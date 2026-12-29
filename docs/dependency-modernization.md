# Dependency modernization plan

Target branch: `chore/modernize-dependencies-2026`
Base: `main`
Policy: compatibility-first; no changes to `main`, no merges, and no dependency major bump without a compile-and-runtime validation path.

## Goals

Move the application to the newest mutually compatible stable dependency stack, not merely the newest individually published versions. Preserve the supported client formats, world rendering, editor/modules, Windows-native upscalers, and Linux CI coverage.

## Migration sequence

### 0. Establish a reproducible baseline
- Record the exact baseline commit and lockfile.
- Run the existing PR workflow unchanged on the branch.
- Preserve all current CI gates and build scripts.
- Treat warnings, skipped tests, and missing Windows coverage as findings, not proof of success.

### 1. Low-risk dependency refresh
- Refresh all dependencies within their current semver requirements.
- Remove duplicate versions where Cargo can unify them safely.
- Review Rust MSRV and platform feature changes before raising the toolchain.
- Keep `Cargo.lock` committed and use `--locked` for validation.

### 2. Graphics/UI stack migration (one compatibility unit)
- Upgrade `wgpu`, `wgpu-hal`, `naga`, `egui`, `egui-winit`, `egui-wgpu`, and `winit` together.
- Current upstream compatibility evidence (egui 0.38.0): the official egui workspace pins `wgpu = 30.0`; egui 0.38.0 uses edition 2024 and Rust 1.95. Therefore the first full-stack candidate is egui/egui-winit/egui-wgpu 0.38.0 with wgpu/wgpu-hal/naga 30.0.x (lock the newest compatible patch), and winit 0.30.x. The newer wgpu 31.0.1 must not be mixed into this stack unless egui-wgpu is upgraded to a release that explicitly supports it or the renderer integration is maintained as a tested fork. Do not combine independently latest but incompatible versions.
- Replace or rebase the local `vendor/egui-wgpu` fork against the matching upstream release, then reapply only project-required patches with documented reasons.
- Migrate renderer construction, texture/buffer APIs, surface configuration, device/adapter requests, egui input/output, and event-loop APIs.
- Validate WGSL parsing/validation and SPIR-V import/export paths against the selected Naga version.

### 3. Windows native graphics integrations
- Upgrade `d3d12`, `wgpu-hal`, `winapi`, and raw-window-handle as a coordinated ABI/API change.
- Audit every `as_hal()`, native D3D12 device/queue/resource access, DXR path, FSR path, and external SDK FFI boundary.
- Keep optional vendor SDK loading and fallback paths intact. Never make a native upscaler mandatory for startup.
- Validate Windows x64 release and debug builds, plus feature initialization/fallback diagnostics.

### 4. Remaining ecosystem
- Review `minifb`, `rodio`, `image`, `png`, `flate2`, `zstd`, `glam`, `goblin`, `bytemuck`, `ahash`, `sha2`, `encoding_rs`, and `mimalloc`.
- Upgrade each to the newest compatible stable release; check changed defaults, feature names, MSRV, licensing, and unsafe/FFI changes.
- Avoid unnecessary major upgrades when the project has no measurable benefit or migration/test coverage.

### 5. Verification and release safety
- Run formatting, all-target checks, unit tests, shader validation, archive/client-matrix tests, and repository-specific audits.
- Run the existing Linux workflow and Windows build workflow on the exact candidate commit.
- Compare startup, world loading, terrain/water/foliage/effects, UI/editor modules, audio, window resize/fullscreen, and native upscaler fallback behavior.
- Inspect the final dependency tree for duplicate major versions, yanked crates, advisories, and unused direct dependencies.
- Publish a PR with a dependency inventory, migration notes, CI results, and any explicitly deferred incompatibilities.

## Current findings (baseline)

- `wgpu 0.19.4`, `wgpu-hal 0.19.5`, `naga 0.19.2`, `egui 0.27.2`, `egui-winit 0.27.2`, `egui-wgpu 0.27.2`, and `winit 0.29.15` form the current graphics/UI generation.
- The repository has a local `vendor/egui-wgpu` fork pinned to egui/epaint 0.27.2 and wgpu 0.19.1. It cannot be version-bumped independently.
- Windows code directly depends on `wgpu-hal` and `d3d12` and uses native D3D12 handles. This is a compatibility boundary, not an ordinary Cargo update.
- The lockfile already resolves many non-graphics dependencies to recent patch releases. A lockfile-only update would not address the main modernization gap.
- The project targets Rust edition 2021. egui 0.38.0 itself requires Rust 1.95 and edition 2024, so the candidate toolchain must be pinned to at least Rust 1.95 while the application can remain edition 2021 initially. This MSRV increase is a deliberate compatibility cost and must be reflected in build documentation and CI.


## Candidate release targets (to be confirmed by CI)

| Crate | Current lock | Candidate | Migration note |
|---|---:|---:|---|
| `wgpu` / `wgpu-hal` / `naga` | 0.19.x | 30.0.2 | Match egui-wgpu 0.38's declared wgpu 30.x dependency; don't force wgpu 31.x into this stack. |
| `egui` / `egui-winit` / `egui-wgpu` | 0.27.2 | 0.38.0 | Coordinated API migration; upstream egui-wgpu is preferable to a stale fork, subject to auditing the local fork's custom patches. |
| `winit` | 0.29.15 | 0.30.x | Event-loop/window API migration. |
| `pollster` | 0.3.0 | 0.4.x | Low-risk async-blocking helper update. |
| `glam` | 0.27.0 | 0.34.2 | Audit changed math APIs and numerical behavior in world transforms. |
| `minifb` | 0.27.0 | 0.29.0 | Audit X11 feature and window/input behavior. |
| `rodio` | 0.17.3 | 0.23.0 | Breaking audio API and cpal 0.18 update; preserve MP3/Vorbis/WAV decoding and Windows output. |
| `d3d12` | 0.19.0 | 22.0.0 | Major wrapper version jump; inspect API and ABI before changing native FFI calls. |
| `image` | 0.25.10 | 0.25.x latest | Stay within current major; preserve DDS/BMP/TGA/PNG/JPEG features. |
| `png` | 0.17.16 | 0.18.x | Breaking API candidate; migrate only after checking direct decoder/encoder usage. |

## Implemented migration

The branch now contains the coordinated API migration rather than a candidate manifest-only update. `Cargo.toml` targets `wgpu`/`wgpu-hal`/`naga` 30.x, `egui`/`egui-winit`/`egui-wgpu` 0.38.x, `winit` 0.30.x, `rodio` 0.23.x, and the listed current ecosystem versions. Renderer, window lifecycle, audio, native D3D12, shader and GPU regression sources were migrated together. The old `vendor/egui-wgpu` patch was removed in favor of the matching upstream crate. `Cargo.lock` is committed and CI uses locked resolution.

These versions are selected as one compatible stack, not as independently newest releases. In particular, the egui 0.38 integration is aligned with wgpu 30.x; do not upgrade only one member of that graphics stack without re-running the complete cross-platform validation.

## Verification status

The standard Windows x64 job has successfully compiled the standalone viewer and uploaded the `Perfect-World-Explorer-Windows-x64` artifact on commit `5d8a1698a7c4d0b656dc7fdeebb84d1d4d1f47fe`. The Linux unit suite reported 1,911 passed, 0 failed, and 3 ignored on that commit. The terrain GPU regression exposed a mismatch in the test fixture's far-vertex format; the fixture was corrected to the production `Float32x3 + Snorm8x4` 16-byte layout. The full workflow is being rerun on the corrected head; this document must not be read as claiming that run has passed until both jobs finish successfully.

## Acceptance criteria

- All changes remain on this branch until reviewed.
- `Cargo.lock` is regenerated from the candidate manifest and committed; CI uses `--locked` for repeatable validation.
- No silent fallback or skipped test is counted as a passing validation.
- Linux checks and Windows build both pass on the final commit.
- No renderer, shader, archive, or client-format regressions are knowingly accepted.
- The PR remains unmerged.
