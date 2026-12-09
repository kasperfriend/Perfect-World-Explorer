# Profile-guided release builds

The normal release profile already uses fat LTO and one codegen unit. LLVM
profile-guided optimization (PGO) is an optional second pass. It must be trained
with a representative client and camera workload; running only startup or a
headless unit test would bias the profile toward archive loading and test code,
not the renderer.

The Windows x64 workflow is driven by `tools/pgo.ps1`:

```powershell
# 1. Build an instrumented release executable and clear older profile data.
.\tools\pgo.ps1 -Mode Instrument

# 2. Run the instrumented application. Load your normal client and world,
#    follow a representative route, then close the application normally.
.\tools\pgo.ps1 -Mode Run

# 3. Repeat step 2 for additional worlds / sessions, then merge all runs.
.\tools\pgo.ps1 -Mode Merge

# 4. Rebuild the release executable using the merged profile.
.\tools\pgo.ps1 -Mode Optimized
```

For useful training, include the same kinds of work that matter in normal use:
near and distant terrain streaming, static scenery, animated models and world
effects, water/reflection areas, the minimap, and the UI. Keep the graphics
settings and display resolution consistent with the workload you intend to
optimize. Profile data is accumulated across separate `Run` invocations and
written only when the viewer exits normally.

The script defaults to `x86_64-pc-windows-msvc`. Pass `-Target` to build a
different installed Rust target, and pass `-Executable` to `Run` to profile a
specific instrumented executable. The Rust `llvm-tools-preview` component is
installed on demand when `Merge` needs `llvm-profdata`.

All instrumentation and merged profiles live under `target/pgo-data/`, which
is already ignored by Git. Do not commit raw profiles or reuse them across
different target triples. Regenerate profiles after substantial rendering,
asset-loading, or scheduling changes. The optimized binary is built with the
same release profile and `-Cprofile-use`; if no merged profile exists, the
script stops rather than silently producing an ordinary release build.

PGO is intentionally not trained in CI: the repository does not contain the
game client or a representative user route, so CI-generated profiles would
measure an artificial workload and could make the actual application slower.
