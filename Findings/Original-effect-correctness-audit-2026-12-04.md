# Original game effect correctness audit — 2026-12-04

## Scope and evidence

This audit is about reproducing the original Perfect World 1.4.2 client effect behaviour, not adding new visual effects or optimizing the renderer. It covers both the retail GFX graph (root/child ownership, per-element clocks and controllers, geometry, texture sampling, blend/depth/fog state and light publication) and the scene-level sky, celestial, cloud, weather, water, glow/post-process and audio effect systems.

The audit branch was created from the repository's then-current `main` at `7cf9eebfc3cfec45fdb2fd277e54bc8f59a5fcbf`. Existing reverse-engineering reports and source comments were checked against the current implementation, especially:

- `src/gfx_file.rs`: text container grammar, element/controller fields and version gates.
- `src/gfx_player.rs`: root clocks, controller sampling, particle/beam/trail/decal geometry, UV animation and camera shake.
- `src/gfx_owner.rs` and `src/gfx_light.rs`: world ownership, child roots and point-light publication.
- `src/gfx_effect_gpu.rs`, `src/gfx_decal.rs`, `src/gfx_decal_gpu.rs`: render-layer ordering, textures, blend/depth/fog state and static decals.
- `Findings/Every-effect-2026-11-08.md`, `Findings/Gfx-effects-parity-estimate-2026-11-09.md`, `Findings/World-effects-2026-11-09.md`, and the GFX reverse-engineering reports.

The historical corpus figures below are measurements recorded by the repository's previous audit against the staged retail `gfx.pck`; they are not a fresh extraction in this environment. The original client executable and the complete 1.4.2 asset set are not staged in this branch, and no live-client visual comparison was available. Accordingly, this report distinguishes binary-backed findings, corpus measurements, code-path findings, and items still requiring a client capture. It does not turn a plausible visual explanation into a claimed fix.

## Executive result

The viewer has unusually broad GFX format and class coverage: the recorded retail census contains 5,459 roots, 31,034 element records and 76,519 controller records. All 21 element IDs found in that census are decoded, and all 13 controller types found there are parsed/dispatched. That is **format/class coverage, not full behavioural parity**. The current player also consumes the average-generation fields (`IsAvgGen`, `AvgGenSeg`, `IsAvgGenSeq`). `ScaleNoOff` remains unread by the runtime: the available 1.5.2 Angelica source applies its matrix-order switch only to a bound particle's per-particle `DummyEle` attachment in `TickDummy`, not to ordinary particle emitter placement. It must be implemented together with that attachment lifecycle and verified against the original 1.4.2 client. The current player consumes `YawEffect` in the ground-draped element-100 path, but the older census identifies a second 11-record path that remains unimplemented; `YawEffect` is therefore only partially covered.

The earlier parity census measured 4,694 of 5,456 non-empty roots (86.0%) as having all visual keys at their client defaults. The remaining 762 roots are not all renderer defects: 43 were the grid class before its implementation, while the others carry one or more visual fields the player parses but does not yet consume. This 86.0% must not be presented as “86% of effects work correctly”; it says nothing about correct behaviour of fields that are consumed, root composition, host integration, or final GPU output.

## Confirmed correctness already present on main

These are not proposed changes. They are existing fixes that must be preserved during further work:

1. **GFX grammar and version handling.** The parser's version ceiling is the SDK format ceiling (103), not the maximum version observed in one 1.4.2 pack. Newer versions are read using the latest known grammar and reported, rather than rejected solely for being newer.
2. **Independent geometry and light loading.** A point-light parser error no longer causes the entire GFX owner and its sprites/particles/trails to disappear. The geometry half remains live and the light failure is reported separately.
3. **Texture addressing and scrolling.** The effect path uses the GFX texture archive path and a repeating sampler. Clamping scrolling UVs was shown to freeze single-image waterfalls and stretch edge texels; that regression was reverted. `TileMode` is a distinct UV-window/scroll mode, not a reason to clamp the sampler.
4. **Ring and grid geometry.** Element 140's default section count is 36 when `Sects: 0`; pitch changes the upper/lower radii rather than rotating the ring; grid elements spread one texture rectangle across their lattice rather than restarting the full image in every cell.
5. **Ground-matched decals.** The sprite path has terrain draping support with the client's two-unit grid and four-cell cap, including the yaw-on-ground-normal path selected by `YawEffect`. Ground matching for the separate grid-decal class remains an open case.
6. **Fractal/curve and particle corrections.** The history records fixes for element 190 segment direction/count, fractal strip UV orientation and half-width, controller 107 amplitude units, and the absent-`TexInterval` flipbook fallback. In particular, the centimetre conversion on controller 107 is intentional and must not be removed: the earlier retraction was disproven by a 708-unit out-of-bounds result.
7. **Corpus-test visibility.** The current `corpus_root()` / `open_pack()` paths call `crate::pck::corpus_absent` when the staged data is missing. Corpus-dependent tests must be considered skipped when the retail data is absent, never counted as evidence of a pass.

## Implemented on this branch: particle ground snapping

The particle birth path now implements the recovered terrain snap rather than leaving it inert. The native gate at `0x715cee` is `(IsBind && element+0x1b5) || element+0x23e` (`Facing` for bound particles, or `IsStartOnGrnd` independently). When that condition is true, the client calls `0x41a430` with the particle position at node`+0x10` and writes the sampled terrain height to node`+0x14`.

The animated player applies the same gate to each newborn particle. Its particle positions are stored in element-local space, while the terrain query is in world space, so the implementation transforms the spawn point through the element placement, samples height at world X/Z, replaces world Y, and transforms the result back into element-local space before simulation continues. Missing terrain hits and invalid/non-finite transforms leave the original spawn position unchanged.

Both in-app host paths already provide the terrain sampler: Walker effects use the map's terrain query in `src/modules/walker/gfx.rs`, and world-placed effects use the renderer's terrain query through `src/world_models_gpu.rs` and `Manager::effect_quads_with_ground`. Thus this covers both Walker-owned and world-owned GFX effects; headless callers with no terrain sampler retain the no-op fallback.

Regression tests pin the native gate truth table, world-space height replacement for a rotated and non-uniformly scaled emitter, and unchanged positions when the sampler or terrain hit is absent.

## Confirmed remaining parity gaps

The following fields are parsed but not fully applied by the runtime player. Counts are from the recorded 5,459-root retail census and overlap; they must not be summed.

| Priority | Field / behaviour | Recorded impact | What is missing |
|---|---|---:|---|

| P1 | `DummyEle` | 399 roots affected (363 blocked by this alone) | Still open. The 1.5.2 Angelica source shows a particle emitter clones the named `IsDummy` element for every live particle, then supplies particle-specific transform, colour, scale, tick and render calls. The current runtime has no per-particle effect instance or lifecycle; drawing the linked element once or treating it as a shared basis would be wrong. The source is corroboration, not proof of exact 1.4.2 binary parity. |
| P1 | `ScaleNoOff` | 178 roots affected (169 alone) | Still open and coupled to `DummyEle`. The public 1.5.2 Angelica source shows the flag selects the matrix multiplication order for each bound particle's cloned dummy attachment in `TickDummy`; it does not change ordinary particle emission/render placement. Implement it only with the per-particle attachment lifecycle, then verify against the 1.4.2 client. |
| P2 | `AlphaCmp` | 8 roots / 9 models | Authored model alpha comparison is parsed but not applied by the GFX model path. The exact comparison function and reference need native confirmation; do not substitute a guessed alpha cutoff. |
| P2 | `StrokeAmp` | 7 roots | This affects the entire shipped element-151 lightning-bolt population. Its native amplitude law must be recovered before enabling a guessed width/offset multiplier. |
| — | ribbon material/origin parameter flags | 11 roots each | **Not a visual gap.** The Angelica source review identifies `EnableMat`, `EnableOrgPos1` and `EnableOrgPos2` as `ID_PARAM_*` hooks for host-driven `UpdateParam` changes (`m_bOutParamChanged` rebuilds the path). This viewer has no such host parameter driver, so the authored endpoints/material remain static; there is no missing autonomous animation to add. |
| — | fractal position parameter flags | 9 roots each | **Not a visual gap.** `Pos1Enable` and `Pos2Enable` are the same host-driven parameter hooks, not autonomous render gates. Without an external driver, the static `StartPos`/`EndPos` values are the values the effect uses. |
| P2 | `YawEffect` second path | 11 of 30 authored records | The current `drape_sprite` path handles the 19 records that enter the ground-draped element-100 branch. The remaining records use the second native branch (`0x71f84e` / `0x7872d0` in the older disassembly notes), whose orientation basis is not yet decoded. |
| P2 | root `2DRender` | 3 roots | The known `Set2DRender` side effect is now applied: it disables depth testing for every element in the root. The separate 2D scheduling/projection path is still not represented; `2DBackLayer` ordering (12 roots) also remains open. |
| P2 | `Warp` distortion | 979 elements in 708 roots | The player correctly excludes these from the ordinary card pass, but there is no native-equivalent distortion queue/pass to bend the already-rendered scene behind them. |
| P2 | element-170 sound | Sound records are parsed and logged, not played | Sound archive resolution, event timing, looping and spatial/2D playback are not wired into the effect graph. |
| P2 | element-210/211 ground matching | 216 grid records in the current source census; the ground-matched subset is not freshly counted | The sprite drape implementation does not automatically implement the separate grid-decal class's ground handling. |

### Host integration: camera shake is applied to the render view

The player computes a per-root `ShakeCam` offset, and the Walker GFX aggregation exposes `camera_shake()`. The recorded corpus contains 241 roots with `ShakeCam` and the matching root-level type-112 fractal-noise controller. The host now consumes the combined Walker and active world-owner aggregates once per frame through `Camera::view_position()` and `Camera::view_matrix()`: each active world GFX player contributes its offset, and the result is applied to the effective render eye while the persistent `Camera::pos` remains untouched. Raster, water, overlay and ray-tracing view matrices therefore share the same shaken camera transform without accumulating shake into movement, teleportation, audio position or world state. The ray-tracing eye, camera light, grass eye, sky, fog, water/reflection, camera-relative culling and spatial-audio listener also use the effective render position; map/UI navigation and movement continue to use the unshaken base position.

This closes the host-integration gap for both Walker-owned and world-owned GFX roots. World-owner aggregation also ignores roots whose request is inactive or whose owner state is no longer `Live`, even if the previous frame's player has not yet been released; the regression test pins both transitions to zero shake. Native camera-shake parity is still incomplete: the type-112 gradient-noise fade curve and octave weighting remain undecoded, and the exact multiplication order of the two random-axis quaternions is not recovered. The player therefore retains its seeded `fbm` approximation and a fresh random unit direction built from the same two angles. The offset is refreshed after the module update and used by the next rendered view, because Walker advances its GFX player during rendering. The one-frame handoff is deliberate and avoids advancing effects twice or mutating the camera while secondary views are rendered.

## Unread fields with no visual effect: closed

The earlier census treated ribbon/wave/fractal parameter-enable fields as renderer gaps because the player did not branch on them. That was too broad. The Angelica source review in `Findings/agent-lists-review-2026-11-09.md` traces these flags to the `ID_PARAM_*` interface: a host may enable and update endpoints/material at runtime, and `m_bOutParamChanged` triggers path rebuilding. The viewer currently has no corresponding external parameter driver. In that state, the flags do not create autonomous movement, geometry, or material changes; the parsed authored values remain the inputs. They are therefore not missing visual effects. The census retains them as unread fields for completeness but excludes them from the visual-blocker set. This does not claim that a future parameter-driver feature is implemented. The same classification applies to two other unread keys: `Use3DCam` is stored but `A3DGFXModel::IsForceUse3DCamera` returns false unconditionally, and `RenderSide` is loaded/clamped but never read after construction. Both are inert in the client and must remain visible in the full unread census without being treated as renderer defects.

## Composition and asset-resolution findings

- The recorded graph census has 1,530 child references; 82 point to paths absent from the staged archive, across 31 distinct names. These are authored/data-pack omissions, not renderer defects. Keep them visible in diagnostics and do not silently substitute unrelated assets.
- Child references are not equivalent to independent top-level placements. Any future parity census must compare the fully resolved graph and preserve parent transforms, active windows, time scaling and owner identity.

- A missing texture must remain distinguishable from a transparent or intentionally empty texture. White stand-ins are useful diagnostics but are not parity.
- Light element 130 is a separate point-light producer. Other elements carrying noise keys such as `Amplitude`, `WaveLen` or `LightNum` must not be misclassified as lights. Unsupported light records must not suppress otherwise renderable geometry.

## Render-state audit

The runtime effect GPU pass groups quads by layer, priority, tile mode, blend pair, texture and depth-test state. It uses client-derived colour/alpha modulation, disables lighting and culling for quads, uses the authored D3D8 blend pair, and keeps quad depth writes off. Element-160 skin draws are a different path: their `WriteZ` field controls model depth writes. Additive slots use black fog (`GFX_FOG_ZERO`); other slots use current region fog. These distinctions are deliberate and should not be collapsed into one generic “effect” pipeline.

Remaining verification work is a capture-driven comparison of the same retail root and frame in the original client and viewer. In particular, render-layer ordering, overlapping translucent sheets, alpha-test edges, fog transitions, animated UVs and model-slot depth writes cannot be certified from parser tests alone.

## Scene-level effects outside the GFX graph

These systems were cross-checked against the existing native-recovery reports and current implementation. They already have substantial code and regression coverage, but their remaining gaps are separate from the element/controller gaps above.

| System | Existing recovered/implemented behaviour | Remaining parity gap |
|---|---|---|
| Sky and celestial | AutoFamily day/night sky IDs and the three textures per set are loaded; the 0.5 day/night selector, 1000 ms transition, sun/moon visibility and elevation curves are represented. The sky sphere rotates on native X/Y axes at 0.018 rad/s, separate from the 0.003 roof-texture drift. The sun/moon visibility and elevation curves are represented. The flare textures may be discovered, but the lens-flare chain is intentionally not rendered: `flare_texture_present()` returns false and the sky shader contains no flare projection/compositing path. | The full 15-sprite screen-space projection and atlas mapping, precise viewport metric and native camera-view direction input remain unimplemented. The 54-point occlusion mask, off-screen accumulation target and band-object pass are also incomplete. |
| Clouds | .cld grid/group data is parsed and bounds-checked; client cumulus texture/atlas selection, depth/fog and main/reflection/refraction submission are present, with a persisted CloudDetail gate. | The current billboard geometry and group scale do not reproduce the native cloud primitive/point-size and time-shading path; secondary water-mask admission is not fully matched. |
| Rain and snow | Regional rain/snow flags are independent; the strict 33 ms clock and client textures are used. Reversed-Z depth, fog, secondary-view clipping and submerged-camera water-mask suppression are covered by tests. | This is still deterministic shader-generated precipitation, not the native per-object RNG/lifetime simulation. Native spawn randomness, lifetime/reset state, terrain collision, wind, impact/splash and exact transition semantics are not complete. |
| Regional fog and visibility | Day/night and underwater fog, EC-BSD local/default selection, AutoFamily fallback ranges/colors, reflection/refraction fog and precipitation fog are wired. | Native material/weather fog variants and authoritative main-world visibility/far-distance policy remain unresolved. |
| Water and refraction | Recovered water shader sources, normal animation, refraction/underwater paths, edge-mask work and alternate-area material have synthetic GPU coverage. | The water implementation is explicitly not parity-certified: low-quality/scroll modes, exact target/clear/depth state, below-surface fog, area-overlap order, RNG phase, dynamic water lighting/fog and live texture comparison remain open. |
| Glow and post-processing | The 17 named full-glow resources are accounted for; blur/mono/sharpen ordering is tested. The underwater warp's texkill is reproduced and spacewarp_tl is confirmed as an equivalent shader variant. | The runtime per-vertex warp-offset scale is still approximated because its stream is generated in native code. Final target dimensions and live-output comparison also remain unverified. |
| Scene audio | World-audio asset decoding and distance/day/night voice selection have Windows synthetic-fixture coverage. | GFX element-170 sound records are still not connected to the effect graph's event timing/loop/spatial playback. |

The sun-shaft/fog separation work tracked separately in PR #72 is intentionally untouched by this branch; this audit does not claim to resolve that PR's outstanding behaviour. These scene-level gaps are recorded rather than filled with new guesses: their remaining rules require the original client call sites, assets or same-frame visual captures.

## Scope boundary and safe next steps

This pass now includes six evidence-backed runtime fixes: `ShakeCam` is applied through the shared camera view transform without mutating the persistent camera position; root `2DRender` disables depth testing as the native setter specifies; newborn particles use the recovered native terrain-snap gate and world-height query; element-152 trails clear their vertex ring on each native `ResumeLoop` boundary when `ResetLoopEnd` is set; the sky sphere rotates on the recovered X/Y axes at 0.018 rad/s; and the 15-sprite flare uses the recovered signed per-sprite axis-offset table rather than an evenly spaced approximation. The remaining open gaps have different native semantics and are not safe to “fix” by applying generic multipliers, forcing every parsed field, or changing shared render state. The repository has previously had plausible-but-wrong changes to the sampler and controller-107 amplitude; both produced visible regressions and were later reverted. A correctness fix should land only with at least one of:

- a recovered native call-site/field rule,
- a retail-corpus measurement that distinguishes competing interpretations, or
- a regression test that fails on the old implementation and passes on the proposed one.

The current player consumes the average-generation fields, so they are removed from the open list. `YawEffect` is only partially implemented: the ground-draped element-100 path handles the 19 records that reach it, while 11 records remain on a second native path. `MatchSurface` is not counted as a separate defect: the ground-aligned frame already covers the observed 16 sprite records. Remaining implementation work includes the second `YawEffect` branch, extending grounded projection to the separate grid-decal class only if its class-specific vertex rules can be established from existing source, the ribbon/child/emitter `ResetLoopEnd` overrides whose caller gating remains unknown, and auditing particle/ribbon/trail composition against corpus assertions. The current source confirms 216 grid elements, but the `MatchGrnd` subset has not been recounted; 216 is a class population, not a claim that all 216 request ground matching. `DummyEle`, `ScaleNoOff`, `AlphaCmp`, `StrokeAmp`, the remaining `YawEffect` branch, full root 2D scheduling/projection and `2DBackLayer` ordering, Warp distortion, effect-sound playback and the exact type-112 noise law remain blocked by missing native behaviour or asset evidence. The remaining visual work must be checked against the 1.4.2 client with the same assets and scene/time settings.

## Validation status

- Static source review: performed on the listed effect modules on `main`, with the runtime fixes applied on this branch.
- Prior retail corpus counts: reused from the dated findings listed above; not regenerated in this environment.
- Baseline CI: workflow run `47335645567` passed both Linux and Windows jobs on implementation commit `45b67730f86fadece5a6af70ebbacd48c4137c74`. Linux passed viewer unit tests, formatting, cross-version matrix checks, the GFX light audit, production shader regressions, software-Vulkan checks, the headless effect-preview smoke test, terrain residency and the terrain per-view GPU check. Windows passed the standalone viewer and audio/scene diagnostic builds, synthetic audio decoding and world-audio selection tests, survey-tool build, portable staging and artifact upload, and package-layout audit.
- The later commits add per-element trail-ring reset, two-axis sky-sphere rotation and native flare-axis placement. They still require a fresh full Linux/Windows CI run on the current PR head; run `47342641087` checked an intermediate head and failed its rustfmt gate before the latest formatting correction.
- Local build: not run because this environment has no local checkout or Rust toolchain; the CI builds above are the build validation.
- Original-client side-by-side captures: not run. The matching 1.4.2 client assets were not accessible through the connected file source in this environment.
- Runtime changes in this audit: `ShakeCam` is wired from Walker and active world GFX owners through the shared camera view transform, including ray-tracing eye and camera-relative render consumers. Inactive or failed world owners no longer leave a stale shake offset behind. Root `2DRender` forces GFX quad/model depth testing off in the animated player. Newborn particle terrain snapping uses the native `(IsBind && Facing) || IsStartOnGrnd` gate and the existing terrain sampler in both Walker and world-owner host paths. `ResetLoopEnd` clears the element-152 trail ring at each native element-play boundary. The sky sphere uses the separate native X/Y angle accumulators; the flare shader uses the native 15-entry signed axis-offset table, while viewport-size metric, exact view-direction input and the full 54-point occlusion/off-screen target remain unresolved. Regression coverage pins these behaviours. Other unresolved field semantics remain unchanged.


## 2026-12-04 follow-up: sky rotation and flare placement

The current branch additionally restores the native sky-sphere X/Y angle accumulators at 0.018 radians/second, independently of the roof texture's 0.003 drift. Only the sky-sphere lookup direction is rotated; sun, moon and flare overlays retain their separately computed view directions. The same angle snapshot is uploaded for the main and reflected sky passes. A regression test checks elapsed-time/frame-rate independence and the shader separation.

The flare shader now places each of its 15 atlas ghosts using the recovered signed per-sprite axis-offset table, rather than evenly interpolating between the sun and screen centre. The size and UV tables remain intact. This is a narrower parity improvement, not a complete flare port: the exact viewport metric, native camera-view direction input, 54-point occlusion mask and off-screen accumulation/band-object pass remain open. No original-client visual comparison was possible in this environment.

The previous flare shader also carried an unused 1×1 depth texture and a six-sample placeholder whose `|| true` fallback always returned fully visible. That was not native occlusion and performed no scene-depth rejection. The placeholder texture, sampler, rebinding method and guessed taps have been removed; the visible result is unchanged and the flare weight is explicitly the sun visibility fade. The native 54-point mask, accumulation target and band-object pass remain unimplemented rather than represented by a fake depth path.

The trail ResetLoopEnd fix remains intentionally scoped to the element-152 trail class. The ribbon, child and emitter overrides have different native implementations and caller gates; they are not inferred from the trail behaviour.


### Sibling binding status

`BindEle` is already implemented in the current animated player and is not an outstanding parity gap. `Player::new` resolves each name after the full sibling array exists; `advance_element` uses the resolved target's stored placement as the follower's parent basis and stops a dependent when its target ends. Regression tests cover bound placement, missing-target fallback, target completion, and mutual bindings. The archive-corpus test `corpus_bind_names_resolve` checks 968 authored references and 967 resolved siblings (one target name is absent). The earlier reverse-engineering paragraph about the attach direction is historical; it must not be read as the current viewer behaviour.
