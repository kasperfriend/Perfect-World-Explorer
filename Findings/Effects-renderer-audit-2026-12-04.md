# Effects renderer audit — 4 December 2026

## Scope and method

Reviewed the current `main` snapshot at `7cf9eebfc3cfec45fdb2fd277e54bc8f59a5fcbf` and traced the principal effects paths: GFX asset/player/owner, world-effect submission, batched GPU receiver, post-processing, environment fog and Raywatcher canopy shafts. This is a source audit, not a claim of retail visual parity. The retail client archives and a running 1.4.2 client were not available in this review environment; GPU execution and physical-device behavior therefore remain separate acceptance gates.

## High-priority findings

### EFX-01 — Canopy shafts and volumetric fog are coupled at the feature boundary

**Evidence:** `src/modules/raywatcher/mod.rs` exposes one checkbox, “Enable canopy volumetric fog and sun/moon shafts”; `src/modules/raywatcher/gpu.rs` allocates/runs the canopy pass only when `settings.canopy_fog_enabled`; `src/modules/raywatcher/canopy.rs` runs one `fog_march` that always integrates `fog.fog.x` density and accumulates ambient in-scattering, then adds directional sun/moon scattering to the same RGB output. Its alpha is the fog transmittance. Thus enabling the shaft feature also enables atmospheric extinction and ambient fog scattering. The density slider can reduce the effect but is not an independent on/off switch.

**Impact:** The user cannot enable direct sun/moon shafts without also introducing the canopy fog layer. This matches the reported blue/white fog wash when shafts are enabled. The ordinary environment/post fog path is separately controlled, so multiple atmosphere systems can also stack.

**Fix on this branch:** Added independent `canopy_shafts_enabled` and retained `canopy_fog_enabled` as the fog-only switch. The GPU pass now runs when either is enabled; the shader integrates fog extinction/ambient scattering separately from direct shaft scattering, and only fog transmittance contributes composite alpha. Shaft-only therefore produces additive light without fog opacity. Sun/moon light-space maps and dynamic occluders remain the source of shaft visibility; no radial screen-space replacement was introduced. Added a shader regression and settings persistence/default coverage. **Still required:** execute the four combinations on a real GPU and compare against the retail client; this environment cannot perform that visual acceptance.

### EFX-02 — Effect coverage metrics overstate runtime parity

**Evidence:** `Findings/Gfx-effects-parity-estimate-2026-11-09.md` reports 5,459 archive members, 5,456 non-empty roots and 31,034 elements. The 99.2% figure means roots whose element classes are drawable, not that their keys, child dependencies, materials or runtime behavior match. The same report records only 46.8% of roots with all parsed-but-unread keys at defaults (86.0% after excluding keys judged non-pixel-affecting), 762 residual roots, 399 `DummyEle` roots and 82 missing child references. It explicitly notes camera shake is computed but not applied by the general world camera.

**Impact:** “Every class reaches a draw call” or a high drawable-root percentage is not equivalent to correct playback. Missing child assets and unsupported keys can silently omit authored content or alter behavior.

**Required correction:** Keep separate metrics for container parsing, class dispatch, required-key interpretation, dependency resolution, emitted geometry, GPU submission and native visual parity. Do not present class reachability as effect completion. Resolve or explicitly diagnose missing child paths; implement `DummyEle` only after its native behavior is established; route world-owner camera shake to the correct host camera if the native host path is confirmed.

### EFX-03 — Runtime caps can truncate valid authored workloads

**Evidence:** `src/gfx_player.rs` defines `MAX_PARTICLES = 1024` and `MAX_SEGMENTS = 512`; particle quota and ribbon generation are clamped to these hard ceilings.

**Impact:** These limits protect against malformed inputs, but unless the shipped corpus and retail runtime's maximum live counts are checked against them, they can silently truncate legitimate effects. A per-emitter cap also does not by itself bound aggregate work from many roots.

**Required correction:** Census peak authored quotas/live counts and generated ribbon segments over the actual archive, compare with native limits, and expose a diagnostic when a safety cap is reached. Bound aggregate per-frame work separately without silently changing ordinary effect output.

## Medium-priority findings

### EFX-04 — Blended effect ordering needs a deterministic cross-batch guarantee

**Evidence:** `EffectQuad` carries `RenderLayer`, `Priority`, depth-test and blend state. `gfx_effect_gpu.rs` batches by render state and texture. The source comments describe depth-tested quads first within a layer, while transparent blending is order-dependent.

**Impact:** Grouping by texture/state can change painter order if the batching key is allowed to reorder elements with non-commutative blending. A per-layer priority sort is necessary but may not be sufficient when equal-priority elements are split across texture batches.

**Required correction:** Verify the complete sort/group/submit sequence against the retail render-slot manager. Preserve stable source order for ties, and only reorder where the blend/depth state makes it provably safe. Add overlapping translucent/additive fixtures using different textures and priorities.

### EFX-05 — Multiple atmosphere systems can overlap

**Evidence:** The ordinary post chain in `src/post_gpu.rs` independently plans screen fog, underwater distortion, bloom, gamma and sharpening. Raywatcher's canopy pass separately ray-marches fog and composites it over the scene. Environment fog is also passed through world rendering.

**Impact:** Fog may be applied in more than one stage, making color/density depend on enabled features and pass ordering rather than one documented atmosphere model.

**Required correction:** Document and test an explicit pass matrix for above-water, underwater, reflection, refraction and main views. Each pixel should receive only the intended fog terms for that pass. Do not collapse unrelated fog systems into one global toggle.

### EFX-06 — World effects and their lights intentionally have different enablement

**Evidence:** `src/gfx_owner.rs` documents `set_effects_enabled` as gating geometry while retaining light producers. The World settings description says disabling waterfalls/fire/glows keeps their lights.

**Impact:** This separation is sensible, but users may interpret “World effects off” as disabling all visual influence. A torch can remain an illumination source after its flame geometry is hidden.

**Required correction:** Preserve the separation, label it clearly in UI/status diagnostics, and test that toggling geometry does not unregister lights or leak stale light publications after owner removal.

## Systems reviewed

| System | Source path | Audit result |
|---|---|---|
| GFX parser/player and simulation | `src/gfx_file.rs`, `src/gfx_player.rs` | Deeply instrumented native reconstruction; broad unit coverage, but corpus key/dependency gaps remain |
| Scene owners and light publication | `src/gfx_owner.rs`, `src/gfx_light.rs`, `src/scene_lights.rs` | Geometry/light lifetime intentionally separated; ground matching and some client behaviors remain unsupported |
| Batched effect GPU pass | `src/gfx_effect_gpu.rs` | State batching is efficient; transparent ordering requires cross-batch proof |
| World integration | `src/world_models_gpu.rs`, `src/gpu.rs` | Main/reflection/refraction routing exists; must be exercised with live client assets |
| Post-processing | `src/post_gpu.rs`, `src/post_plan.rs` | Bloom, gamma, sharpening, underwater warp and screen fog are separate planned stages; pass-combination tests exist |
| Canopy shafts/fog | `src/modules/raywatcher/canopy.rs`, `src/modules/raywatcher/gpu.rs` | **Confirmed coupling defect EFX-01**; world-space light maps and dynamic occluder maps are present |
| Settings and persistence | `src/modules/raywatcher/plan.rs`, `src/modules/raywatcher/mod.rs` | One combined canopy toggle is the root UI/config limitation |

## Validation limits and acceptance gates

- Existing source-level tests and WGSL validation are useful but do not prove correct output on an actual GPU.
- The README explicitly says shipped-corpus tests skip on CI unless the retail archives are staged and that synthetic GPU tests do not establish in-game visual parity.
- The audit did not have the retail `gfx.pck`, `world.ecwld`, `elementclient.exe` or a running client available. Do not interpret this report as a completed corpus sweep or side-by-side visual verification.
- Before calling the effects renderer complete, run the archive-required tests with `PWE_CORPUS=require`, run the GPU checks on Windows/NVIDIA plus at least one other vendor, and compare matched locations/time/weather/camera positions against the original client.

## Fix order

1. [x] Split canopy shafts from fog (EFX-01); add independent compositing and source-level regression. Real-GPU four-way visual validation remains open.
2. Verify and repair effect ordering across texture/state batches (EFX-04).
3. Add diagnostics/corpus checks for particle/ribbon caps (EFX-03).
4. Resolve or explicitly classify the remaining GFX dependency/key gaps (EFX-02).
5. Add cross-pass atmosphere tests and clarify geometry-vs-light toggles (EFX-05/06).
