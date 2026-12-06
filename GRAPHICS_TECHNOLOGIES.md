# Graphics technologies — what ships, what is gated, what is unverified

The Graphics tab lists every provider, including ones this build cannot run.
Unavailable entries stay visible with the exact reason. Nothing here is
faked: the viewer never substitutes a different algorithm and presents it as
the selected one.

## Antialiasing and texture filtering

| Graphics control | Status | Behaviour |
|---|---|---|
| Antialiasing: Off | **Works** | No additional spatial pass. Vendor temporal upscalers retain their own reconstruction/AA. |
| Antialiasing: FXAA | **Implemented** | Single-pass FXAA-style luma edge detection and directional filtering in the final native/bilinear resolution-scale blit, including after FSR 1 EASU/RCAS. Not stacked on successful DLSS, FSR 2/3/4 or XeSS reconstruction. |
| Antialiasing: MLAA | **Implemented** | Lightweight two-stage morphological edge detection and neighborhood resolve at display resolution. The edge-aware resolve is applied after native/bilinear scaling and after FSR 1 EASU/RCAS. |
| Antialiasing: SMAA + TAA | **Implemented, runtime-unverified** | Viewer hybrid: reference SMAA 1x edge/weight/neighborhood resolve feeds the native-resolution 8-phase temporal reprojection path. Uses the existing depth/object-motion rejection and clipped history; this is explicitly not advertised as reference SMAA T2x. Requires Upscaling Off. |
| Antialiasing: SMAA 1x | **Implemented** | Reference SMAA 1x three-pass pipeline: luma edge detection with local-contrast adaptation, diagonal and corner pattern searches, precomputed area/search lookup textures, then neighborhood blending. Runs after native/bilinear scaling or FSR 1 EASU/RCAS. Spatial only; no temporal history or ghosting. WGSL port and lookup data are MIT-licensed and attributed in `src/shaders/SMAA-LICENSE.md`. |
| Antialiasing: CMAA2 | **Implemented, runtime-unverified** | Intel CMAA2 2.3 single-sample compute port: conservative luma edge detection, candidate compaction, indirect candidate dispatch, Z-shape/simple-shape blending and deferred per-quad resolve. Runs at display resolution after native scaling, bilinear upscaling, Lanczos downsampling, or FSR 1 EASU/RCAS. Uses bounded storage buffers and drops overflow work safely. The WGSL port is Apache-2.0 licensed and attributed in `src/shaders/cmaa2.wgsl`; full license in `src/shaders/CMAA2-LICENSE.txt`. MSAA integration is not included. |
| Antialiasing: DLAA | **Implemented** | NVIDIA NGX native-resolution temporal antialiasing. Selects DLSS with the provider's DLAA quality mode (1.0× render resolution); requires a supported RTX GPU and DLSS runtime. |
| Antialiasing: FSR 3.1 Native AA | **Implemented** | AMD FidelityFX temporal native-resolution antialiasing (1.0×); selects the FSR 3.1 provider's Native AA quality mode and requires its supported runtime/backend. |
| Antialiasing: FSR 4.1 Native AA | **Implemented** | FSR 4 temporal native-resolution antialiasing (1.0×); selects the FSR 4 provider's Native AA quality mode and requires its supported runtime/backend. |
| Antialiasing: XeSS Native AA | **Implemented** | Intel XeSS native-resolution temporal antialiasing (1.0×); selects the XeSS AA quality mode and requires a supported XeSS runtime/device. |
| Antialiasing: TAA | **Implemented** | Native-resolution 8-phase Halton jitter with reversed-Z depth reprojection, the renderer's object-motion/coverage attachments, history-depth rejection at disocclusions, and 3×3 neighborhood-clamped history. History resets on camera cuts/resizes and is not layered over vendor temporal reconstruction. |
| Antialiasing: TAAU | **Implemented, runtime-unverified** | Temporal upscaling to the native output extent using the same 8-phase jitter, reversed-Z camera reprojection, object-motion/coverage attachments and disocclusion rejection. Scene colour/depth/motion are sampled at the selected 50%–100% render scale; colour and depth history are accumulated at display resolution. Catmull–Rom reconstruction is locally clamped to source samples, temporal history is clipped in YCoCg to a 3×3 neighborhood envelope, and moving-object feedback is reduced with pixel motion. History resets on camera cuts and either render/output extent changes. |
| TAA history filter: Catmull-Rom | **Implemented, optional** | Uses the optimized 9-bilinear-fetch Catmull–Rom bicubic reconstruction when sampling the reprojected history buffer, reducing the repeated bilinear blur described in Microsoft's Xbox TAA sample. Bilinear remains the fast default. Catmull–Rom's negative lobes can ring around extreme contrast edges. |
| TAA history clipping: Variance | **Implemented, optional** | Replaces the existing YCoCg 3x3 neighborhood AABB with mean +/- 1.25 standard deviations from first and second moments. This tighter statistical envelope can reduce stale-history ghosting, but is more sensitive to local changes; AABB remains the default. Based on the variance-clipping approach described in Microsoft's Xbox temporal AA sample. |
| Temporal history resolution: 200% | **Implemented, optional** | TAA, TAAU and SMAA + TAA can keep history at 2x output width and height (4x history texels). The reprojection resolve runs at that larger extent and a Mitchell–Netravali low-pass pass downsamples to the window. This is a focused adaptation of the high-resolution-history idea described for Unreal TSR, not a port or claim of full TSR. The viewer falls back to native history if 2x exceeds the adapter's maximum 2D texture dimension. |
| Antialiasing: SSAA 1.1x / 1.2x / 1.25x / 1.5x / 2x / 3x / 4x | **Implemented** | Renders the world at 104.9% / 109.5% / 111.8% / 122.5% / 141.4% / 173.2% / 200% per axis (1.1x–4x total samples), then resolves with a footprint-scaled Lanczos-2 low-pass filter. Presets are enabled only with Upscaling Off and override the Resolution scale slider, giving finer quality/performance steps. |
| Anisotropic filtering: 1x–16x | **Implemented** | One persisted setting drives terrain colour, far-tree, ordinary world-model, Walker and Populator model samplers. The selected level is applied when samplers are created; restart after changing it. |

Resolution scale above 100% is supersampling (SSAA): the fixed presets provide
1.1x, 1.2x, 1.25x, 1.5x, 2x, 3x and 4x total samples per output pixel, with
105%, 110%, 112%, 123%, 141%, 173% and 200% render scale per axis. It remains independent of
the FXAA/MLAA/TAA selector when no temporal provider is active. FXAA is the cheaper
single-pass option; MLAA is a lightweight two-pass morphological filter; SMAA 1x
uses the reference three-pass edge/weight/neighborhood algorithm and is the
higher-quality spatial choice. TAAU is the temporal option when a lower scene
render resolution is needed: it reconstructs directly into display-resolution
history rather than applying a one-frame bilinear enlargement. It requires
Upscaling Off and uses the Resolution scale control up to 100%. SMAA is not stacked on temporal DLSS, FSR 2/3/4,
or XeSS reconstruction.

The optional Catmull–Rom history filter uses the nine-fetch bicubic reconstruction described in Microsoft's Xbox TAA sample. It sharpens reprojected history relative to a single bilinear lookup, at extra texture-sampling cost; the default remains bilinear for compatibility and speed. The nine-tap optimization combines the middle two samples into one hardware bilinear lookup per axis: https://learn.microsoft.com/en-us/samples/microsoft/xbox-gdk-samples/temporalantialiasing/ and https://vec3.ca/posts/bicubic-filtering-in-fewer-taps/.

Variance clipping is an optional history-validation strategy alongside the original neighborhood AABB. It computes first and second moments over the current 3x3 YCoCg neighborhood and clamps history to mean +/- 1.25 sigma. Microsoft's Xbox GDK sample describes variance clipping as a tighter alternative to AABB clipping for reducing ghosting: https://learn.microsoft.com/en-us/samples/microsoft/xbox-gdk-samples/temporalantialiasing/.

Optional 200% temporal history doubles history width and height (four times the history texels) without increasing scene render resolution. It uses a Mitchell–Netravali resolve to reduce reprojection blur; expect higher history memory and temporal-pass cost. The idea follows Epic's published TSR history guidance, but the viewer retains its own TAA reprojection and rejection logic: https://dev.epicgames.com/documentation/unreal-engine/temporal-super-resolution-in-unreal-engine.

## Upscaling

| Entry (Graphics tab) | Status | Gate |
|---|---|---|
| Off | **Works** (bilinear blit). | Always available. |
| FSR 1 (EASU + RCAS) | **Implemented, runtime-unverified.** In-tree scalar WGSL port of the MIT FSR 1 algorithm (`src/fsr1.wgsl`); no SDK, no FFX context. Renders the world at the provider resolution, then EASU upscales and RCAS sharpens into the composition view. | Any real GPU (disabled on software adapters). |
| FSR 2 | **Implemented, runtime-unverified.** FFX provider **2.3.4** from the unified `amd_fidelityfx_upscaler_dx12.dll`, requested with `ffxOverrideVersion`; at creation the viewer links the mandatory `ffxCreateContextDescUpscaleVersion` and, if the chosen provider refuses to create, retries every other provider the SDK advertises for this GPU (newest first) before falling back to bilinear. Same jitter + reversed-Z depth-reprojection motion-vector pass as FSR 3/4. | Vendored AMD SDK 2.4.0 (included) + Windows/DX12 + any real GPU. |
| FSR 3.1 | **Implemented, runtime-unverified.** FFX provider **3.1.6**, identical path (version-descriptor fix + provider retry chain apply here too). | Vendored AMD SDK 2.4.0 (included) + Windows/DX12 + any real GPU. |
| FSR 4.1 | **Implemented, runtime-unverified.** FFX provider **4.1.2** (ML), identical path. | Vendored AMD SDK 2.4.0 (included) + Windows/DX12 + **AMD Radeon RX 6000/7000/9000 discrete GPUs and selected Ryzen AI / Ryzen Z2 APUs** — gated by vendor and adapter name in `support()`. The Vulkan backend is available in AMD's SDK but is not yet integrated into this viewer; this row describes the current DX12 path. Context creation failures fall back safely to native rendering and are logged. |
| DLSS Super Resolution | **Implemented, runtime-unverified.** NVIDIA NGX `NVSDK_NGX_Feature_SuperSampling` from the vendored `nvngx_dlss.dll`: reversed-Z depth (`DLSS.Feature.Create.Flags = DepthInverted`), LDR sRGB input, Halton(2,3) jitter passed both as the projection shear and as `Jitter.Offset.X/Y`, and the shared reversed-Z depth-reprojection motion vectors. The vendor DLL is an NGX *snippet*, driven by NGX **Core** — the `_nvngx.dll`/`nvngx.dll` that ships with the display driver and lives in the `DriverStore` since driver 471.11: the viewer initialises Core once per device (`NVSDK_NGX_D3D12_Init_with_ProjectID`, falling back to `…Init`; `…Init_Ext` is the Core-to-snippet entry point and answers `0xbad00002` when an application calls it, which is why the viewer never does) and creates both features through it, with the viewer's `sdk/` folder first in `PathListInfo` so the vendored build is the one that runs. Core is looked for in the DriverStore first, then next to the executable and in the viewer's `sdk/` folders, then in `System32` (a copy left there belongs to a pre-471.11 driver and answers `0xbad0000c FAIL_OutOfDate` to everything newer), and **every** module found is tried in that order, so a stale copy cannot block a good one; the vendored snippet itself is the last resort; the parameter map is Core's (`NVSDK_NGX_D3D12_AllocateParameters` + `NVSDK_NGX_Parameter_Set*`), with the viewer's own `NVSDK_NGX_Parameter` table (`src/dlss/params.rs`) as the fallback. NGX's log lines go into `session.log` and `SuperSampling.Available` is logged after init. `DLAA` is the Native AA entry. Any init/create/evaluate failure logs the named `NVSDK_NGX_Result` and falls back to bilinear for the session. | Vendored NVIDIA DLSS/NGX (`nvngx_dlss.dll`, included in `sdk/`) + Windows/DX12 + an RTX GPU. |
| XeSS | **Implemented, runtime-unverified.** Intel XeSS Super Resolution (SDK 3.0.2, `libxess.dll`) as a temporal `xessD3D12Execute` on a native DX12 command list: reversed-Z depth, LDR sRGB input, Halton(2,3) jitter, and the shared reversed-Z depth-reprojection motion-vector pass. Any loader/dispatch failure logs and falls back to bilinear for the session. | Vendored Intel XeSS SDK 3.0.2 (`libxess.dll`, included in `sdk/`) + Windows/DX12 + SM 6.4 GPU. |

### Quality modes: one table per provider

The providers do **not** share a quality list, and the same word does not mean
the same thing in two of them, so the matrix lives in one place —
`src/modes.rs` — and the UI, the CLI (`--diagnose`), the render-extent helper
and both vendor `create` paths read it. Each row carries the provider's own
name for the mode, the render ratio it asks for, and the vendor enum value:

| Mode | DLSS (NGX `PerfQualityValue`) | FSR 3.1 / 4 (FFX `qualityMode`) | FSR 2 | FSR 1 (EASU) | XeSS (`qualitySetting`) |
| --- | --- | --- | --- | --- | --- |
| Native AA | **DLAA** `5`, 1.0× | **Native AA** `0`, 1.0× | — | — | **Native AA** `106`, 1.0× |
| Ultra Quality | — | — | — | — | **Ultra Quality** `104`, 1.3× |
| Quality | `2`, 1.5× | `1`, 1.5× | `1`, 1.5× | 1.5× | `103`, 1.5× |
| Balanced | `1`, 1.7× | `2`, 1.7× | `2`, 1.7× | 1.7× | `102`, 1.7× |
| Performance | `0` (`MaxPerf`), 2.0× | `3`, 2.0× | `3`, 2.0× | 2.0× | `101`, 2.0× |
| Ultra Performance | `3`, 3.0× | `4`, 3.0× | `4`, 3.0× | 3.0× | `100`, 3.0× |

The four dashes are not gaps in the viewer:

* **DLSS has no Ultra Quality.** `NVSDK_NGX_PerfQuality_Value` declares value 4,
  but the installed core (32.0.16.2114) answers `CreateFeature` with
  `0xbad00010 FAIL_UnsupportedParameter` for it, and the optimal-settings
  callback answers `0x0` (no render size) — measured, `docs/blockers.md` B-28.
  DLSS's native-resolution mode is DLAA, which is `upscale_quality=nativeaa` on
  DLSS.
* **The FFX upscaler has no Ultra Quality preset.** `ffx_upscale.h` (SDK 2.4.0)
  runs Native AA 1.0×, Quality 1.5×, Balanced 1.7×, Performance 2.0×, Ultra
  Performance 3.0×.
* **FSR 1's EASU is spatial**, so a 1.0× dispatch would be a no-op, and **FSR 2
  predates `FFX_UPSCALE_QUALITY_MODE_NATIVEAA`** (a 3.1/4.0 provider mode).
* **XeSS 1.x had no Ultra Performance**, which is why it used to be hidden; the
  vendored 3.0.2 runtime documents it (`XESS_QUALITY_SETTING_ULTRA_PERFORMANCE`,
  3.0×) and the viewer offers it.

Three rules follow from the table, and they are what keep a mode from silently
becoming another one:

1. `modes::require` is what `DlssUpscaler::new` and `XessUpscaler::new` call. A
   mode the table does not carry for that provider is an error naming the reason
   (`… the NGX core rejects NVSDK_NGX_PerfQuality_Value 4 with 0xbad00010 …`),
   never a fold into a neighbouring mode — XeSS "Native AA" used to become
   `XESS_QUALITY_SETTING_ULTRA_QUALITY` at a 1.0× render, and XeSS "Ultra
   Performance" used to render at Performance's 2.0×.
2. A persisted mode the selected provider does not offer degrades to the
   **nearest advertised ratio** (`modes::nearest_available`) — once, at the top
   of the frame, before the extent and the create call — so `ultraquality` saved
   with XeSS becomes Quality under DLSS rather than a 1.0× render that fails.
3. `--diagnose` prints every provider's rows with the vendor value and lists the
   modes it does not offer, with the reason.

**Sharpening is a per-upscaler slider, for every provider.** A temporal
upscaler reconstructs detail from jittered history rather than inventing it
with a spatial filter, so its output is softer than a Lanczos/EASU upscale, and
which knob sharpens it back is vendor-specific — that is why each upscaler has
its own setting instead of one shared one:

| Upscaler | Setting | Where it is applied | Default |
| --- | --- | --- | --- |
| FSR 1 | `fsr1_sharpness` (0–2 stops, lower = sharper) | RCAS in `src/fsr1.wgsl` | 0.2 |
| FSR 2 / 3.1 / 4 | `fsr3_sharpness` (0 = off, 1 = maximum) | `ffxDispatchDescUpscale.sharpness` with `enableSharpening = sharpness > 0` | 0.75 |
| DLSS | `dlss_sharpness` (0 = off, 1 = maximum) | the viewer's own pass, in `DlssUpscaler::composite` (same filter as XeSS) | 0.35 |
| XeSS | `xess_sharpness` (0 = off, 1 = maximum) | the viewer's own RCAS-style pass while the XeSS result is copied into the composition | 0.35 |

DLSS used to be handed `Sharpness = 0`, i.e. *no* sharpening at all, which is
what made Quality look blurry next to FSR: FSR arrives with RCAS at 0.75 and
DLSS arrived with nothing. Setting `NVSDK_NGX_Parameter_Sharpness` per
*evaluate* did not change anything on screen, though, and that is a real
limitation rather than a mystery: every shipped NGX wrapper writes `Sharpness`
in the **create** parameter map (`NVSDK_NGX_D3D12_DlssCreateParams`,
`nvsdk_ngx_helpers_d3d.h`), so an evaluate-time value is simply not read. The
feature flag that used to enable NGX's own sharpening is deprecated as well
(`nvsdk_ngx_defs.h:296`, "Sharpness is not supported"). So the DLSS slider now
runs the *same* pass as XeSS, after `EvaluateFeature`, inside
`DlssUpscaler::composite` — predictable, live, and impossible to apply twice
(NGX is still handed `Sharpness = 0`).

XeSS has no sharpening control at all: Intel's SDK 3.0.2 (`sdk/include/xess/xess.h`)
exposes `xessD3D12CreateContext`, `xessD3D12Init`, `xessD3D12Execute` and the
jitter/logging helpers, and nothing else. Its slider therefore runs our own
pass — an unsharp filter against the 4-neighbour average, clamped to the local
neighbourhood minimum/maximum so even 1 cannot ring or halo — inside
`FsrComposite`, in linear light (after the sRGB decode) when the composition
target is sRGB. FSR and DLSS pass 0 to that pass, because their own runtime
already sharpened; sharpening twice would double the halos.

Every one of these values is read every frame, so dragging a slider takes
effect without recreating the context. The filter's gain is the slider value
times 1.5 (so 1.0 is a strong but still halo-free sharpen) and it is applied in
linear light whenever the composition target is sRGB.

**A provider that is not running does not get to shrink the world.** The render
extent comes from the *support* table (`crate::render_extent`), which keeps
answering "1280×720" for a quality preset even when the provider itself failed
to initialise. The fallback in that case is `RenderScale::blit`, a bilinear
stretch — so a failed DLSS/XeSS used to be *worse* than Upscaling Off: 720p
bilinearly stretched to 1080p instead of a native 1080p render. At a 1.0× ratio
(DLAA / Ultra Quality) that stretch is the identity, which is why "DLAA" and
"Upscaling Off" were indistinguishable. The frame loop now asks
`RenderScale::input_extent` and, when no provider is actually alive (FSR 1
counts only while `crate::fsr1_eligible`), renders the world at the native
extent. A provider that failed once is retried three times, three seconds
apart, before the failure becomes final.

**Jitter and colour, fixed in this build.** All three temporal providers share
one jitter helper (`crate::fsr::jittered_clip_vp`): the Halton offset lands as a
constant NDC offset, by putting the offset in the `w` column of the
view-projection (`clip.xy += offset * clip.w`) — which is what "jitter the
projection matrix" means in all three vendor guides. Adding a clip-space
translation instead (`T * VP`) divides the on-screen displacement by `clip.w`, so
near geometry moves several pixels while the horizon barely moves; no temporal
accumulator can converge on that, and it showed up as blur and ghosting from
DLSS and XeSS. The same raw pixel offsets still go to `ffxDispatchDescUpscale.
jitterOffset`, `xessExecute` and NGX `Jitter.Offset`. FSR 2/3/4 takes its
sequence from FFX itself (`GetJitterOffset`, resets on a camera cut), DLSS and
XeSS use the in-tree 16-phase Halton(2,3) sequence, and every provider applies
it to the world matrix *and* its own evaluate call from the same value. The
frame loop keeps that value in one place (`frame_jitter` in `src/gpu.rs`), so
frame generation sees the jitter the world was actually rendered with no matter
which upscaler is active — FSR-FG used to be handed `(0, 0)` while DLSS or XeSS
jittered the world, which made the interpolator correct for a jitter that was
not there. Separately, the composite
pass that writes the FFX result into the sRGB world target now decodes first
(`fs_decode`, `src/fsr/mv.rs`): copying sRGB bytes into an sRGB render target
encoded them a second time (mid grey 0.5 landed at 0.735), which is exactly the
washed-out, flat look FSR had next to FSR 1.

**DLSS parameters that describe the buffers, not a preference.** Four NGX
values have to match the buffers the viewer actually uploads, and getting any of
them wrong shows up as softness or ghosting rather than as an error:

* `NVSDK_NGX_DLSS_Feature_Flags_MVLowRes` (create flag) — the motion vectors are
  written at *render* resolution (`FsrMotionVectorPass` runs over the render
  extent and subtracts previous/current UVs in render pixels), not at display
  resolution. DLSS defaults to display-resolution vectors, so without this flag
  it read 1.5× more motion than there was at Quality and reconstructed detail
  from badly matched history.
* `MV.Scale.X/Y = 1.0` — because the vectors are already in pixels; NGX's own
  helper sets the same default when the field is zero.
* `FrameTimeDeltaInMsec` — measured per evaluate call
  (`DlssUpscaler::record`). NGX uses it to decide how far it may trust history
  and how hard to denoise/anti-alias, so it must be the real frame time, not a
  constant.
* `Jitter.Offset.X/Y` in render pixels (same value that jitters the world
  matrix, `nvsdk_ngx_helpers_d3d.h`: "Jitter offset must be in input/render
  pixel space"), and the in-tree Halton(2,3) pattern lengthened with the
  reconstruction ratio (`ceil(8 · ratio²)`, clamped to 16…64) so that a 1.5×
  or 3× reconstruction still sees distinct sub-pixel phases instead of repeating
  the same 16.

FSR 1 and the FFX providers are independent implementations; picking
`FSR 1` never touches FFX, and picking `FSR 2/3/4` never loads the FSR 1
pipelines. Legacy `viewer-settings.txt` files with `upscaling=fsr` and
`fsr_version=` migrate on read: `1|2|3|4 → fsr1|fsr2|fsr3|fsr4`,
absent/`0` → `fsr4` (the old "newest" default). The old sub-selector is gone
from the tab.

**Colour space: what the upscaler is told it is reading.** The world target
holds sRGB-encoded bytes (mid grey is 0.5 in the *encoded* domain), and every
provider is configured for exactly that: FSR creates with
`FFX_UPSCALE_ENABLE_NON_LINEAR_COLORSPACE` and dispatches with
`FFX_UPSCALE_FLAG_NON_LINEAR_COLOR_SRGB`, XeSS with
`XESS_INIT_FLAG_LDR_INPUT_COLOR` ("disable tonemapping for input and output"),
NGX with the LDR `SuperSampling` feature and `IsHDR` clear. All three build
their own SRV from the resource *description*, so the description of the colour
input has to be the plain UNORM twin: describing it as `_UNORM_SRGB` made the
hardware decode the bytes to linear *before* the upscaler ran, and the provider
then performed its own perceptual→linear step for the bytes it had been told
were perceptual. XeSS showed it as a world noticeably darker than the bilinear
path while the HUD (composited later, outside the provider) stayed correct.
The declaration and the description now agree — UNORM resource, perceptual
flags — and the upscaler's output is likewise read as sRGB by the composite
pass, which decodes once (`fs_decode`).

**Camera: one lens for the matrices and the providers.** The projection is
built with `perspective_rh(70°, aspect, far, CAMERA_NEAR)` (reversed-Z: near→1,
far→0), and the same three numbers are handed to the providers instead of being
repeated as literals: `crate::fsr::CameraLens` (`near`, `far`,
`fov_y_radians`) comes from `Camera::lens()` and reaches
`ffxDispatchDescUpscale.cameraNear/cameraFar/cameraFovAngleVertical` and the
`FrameGenerationPrepareV2` descriptor. The values used to be
`1.0 / 16000.0 / 70°` regardless of the live far plane, so every provider
linearised depth against a matrix that did not exist; FFX uses those numbers to
turn the sampled reversed-Z depth into view-space distance, and a mismatch skews
every depth-derivative and disocclusion test — blur towards the horizon,
ghosting on silhouette edges. `viewSpaceToMetersFactor` stays 1.0: the viewer's
world unit *is* a metre.

## Frame generation

| Entry (Graphics tab) | Status | Gate |
|---|---|---|
| Off | **Works.** | Always available. |
| FSR Frame Generation | **Implemented, runtime-unverified.** FFX swapchain (`FrameGenerationSwapChainForHwndDX12`) takes over the window through the shared hand-over (`src/fsr/swapchain.rs`, see `docs/blockers.md` B-10); keeps the HUD out of the interpolated image by handing FFX `HUDLessColor` (see *The HUD is never interpolated* below), `PW_FSRFG_UI_COMPOSITION=1` restoring the old in-composition path; `ffxDispatchDescFrameGeneration` runs on the swapchain's interpolation command list for `numGeneratedFrames = 1`, i.e. 2x. **Independent of the upscaler — works with FSR 1, FSR 2/3/4, the DLSS/XeSS fallback, or Upscaling Off entirely.** The FG context creates with the mandatory `ffxCreateContextDescFrameGenerationVersion` plus the DX12 backend descriptor, and retries the older advertised FG providers before giving up; FFX diagnostic messages are piped to stderr (`[FSR ...]`). When the proxy exposes DXGI's frame-latency waitable object, the viewer sets its maximum frame latency to 2 (one real/generated pair) and waits on it before beginning the next frame; this bounds CPU run-ahead without imposing the one-buffer cap that would prevent the generated frame from being queued, and without replacing FFX's own two-thread presentation pacer. If the app-side wait fails to signal within 250 ms, it is disabled for the rest of that session to avoid repeated long stalls; the two-frame queue cap and FFX presenter remain in place. If setting the two-frame cap itself fails, the app-side wait is not installed, avoiding a waitable-swapchain one-frame queue deadlock. Failure of the FG feature restores the standard present path for the session. | Vendored AMD SDK 2.4.0 (included) + Windows/DX12 + any real GPU. |
| DLSS Frame Generation | **Implemented, runtime-unverified.** `NVSDK_NGX_Feature_FrameGeneration` from the vendored `nvngx_dlssg.dll`, created through the driver's NGX Core (same bootstrap and module search as DLSS SR) and driven without Streamline: the viewer owns a flip-model swapchain for the window (shared hand-over, `src/fsr/swapchain.rs`), copies the composition into the current backbuffer, then evaluates the feature once per generated frame — `DLSSG.MultiFrameCount` = n, `DLSSG.MultiFrameIndex` = 1..n, `DLSSG.BackbufferFrameID` monotonic — with each generated frame writing into its own backbuffer (`desc.BufferCount = n + 2`). The shared DXGI hand-over probes that exact buffer count (up to DXGI's 16-buffer flip-model limit); it refuses a lower-count fallback instead of silently increasing an untested descriptor. It finally presents the real frame and every generated frame with `Present(1, 0)`. The swapchain retains DXGI's frame-latency waitable object, caps queued presents at two, and the app waits before each rendered frame; larger generated groups are paced by DXGI back-pressure. Presenting the generated frames with sync interval 0 instead lets the next real frame land on the same vblank, which coalesces the group away and reads as stutter. n = 1 on Ada (`DLSSG.MultiFrameCountMax` = 1, the 2x path); **DLSS Multi Frame Generation** (n > 1) needs Blackwell — see *Frame multiplier* below. Every generated frame is presented with sync interval 1, consuming a separate VSync interval; the UI now gates x6 on the current monitor refresh to avoid NVIDIA's documented high-latency queue buildup at 60/75 Hz. Depth and the shared reprojected motion vectors are fed at internal resolution, the unwarped camera matrices as `ClipToPrevClip`/`PrevClipToClip`. **Independent of the upscaler — works with DLSS SR, FSR, XeSS or Upscaling Off, but needs an RTX 40-series or newer GPU** (the setting is gated on the GPU name). The HUD is separated from the interpolated image: the scene goes to NGX as `DLSSG.HUDLess`, the HUD alone as `DLSSG.UI`, and the runtime recomposites the UI onto generated frames (User Interface Recomposition). Any init/create/evaluate failure logs the named `NVSDK_NGX_Result` and restores the standard present path for the session. | Vendored NVIDIA DLSS/NGX (`nvngx_dlssg.dll`, included in `sdk/`) + Windows/DX12 + an RTX 40-series or newer GPU. |
| XeSS Frame Generation | **Implemented, runtime-unverified.** XeSS-FG proxy swapchain (`xefgSwapChainD3D12InitFromSwapChainDesc`) takes over the window through the same hand-over as the FSR path. It paces real and interpolated frames, takes the multiplier through `XefgD3D12InitParams.maxInterpolatedFrames` (clamped to the `maxSupportedInterpolations` the SDK reports), and keeps the HUD out of the interpolated image with `XEFG_SWAPCHAIN_UI_MODE_BACKBUFFER_HUDLESS`. **Documented pairing: XeSS upscaling or none.** XeSS 3 supports single-frame x2 FG on compatible non-Intel D3D12 GPUs with SM 6.4 (Intel recommends NVIDIA RTX 3000-series and AMD RX 6000-series or newer); the SDK context creation is the final capability check. Intel hardware additionally supports Multi Frame Generation up to three generated frames (x4); non-Intel devices are x2 only. XeLL is required and owned by the XeSS-FG context on every supported GPU. Failure restores the standard present path for the session. | Vendored Intel XeSS SDK 3.0.2 (`libxess_fg.dll` **and** `libxell.dll`, included in `sdk/`) + Windows/DX12 + supported Intel Arc or non-Intel SM 6.4 GPU. |

**DLSS-G gets the whole parameter set, not a subset.** Three of them decide
whether the interpolated frame lines up with the real ones. `DLSSG.JitterOffsetX/Y`
is *clip space* jitter (`2 * jx / width`, `-2 * jy / height` for the y-down pixel
offsets the world was rendered with) and the matrices are deliberately
unjittered, so leaving the offset at 0,0 — which is what the viewer used to do —
leaves the generated frame sampling a sub-pixel position the real frame never
used. `DLSSG.MvecScale` "specifies scale factors used to normalize motion
vectors (so the values are in [-1,1] range)": the reprojection pass writes
render-resolution *pixels*, so the factor is `1 / renderWidth, 1 / renderHeight`,
the same convention `DLSS.MV.Scale` uses for Super Resolution; feeding `1.0`
told the runtime the vectors were already normalised and it interpolated as if
the camera had not moved. The camera basis (`CameraPos/Up/Right/Fwd`) and lens
(`CameraNear/Far/FOV/AspectRatio`) are filled from the same `CameraLens` and
`Camera` the matrices came from, so the runtime can separate camera motion from
object motion. `DLSSG.Reset` is set on the first frame *and* on every camera cut
(`prepare`'s `reset`), not just the first. On the vector pass, all four
providers now zero their motion vectors on a reset frame: the matrices on either
side of a cut describe unrelated views, so reprojecting through them yields
garbage that the upscaler would otherwise blend into its first post-cut frame.

### Frame multiplier (x2 / x3 / x4 / x6)

`Graphics → Frame multiplier` is how many frames are presented per rendered
frame: the real frame plus `multiplier - 1` generated ones. It is a separate
setting because the vendors genuinely differ, and nothing is unlocked behind a
runtime's back — an entry that the hardware cannot do is greyed out with the
reason on screen.

| Multiplier | FSR Frame Generation | DLSS Frame Generation | XeSS Frame Generation |
|---|---|---|---|
| x2 | **yes** (`numGeneratedFrames = 1`) | **yes** (RTX 40 series and later) | **yes** |
| x3 | no — greyed out | **yes** on Blackwell (RTX 50 series) | **Intel hardware only** |
| x4 | no — greyed out | **yes** on Blackwell | **Intel hardware only** (up to three generated frames) |
| x6 | no — greyed out | **yes** on Blackwell only above 75 Hz; disabled at 75 Hz and below | no — XeSS 3 maximum is x4 |

* **DLSS** reads `DLSSG.MultiFrameCountMax` from the GPU architecture: the
  runtime reports **1 on Ada**, so a 40-series card cannot interpolate more than
  the single frame that 2x produces, and up to **5 on Blackwell**. Unlocking it
  on Ada would mean patching `nvngx_dlssg.dll`, which this project does not do;
  the option says so instead.
* **XeSS 3** supports single-frame x2 generation on compatible non-Intel D3D12
  GPUs with SM 6.4. Multi Frame Generation (x3/x4, at most three generated
  frames) is Intel-only. The SDK reports `maxSupportedInterpolations`; the
  viewer clamps to that value and logs the request and the device maximum.
* **FSR** frame generation generates exactly one frame per present
  (`ffxDispatchDescFrameGeneration.numGeneratedFrames`; `outputs[4]` exists in
  the header but the shipped runtime only fills one).

Changing the multiplier rebuilds the active frame generator (the count is part
of its construction), and the whole group is paced onto consecutive vsync
intervals rather than being queued at once. For DLSS-G with VSync, the viewer
applies NVIDIA's published safe limits: x4 at 60 Hz and x5 at 75 Hz. Since the
available presets are x2/x3/x4/x6 (there is no x5), x6 is enabled only above
75 Hz. Unknown monitor refresh is treated conservatively as 60 Hz; a persisted
x6 request on a 60/75 Hz display falls back to x4. The limit is re-evaluated
when the window's current monitor changes.

XeLL (`libxell.dll`) is mandatory for XeSS-FG on every supported device, not
just Intel GPUs. XeSS 3 supports single-frame FG on Intel Arc and compatible
non-Intel D3D12 devices with Shader Model 6.4; Intel recommends NVIDIA RTX
3000-series and AMD RX 6000-series or newer. The XeSS-FG context creation call
is the authoritative capability check. Intel hardware additionally supports
Multi Frame Generation (up to three generated frames); non-Intel hardware is
limited to single-generated-frame x2 mode. Standalone XeLL remains Intel-Arc-
only. The viewer creates and links the required XeLL context, enables low-latency
mode (`xellSetSleepMode`) and delivers the simulation / render-submit / present
markers each frame; XeLL is destroyed after XeSS-FG, as required.
each frame; the XeLL context is destroyed after the XeSS-FG context, as required.

Depth and motion vectors are always tagged as `XEFG_SWAPCHAIN_RV_ONLY_NOW` on the viewer's own
command list, so XeSS-FG records its copies there and they execute on the app's direct queue
right after the writes that produced the textures (with `RV_UNTIL_NEXT_PRESENT` the SDK could
read the live textures during `Present` instead). With `PW_XEFG_UI_COMPOSITION=1` the same
applies to the two composition inputs — the UI texture *and* the HUD-less colour, which that
mode requires (`XEFG_SWAPCHAIN_RES_HUDLESS_COLOR`); tagging only the UI texture leaves XeSS-FG
with no colour to interpolate and no UI to composite, which reads on screen as "the whole HUD
vanished" while the scene keeps rendering. `PW_XEFG_UI_MODE=<0..5>` selects the composition
mode, and the ready line in `session.log` names the mode, the UI target and whether generation
is on.

The proxy swapchain is created **without**
`DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT`, even though the shared hand-over prefers
it for FSR: XeSS-FG presents two frames per app Present, and with the flag set the proxy is
capped at one queued frame unless its owner also calls `SetMaximumFrameLatency`, which leaves
the generated frame nowhere to go. `PW_XEFG_ENABLED=0` keeps the proxy as the presenter but
turns generation off — one run with it separates "the generated frames are broken" from
"presenting through the proxy is broken".


## The HUD is never interpolated

All three frame generators support the same contract, and the viewer now uses it
in all three: **the scene and the UI are separate inputs, and the presented frame
is the scene plus the UI.**

* The world is rendered into the generator's composition target, which contains
  no HUD pixels at all.
* `prepare` copies that composition into a second surface, and the HUD pass draws
  egui over the copy (`Load`, not `Clear`). That surface is the presented frame
  and the only thing that reaches the backbuffer.
* The composition itself is handed to the provider as its HUD-less input:
  `ffxConfigureDescFrameGeneration.HUDLessColor`, `DLSSG.HUDLess` (plus
  `DLSSG.UI`, the HUD alone, for User Interface Recomposition) and
  `XEFG_SWAPCHAIN_RES_HUDLESS_COLOR` with
  `XEFG_SWAPCHAIN_UI_MODE_BACKBUFFER_HUDLESS`.

The interpolator therefore only ever sees scene pixels, and the HUD is
recomposited onto generated frames from the real frame's own pixels — never
blended by the vendor's own UI pass, which is what washed HUD colours out when
the UI was registered as a separate resource (FSR's `RegisterUiResource`), and
never interpolated, which is what smeared it when it was part of the
composition.

## Latency

A separate choice next to Upscaling and Frame generation. It selects the
latency owner, not the reconstruction algorithm. VSync remains the general
default. Standalone XeLL is available only on Intel Arc A-Series or later
when Frame Generation is Off. XeSS-FG owns its mandatory XeLL context on Intel
Arc and supported non-Intel D3D12 SM 6.4 devices.

| Entry (Graphics tab) | Status | Gate |
|---|---|---|
| VSync | **Works** — the default, and what every build before this setting did. The display paces presents (`PresentMode::Fifo`); no latency library is involved. | Always available. |

| XeLL | **Implemented, runtime-unverified.** Intel Xe Low Latency (`libxell.dll`) uses `xellSleep` and per-frame simulation / render-submit / present markers to reduce CPU run-ahead. Standalone XeLL is Intel-Arc-only and the viewer creates that context itself (`src/latency.rs`). With XeSS-FG, the frame-generation context owns the mandatory XeLL instance on Intel and supported non-Intel GPUs; the viewer does not create a second context. Any failure logs and leaves the standard present path untouched. | Vendored Intel XeSS SDK 3.0.2 (`libxell.dll`) + Windows/DX12 + Intel Arc for standalone XeLL, or any device accepted by XeSS-FG context creation. XeLL is disabled alongside FSR/DLSS Frame Generation to avoid stacking an independent wait-based reducer over those presenters. |

Ownership: XeSS Frame Generation needs a XeLL context of its own and refuses to
initialise its proxy swapchain without one, so with `Frame generation = XeSS
Frame Generation` the frame generator owns it and the viewer does not create a
second context (`crate::latency_owner`). That combination shows
`XeLL via XeSS FG (latency reduction)` on the mark. With FSR/DLSS frame
generation, standalone XeLL is disabled to avoid combining two independent
wait-based pacing systems. With Frame Generation Off, the viewer's own session
runs. The previous experimental "Reflex" CPU pacer is removed: it was not
NVIDIA Reflex/Streamline, it guessed 60 Hz, and it added a sleep after a
VSync-paced present. That could make the CPU miss the next refresh and it
double-waited when XeSS-FG already called `xellSleep`. Legacy
`latency=reflex` settings now load as VSync.

## Frame pacing diagnostics

Enable the `TimingFrame` channel in the Logging tab to get complementary
once-per-second CPU, end-to-end and asynchronous GPU reports. When this channel
is off, the renderer skips per-stage clock reads and accumulator writes, so the
detailed CPU instrumentation does not run in ordinary viewing sessions:

- `CPU frame` splits renderer command recording into visibility, frame setup, opaque scene,
  models, add-ons, clouds/weather/water, extra water views, post, minimap and
  remaining renderer work. This is CPU time spent inside the world renderer.
- `End-to-end pacing` spans the full redraw transaction: time between
  successfully rendered frames (failed surface-acquisition attempts are not
  counted as frames), vendor pacing waits (DXGI waitable object / XeLL sleep), whole-world
  page-upload CPU time (with individual page uploads over 5 ms logged
  separately), world-render CPU time, Raywatcher planning/tracing, temporal
  upscaler CPU submission, frame-generation preparation, swapchain surface
  acquisition, frame-generation finish/present call, unclassified CPU work (UI and setup),
  and total redraw CPU time. Frame-interval and total-redraw samples include
  p95/p99/max, and each CPU phase reports its maximum, so occasional hitches
  remain visible even when averages look healthy. The CPU-render, end-to-end
  pacing, GPU timestamp and slow-vendor-call lines are independently sampled;
  the `TimingFrame` channel does not throttle one report against another.
  A shared token budget still bounds unexpected log volume. Whole-world scenery page uploads are limited to a
  4 ms slice per redraw by default; `PW_WORLD_UPLOAD_BUDGET_MS` (1–250) trades
  frame pacing for faster preload when explicitly raised. The reported redraw
  rate is the application-rendered rate; frame generation may display
  additional frames. These are advisory warnings, not automatic feature
  switches. For XeSS-FG, the log warns below Intel's 60 FPS recommended target
  and identifies the 40 FPS minimum separately. For FSR-FG, it warns below
  AMD's 60 FPS target and marks sub-30 FPS as a level to absolutely avoid.
  DLSS-FG retains a conservative viewer-side warning below 30 FPS; that is not
  presented as an NVIDIA-published minimum. The vendor targets are documented
  in Intel's [XeSS-FG Developer Guide](https://www.intel.com/content/www/us/en/developer/articles/technical/xess-fg-developer-guide.html)
  and AMD's [FSR Frame Generation guidance](https://gpuopen.com/amd-fsr-framegeneration/).

D3D12 native command-ring fence waits above 1 ms are also logged with
their subsystem tag. Vendor calls exceeding 5 ms are identified separately too:
FSR/DLSS/XeSS upscaler dispatch or execution, FSR frame-generation dispatch,
DLSS-G NGX evaluation, and XeSS-FG proxy resource/command preparation. This
helps distinguish SDK CPU overhead from allocator-reuse stalls and the VSync
time spent in the frame-generation finish/present path.

The phase breakdown above is CPU-side. The profiler does no device polling
or query work unless the `TimingFrame` channel is enabled. When the adapter
supports `TIMESTAMP_QUERY`, sparse asynchronous GPU timestamp samples (one in
four application-rendered frames) add stage-level readings:

- **GPU queue span** runs from a marker submitted before scene work to a marker
  submitted after the active frame-generation/present path. It includes gaps
  where the GPU queue is idle waiting for the CPU to submit more work; it is a
  timeline span, not a measure of continuous shader execution.
- **GPU main scene** brackets the primary world command encoder itself. It
  excludes the separate water reflection/refraction views, later post/UI
  composition, frame-generation interpolation dispatch and presentation.
- **Raywatcher**, **upscaler/composition**, **frame-generation preparation**,
  **UI/minimap composition**, and **frame-generation finish/present** each have
  their own marker pair. The finish/present interval can include sync-interval
  back-pressure; compare it with CPU present duration before attributing it to
  the interpolation shader.

The readback is asynchronous and does not wait for the GPU each frame. When
timestamp queries are unavailable, CPU diagnostics continue unchanged. The
camera simulation delta remains capped at 100 ms after a pause. Temporal vendor
frame time is measured between frames that actually enter the render path
(bounded to 1 s), so failed surface acquisitions do not shorten the next
FSR/DLSS/frame-generation delta. Camera-cut detection runs after camera input
and add-on movement updates; a detected cut remains pending across skipped
surface acquisitions and resets temporal histories on the next rendered frame. A long CPU
stage or GPU queue interval can still reflect driver/queue back-pressure rather
than an expensive shader alone; compare CPU and GPU timings with utilization and
a presentation-time capture (FrameView / PresentMon). For DLSS Frame
Generation, measure displayed-frame cadence rather than relying only on the
host's `Present()` call interval: the presentation system can delay or drop
generated frames independently of the host submission cadence.

## On-screen mark

While an upscaler, frame generation or XeLL is active, the viewer draws a small
non-interactive mark (top-left) showing the live path: the FFX provider
actually selected (e.g. `FSR 4.1.2`), `FSR 1 (EASU + RCAS)`, `XeSS (<quality>)`,
`FG x2` / `XeSS FG x2` with the pipeline's finished-frame counter (the
multiplier shown is the one the frame generator was built with, so a clamped
XeSS request still reads honestly), and `XeLL <version> - N frames paced` (or
`XeLL via XeSS FG`) for the latency setting. When a path
fails and the fallback engaged, the mark shows a red line (with the reason,
truncated) saying so instead of vanishing.

## Settings tokens

`upscaling=off|dlss|fsr1|fsr2|fsr3|fsr4|xess` ·
`upscale_quality=nativeaa|ultraquality|quality|balanced|performance|ultraperformance` (which of these a provider offers is the table above) ·
`fsr1_sharpness=<0..2 stops>` ·
`fsr3_sharpness=<0..1>` (FFX sharpening for FSR 2/3.1/4 and Native AA) ·
`dlss_sharpness=<0..1>` (NGX `Sharpness`; 0 = the raw, softer DLSS look) ·
`xess_sharpness=<0..1>` (our own pass, XeSS has no control of its own) ·
`frame_generation=off|dlss|fsr|xess` ·
`frame_multiplier=2|3|4|6` (also accepted: `x2`, `2x`, …) ·
`latency=vsync|xell` (legacy `reflex` reads as `vsync`) ·
`upscale_sdk_dir=<path>` (FFX / XeSS SDKs; empty = env var or `<exe>\sdk\`).

## Verifying the vendor binaries

`python3 tools/verify-vendor-sdks.py` checks the vendored DLLs without a GPU:
their SHA-256, that every symbol the loader resolves with `GetProcAddress` is
really exported by the real DLL, that the FFI constants equal the vendored
headers, and that the probe, the loaders, the packaging script and the ignore
rules all name the same files. It also checks the quality-mode values in
`src/modes.rs` — NGX's `PerfQualityValue`, the FFX upscaler's `qualityMode` and
XeSS's `qualitySetting` — against their headers, because a wrong one there is a
mode that renders at another mode's ratio rather than a compile error. It runs
in CI on every pull request.

See also: [README](README.md#upscaling-and-frame-generation-optional),
[docs/blockers.md](docs/blockers.md), [docs/dx12-port-notes.md](docs/dx12-port-notes.md),
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
