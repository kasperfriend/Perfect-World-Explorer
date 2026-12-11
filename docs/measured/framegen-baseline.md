# Frame-generation pacing baseline

**Baseline ref:** `main` (repository default branch at inspection time)  
**Inspection date:** 2026-12-03  
**Method:** source inspection and CI only. No Windows display, GPU, or frame-capture hardware is available in this environment; no native or frame-generation runtime log files were supplied to this session.

## Measurement gap and runtime evidence

Displayed FPS and perceived smoothness are **not measured** by this branch or by the session/timing logs. The FSR proxy-Present CPU duration, callback dispatch count, application pacing wait, and SDK queued-frame status are diagnostic signals; none is a monitor-side displayed-frame measurement. No smoothness claim is made.

The native (frame generation off) and frame-generation runtime logs are not attached to this PR because neither run's log files were available in the conversation or Library inputs used for this change, and this environment cannot recreate the user's Windows display/GPU session. Do not treat CI as a substitute for those captures.

For each evidence bundle, attach the session log and timing log together and state:
- frame-generation/upscaling mode and output multiplier;
- whether the whole-world preload and/or regional streaming was active during the run;
- the map/zone and camera location, preferably an F8 pose marker;
- exact run duration and the interval used for comparison;
- display refresh and VRR state, resolution, and driver/GPU.

A useful comparison requires one native run and one otherwise identical frame-generation run at the same marked spot, with the same streaming state and duration. The evidence remains outstanding until those actual files and conditions are attached.

## Code paths inspected

The following source files were fetched and read in full before implementation:

- `src/dlss/fg.rs` (1,043 lines)
- `src/fsr/fg.rs` (1,399 lines)
- `src/fsr/swapchain.rs` (405 lines)
- `src/gpu.rs` (12,795 lines; RedrawRequested and FG prepare/finish paths inspected at the line references below)

Supporting paths checked for ownership and telemetry:

- `src/latency.rs` (271 lines)
- `src/diagnostics.rs` (existing `TimingFrame` channel)
- `src/main.rs` (module declarations)

## Exact paths and present sequence

### DLSS Frame Generation

- `src/gpu.rs:8826-8830`: before simulation/render, the redraw handler calls `DlssFrameGeneration::wait_for_frame_latency()`.
- `src/gpu.rs:10888-10907`: the DLSS FG path calls `fg.finish(ui_visible, frame_jitter)`; on error it drops FG and recreates the standard wgpu surface.
- `src/dlss/fg.rs:776-784`: `finish` gets the current backbuffer and the next N generated backbuffers.
- `src/dlss/fg.rs:~900-953`: one NGX `EvaluateFeature` dispatch is issued for each generated backbuffer before presentation.
- `src/dlss/fg.rs:998-1018`: presentation is ordered as one real `Present(1, 0)`, followed by N generated `Present(1, 0)` calls, on the render thread. This present order is recorded as an observation, not changed or endorsed here.
- `src/dlss/fg.rs`: DLSS's DXGI maximum frame latency is now derived from the output multiplier and matches the accepted `generated_frames + 2` backbuffer count; FSR retains its fixed two-present proxy limit.

**Per rendered frame:** render real frame → prepare N generated backbuffers → evaluate NGX N times → Present(real, sync interval 1) → Present(generated 1..N, sync interval 1).

### FSR Frame Generation

- `src/gpu.rs:8819-8825`: the redraw handler calls `FrameGeneration::wait_for_frame_latency()` before CPU/GPU work.
- `src/gpu.rs:10928-10948`: the FSR path calls `fg.finish(ui_visible, camera_jumped)`; on error it restores the ordinary surface path.
- `src/fsr/fg.rs`: the create-context descriptor enables both inverted depth and `FFX_FRAMEGENERATION_ENABLE_ASYNC_WORKLOAD_SUPPORT`; per-frame configuration enables `allow_async_workloads`.
- `src/fsr/fg.rs`: asynchronous `HUDLessColor` input is double-buffered. The composition target alternates by frame ID so the async interpolation queue does not read from a texture while the next rendered frame overwrites it.
- `src/fsr/fg.rs`: frame interpolation is dispatched through `frame_generation_dispatch_callback`, invoked by the FFX proxy-swapchain Present path. The SDK supplies the per-frame command list, input and output resources. This replaces manual querying and dispatch against swapchain-owned resources.
- `src/fsr/fg.rs`: `max_render_size` matches the actual world render extent; `display_size` remains the output extent.
- The proxy receives one Present call per rendered frame; FFX's swapchain owns the real/generated presentation cadence. The accepted proxy descriptor determines FIFO versus tearing presentation.
- `src/fsr/fg.rs`: the FSR path obtains a frame-latency waitable handle and retains its bounded wait with disable-after-timeout behaviour.

**Per rendered frame:** render into the current HUD-less buffer → copy it to the UI/present surface → configure FFX with that buffer and the dispatch callback → proxy Present invokes the callback and lets FFX schedule interpolation → the FFX swapchain paces real/generated output.

### Shared swapchain and redraw loop

- `src/fsr/swapchain.rs:106-120`: base flip-model descriptor includes `DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT`.
- `src/fsr/swapchain.rs:141-179`: candidate descriptors try `ALLOW_TEARING` in two variants, but the first preferred candidate is waitable without tearing.
- `src/fsr/swapchain.rs:182-194`: the fullscreen descriptor passed to the proxy setup is explicitly windowed.
- `src/gpu.rs:8811-8841`: `RedrawRequested` waits on FSR and DLSS waitables, then starts XeSS/standalone XeLL frame markers. The existing `TimingFrame` pacing report is emitted from the frame timing accumulator (`src/gpu.rs:814-839`).

The current swapchain candidate list therefore makes tearing available but does not guarantee that the active FG swapchain was created with the tearing flag. The code's explicit windowed fullscreen descriptor is not proof that the OS window is borderless/windowed in every runtime state.

## Baseline measurements

No physical display, GPU, driver, or capture instrumentation is available in this environment. No frame-pacing or input-latency measurements were taken. Values are deliberately not estimated.

| mode | refresh | VRR on/off | base fps | displayed fps | interval avg/p95/p99 | input latency if measurable |
|---|---:|---|---:|---:|---|---|
| DLSS FG x2 | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| DLSS FG x3 | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| DLSS FG x4 | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| FSR FG | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED |
| XeSS FG | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED | NOT MEASURED |

## Implementation and remaining constraints

The redraw loop reads the refresh rate of the monitor currently containing the window through winit, then resolves the effective multiplier actually selected for the active frame-generation provider. While a vendor FG context is active, a monotonic `Instant`/QPC-backed limiter caps application-rendered frames to:

`monitor refresh rate / effective presented-frame multiplier`

Examples at 165 Hz: x2 = 82.5 real frames/s, x3 = 55, x4 = 41.25. The limiter resets its deadline after a refresh/multiplier target change, discards missed slots rather than catching up in bursts, and disables itself when FG is inactive or refresh data is unavailable. The limiter is an upper cap; it cannot make a GPU render at the target rate if the scene takes longer.

The **Graphics → Latency → Auto** default uses NVIDIA NVAPI's per-display VRR query when the NVIDIA display driver is installed. The query obtains the display ID by Winit's Windows monitor device name and calls `NvAPI_Disp_GetVRRInfo`; only a positive `bIsVRREnabled` result enables the supported FSR/XeSS tearing path. NVAPI is optional: missing DLL, unsupported/old driver, non-NVIDIA active display, unknown monitor or API error returns unknown and retains fixed-refresh FIFO. NVIDIA documents this query for Windows 10+ and drivers from release 525. AMD/Intel users can choose the explicit **VRR (G-Sync / FreeSync)** override after enabling VRR in the display driver. Windows' DXGI query still only confirms system-wide tearing capability; it does not reveal the display's VRR lower bound. The swapchain hand-over queries `IDXGIFactory5::CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING)`, probes a tearing-enabled proxy descriptor before using it, and verifies the accepted descriptor has the tearing flag. Only then does the proxy use `Present(0, DXGI_PRESENT_ALLOW_TEARING)`. If the system/probe rejects it, the provider uses FIFO; if a tearing Present itself fails, FSR/XeSS retry with `Present(1, 0)` and keep the proxy on FIFO. FSR VRR is offered only in borderless fullscreen (AMD documents no VRR in ordinary windowed mode); XeSS supports windowed and borderless presentation. Exclusive fullscreen is deliberately excluded from this DXGI tearing path.

For accepted FSR/XeSS VRR contexts, the base cap keeps 3 Hz headroom below the monitor's reported maximum refresh (165 Hz x2 → 81 base FPS / 162 nominal output FPS). Fixed-refresh mode uses the exact refresh/multiplier ratio (165 Hz x2 → 82.5 base FPS). This is only an upper-edge guard; it is not a substitute for knowing the display's actual VRR range. When a tearing descriptor is not accepted, the limiter uses the fixed-refresh target instead.

DLSS remains on its existing FIFO path. This repository uses direct NGX calls, not a Streamline proxy-present contract, so neither its `Present(1, 0)` sequence nor its real/generated backbuffer order was changed. The DLSS path still logs that order for diagnosis. FSR's DXGI waitable proxy retains its documented two-present queue bound. DLSS's direct NGX waitable proxy derives its queue depth as output multiplier + 1, matching its accepted `generated_frames + 2` swapchain buffers (x2/x3/x4/x6 → 3/4/5/7 queued presents); this allows a complete real/generated group plus one spare without exceeding the accepted buffer count. XeSS clears the DXGI waitable flag and uses its own XeLL/proxy presentation queue. XeSS's per-present status is sampled in Timing diagnostics once per second; Intel defines its `frames_presented` value as frames **queued for presentation**, not a count of what the monitor displayed.

The Timing channel now separates total pacing waits (the base cap plus provider waitable/XeLL waits) from the automatic base-cap wait itself. It also reports application-rendered frame intervals and CPU/GPU stage timing. DLSS additionally reports one-second averages and maximum CPU time spent inside its real-frame and generated-frame `Present(1, 0)` calls separately. Those durations include time blocked in the synchronous DXGI present call; they are not actual display timestamps. XeSS's SDK queued-frame count and DLSS Present-call durations are pacing diagnostics, not displayed-frame traces. No generated FSR/XeSS frame interval or input-to-photon latency is inferred from application counters.

The vendor contracts underpinning the explicit VRR path are documented by Microsoft (tearing support requires the swapchain creation flag, sync interval 0 and the present tearing flag), Intel (XeSS-FG supports fixed and variable refresh and owns asynchronous presentation pacing), and AMD (FSR's swapchain owns its frame pacing; its VRR path has fullscreen requirements; FSR 4.0.0 can use driver-assisted pacing on qualifying RDNA 4 + driver configurations). References: Microsoft [VRR display guidance](https://learn.microsoft.com/windows/win32/direct3ddxgi/variable-refresh-rate-displays), Intel [XeSS-FG developer guide](https://www.intel.com/content/www/us/en/developer/articles/technical/xess-fg-developer-guide.html), AMD [FSR Frame Generation Swapchain guide](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/blob/main/Kits/FidelityFX/docs/techniques/frame-interpolation-swap-chain.md).

## Measurement procedure for hardware follow-up

Use the viewer's **Timing** logging channel and capture at least 10 seconds per case after warm-up. No environment-variable or command-line switch is required. Record GPU/vendor/driver, refresh rate, VRR state, windowed/borderless/fullscreen state, frame-generation mode and multiplier, base FPS, displayed FPS, present interval percentiles, and input-latency measurement method. Every hardware result remains unverified until such logs are attached.


## Follow-up defaults

FSR's asynchronous path is enabled automatically while FSR Frame Generation is active. Both required levels are set: the create-context `FFX_FRAMEGENERATION_ENABLE_ASYNC_WORKLOAD_SUPPORT` flag and the per-frame `allow_async_workloads` setting. This removes the former environment-variable opt-in and avoids asking the provider to schedule async work when its context was created without async support. The provider and driver still determine actual overlap; performance remains runtime-unverified until tested on hardware.


## Current verification status

- The last completed full GitHub Actions run passed **Rust checks and tests (Linux)** and **Windows executable (x64)** on head `4e99dadb9ab2151eab92482a9769fd8b463ad879`, including the FFX context mutex, prepare-entry instrumentation, and refreshed generated audit report: https://github.com/kasperfriend/Perfect-World-Explorer/actions/runs/46895051614
- Additional pre-render main-loop checkpoints are on head `7c336200f4ac45316a76d6a7bb22654cb04dde73`; this newer diagnostic-only commit does not yet have a reported CI result.
- The automatic refresh-aware cap, explicit FSR/XeSS VRR path, FIFO fallback, and Timing diagnostics are integrated in source.
- Hardware behavior is still **unverified**: no 165 Hz G-Sync/FreeSync display capture, GPU/driver session log, PresentMon trace, or input-latency measurement has been collected.
- The application does not currently measure every generated frame's actual display timestamp. XeSS exposes a queue-status counter (reported as queued frames); FSR 4.0.0+ can expose real/generated frame types to PresentMon when its documented driver/platform requirements are met. Use an external PresentMon/ETW capture for displayed-frame cadence rather than treating app FPS or SDK queue depth as displayed FPS.
- The user's supplied log shows native-resolution world rendering with upscaling off. The fixed-refresh 82.5 base-FPS target at 165 Hz / x2 is an application pacing ceiling, not an achieved base or displayed frame rate and not evidence of a performance boost.

## 165 Hz validation procedure

1. Set the Windows display refresh rate to 165 Hz, enable G-Sync/FreeSync for the active display in the GPU driver, and use borderless fullscreen for FSR VRR.
2. Enable the viewer's **Settings → Logging → Timing** channel. Start with FG off to capture a baseline.
3. Test each supported FG provider/multiplier. For FSR/XeSS, compare **VSync** against **VRR (G-Sync / FreeSync)**; DLSS is the FIFO comparison path.
4. Capture at least 30 seconds per case after warm-up with PresentMon (or another ETW-based displayed-frame capture). Save the viewer's `pwe-logs/TimingFrame.log` and `session.log`, the PresentMon trace, and the GPU/driver/window-mode/multiplier settings.
5. Repeat with VRR disabled in ## FSR asynchronous resource-lifetime crash investigation (user capture, 2026-12-02)

The supplied capture reports successful FSR context initialization, successful frame-0 prepare/configure/dispatch calls, and a successful proxy Present. It does not contain an exception code or prove that the asynchronous GPU work completed safely after Present.

A deeper contract check found a concrete resource-lifetime hazard in the previous implementation: it enabled `allow_async_workloads` while reusing one `HUDLessColor` composition texture every frame. AMD's API documentation says this texture must be double-buffered when async workloads are enabled, because frame interpolation can still be reading it while the next frame is rendered. The previous code also manually queried the swapchain interpolation command list/output and dispatched itself; AMD recommends the frame-generation callback and describes manual dispatch as highly discouraged, with synchronization responsibility left to the application.

The implementation now alternates between two HUD-less composition textures and registers a stable FFX frame-generation dispatch callback. The SDK supplies the per-frame dispatch descriptor and schedules the callback from its proxy-swapchain Present path. The callback invokes the loaded `ffxDispatch` entry point and logs its first three invocations and any errors. This removes the explicit manual query/dispatch path and addresses the identified single-buffer async read/write hazard. It is a source-level correction; a Windows hardware run is still required to confirm whether it resolves the user's crash and whether async overlap improves performance on the target GPU.

The incorrect queue-device diagnostic has also been corrected: the proxy pre-flight calls `ID3D12CommandQueue::GetDevice`, separately from querying `ID3D12CommandQueue` support. The first three FSR frames emit stage markers around prepare, configure, callback dispatch and proxy Present so a remaining native failure can be localized.


## Second-frame main-loop crash investigation (user capture, 2026-12-02)

The newest hardware capture confirms that frame 0 completes prepare, configure, callback dispatch, and proxy Present. Frame 1's DXGI waitable-object wait returns `WAIT_OBJECT_0` in 0.72 ms. Execution then reaches `frame-generation lifecycle checks complete`, but the process exits before `render target selection complete`. This localizes the observed failure to the main-loop update work between those checkpoints, before frame-1 world rendering and before the next FSR PrepareV2 call. It does not identify the responsible operation yet.

Diagnostic-only head `7c336200f4ac45316a76d6a7bb22654cb04dde73` adds first-three-frame checkpoints after the latency-owner transition, add-on update, walker audio, camera/input, terrain streaming, LOD scheduling, music, ambience, world audio, zone/fullscreen updates, whole-world load-state transition and upload queue, camera/regional clock, regional fog/lighting, and asynchronous map texture updates. The next session log should reveal the last completed stage. These checkpoints do not disable or change any of those systems.

The FFX context mutex remains in place, but this capture does not prove it fixed the crash. Hardware validation remains outstanding; no root cause or performance improvement is claimed.

## Per-upload disable-configure crash investigation (user capture, 2026-12-03)

The latest capture shows frame 0 completing FSR configuration, PrepareV2, callback dispatch and proxy Present successfully. On frame 1, a whole-world page arrives with 199,293 vertices, 388,998 indices, a 64 MiB RGBA atlas payload and approximately 22.37 MiB of compressed atlas data. The last log entry is:

`configure begin (frame_generation_enabled=false, allow_async_workloads=false)`

There is no matching `configure returned` marker and no `GpuPage::upload_world` entry. This localizes this particular stop to the attempted per-upload disable configuration (or the FFX context-lock wait immediately before the native call), before page texture or geometry allocation. The log does not include a native crash stack or exception code, so it cannot distinguish a native access violation from a blocked call.

AMD's API documentation describes disabling configuration as part of the shutdown sequence and states that this call waits for proxy-swapchain GPU work before the FG context is destroyed. It does not establish the wait as a general per-upload synchronization primitive. The branch therefore removes the per-page `configure_for_frame(false)` attempt. On page arrival, it now requests the normal enabled configuration (`configure_for_frame(true)`) before the upload; the subsequent PrepareV2 call reuses that same once-per-frame configuration. The regular PrepareV2/Present sequence is no longer intentionally skipped on upload frames.

Code commits: `7004626c53ab2eb61610703b9edae3b87a845d6a` (remove per-upload disable configure) and `8add6c5a691df221018c0c0f473e9e5b5f51b2df` (clarify lifecycle comments).

This is a correction to the unsupported barrier, not proof that the underlying post-Present GPU resource-creation failure is resolved. The next hardware run should pass through the enabled configure markers and reach the inner `GpuPage::upload_world` stages. The earlier separate failure reported at `Device::create_buffer` for `whole-world object vertices` remains a distinct unresolved issue if it recurs.

## Post-Present streamed world-buffer failure and FSR activation deferral (user capture, 2026-12-03)

The user's latest capture shows that the first world page uploads successfully before FSR's first proxy Present. Frame 0 then completes FSR PrepareV2, the callback dispatch and proxy Present. In frame 1, a second shared-atlas geometry page (5,754 vertices, 7,044 indices) arrives; normal enabled FSR configuration returns success, but `GpuPage::upload_world` fails while creating `whole-world object vertices`. The main loop catches that error and proceeds into frame 1's FSR prepare path; the provided excerpt ends before its WGPU submission completion marker.

The generic wgpu error text `Creation of a resource failed for a reason other than running out of memory` does not establish that the original D3D12 allocation HRESULT was not OOM. In wgpu-hal 0.19.4's committed D3D12 buffer path, the helper checks the returned COM pointer before the outer caller converts the `CreateCommittedResource` HRESULT, so a null pointer can be collapsed into generic `ResourceCreationFailed`. The original HRESULT is not present in the user's trace.

The branch now applies a conservative runtime mitigation: when whole-world loading is requested, FSR Frame Generation activation is deferred while the preload is starting or while its GPU pages are still being uploaded. The standard wgpu surface remains active for the stream; FSR's proxy swapchain is created only after the preload completes, or after the preload has failed/cancelled and no more page uploads will be attempted. If a running session turns whole-world loading on, the FSR context is released before the new stream begins. This avoids the specific ordering observed in the capture—creating later world buffers after the first FSR proxy Present—without using the unsupported per-upload disable-configure barrier.

Additional diagnostics now install WGPU device-lost and uncaptured-error callbacks, sample/log DXGI local-memory usage and budget plus process memory when page upload fails, and record D3D12 `GetDeviceRemovedReason()` at that point. FSR PrepareV2 now has fine-grained markers around its WGPU parameter write, texture views, bind group, motion pass encoding and queue submission. Relevant commits: `4351ac227349c61bedfe89b89e3dc31c5edb6949`, `9446da67b54e8c165e73436d6c6242e8d2bb2cad`, `4f0fd38dc7b9892fe12c1d5d51fae4f293210712`, and `c985c94f4d95f53276572a311b44da8bc7615fd2`.

This is a targeted mitigation based on the confirmed ordering in the capture, not yet a verified hardware fix. The next Windows run must confirm that all world pages upload on the ordinary surface, then FSR activates and runs normally afterward. If a buffer allocation still fails before FSR activation, the captured DXGI budget and D3D12 removal reason will distinguish the next line of investigation.

## FSR works through frame 0; frame 1 stops during WGPU prepare (user capture, 2026-12-03)

The next hardware retest confirms the world-preload deferral removed the previous post-Present world-buffer overlap from this session:

- The preload has 1,234 GPU pages already resident and the worker channel is disconnected, indicating that page streaming has ended.
- FSR is activated only after the preload. Frame 0 completes the WGPU motion-vector submission, native PrepareV2 dispatch, proxy callback and Present.
- Frame 1 also completes the enabled configure call, parameter upload, texture-view creation, bind-group creation and motion-pass encoding. The log ends before the next WGPU prepare marker, `prepare WGPU submission begin`.

In the source sequence used by that build, the next operation after `prepare WGPU motion pass encoded` is the optional composition-to-UI texture copy (the default separate HUD-less UI path), followed by command-encoder finish and queue submission. The old log did not distinguish those operations, so it does **not** prove which one crashes. Commit `1fab737fef86c3ca3b4184d73c870ac616c1a3ce` adds explicit branch, texture-copy, encoder-finish and queue-submit markers, and logs whether `PW_FSRFG_UI_COMPOSITION` is active.

A second likely synchronization risk is the unconditional FSR async-compute mode. AMD's [FSR 3 integration overview](https://gpuopen.com/fidelityfx-super-resolution-3/) says to start with async disabled while validating integration quality. The current [Frame Generation API manual](https://gpuopen.com/manuals/fsr_sdk/techniques/frame-interpolation-api/) explains that when async is enabled, interpolation runs on a separate compute queue and overlaps the next frame's graphics work; when disabled, it runs on the main graphics queue and has lower memory overhead. The user trace shows the remaining stop during this cross-frame interval. The branch therefore removes `FFX_FRAMEGENERATION_ENABLE_ASYNC_WORKLOAD_SUPPORT` from the FG context creation descriptor and sets per-frame `allow_async_workloads=false`. FSR's SDK-owned asynchronous UI-composition/presentation queue remains available; only async interpolation/optical-flow compute is disabled for stability validation. The composition/HUD-less inputs remain ping-ponged by frame ID; AMD's resource-lifetime guidance says the application must double-buffer HUD-less input only when async interpolation is enabled, while it can be reused on the next frame when the work is serialized on the graphics queue.

Relevant commits: `1fab737fef86c3ca3b4184d73c870ac616c1a3ce` (fine-grained WGPU prepare checkpoints), `fa24a637dc5a30c62e48fd12694f9e5bb1680577` (disable FSR async compute), and `943c629714d61ba58b23b2b7759045e4aea9ff6a` (remove stale async-compute declarations/comments).

This is a conservative synchronization reduction, not yet a verified fix. The next capture should show `async compute disabled for stability`, `allow_async_workloads=false`, and the exact last UI-copy / encoder-finish / queue-submit marker. If frame 1 then completes, FSR async interpolation can be reconsidered separately after a stable serial baseline.
