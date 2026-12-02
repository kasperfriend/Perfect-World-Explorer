# Frame-generation pacing baseline

**Baseline ref:** `main` (repository default branch at inspection time)  
**Inspection date:** 2026-12-02  
**Method:** static source inspection only. No Windows display, GPU, or frame-capture hardware is available in this environment.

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
- `src/fsr/fg.rs`: FSR's create-context descriptor now sets both `FFX_FRAMEGENERATION_ENABLE_DEPTH_INVERTED` and `FFX_FRAMEGENERATION_ENABLE_ASYNC_WORKLOAD_SUPPORT`; the per-frame configure descriptor enables `allow_async_workloads` with FSR FG. The creation flag is required for the provider to build its async frame-interpolation backend, so the creation and configure flags now agree.
- `src/fsr/fg.rs:1193 onward`: `finish` copies/configures/dispatches the interpolation workload and then presents once through the FFX proxy.
- `src/fsr/fg.rs:1389-1395`: the proxy receives one `Present(1, 0)` call per rendered frame; FFX's proxy/swapchain owns the generated-frame presentation cadence.
- `src/fsr/fg.rs:255-258, 681-700, 762-783`: the FSR path obtains a frame-latency waitable handle and retains its bounded wait with disable-after-timeout behaviour.

**Per rendered frame:** render → configure FFX → dispatch frame generation → one proxy `Present(1, 0)`; generated presentation is internal to the FFX swapchain path.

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

- Latest fully completed GitHub Actions run passed both **Rust checks and tests (Linux)** and **Windows executable (x64)**. The newer wait/cap telemetry, XeSS status logging and shared queue-depth constant are awaiting their own CI run.
- The automatic refresh-aware cap, explicit FSR/XeSS VRR path, FIFO fallback, and Timing diagnostics are integrated in source.
- Hardware behavior is still **unverified**: no 165 Hz G-Sync/FreeSync display capture, GPU/driver session log, PresentMon trace, or input-latency measurement has been collected.
- The application does not currently measure every generated frame's actual display timestamp. XeSS exposes a queue-status counter (reported as queued frames); FSR 4.0.0+ can expose real/generated frame types to PresentMon when its documented driver/platform requirements are met. Use an external PresentMon/ETW capture for displayed-frame cadence rather than treating app FPS or SDK queue depth as displayed FPS.

## 165 Hz validation procedure

1. Set the Windows display refresh rate to 165 Hz, enable G-Sync/FreeSync for the active display in the GPU driver, and use borderless fullscreen for FSR VRR.
2. Enable the viewer's **Settings → Logging → Timing** channel. Start with FG off to capture a baseline.
3. Test each supported FG provider/multiplier. For FSR/XeSS, compare **VSync** against **VRR (G-Sync / FreeSync)**; DLSS is the FIFO comparison path.
4. Capture at least 30 seconds per case after warm-up with PresentMon (or another ETW-based displayed-frame capture). Save the viewer's `pwe-logs/TimingFrame.log` and `session.log`, the PresentMon trace, and the GPU/driver/window-mode/multiplier settings.
5. Repeat with VRR disabled in the driver, and with borderless/windowed mode as applicable. Confirm that unsupported VRR falls back to FIFO and that the app's Timing report distinguishes the base-cap wait from vendor waits.

Report base FPS, displayed FPS, generated vs application-rendered frame intervals (average/p95/p99), dropped/repeated frames, and input-latency methodology. Do not compare app FPS alone as a proxy for monitor presentation cadence.


## FSR initialization crash investigation (user capture, 2026-12-02)

The supplied FSR session log reaches the successful DXGI frame-latency-waitable-object acquisition at approximately 179.429 seconds, after the FFX swapchain and frame-generation contexts have been created. No completed FSR present is shown after that point. Source inspection found that the per-frame FFX configure descriptor enabled `allow_async_workloads`, while the frame-generation create-context flags only requested inverted depth. The FFX SDK contract has a separate `FFX_FRAMEGENERATION_ENABLE_ASYNC_WORKLOAD_SUPPORT` creation flag (bit 0); its provider records that flag as its async-capability state and configures the frame-interpolation backend accordingly. The context now sets that flag too. This is a concrete initialization/configuration mismatch matching the first FSR frame path; it still requires the user's next Windows run to confirm that it was the crash trigger.

The FSR log's former `queue GetDevice hr 0x80004002` diagnostic was also inaccurate: the code had queried `ID3D12Device` directly from an `ID3D12CommandQueue` using QueryInterface, rather than calling the command queue's `GetDevice` method. It now queries the command queue and calls its real `GetDevice` method, so the result is meaningful.

For the next FSR retest, the first three frames emit stage markers for FFX prepare, configure, interpolation dispatch and proxy Present. If a native crash persists, the final emitted stage will narrow down the failing SDK call. These one-time startup markers are not a displayed-frame measurement.
