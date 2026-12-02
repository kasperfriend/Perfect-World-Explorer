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
- `src/dlss/fg.rs:163-186`: the DXGI maximum frame latency is hard-coded to 2.

**Per rendered frame:** render real frame → prepare N generated backbuffers → evaluate NGX N times → Present(real, sync interval 1) → Present(generated 1..N, sync interval 1).

### FSR Frame Generation

- `src/gpu.rs:8819-8825`: the redraw handler calls `FrameGeneration::wait_for_frame_latency()` before CPU/GPU work.
- `src/gpu.rs:10928-10948`: the FSR path calls `fg.finish(ui_visible, camera_jumped)`; on error it restores the ordinary surface path.
- `src/fsr/fg.rs:941-950`: the frame-generation configure descriptor enables `allow_async_workloads` whenever FSR Frame Generation is enabled; the SDK owns its asynchronous scheduling.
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

The redraw loop now reads the refresh rate of the monitor containing the window through winit's current-monitor API and resolves the same effective frame multiplier that is passed to the vendor FG context. While a frame-generation context is active, a monotonic `Instant`/QPC-backed limiter caps application-rendered frames to:

`monitor refresh rate / effective presented-frame multiplier`

Examples at 165 Hz: x2 = 82.5 real frames/s, x3 = 55, x4 = 41.25. The limiter resets its deadline when the target changes, discards missed slots rather than catching up in bursts, and is automatically disabled when FG is off or the monitor refresh is unavailable. Timing logging reports the configured base/output ceiling. No CLI or environment flag is required.

The default is automatic fixed-refresh FIFO pacing. The existing Graphics → Latency dropdown now also exposes an explicit **VRR (G-Sync / FreeSync)** choice for FSR and XeSS Frame Generation. The user choice is explicit because Windows/DXGI does not provide a reliable per-monitor VRR-range query. When selected, the swapchain hand-over probes tearing-enabled descriptors first. FSR requires borderless fullscreen (AMD's swapchain does not support VRR in ordinary windowed mode); XeSS supports windowed or borderless presentation. If DXGI accepts one, the active proxy receives `Present(0, DXGI_PRESENT_ALLOW_TEARING)`; if not, the probe falls back to the ordinary FIFO descriptor and `Present(1, 0)`. Exclusive fullscreen is excluded. DLSS remains FIFO because this repository uses a direct NGX integration, not Streamline's proxy-present path; its present order and sync intervals are not changed.

For VRR-enabled FSR/XeSS contexts, the base cap uses a 3 Hz headroom below the monitor's reported maximum refresh (165 Hz x2 → 81 base FPS / 162 nominal output FPS). Fixed-refresh mode uses the exact refresh/multiplier ratio (165 Hz x2 → 82.5 base FPS). The margin is a conservative upper-edge guard, not a claim about the monitor's lower VRR bound. The DXGI tearing flag is only a capability gate; the user must select VRR only when the active display actually supports G-Sync/FreeSync/Adaptive-Sync.

This behavior follows the public contracts: Microsoft requires the swapchain creation tearing flag plus sync interval 0 and the present tearing flag for VRR; Intel's XeSS-FG guide demonstrates the same proxy-swapchain Present call and states XeSS-FG supports fixed and variable refresh; AMD's FSR swapchain documentation describes its internal pacing, recommends a render rate slightly below half the output target, and documents automatic driver-assisted pacing on qualifying FSR 4.0.0/RDNA 4/driver configurations. References: Microsoft [VRR display guidance](https://learn.microsoft.com/windows/win32/direct3ddxgi/variable-refresh-rate-displays), Intel [XeSS-FG developer guide](https://github.com/intel/xess/blob/main/doc/xess_fg_developer_guide_english.md), AMD [FSR Frame Generation Swapchain guide](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/blob/main/Kits/FidelityFX/docs/techniques/frame-interpolation-swap-chain.md).

The existing `TimingFrame` report measures application-rendered frame intervals and CPU/GPU stages. It does not yet measure each internally generated FSR/XeSS present, nor is there a hardware capture proving displayed intervals. DLSS's explicit per-buffer present order remains unchanged. These are source-level implementation facts, not measured results on a particular GPU/display combination.

## Measurement procedure for hardware follow-up

Use the viewer's **Timing** logging channel and capture at least 10 seconds per case after warm-up. No environment-variable or command-line switch is required. Record GPU/vendor/driver, refresh rate, VRR state, windowed/borderless/fullscreen state, frame-generation mode and multiplier, base FPS, displayed FPS, present interval percentiles, and input-latency measurement method. Every hardware result remains unverified until such logs are attached.


## Follow-up defaults

FSR's `allow_async_workloads` is enabled automatically while FSR Frame Generation is active. This removes the former environment-variable opt-in. It is compile-time integrated but remains runtime-unverified on AMD hardware; the SDK may still serialize workloads internally depending on its implementation and driver.


## Current verification status

- Pure pacing math and target-rate validation have unit tests in `src/framegen_pacing.rs`.
- The limiter is integrated in `src/gpu.rs` before render work while a vendor FG swapchain is active.
- GitHub Actions must pass both Linux checks/tests and the Windows x64 build for the current branch head.
- Physical 165 Hz VRR-on/off testing remains required; no result is claimed without a session log and an external displayed-frame measurement.
