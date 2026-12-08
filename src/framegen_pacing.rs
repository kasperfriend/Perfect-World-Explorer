//! Pure frame-generation pacing math. No platform or GPU dependencies.

use std::time::{Duration, Instant};

/// Fixed shallow DXGI queue used by the waitable FSR proxy.
/// DLSS derives its queue depth from its output multiplier; XeSS manages its own
/// queue and deliberately clears the waitable-object flag.
pub(crate) const DXGI_MAX_FRAME_LATENCY: u32 = 2;

/// Optional NVIDIA NVAPI probe for the currently active display's VRR state.
/// DXGI only reports system-wide tearing capability; this adds a positive
/// per-display signal on NVIDIA systems. If the driver/API/display name is not
/// available, callers must keep the fixed-refresh FIFO path.
#[cfg(windows)]
mod nvidia_vrr {
    use std::ffi::{c_void, CString};
    use std::mem::{size_of, transmute};
    use std::time::{Duration, Instant};

    use winapi::shared::minwindef::HMODULE;
    use winapi::um::libloaderapi::{FreeLibrary, GetProcAddress, LoadLibraryA};

    const NVAPI_OK: i32 = 0;
    const NVAPI_INITIALIZE_ID: u32 = 0x0150_e828;
    const NVAPI_UNLOAD_ID: u32 = 0xd22b_dd7e;
    const NVAPI_GET_DISPLAY_ID_BY_NAME_ID: u32 = 0xae45_7190;
    const NVAPI_GET_VRR_INFO_ID: u32 = 0xdf8f_da57;

    type QueryInterface = unsafe extern "C" fn(u32) -> *mut c_void;
    type NvApiInitialize = unsafe extern "C" fn() -> i32;
    type NvApiUnload = unsafe extern "C" fn() -> i32;
    type GetDisplayIdByName = unsafe extern "C" fn(*const i8, *mut u32) -> i32;
    type GetVrrInfo = unsafe extern "C" fn(u32, *mut NvGetVrrInfoV1) -> i32;

    // NV_GET_VRR_INFO_V1 from NVIDIA's public nvapi.h. bIsVRREnabled is
    // the low bit of the second 32-bit word.
    #[repr(C)]
    struct NvGetVrrInfoV1 {
        version: u32,
        vrr_flags: u32,
        reserved_ex: [u32; 4],
    }

    impl NvGetVrrInfoV1 {
        fn new() -> Self {
            let size = size_of::<Self>() as u32;
            Self {
                version: (1 << 16) | size,
                vrr_flags: 0,
                reserved_ex: [0; 4],
            }
        }

        fn enabled(&self) -> bool {
            self.vrr_flags & 1 != 0
        }
    }

    pub(crate) struct NvidiaVrrDetector {
        module: HMODULE,
        unload: NvApiUnload,
        get_display_id: GetDisplayIdByName,
        get_vrr_info: GetVrrInfo,
        cached_display: Option<String>,
        cached_status: Option<bool>,
        last_query: Option<Instant>,
    }

    impl NvidiaVrrDetector {
        pub(crate) fn new() -> Option<Self> {
            let module_name = if cfg!(target_pointer_width = "64") {
                b"nvapi64.dll\0".as_ptr()
            } else {
                b"nvapi.dll\0".as_ptr()
            };
            let module = unsafe { LoadLibraryA(module_name as *const i8) };
            if module.is_null() {
                return None;
            }

            let query_symbol =
                unsafe { GetProcAddress(module, b"nvapi_QueryInterface\0".as_ptr() as *const i8) };
            // Win32 GetProcAddress returns a nullable FARPROC (raw function
            // pointer), not an Option. Check the null pointer before converting
            // it to NVAPI's query-interface signature.
            if query_symbol.is_null() {
                unsafe { FreeLibrary(module) };
                return None;
            }
            let query: QueryInterface = unsafe { transmute(query_symbol) };

            let initialize_ptr = unsafe { query(NVAPI_INITIALIZE_ID) };
            if initialize_ptr.is_null() {
                unsafe { FreeLibrary(module) };
                return None;
            }
            let initialize: NvApiInitialize = unsafe { transmute(initialize_ptr) };
            if unsafe { initialize() } != NVAPI_OK {
                unsafe { FreeLibrary(module) };
                return None;
            }

            let unload_ptr = unsafe { query(NVAPI_UNLOAD_ID) };
            let display_id_ptr = unsafe { query(NVAPI_GET_DISPLAY_ID_BY_NAME_ID) };
            let vrr_info_ptr = unsafe { query(NVAPI_GET_VRR_INFO_ID) };
            if unload_ptr.is_null() || display_id_ptr.is_null() || vrr_info_ptr.is_null() {
                if !unload_ptr.is_null() {
                    let unload: NvApiUnload = unsafe { transmute(unload_ptr) };
                    unsafe { unload() };
                }
                unsafe { FreeLibrary(module) };
                return None;
            }

            Some(Self {
                module,
                unload: unsafe { transmute(unload_ptr) },
                get_display_id: unsafe { transmute(display_id_ptr) },
                get_vrr_info: unsafe { transmute(vrr_info_ptr) },
                cached_display: None,
                cached_status: None,
                last_query: None,
            })
        }

        /// Returns Some(true) only when NVAPI positively reports VRR enabled
        /// for the current Windows display. Unknown/unsupported cases return
        /// None, so callers do not guess.
        pub(crate) fn is_vrr_enabled(&mut self, display_name: Option<&str>) -> Option<bool> {
            let display_name = display_name?;
            if self.cached_display.as_deref() == Some(display_name)
                && self
                    .last_query
                    .is_some_and(|last| last.elapsed() < Duration::from_secs(1))
            {
                return self.cached_status;
            }

            // Winit returns MONITORINFOEXW.szDevice (normally "\\\\.\\DISPLAY1").
            // NVIDIA examples also document "\\\\DISPLAY1", so try both
            // spellings without guessing a display when neither maps.
            let mut display_names = vec![display_name.to_string()];
            if let Some(suffix) = display_name.strip_prefix(r"\\.\") {
                display_names.push(format!(r"\\{suffix}"));
            } else if let Some(suffix) = display_name.strip_prefix(r"\\") {
                if !suffix.starts_with('.') {
                    display_names.push(format!(r"\\.\{suffix}"));
                }
            }
            let status = display_names.into_iter().find_map(|display_name| {
                let name = match CString::new(display_name) {
                    Ok(name) => name,
                    Err(_) => {
                        crate::diag!(
                            TimingFrame,
                            "NVAPI VRR probe skipped: the Windows display name contains an interior NUL"
                        );
                        return None;
                    }
                };
                let mut display_id = 0u32;
                let id_result = unsafe { (self.get_display_id)(name.as_ptr(), &mut display_id) };
                if id_result != NVAPI_OK {
                    return None;
                }

                let mut info = NvGetVrrInfoV1::new();
                let vrr_result =
                    unsafe { (self.get_vrr_info)(display_id, &mut info as *mut NvGetVrrInfoV1) };
                (vrr_result == NVAPI_OK).then(|| info.enabled())
            });

            self.cached_display = Some(display_name.to_string());
            self.cached_status = status;
            self.last_query = Some(Instant::now());
            status
        }
    }

    impl Drop for NvidiaVrrDetector {
        fn drop(&mut self) {
            unsafe {
                (self.unload)();
                FreeLibrary(self.module);
            }
        }
    }
}

#[cfg(windows)]
pub(crate) use nvidia_vrr::NvidiaVrrDetector;

/// Monotonic base-frame limiter for fixed-refresh frame generation.
///
/// The SDK swapchains remain the presentation owners. This limiter only keeps
/// the application from submitting real frames faster than the display can
/// consume the real + generated group. On Windows, `Instant` is backed by
/// QueryPerformanceCounter; the final sub-millisecond wait is a short spin to
/// avoid coarse scheduler wakeups. It is disabled whenever frame generation
/// is not actually running.
#[cfg(windows)]
#[derive(Debug)]
struct HighResolutionWaitTimer {
    handle: *mut std::ffi::c_void,
}

#[cfg(windows)]
impl HighResolutionWaitTimer {
    fn new() -> Option<Self> {
        // CREATE_WAITABLE_TIMER_HIGH_RESOLUTION is 0x2 and is available on
        // Windows 10 1803+. Older Windows builds reject it; the caller then
        // uses the original sleep-and-spin pacing path.
        const CREATE_WAITABLE_TIMER_HIGH_RESOLUTION: u32 = 0x0000_0002;
        const TIMER_ALL_ACCESS: u32 = 0x001F_0003;
        let handle = unsafe {
            CreateWaitableTimerExW(
                std::ptr::null_mut(),
                std::ptr::null(),
                CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                TIMER_ALL_ACCESS,
            )
        };
        (!handle.is_null()).then_some(Self { handle })
    }

    fn wait_until(&self, deadline: Instant) -> bool {
        let remaining = deadline.saturating_duration_since(Instant::now());
        let ticks = remaining.as_nanos().saturating_add(99) / 100;
        let ticks = ticks.min(i64::MAX as u128) as i64;
        let due_time = -ticks.max(1);
        let armed =
            unsafe { SetWaitableTimer(self.handle, &due_time, 0, None, std::ptr::null_mut(), 0) };
        if armed == 0 {
            return false;
        }
        unsafe { WaitForSingleObject(self.handle, u32::MAX) == 0 }
    }
}

#[cfg(windows)]
impl Drop for HighResolutionWaitTimer {
    fn drop(&mut self) {
        unsafe {
            CancelWaitableTimer(self.handle);
            CloseHandle(self.handle);
        }
    }
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn CreateWaitableTimerExW(
        attributes: *mut std::ffi::c_void,
        name: *const u16,
        flags: u32,
        access: u32,
    ) -> *mut std::ffi::c_void;
    fn SetWaitableTimer(
        timer: *mut std::ffi::c_void,
        due_time: *const i64,
        period_ms: i32,
        completion: Option<unsafe extern "system" fn(*mut std::ffi::c_void, u32, u32)>,
        argument: *mut std::ffi::c_void,
        resume: i32,
    ) -> i32;
    fn WaitForSingleObject(handle: *mut std::ffi::c_void, milliseconds: u32) -> u32;
    fn CancelWaitableTimer(timer: *mut std::ffi::c_void) -> i32;
    fn CloseHandle(handle: *mut std::ffi::c_void) -> i32;
}

#[derive(Debug, Default)]
pub(crate) struct FramePacer {
    period: Option<Duration>,
    next_deadline: Option<Instant>,
    /// EWMA of lateness after a high-resolution timer wake, in microseconds.
    /// The next wake is armed this much plus a 50 us guard before its deadline.
    timer_overshoot_avg_us: f64,
    timer_overshoot_samples: u64,
    timer_overshoot_max_us: f64,
    /// Timing-channel samples are retained only while the user has enabled
    /// TimingFrame diagnostics.
    timer_overshoot_samples_us: Vec<f64>,
    timer_report_since: Option<Instant>,
    #[cfg(windows)]
    high_resolution_timer: Option<HighResolutionWaitTimer>,
}

fn next_deadline_after(deadline: Instant, now: Instant, period: Duration) -> Instant {
    let fallback = now.checked_add(period).unwrap_or(now);
    let mut next = deadline.checked_add(period).unwrap_or(fallback);
    while next <= now {
        let Some(candidate) = next.checked_add(period) else {
            return fallback;
        };
        next = candidate;
    }
    next
}

impl FramePacer {
    /// Set the target real-frame rate. Invalid or non-positive values disable
    /// the limiter. A changed target starts a fresh interval, avoiding a burst
    /// or a long wait after a refresh-rate / multiplier change.
    pub(crate) fn set_target_fps(&mut self, fps: Option<f64>) -> bool {
        let period = match fps {
            Some(value) if value.is_finite() && (1.0..=1000.0).contains(&value) => {
                Some(Duration::from_secs_f64(1.0 / value))
            }
            _ => None,
        };
        let changed = self.period != period;
        if changed {
            self.period = period;
            self.next_deadline = None;
        }
        changed
    }

    /// Wait until the next base-frame slot and return the actual wait in ms.
    /// Missed slots are discarded rather than replayed as a catch-up burst.
    pub(crate) fn wait(&mut self) -> f64 {
        let Some(period) = self.period else {
            self.next_deadline = None;
            return 0.0;
        };
        let now = Instant::now();
        let deadline = self.next_deadline.unwrap_or(now);
        if deadline > now {
            let mut timer_waited = false;
            #[cfg(windows)]
            {
                if self.high_resolution_timer.is_none() {
                    self.high_resolution_timer = HighResolutionWaitTimer::new();
                }
                // Windows timer wakeups can be several hundred microseconds
                // late. Start with a 450 us margin, then adapt to observed
                // overshoot instead of leaving only 75 us for the final spin.
                const MIN_EARLY_WAKE_US: u64 = 450;
                const OVERSHOOT_GUARD_US: f64 = 50.0;
                const MAX_EARLY_WAKE_US: f64 = 2_000.0;
                let margin_us = (self.timer_overshoot_avg_us + OVERSHOOT_GUARD_US)
                    .max(MIN_EARLY_WAKE_US as f64)
                    .min(MAX_EARLY_WAKE_US) as u64;
                let wake_deadline = deadline
                    .checked_sub(Duration::from_micros(margin_us))
                    .unwrap_or(deadline);
                if let Some(timer) = self.high_resolution_timer.as_ref() {
                    timer_waited = timer.wait_until(wake_deadline);
                }
                if timer_waited {
                    let woke_at = Instant::now();
                    let overshoot_us = woke_at
                        .saturating_duration_since(wake_deadline)
                        .as_secs_f64()
                        * 1_000_000.0;
                    self.timer_overshoot_avg_us = if self.timer_overshoot_samples == 0 {
                        overshoot_us
                    } else {
                        self.timer_overshoot_avg_us * 0.8 + overshoot_us * 0.2
                    };
                    self.timer_overshoot_samples = self.timer_overshoot_samples.saturating_add(1);
                    self.timer_overshoot_max_us = self.timer_overshoot_max_us.max(overshoot_us);
                    self.report_timer_overshoot(overshoot_us, margin_us as f64);
                } else {
                    // A timer can fail to arm even after creation (for example,
                    // when the OS rejects the high-resolution flag at runtime).
                    // Drop it and retain the known-good scheduler fallback.
                    self.high_resolution_timer = None;
                }
            }
            if !timer_waited {
                let coarse_deadline = deadline
                    .checked_sub(Duration::from_micros(750))
                    .unwrap_or(deadline);
                if coarse_deadline > Instant::now() {
                    std::thread::sleep(coarse_deadline - Instant::now());
                }
            }
            while Instant::now() < deadline {
                std::hint::spin_loop();
            }
        }
        let finished = Instant::now();
        // Advance on the original cadence and skip every expired slot.
        // Anchoring the next slot at finished + period would unnecessarily
        // add a full interval after a single slow frame and shift the phase.
        self.next_deadline = Some(next_deadline_after(deadline, finished, period));
        finished.duration_since(now).as_secs_f64() * 1000.0
    }

    #[cfg(windows)]
    fn report_timer_overshoot(&mut self, overshoot_us: f64, margin_us: f64) {
        if !crate::diagnostics::enabled(crate::diagnostics::Channel::TimingFrame) {
            return;
        }
        let now = Instant::now();
        self.timer_overshoot_samples_us.push(overshoot_us);
        let since = *self.timer_report_since.get_or_insert(now);
        if now.duration_since(since).as_secs_f64() < 1.0 {
            return;
        }
        self.timer_overshoot_samples_us.sort_by(f64::total_cmp);
        let n = self.timer_overshoot_samples_us.len().max(1) as f64;
        let average = self.timer_overshoot_samples_us.iter().sum::<f64>() / n;
        let percentile = |p: f64| {
            if self.timer_overshoot_samples_us.is_empty() {
                0.0
            } else {
                let index =
                    ((self.timer_overshoot_samples_us.len() - 1) as f64 * p).ceil() as usize;
                self.timer_overshoot_samples_us[index]
            }
        };
        crate::diag!(
            TimingFrame,
            "Frame-pacing timer wake overshoot: {:.0} us avg / {:.0} p95 / {:.0} p99 / {:.0} max; next early-wake margin {:.0} us",
            average,
            percentile(0.95),
            percentile(0.99),
            self.timer_overshoot_max_us,
            margin_us
        );
        self.timer_overshoot_samples_us.clear();
        self.timer_overshoot_max_us = 0.0;
        self.timer_report_since = Some(now);
    }
}

/// Maximum rendered-frame rate for a total output multiplier.
///
/// Pass a zero margin for fixed-refresh pacing and the configured VRR margin
/// (normally 3 Hz) for VRR pacing. Invalid/zero inputs return 0 rather than
/// producing infinity or a negative cap.
pub(crate) fn max_base_fps(refresh_hz: f64, multiplier: u32, vrr_margin_hz: f64) -> f64 {
    if !refresh_hz.is_finite() || refresh_hz <= 0.0 || multiplier == 0 {
        return 0.0;
    }
    let margin = if vrr_margin_hz.is_finite() {
        vrr_margin_hz.max(0.0)
    } else {
        0.0
    };
    ((refresh_hz - margin).max(0.0)) / f64::from(multiplier)
}

/// Maximum number of presents DXGI may queue for a DLSS output group.
///
/// The direct NGX swapchain has `generated_frames + 2` backbuffers: room for
/// the complete real/generated group and one spare render target. Set the
/// waitable queue to the same depth, bounded by DXGI's 16-frame limit, so
/// higher multipliers do not serialize every generated Present behind a
/// two-frame queue. FSR keeps its documented two-buffer proxy limit, and XeSS
/// clears this waitable flag because its SDK owns the queue.
pub(crate) fn latency_depth(multiplier: u32) -> u32 {
    multiplier.saturating_add(1).clamp(2, 16)
}

/// Even target offsets, in milliseconds, for the generated frames in one
/// group. `multiplier` is the total displayed/base ratio: x2 has one generated
/// frame, x3 has two, and so on. The real frame is at t=0; the next real frame
/// is due at `real_interval_ms`.
#[cfg(test)]
pub(crate) fn generated_schedule(real_interval_ms: f64, multiplier: u32) -> Vec<f64> {
    if !real_interval_ms.is_finite() || real_interval_ms <= 0.0 || multiplier <= 1 {
        return Vec::new();
    }
    (1..multiplier)
        .map(|step| real_interval_ms * f64::from(step) / f64::from(multiplier))
        .collect()
}

/// Population standard deviation of present intervals, in milliseconds.
#[cfg(test)]
pub(crate) fn judder_stddev(intervals_ms: &[f64]) -> f64 {
    let values: Vec<f64> = intervals_ms
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if values.is_empty() {
        return 0.0;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64;
    variance.sqrt()
}

/// Linearly interpolated percentile (0..=100); ignores non-finite samples.
#[cfg(test)]
pub(crate) fn percentile(values: &[f64], percentile: f64) -> f64 {
    let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return 0.0;
    }
    sorted.sort_by(f64::total_cmp);
    let p = if percentile.is_finite() {
        percentile.clamp(0.0, 100.0)
    } else {
        0.0
    };
    let rank = (p / 100.0) * (sorted.len() - 1) as f64;
    let low = rank.floor() as usize;
    let high = rank.ceil() as usize;
    sorted[low] + (sorted[high] - sorted[low]) * (rank - low as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_165_hz_caps_for_x2_x3_x4() {
        assert!((max_base_fps(165.0, 2, 0.0) - 82.5).abs() < 1e-9);
        assert!((max_base_fps(165.0, 3, 0.0) - 55.0).abs() < 1e-9);
        assert!((max_base_fps(165.0, 4, 0.0) - 41.25).abs() < 1e-9);
    }

    #[test]
    fn vrr_165_hz_uses_three_hz_margin() {
        assert!((max_base_fps(165.0, 2, 3.0) - 81.0).abs() < 1e-9);
    }

    #[test]
    fn fixed_60_hz_x2_cap() {
        assert!((max_base_fps(60.0, 2, 0.0) - 30.0).abs() < 1e-9);
    }

    #[test]
    fn dlss_queue_depth_tracks_the_complete_output_group() {
        // x2/x3/x4/x6 output groups need 3/4/5/7 swapchain presents queued.
        for (multiplier, expected) in [(2, 3), (3, 4), (4, 5), (6, 7)] {
            assert_eq!(latency_depth(multiplier), expected);
            assert_eq!(
                latency_depth(multiplier),
                multiplier + 1,
                "the direct NGX proxy has generated_frames + 2 buffers"
            );
        }
        assert_eq!(latency_depth(0), 2);
        assert_eq!(latency_depth(u32::MAX), 16);
    }

    #[test]
    fn generated_schedule_is_even_and_excludes_next_real_frame() {
        let schedule = generated_schedule(20.0, 4);
        assert_eq!(schedule.len(), 3);
        assert!((schedule[0] - 5.0).abs() < 1e-9);
        assert!((schedule[1] - 10.0).abs() < 1e-9);
        assert!((schedule[2] - 15.0).abs() < 1e-9);
        let intervals = [
            schedule[0],
            schedule[1] - schedule[0],
            schedule[2] - schedule[1],
            20.0 - schedule[2],
        ];
        assert!(judder_stddev(&intervals) < 1e-9);
    }

    #[test]
    fn slow_frames_skip_deadlines_without_rebasing_the_cadence() {
        let start = Instant::now();
        let period = Duration::from_millis(10);
        let finished = start + Duration::from_millis(35);
        let next = next_deadline_after(start, finished, period);
        assert_eq!(next.duration_since(start), Duration::from_millis(40));
    }

    #[test]
    fn frame_pacer_accepts_valid_rate_and_disables_on_invalid_rate() {
        let mut pacer = FramePacer::default();
        assert!(pacer.set_target_fps(Some(82.5)));
        assert!(pacer.period.is_some());
        assert!(pacer.set_target_fps(Some(f64::NAN)));
        assert!(pacer.period.is_none());
        assert!(!pacer.set_target_fps(Some(0.5)));
        assert!(pacer.period.is_none());
    }

    #[test]
    fn percentile_interpolates_and_ignores_nan() {
        assert!((percentile(&[1.0, 2.0, 3.0, 4.0], 50.0) - 2.5).abs() < 1e-9);
        assert_eq!(percentile(&[f64::NAN, 5.0], 99.0), 5.0);
    }
}
