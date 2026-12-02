//! Pure frame-generation pacing math. No platform or GPU dependencies.

use std::time::{Duration, Instant};

/// Monotonic base-frame limiter for fixed-refresh frame generation.
///
/// The SDK swapchains remain the presentation owners. This limiter only keeps
/// the application from submitting real frames faster than the display can
/// consume the real + generated group. On Windows, `Instant` is backed by
/// QueryPerformanceCounter; the final sub-millisecond wait is a short spin to
/// avoid coarse scheduler wakeups. It is disabled whenever frame generation
/// is not actually running.
#[derive(Debug, Default)]
pub(crate) struct FramePacer {
    period: Option<Duration>,
    next_deadline: Option<Instant>,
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
            let coarse_deadline = deadline
                .checked_sub(Duration::from_micros(750))
                .unwrap_or(deadline);
            if coarse_deadline > now {
                std::thread::sleep(coarse_deadline - now);
            }
            while Instant::now() < deadline {
                std::hint::spin_loop();
            }
        }
        let finished = Instant::now();
        let candidate = deadline + period;
        self.next_deadline = Some(if candidate > finished {
            candidate
        } else {
            finished + period
        });
        finished.duration_since(now).as_secs_f64() * 1000.0
    }
}

/// Requested pacing policy. `Auto` is resolved once the best-effort VRR
/// detection result is known.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PacingMode {
    Fixed,
    Vrr,
    Auto,
}

/// Resolve Auto conservatively: VRR is selected only on a positive detection.
#[cfg(test)]
pub(crate) fn choose_mode(setting: PacingMode, vrr_detected: Option<bool>) -> PacingMode {
    match setting {
        PacingMode::Auto if vrr_detected == Some(true) => PacingMode::Vrr,
        PacingMode::Auto => PacingMode::Fixed,
        explicit => explicit,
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
    let variance = values
        .iter()
        .map(|v| (v - mean).powi(2))
        .sum::<f64>()
        / values.len() as f64;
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

/// DXGI queue depth, bounded to a conservative supported range.
#[cfg(test)]
pub(crate) fn latency_depth(multiplier: u32) -> u32 {
    multiplier.saturating_add(1).clamp(2, 16)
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
    fn auto_requires_positive_vrr_detection() {
        assert_eq!(choose_mode(PacingMode::Auto, Some(true)), PacingMode::Vrr);
        assert_eq!(
            choose_mode(PacingMode::Auto, Some(false)),
            PacingMode::Fixed
        );
        assert_eq!(choose_mode(PacingMode::Auto, None), PacingMode::Fixed);
        assert_eq!(choose_mode(PacingMode::Vrr, None), PacingMode::Vrr);
        assert_eq!(
            choose_mode(PacingMode::Fixed, Some(true)),
            PacingMode::Fixed
        );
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
    fn latency_depth_is_bounded() {
        assert_eq!(latency_depth(0), 2);
        assert_eq!(latency_depth(1), 2);
        assert_eq!(latency_depth(2), 3);
        assert_eq!(latency_depth(15), 16);
        assert_eq!(latency_depth(100), 16);
        assert_eq!(latency_depth(u32::MAX), 16);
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
