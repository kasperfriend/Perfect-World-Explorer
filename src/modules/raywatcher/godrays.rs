//! Independent volumetric celestial-light scattering.
//!
//! This module defines the CPU reference rules for the GPU march. God rays
//! consume the shared light-visibility field; they never issue scene queries
//! from individual volume samples.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GodRayQuality { Low, #[default] Medium, High }

impl GodRayQuality {
    pub const ALL: [Self; 3] = [Self::Low, Self::Medium, Self::High];
    pub const fn label(self) -> &'static str {
        match self { Self::Low => "Low", Self::Medium => "Medium", Self::High => "High" }
    }
    pub const fn token(self) -> &'static str {
        match self { Self::Low => "low", Self::Medium => "medium", Self::High => "high" }
    }
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "low" => Some(Self::Low), "medium" | "med" => Some(Self::Medium),
            "high" => Some(Self::High), _ => None,
        }
    }
    pub const fn steps(self) -> u32 {
        match self { Self::Low => 16, Self::Medium => 20, Self::High => 24 }
    }
}

pub const MIN_DISTANCE: f32 = 256.0;
pub const MAX_DISTANCE: f32 = 4096.0;
pub const DEFAULT_DISTANCE: f32 = 2048.0;
pub const MAX_HISTORY_MOTION_PIXELS: f32 = 48.0;
pub const SUN_HORIZON_MIN_Y: f32 = 0.015;
pub const MOON_HORIZON_MIN_Y: f32 = 0.01;

pub fn effective_distance(requested: f32, camera_far: f32) -> f32 {
    let requested = if requested.is_finite() { requested.clamp(MIN_DISTANCE, MAX_DISTANCE) } else { DEFAULT_DISTANCE };
    let camera_far = if camera_far.is_finite() { camera_far.max(0.0) } else { MAX_DISTANCE };
    requested.min(camera_far).min(MAX_DISTANCE)
}

/// Dense-near / sparse-far exponential march position.
pub fn step_distance(step: u32, jitter: f32, steps: u32, max_distance: f32) -> f32 {
    let count = steps.max(1) as f32;
    let u = ((step as f32 + jitter.clamp(0.0, 0.999_999)) / count).clamp(0.0, 1.0);
    u.powf(1.65) * max_distance.max(0.0)
}

/// Normalised Henyey-Greenstein phase function (integral over 4π is one).
pub fn phase_hg(cos_theta: f32, anisotropy: f32) -> f32 {
    let g = anisotropy.clamp(-0.95, 0.95);
    let c = cos_theta.clamp(-1.0, 1.0);
    let denominator = (1.0 + g*g - 2.0*g*c).max(1.0e-5).powf(1.5);
    (1.0 - g*g) / (4.0 * std::f32::consts::PI * denominator)
}

pub fn source_enabled(visible: bool, direction_y: f32, moon: bool) -> bool {
    visible && direction_y.is_finite()
        && direction_y > if moon { MOON_HORIZON_MIN_Y } else { SUN_HORIZON_MIN_Y }
}

/// Reject temporal history on camera cuts, celestial-source transitions, or
/// excessive reprojection displacement.
pub fn reject_history(dx: f32, dy: f32, camera_cut: bool, source_changed: bool) -> bool {
    camera_cut || source_changed || !dx.is_finite() || !dy.is_finite()
        || dx*dx + dy*dy > MAX_HISTORY_MOTION_PIXELS * MAX_HISTORY_MOTION_PIXELS
}

/// Beer-Lambert contribution for one constant-density integration segment.
pub fn segment_scattering(extinction: f32, step_length: f32) -> f32 {
    if !extinction.is_finite() || !step_length.is_finite() || extinction <= 0.0 || step_length <= 0.0 { return 0.0; }
    1.0 - (-(extinction * step_length).clamp(0.0, 80.0)).exp()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn quality_steps() {
        assert_eq!(GodRayQuality::Low.steps(),16);
        assert_eq!(GodRayQuality::Medium.steps(),20);
        assert_eq!(GodRayQuality::High.steps(),24);
    }
    #[test] fn exponential_steps_are_monotonic() {
        let d: Vec<_>=(0..24).map(|i|step_distance(i,0.5,24,2048.0)).collect();
        assert!(d.windows(2).all(|w|w[1]>w[0]));
        assert!(d[3]<204.8 && d[23]>1843.2);
    }
    #[test] fn phase_is_finite_and_positive() {
        for c in [-1.0,-0.5,0.0,0.5,1.0] { let v=phase_hg(c,0.65); assert!(v.is_finite()&&v>0.0); }
    }
    #[test] fn horizon_and_visibility_gate_sources() {
        assert!(source_enabled(true,0.2,false));
        assert!(!source_enabled(true,-0.2,false));
        assert!(!source_enabled(false,0.8,true));
        assert!(source_enabled(true,0.02,true));
    }
    #[test] fn temporal_rejection_is_bounded() {
        assert!(reject_history(0.0,0.0,true,false));
        assert!(reject_history(0.0,0.0,false,true));
        assert!(reject_history(49.0,0.0,false,false));
        assert!(!reject_history(2.0,3.0,false,false));
    }
    #[test] fn distance_is_sanitised() {
        assert_eq!(effective_distance(f32::NAN,5000.0),DEFAULT_DISTANCE);
        assert_eq!(effective_distance(100.0,5000.0),MIN_DISTANCE);
        assert_eq!(effective_distance(5000.0,1200.0),1200.0);
    }
}
