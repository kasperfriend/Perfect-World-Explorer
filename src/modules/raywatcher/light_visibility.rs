//! Shared celestial-light visibility map geometry and refresh policy.
//!
//! Canopy shafts and independent god rays must consume the same light-space
//! visibility maps. Keeping the transform and refresh decisions here prevents
//! either effect from silently building a differently oriented or stale map.

use glam::Vec3;

/// Rebuild a light-space map once its angular drift would move the far edge
/// by roughly 0.61 of a 1024-map texel (4096 units / 2 units per texel).
pub(crate) const LIGHT_MAP_DIRECTION_EPSILON: f32 = 0.0003;
pub(crate) const LIGHT_MAP_MAX_AGE_FRAMES: u32 = 2;

/// Stable light-space basis and world-space origin used by both sun and moon
/// visibility maps. The values are pure frame data; GPU resources remain owned
/// by the Raywatcher visibility pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LightMapTransform {
    pub(crate) center: Vec3,
    pub(crate) direction: Vec3,
    pub(crate) right: Vec3,
    pub(crate) up: Vec3,
}

pub(crate) fn light_map_transform(center: Vec3, direction: Vec3) -> LightMapTransform {
    let direction = if direction.is_finite() && direction.length_squared() > 0.5 {
        direction.normalize_or_zero()
    } else {
        Vec3::Y
    };
    // Frisvad's branch-light orthonormal basis avoids the abrupt 90-degree
    // roll caused by switching reference axes near vertical light directions.
    // Celestial sources used by the volume passes are above the horizon, so
    // the south-pole fallback is only needed for defensive/general callers.
    let (right, up) = if direction.z < -0.999_999_9 {
        (Vec3::new(0.0, -1.0, 0.0), Vec3::new(-1.0, 0.0, 0.0))
    } else {
        let sign = if direction.z >= 0.0 { 1.0 } else { -1.0 };
        let a = -1.0 / (sign + direction.z);
        let b = direction.x * direction.y * a;
        (
            Vec3::new(
                1.0 + sign * direction.x * direction.x * a,
                sign * b,
                -sign * direction.x,
            ),
            Vec3::new(b, sign + direction.y * direction.y * a, -direction.y),
        )
    };
    LightMapTransform {
        center,
        direction,
        right,
        up,
    }
}

/// CPU reference for the shared visibility-map refresh cadence. The first
/// frame, a forced refresh (camera relocation), or a wrapped frame delta at
/// the interval refreshes.
pub fn should_refresh_map(
    frame: u32,
    last_refresh: Option<u32>,
    force_refresh: bool,
    interval: u32,
) -> bool {
    force_refresh
        || match last_refresh {
            None => true,
            Some(last) => frame.wrapping_sub(last) >= interval.max(1),
        }
}

/// Per-light cached projection and refresh cadence shared by every volumetric
/// consumer. The owning GPU pass supplies the current eye/frame and updates
/// this state only after recording a successful map dispatch.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LightVisibilityState {
    pub(crate) last_sun_refresh: Option<u32>,
    pub(crate) last_moon_refresh: Option<u32>,
    pub(crate) sun_transform: Option<LightMapTransform>,
    pub(crate) moon_transform: Option<LightMapTransform>,
}

impl LightVisibilityState {
    pub(crate) fn camera_requires_refresh(
        &self,
        eye: Vec3,
        sun_active: bool,
        moon_active: bool,
    ) -> bool {
        // Compare each active map against the origin that generated it, not
        // against the previous rendered frame. Ignore stale inactive-source
        // maps so (for example) an old daytime sun map cannot force a refresh
        // every frame during a moon-only night.
        (sun_active
            && self
                .sun_transform
                .map_or(true, |map| map.center.distance(eye) > 192.0))
            || (moon_active
                && self
                    .moon_transform
                    .map_or(true, |map| map.center.distance(eye) > 192.0))
    }

    pub(crate) fn sun_requires_refresh(&self, frame: u32, force: bool, direction: Vec3) -> bool {
        let direction_changed = self.sun_transform.map_or(true, |cached| {
            !direction.is_finite()
                || cached.direction.distance_squared(direction)
                    > LIGHT_MAP_DIRECTION_EPSILON * LIGHT_MAP_DIRECTION_EPSILON
        });
        self.sun_transform.is_none()
            || direction_changed
            || should_refresh_map(
                frame,
                self.last_sun_refresh,
                force,
                LIGHT_MAP_MAX_AGE_FRAMES,
            )
    }

    pub(crate) fn moon_requires_refresh(&self, frame: u32, force: bool, direction: Vec3) -> bool {
        let direction_changed = self.moon_transform.map_or(true, |cached| {
            !direction.is_finite()
                || cached.direction.distance_squared(direction)
                    > LIGHT_MAP_DIRECTION_EPSILON * LIGHT_MAP_DIRECTION_EPSILON
        });
        self.moon_transform.is_none()
            || direction_changed
            || should_refresh_map(
                frame,
                self.last_moon_refresh,
                force,
                LIGHT_MAP_MAX_AGE_FRAMES,
            )
    }

    pub(crate) fn reset(&mut self) {
        *self = Self::default();
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct LightVisibilityViews<'a> {
    pub(crate) sun: &'a wgpu::TextureView,
    pub(crate) moon: &'a wgpu::TextureView,
    pub(crate) dynamic_sun_depth: &'a wgpu::TextureView,
    pub(crate) dynamic_moon_depth: &'a wgpu::TextureView,
    /// False when the current frame contains no Walker/Populator occluder
    /// triangles; consumers can skip all dynamic-depth texture fetches.
    pub(crate) has_dynamic_occluders: bool,
    pub(crate) sun_transform: Option<LightMapTransform>,
    pub(crate) moon_transform: Option<LightMapTransform>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn light_basis_is_orthogonal_and_finite() {
        for direction in [Vec3::Y, Vec3::NEG_Y, Vec3::X, Vec3::new(0.3, 0.4, 0.5)] {
            let t = light_map_transform(Vec3::new(3.0, 4.0, 5.0), direction);
            assert!(t.direction.is_finite() && t.right.is_finite() && t.up.is_finite());
            assert!((t.direction.length() - 1.0).abs() < 1.0e-5);
            assert!(t.direction.dot(t.right).abs() < 1.0e-5);
            assert!(t.direction.dot(t.up).abs() < 1.0e-5);
        }
    }

    #[test]
    fn light_basis_does_not_roll_at_the_old_vertical_axis_switch() {
        let below = light_map_transform(Vec3::ZERO, Vec3::new(0.30, 0.949, 0.08));
        let above = light_map_transform(Vec3::ZERO, Vec3::new(0.30, 0.951, 0.08));
        assert!(below.right.dot(above.right) > 0.999);
        assert!(below.up.dot(above.up) > 0.999);
    }

    #[test]
    fn camera_refresh_uses_active_cached_map_origins_not_previous_frame() {
        let mut state = LightVisibilityState::default();
        state.sun_transform = Some(light_map_transform(Vec3::ZERO, Vec3::Y));
        state.moon_transform = Some(light_map_transform(Vec3::new(-500.0, 0.0, 0.0), Vec3::Y));
        assert!(state.camera_requires_refresh(Vec3::new(200.0, 0.0, 0.0), true, false));
        assert!(!state.camera_requires_refresh(Vec3::new(150.0, 0.0, 0.0), true, false));
        assert!(!state.camera_requires_refresh(Vec3::ZERO, true, false));
        assert!(state.camera_requires_refresh(Vec3::ZERO, false, true));
        assert!(!state.camera_requires_refresh(Vec3::ZERO, false, false));
    }

    #[test]
    fn light_maps_reuse_sub_texel_drift_but_refresh_on_visible_direction_changes() {
        let mut state = LightVisibilityState::default();
        state.sun_transform = Some(light_map_transform(Vec3::ZERO, Vec3::Y));
        state.moon_transform = Some(light_map_transform(Vec3::ZERO, Vec3::Y));
        state.last_sun_refresh = Some(10);
        state.last_moon_refresh = Some(10);

        assert!(!state.sun_requires_refresh(11, false, Vec3::Y));
        assert!(!state.moon_requires_refresh(11, false, Vec3::Y));
        assert!(state.sun_requires_refresh(
            11,
            false,
            Vec3::new(LIGHT_MAP_DIRECTION_EPSILON * 2.0, 1.0, 0.0).normalize(),
        ));
        assert!(state.moon_requires_refresh(
            11,
            false,
            Vec3::new(0.0, 1.0, LIGHT_MAP_DIRECTION_EPSILON * 2.0).normalize(),
        ));
        assert!(state.sun_requires_refresh(11, true, Vec3::Y));
        assert!(state.moon_requires_refresh(11, true, Vec3::Y));
        assert!(state.sun_requires_refresh(12, false, Vec3::Y));
        assert!(state.moon_requires_refresh(12, false, Vec3::Y));
    }

    #[test]
    fn refresh_policy_handles_first_frame_forced_and_wrapped_frames() {
        assert!(should_refresh_map(0, None, false, 2));
        assert!(should_refresh_map(7, Some(6), true, 100));
        assert!(!should_refresh_map(7, Some(6), false, 2));
        assert!(should_refresh_map(8, Some(6), false, 2));
        assert!(should_refresh_map(1, Some(u32::MAX), false, 2));
    }
}
