//! Shared distance-band selection for terrain and scenery residency.
//! The callers retain their native thresholds; this module centralizes the
//! boundary and hysteresis rules so both render paths make the same decision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnifiedLodPolicy {
    pub near_distance: f32,
    pub far_distance: f32,
    pub hysteresis: f32,
}
impl Default for UnifiedLodPolicy {
    fn default() -> Self {
        Self {
            near_distance: 120.0,
            far_distance: 600.0,
            hysteresis: 0.0,
        }
    }
}
impl UnifiedLodPolicy {
    /// Inclusive load boundary and previous-level hysteresis used by scenery.
    pub fn level(self, distance: f32, previous: u8) -> u8 {
        if !distance.is_finite() {
            return 0;
        }
        let distance = distance.max(0.0);
        let near = self.near_distance.max(0.0);
        let far = self.far_distance.max(near);
        let h = self.hysteresis.max(0.0);
        match previous {
            3 if distance <= near + h => 3,
            2 if distance > near - h && distance <= far + h => 2,
            1 if distance > far - h => 1,
            _ if distance <= near => 3,
            _ if distance <= far => 2,
            _ => 1,
        }
    }
    /// Strict threshold boundary recovered for terrain block selection.
    pub fn level_exclusive(self, distance: f32) -> u8 {
        if !distance.is_finite() {
            return 0;
        }
        let distance = distance.max(0.0);
        let near = self.near_distance.max(0.0);
        let far = self.far_distance.max(near);
        if near > 0.0 && distance < near {
            3
        } else if far > 0.0 && distance < far {
            2
        } else {
            1
        }
    }
    pub fn scenery_scale(self, distance: f32, previous: u8) -> f32 {
        match self.level(distance, previous) {
            3 => 1.0,
            2 => 0.5,
            _ => 0.25,
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn boundaries_and_hysteresis_are_explicit() {
        let p = UnifiedLodPolicy {
            near_distance: 100.0,
            far_distance: 500.0,
            hysteresis: 10.0,
        };
        assert_eq!(p.level(100.0, 0), 3);
        assert_eq!(p.level(110.0, 3), 3);
        assert_eq!(p.level(111.0, 3), 2);
        assert_eq!(p.level(500.0, 2), 2);
        assert_eq!(p.level(511.0, 2), 1);
        assert_eq!(p.level_exclusive(100.0), 2);
        assert_eq!(p.level_exclusive(500.0), 1);
    }
}
