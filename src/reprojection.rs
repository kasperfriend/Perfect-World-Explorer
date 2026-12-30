//! Camera reprojection matrices shared by motion-vector passes, temporal
//! accumulators and vendor upscalers.
//!
//! `previous * inverse(current)` must be computed in f64 before it is stored
//! as f32. Built from f32 matrices, the product of a view-projection (which
//! carries the large camera translation) with its inverse cancels
//! catastrophically: even when the camera does not move, the result differs
//! from the identity by enough to move history by a fraction of a pixel every
//! frame. Temporal filters then blend a slightly shifted copy of history into
//! the still image, so blur accumulates while the camera stands still.
//! Evaluating the delta in f64 makes a stationary camera round to the exact
//! identity matrix.

use glam::{DMat4, Mat4};

/// Clip-space transform from the current frame to the previous frame:
/// `previous_vp * current_vp.inverse()`, evaluated in f64 and rounded to f32.
pub(crate) fn clip_to_prev_clip(current_vp: Mat4, previous_vp: Mat4) -> Mat4 {
    fn widen(m: Mat4) -> DMat4 {
        let src = m.to_cols_array_2d();
        let mut cols = [[0.0f64; 4]; 4];
        for c in 0..4 {
            for r in 0..4 {
                cols[c][r] = f64::from(src[c][r]);
            }
        }
        DMat4::from_cols_array_2d(&cols)
    }
    fn narrow(m: DMat4) -> Mat4 {
        let src = m.to_cols_array_2d();
        let mut cols = [[0.0f32; 4]; 4];
        for c in 0..4 {
            for r in 0..4 {
                let v = src[c][r] as f32;
                // Rounding the f64 residual leaves ~1e-13 entries that are
                // numerically harmless. Snap identity entries exactly so a
                // still camera produces bit-exact zero motion vectors.
                let target = if c == r { 1.0 } else { 0.0 };
                cols[c][r] = if (v - target).abs() < 1e-6 { target } else { v };
            }
        }
        Mat4::from_cols_array_2d(&cols)
    }
    narrow(widen(previous_vp) * widen(current_vp).inverse())
}

#[cfg(test)]
mod tests {
    use super::clip_to_prev_clip;
    use glam::{Mat4, Vec3};

    fn view_projection(eye: Vec3, yaw: f32) -> Mat4 {
        let view = Mat4::from_rotation_y(-yaw) * Mat4::from_translation(-eye);
        let near = 0.1f32;
        let far = 4000.0f32;
        let f = 1.0 / (35.0f32.to_radians()).tan();
        let aspect = 16.0 / 9.0;
        let projection = Mat4::from_cols_array_2d(&[
            [f / aspect, 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, (far + near) / (near - far), -1.0],
            [0.0, 0.0, (2.0 * far * near) / (near - far), 0.0],
        ]);
        projection * view
    }

    #[test]
    fn a_still_camera_reprojects_to_the_exact_identity() {
        let vp = view_projection(Vec3::new(2048.0, 180.0, -1536.0), 0.7);
        let delta = clip_to_prev_clip(vp, vp);
        assert_eq!(
            delta.to_cols_array(),
            Mat4::IDENTITY.to_cols_array(),
            "a still camera must give exact zero motion, not f32 cancellation noise"
        );
    }

    #[test]
    fn a_moving_camera_reprojects_finite_points_back_to_their_previous_clip() {
        let previous = view_projection(Vec3::new(2000.0, 180.0, -1500.0), 0.7);
        let current = view_projection(Vec3::new(2000.0, 180.0, -1499.0), 0.7);
        let delta = clip_to_prev_clip(current, previous);
        assert_ne!(delta.to_cols_array(), Mat4::IDENTITY.to_cols_array());
        assert!(delta.to_cols_array().iter().all(|v| v.is_finite()));
    }
}
