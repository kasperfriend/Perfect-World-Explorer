//! The GPU half of Raywatcher: WGSL for the ray pass and the denoiser, plus the
//! pipelines that run them.
//!
//! The shaders here are transcribed from the CPU reference implementations in
//! [`super::bvh`] and [`super::shade`] — same traversal, same weight functions,
//! same arithmetic order where the order matters — so the two paths cannot
//! disagree about what the world looks like. The tests in this crate run the
//! CPU reference; CI's lavapipe job runs these shaders over a real adapter and
//! compares the two on a synthetic scene (see `tests/raywatcher_gpu.rs`).
//!
//! # Bindings
//!
//! Group 0 is the scene (immutable for a frame, uploaded when the resident set
//! changes): the triangle array, the material array, the BVH nodes, the
//! triangle order, and the per-frame uniform.
//!
//! Group 1 is the previous frame's history, for the temporal pass.
//!
//! Group 2 is the destination: the output colour image, the guide buffer the
//! denoiser consumes and the denoiser's own working planes.

use std::sync::Arc;

use glam::Vec3;
use wgpu::util::DeviceExt;

use super::bvh::{BvhNode, RayMaterial, RayTriangle};
use super::denoise::DenoiseConfig;
use super::frame::FrameParams;

/// One-to-one with the `Params` struct in [`RAY_SHADER`]. `#[repr(C)]` and
/// explicit padding keep the Rust and WGSL layouts identical; the size
/// assertion at the bottom of this file is the check.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RayParams {
    pub inv_view_projection: [[f32; 4]; 4],
    pub view_projection: [[f32; 4]; 4],
    /// xyz camera position; w holds the active Walker receiver-sphere radius.
    pub eye: [f32; 4],
    /// xyz sun direction; w holds the Walker sphere centre x.
    pub sun_direction: [f32; 4],
    /// xyz sun colour; w holds the Walker sphere centre y.
    pub sun_colour: [f32; 4],
    /// xyz ambient colour; w holds the Walker sphere centre z.
    pub ambient: [f32; 4],
    /// rgb fog colour; w is 1 when the Walker receiver sphere is valid.
    pub fog_colour: [f32; 4],
    /// `x` near, `y` far, `z` sun angular radius, `w` sun intensity.
    pub lens: [f32; 4],
    /// `x` grid width, `y` grid height, `z` render width, `w` render height.
    pub extents: [f32; 4],
    /// `x` frame index, `y` samples, `z` bounces, `w` history valid.
    pub frame: [f32; 4],
    /// `x` jitter x, `y` jitter y, `z` ambient strength, `w` bounce strength.
    pub tuning: [f32; 4],
    /// `x` roughness cutoff, `y` effect bits, `z` bias, `w` unused.
    pub effects: [f32; 4],
    /// `x` fog start, `y` fog end, `z` AO radius, `w` regional underwater fog end.
    pub fog: [f32; 4],
    /// `x` triangle count, `y` node count, `z` material count, `w` debug view mode.
    pub counts: [f32; 4],
    /// `x` active light count (<= 128), `y` point_light_shadows, `z` write_albedo, `w` write_guide.
    pub point_light_meta: [f32; 4],
    /// Up to 128 nearest scene point + world-effect lights: `xyz` world position, `w` radius.
    pub point_lights_pos_rad: [[f32; 4]; 128],
    /// Matching light colours: `rgb` colour, `w` intensity.
    pub point_lights_col_int: [[f32; 4]; 128],
    /// Conservative world-space point-light BVH metadata: `x` active node count,
    /// `w` regional underwater fog end for native water Fresnel parity.
    pub point_light_bvh_meta: [f32; 4],
    pub point_light_bvh_min: [[f32; 4]; 63],
    pub point_light_bvh_max: [[f32; 4]; 63],
    /// Four original light indices per vec4, avoiding uniform-array scalar stride.
    pub point_light_order: [[u32; 4]; 32],
    /// Top-down real textured terrain albedo map bounds: `[min_x, max_z, inv_diameter, valid]`.
    pub terrain_map_bounds: [f32; 4],
    /// f64-evaluated transform from current clip space to previous clip space for GI reservoirs.
    pub restir_prev_clip_from_current: [[f32; 4]; 4],
    /// x=ReSTIR GI enabled, y=max adaptive samples, z=spatial reuse count, w=history ping-pong parity.
    pub restir: [f32; 4],
}

/// ReSTIR history is only reusable when the host explicitly says this frame
/// continues the same camera history. Checking only that a previous VP exists
/// lets reservoirs survive camera cuts even though the denoiser correctly resets.
fn restir_history_valid_for_frame(
    frame_history_valid: u32,
    frames: u32,
    has_previous_view_projection: bool,
) -> bool {
    frame_history_valid > 0 && frames > 0 && has_previous_view_projection
}

/// ReSTIR reservoirs live in the jittered ray-grid pixel lattice. Reproject
/// current jittered clip coordinates into the previous frame's *jittered*
/// clip space; mixing the previous unjittered camera VP with the current
/// jittered VP shifts the lookup by the previous frame's Halton jitter.
fn restir_clip_to_previous_jittered(
    current_jittered_vp: glam::Mat4,
    previous_jittered_vp: Option<glam::Mat4>,
) -> [[f32; 4]; 4] {
    crate::reprojection::clip_to_prev_clip(
        current_jittered_vp,
        previous_jittered_vp.unwrap_or(current_jittered_vp),
    )
    .to_cols_array_2d()
}

/// The lighting baseline is held until a meaningful change is observed. This
/// catches gradual day/night movement (which would otherwise never exceed a
/// per-frame threshold) without throwing away temporal history for floating
/// point noise in the renderer's per-frame lighting values.
fn lighting_history_changed(previous: Option<[f32; 19]>, current: [f32; 19]) -> bool {
    let Some(previous) = previous else {
        return false;
    };
    let direction_changed = |offset: usize| {
        let a =
            glam::Vec3::from_array([previous[offset], previous[offset + 1], previous[offset + 2]]);
        let b = glam::Vec3::from_array([current[offset], current[offset + 1], current[offset + 2]]);
        !a.is_finite()
            || !b.is_finite()
            || (a.length_squared() > 1e-8
                && b.length_squared() > 1e-8
                && a.normalize().dot(b.normalize()) < 0.9999905)
    };
    let colour_changed = |offset: usize| {
        let a =
            glam::Vec3::from_array([previous[offset], previous[offset + 1], previous[offset + 2]]);
        let b = glam::Vec3::from_array([current[offset], current[offset + 1], current[offset + 2]]);
        !a.is_finite()
            || !b.is_finite()
            || (a - b).length() > 0.01 * a.length().max(b.length()).max(0.1)
    };
    direction_changed(0)
        || direction_changed(7)
        || colour_changed(3)
        || (previous[6] - current[6]).abs()
            > 0.01 * previous[6].abs().max(current[6].abs()).max(0.1)
        || colour_changed(10)
        || colour_changed(13)
        || colour_changed(16)
}

/// Coarser threshold for resetting DLSS RR's persistent temporal history.
/// Small per-frame sun drift must not trigger Reset popping, but a night/day
/// switch or large accumulated time-of-day shift must drop stale dark history
/// immediately instead of keeping it until the camera moves.
fn major_lighting_history_changed(previous: Option<[f32; 19]>, current: [f32; 19]) -> bool {
    let Some(previous) = previous else {
        return false;
    };
    let direction_changed = |offset: usize| {
        let a =
            glam::Vec3::from_array([previous[offset], previous[offset + 1], previous[offset + 2]]);
        let b = glam::Vec3::from_array([current[offset], current[offset + 1], current[offset + 2]]);
        !a.is_finite()
            || !b.is_finite()
            || (a.length_squared() > 1e-8
                && b.length_squared() > 1e-8
                && a.normalize().dot(b.normalize()) < 0.996)
    };
    let colour_changed = |offset: usize| {
        let a =
            glam::Vec3::from_array([previous[offset], previous[offset + 1], previous[offset + 2]]);
        let b = glam::Vec3::from_array([current[offset], current[offset + 1], current[offset + 2]]);
        !a.is_finite()
            || !b.is_finite()
            || (a - b).length() > 0.15 * a.length().max(b.length()).max(0.05)
    };
    direction_changed(0)
        || direction_changed(7)
        || colour_changed(3)
        || (previous[6] - current[6]).abs()
            > 0.15 * previous[6].abs().max(current[6].abs()).max(0.05)
        || colour_changed(10)
        || colour_changed(13)
        || colour_changed(16)
}

fn lighting_history_signature(params: &FrameParams) -> [f32; 19] {
    let sun_direction = params.sun.direction.to_array();
    let sun_colour = params.sun.colour.to_array();
    let light_direction = params.lighting.direction.to_array();
    let ambient = params.lighting.ambient.to_array();
    let diffuse = params.lighting.diffuse.to_array();
    let fog = params.lighting.fog_colour.to_array();
    [
        sun_direction[0],
        sun_direction[1],
        sun_direction[2],
        sun_colour[0],
        sun_colour[1],
        sun_colour[2],
        params.sun.intensity,
        light_direction[0],
        light_direction[1],
        light_direction[2],
        ambient[0],
        ambient[1],
        ambient[2],
        diffuse[0],
        diffuse[1],
        diffuse[2],
        fog[0],
        fog[1],
        fog[2],
    ]
}

#[cfg(test)]
mod restir_jitter_reprojection_tests {
    use super::*;

    #[test]
    fn previous_reservoir_lookup_tracks_both_frames_jitter() {
        let world = glam::Vec4::new(0.21, -0.17, 0.42, 1.0);
        let current_jitter = glam::Mat4::from_translation(glam::Vec3::new(0.013, -0.009, 0.0));
        let previous_jitter = glam::Mat4::from_translation(glam::Vec3::new(-0.021, 0.015, 0.0));
        let current_clip = current_jitter * world;
        let reprojection = glam::Mat4::from_cols_array_2d(&restir_clip_to_previous_jittered(
            current_jitter,
            Some(previous_jitter),
        ));
        let reprojected = reprojection * current_clip;
        let expected_previous_clip = previous_jitter * world;
        assert!(
            reprojected.abs_diff_eq(expected_previous_clip, 1e-6),
            "ReSTIR must land on the previous jittered grid: {reprojected:?} != {expected_previous_clip:?}"
        );
    }

    #[test]
    fn first_frame_uses_current_jitter_as_a_safe_identity_baseline() {
        let current_jitter = glam::Mat4::from_translation(glam::Vec3::new(0.013, -0.009, 0.0));
        let reprojection =
            glam::Mat4::from_cols_array_2d(&restir_clip_to_previous_jittered(current_jitter, None));
        assert!(reprojection.abs_diff_eq(glam::Mat4::IDENTITY, 1e-6));
    }
}

#[cfg(test)]
mod lighting_history_tests {
    use super::*;

    fn baseline() -> [f32; 19] {
        [
            0.0, 1.0, 0.0, 1.0, 0.9, 0.8, 1.0, 0.0, 1.0, 0.0, 0.3, 0.4, 0.5, 1.0, 0.9, 0.8, 0.5,
            0.6, 0.7,
        ]
    }

    #[test]
    fn unchanged_lighting_keeps_temporal_history() {
        let signature = baseline();
        assert!(!lighting_history_changed(Some(signature), signature));
    }

    #[test]
    fn gradual_sun_direction_change_eventually_invalidates_history() {
        let previous = baseline();
        let mut current = previous;
        let angle = 0.5f32.to_radians();
        current[0] = angle.sin();
        current[1] = angle.cos();
        current[7] = angle.sin();
        current[8] = angle.cos();
        assert!(lighting_history_changed(Some(previous), current));
    }

    #[test]
    fn material_lighting_change_invalidates_history() {
        let previous = baseline();
        let mut current = previous;
        current[3] *= 1.02;
        assert!(lighting_history_changed(Some(previous), current));
    }

    #[test]
    fn sub_threshold_lighting_noise_does_not_reset_history() {
        let previous = baseline();
        let mut current = previous;
        current[3] *= 1.002;
        current[0] = 0.0005;
        current[1] = (1.0f32 - current[0] * current[0]).sqrt();
        current[7] = current[0];
        current[8] = current[1];
        assert!(!lighting_history_changed(Some(previous), current));
        assert!(!major_lighting_history_changed(Some(previous), current));
        let mut night = previous;
        night[6] = 0.2; // intensity jump between day and night
        assert!(major_lighting_history_changed(Some(previous), night));
        let mut small_step = previous;
        small_step[6] = previous[6] * 1.02; // tiny 2% step must not trigger Reset
        assert!(!major_lighting_history_changed(Some(previous), small_step));
    }
}

/// Conservative sphere enclosing the active Walker's posed world-space triangles.
/// Invalid or empty geometry publishes no mask rather than an undersized one.
fn walker_geometry_sphere(vertices: &[[f32; 3]]) -> Option<(Vec3, f32)> {
    if vertices.is_empty() {
        return None;
    }
    let mut minimum = Vec3::splat(f32::INFINITY);
    let mut maximum = Vec3::splat(f32::NEG_INFINITY);
    for vertex in vertices {
        let position = Vec3::from_array(*vertex);
        if !position.is_finite() {
            return None;
        }
        minimum = minimum.min(position);
        maximum = maximum.max(position);
    }
    let center = (minimum + maximum) * 0.5;
    let radius = vertices
        .iter()
        .map(|vertex| Vec3::from_array(*vertex).distance(center))
        .fold(0.0f32, f32::max)
        .max(0.05);
    Some((center, radius))
}

/// Maximum active point lights + luminous world effects packed for ReSTIR DI.
pub const MAX_RAY_LIGHTS: usize = 128;
const POINT_LIGHT_BVH_LEAF_SIZE: usize = 4;
const MAX_POINT_LIGHT_BVH_NODES: usize =
    ((MAX_RAY_LIGHTS + POINT_LIGHT_BVH_LEAF_SIZE - 1) / POINT_LIGHT_BVH_LEAF_SIZE) * 2 - 1;

/// One-cell dummy retained for descriptor compatibility; the collision-prone cache is disabled.
pub const RADIANCE_CACHE_CELLS: usize = 1;

/// Uniform per-frame scene-illumination albedo recovery gain (`1 / max(scene_illum, 0.08)`).
/// Preserves true dark stone/wood albedo by day while allowing night point lights to
/// reveal crisp surface textures without ever turning dark walls chalky grey.
pub fn compute_scene_albedo_gain(
    sun_colour: glam::Vec3,
    sun_intensity: f32,
    ambient: glam::Vec3,
    ambient_strength: f32,
) -> f32 {
    let luma_w = glam::Vec3::new(0.2126, 0.7152, 0.0722);
    let sun_luma = (sun_colour * sun_intensity).dot(luma_w).max(0.0);
    let amb_luma = (ambient * ambient_strength).dot(luma_w).max(0.0);
    let scene_illum = (sun_luma * 0.65 + amb_luma).max(0.08);
    let raw_gain = (1.0 / scene_illum).clamp(1.0, 9.0);
    // Keep daytime albedo gain at 1.0 so layered GI never washes daytime surfaces white,
    // while preserving full night texture recovery under point lights.
    let day_t = ((sun_luma - 0.18) / 0.22).clamp(0.0, 1.0);
    raw_gain * (1.0 - day_t) + 1.0 * day_t
}

/// Build a conservative world-space BVH over active point-light influence
/// spheres and reflected-glow tubes. Each node bounds the largest required
/// direct or reflected influence cube of every descendant light, so point and
/// ray queries can prune subtrees without dropping any contribution.
struct PointLightBvh {
    nodes: [BvhNode; MAX_POINT_LIGHT_BVH_NODES],
    node_count: usize,
    order: [u32; MAX_RAY_LIGHTS],
    order_count: usize,
}

impl PointLightBvh {
    fn nodes(&self) -> &[BvhNode] {
        &self.nodes[..self.node_count]
    }

    fn order(&self) -> &[u32] {
        &self.order[..self.order_count]
    }
}

/// Build the point-light BVH in fixed-size stack storage.
///
/// There can be at most 128 lights and the four-light leaf size therefore
/// needs at most 63 nodes. Keeping this tiny structure inline avoids creating
/// and freeing three heap allocations every frame.
fn build_point_light_bvh(positions: &[[f32; 4]; MAX_RAY_LIGHTS], count: usize) -> PointLightBvh {
    fn build(
        indices: &mut [u32],
        positions: &[[f32; 4]; MAX_RAY_LIGHTS],
        nodes: &mut [BvhNode; MAX_POINT_LIGHT_BVH_NODES],
        node_count: &mut usize,
        order: &mut [u32; MAX_RAY_LIGHTS],
        order_count: &mut usize,
    ) -> u32 {
        debug_assert!(!indices.is_empty());
        let mut minimum = Vec3::splat(f32::INFINITY);
        let mut maximum = Vec3::splat(f32::NEG_INFINITY);
        for &index in indices.iter() {
            let light = positions[index as usize];
            let center = Vec3::new(light[0], light[1], light[2]);
            let direct_radius = light[3].max(0.0);
            let reflection_radius = (direct_radius * 0.11).clamp(0.5, 3.2) * 6.0f32.sqrt();
            let padding = (direct_radius.abs() * 1e-5).max(1e-4);
            let radius = Vec3::splat(direct_radius.max(reflection_radius) + padding);
            minimum = minimum.min(center - radius);
            maximum = maximum.max(center + radius);
        }

        let node_index = *node_count;
        *node_count += 1;
        if indices.len() <= POINT_LIGHT_BVH_LEAF_SIZE {
            let first = *order_count;
            let count = indices.len();
            order[first..first + count].copy_from_slice(indices);
            *order_count += count;
            nodes[node_index] = BvhNode {
                min: [minimum.x, minimum.y, minimum.z, count as f32],
                max: [maximum.x, maximum.y, maximum.z, first as f32],
            };
            return node_index as u32;
        }

        let extent = maximum - minimum;
        let mut axis = 0usize;
        if extent.y > extent.x {
            axis = 1;
        }
        if extent.z > extent[axis] {
            axis = 2;
        }
        let midpoint = indices.len() / 2;
        indices.select_nth_unstable_by(midpoint, |&left, &right| {
            positions[left as usize][axis]
                .partial_cmp(&positions[right as usize][axis])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let (left, right) = indices.split_at_mut(midpoint);
        build(left, positions, nodes, node_count, order, order_count);
        let right_child = build(right, positions, nodes, node_count, order, order_count);
        nodes[node_index] = BvhNode {
            min: [minimum.x, minimum.y, minimum.z, -1.0],
            max: [maximum.x, maximum.y, maximum.z, right_child as f32],
        };
        node_index as u32
    }

    let mut result = PointLightBvh {
        nodes: [BvhNode {
            min: [0.0; 4],
            max: [0.0; 4],
        }; MAX_POINT_LIGHT_BVH_NODES],
        node_count: 0,
        order: [0; MAX_RAY_LIGHTS],
        order_count: 0,
    };
    let count = count.min(MAX_RAY_LIGHTS);
    if count > 0 {
        let mut indices = [0u32; MAX_RAY_LIGHTS];
        for (index, value) in indices.iter_mut().take(count).enumerate() {
            *value = index as u32;
        }
        build(
            &mut indices[..count],
            positions,
            &mut result.nodes,
            &mut result.node_count,
            &mut result.order,
            &mut result.order_count,
        );
    }
    result
}

impl RayParams {
    /// Effect bits, mirroring [`super::plan::Effects`]:
    /// 1 shadows, 2 lighting, 4 reflections, 8 AO, 16 GI
    pub fn effect_bits(effects: super::plan::Effects) -> u32 {
        let mut bits = 0;
        if effects.shadows {
            bits |= 1;
        }
        if effects.lighting {
            bits |= 2;
        }
        if effects.reflections {
            bits |= 4;
        }
        if effects.ambient_occlusion {
            bits |= 8;
        }
        if effects.global_illumination {
            bits |= 16;
        }
        if effects.contact_shadows {
            bits |= 256;
        }
        if effects.moonlit_night {
            bits |= 512;
        }
        if effects.twilight_sky {
            bits |= 4096;
        }
        bits
    }

    /// Pack a frame's parameters for the shader. `counts` comes from the
    /// uploaded scene so the shader never walks past the arrays.
    pub fn pack(
        params: &FrameParams,
        plan: &super::plan::Plan,
        config: &super::shade::TransportConfig,
        counts: [u32; 3],
        point_lights: &[super::frame::PointLight],
    ) -> Self {
        let fog = config.lighting.fog_range;
        let mut pl_pos_rad = [[0.0f32; 4]; MAX_RAY_LIGHTS];
        let mut pl_col_int = [[0.0f32; 4]; MAX_RAY_LIGHTS];
        // A light can affect a visible receiver only when its influence sphere intersects
        // the camera's far-distance sphere. This conservative test removes no contributing light.
        let far = params.far.max(0.0);
        let mut visible_lights = Vec::with_capacity(point_lights.len().min(MAX_RAY_LIGHTS));
        for l in point_lights {
            if visible_lights.len() == MAX_RAY_LIGHTS {
                break;
            }
            if !l.position.is_finite() || !l.radius.is_finite() {
                continue;
            }
            let radius = l.radius.max(0.0);
            let reach = far + radius;
            if (l.position - params.eye).length_squared() > reach * reach {
                continue;
            }
            visible_lights.push(*l);
        }
        // Preserve exact real lights (including multi-colour Walker flight lights) without
        // blind tripling that pushes pixels over the exact-eval cap and triggers resampling flicker.
        let mut pl_count = 0usize;
        for l in &visible_lights {
            if pl_count == MAX_RAY_LIGHTS {
                break;
            }
            pl_pos_rad[pl_count] = [l.position.x, l.position.y, l.position.z, l.radius.max(0.0)];
            pl_col_int[pl_count] = [l.colour.x, l.colour.y, l.colour.z, l.intensity.max(0.0)];
            pl_count += 1;
        }
        let light_bvh = build_point_light_bvh(&pl_pos_rad, pl_count);
        let mut light_bvh_min = [[0.0f32; 4]; 63];
        let mut light_bvh_max = [[0.0f32; 4]; 63];
        let mut light_order = [[0u32; 4]; 32];
        for (i, node) in light_bvh.nodes().iter().enumerate() {
            light_bvh_min[i] = node.min;
            light_bvh_max[i] = node.max;
        }
        for (i, &light_index) in light_bvh.order().iter().enumerate() {
            light_order[i / 4][i % 4] = light_index;
        }
        Self {
            inv_view_projection: params.inv_view_projection.to_cols_array_2d(),
            view_projection: params.view_projection.to_cols_array_2d(),
            eye: params.eye.extend(-1.0e6).to_array(),
            sun_direction: params.sun.direction.extend(0.).to_array(),
            sun_colour: (params.sun.colour * params.sun.intensity)
                .extend(0.)
                .to_array(),
            ambient: config.lighting.ambient.extend(0.).to_array(),
            fog_colour: config.lighting.fog_colour.extend(0.).to_array(),
            lens: [
                params.near,
                params.far,
                params.sun.angular_radius,
                params.sun.intensity,
            ],
            extents: [
                params.grid.0 as f32,
                params.grid.1 as f32,
                plan.render.0 as f32,
                plan.render.1 as f32,
            ],
            frame: [
                params.frame as f32,
                plan.samples.max(1) as f32,
                plan.bounces as f32,
                if params.history_valid > 0 { 1. } else { 0. },
            ],
            tuning: [
                params.jitter.0,
                params.jitter.1,
                config.ambient_strength,
                config.bounce_strength,
            ],
            effects: [
                config.reflection_roughness_cutoff,
                Self::effect_bits(plan.effects) as f32,
                config.bias,
                if plan.replace_raster { 0. } else { 1. },
            ],
            fog: [fog.0, fog.1, 5.0, 0.0],
            counts: [
                counts[0] as f32,
                counts[1] as f32,
                counts[2] as f32,
                plan.debug_view.as_u32() as f32,
            ],
            point_light_meta: [
                pl_count as f32,
                if plan.point_light_shadows { 1.0 } else { 0.0 },
                1.0,
                1.0,
            ],
            point_lights_pos_rad: pl_pos_rad,
            point_lights_col_int: pl_col_int,
            point_light_bvh_meta: [
                light_bvh.nodes().len() as f32,
                super::frame::point_light_temporal_phase(params.frame),
                super::frame::halo_density_for_sun_elevation(params.sun.direction.y),
                params.water_fog_end.max(1e-6),
            ],
            point_light_bvh_min: light_bvh_min,
            point_light_bvh_max: light_bvh_max,
            point_light_order: light_order,
            terrain_map_bounds: [0.0; 4],
            restir_prev_clip_from_current: [[0.0; 4]; 4],
            restir: [
                if plan.effects.global_illumination {
                    1.0
                } else {
                    0.0
                },
                4.0,
                4.0,
                0.0,
            ],
        }
    }
}

/// One-to-one with `DenoiseParams` in [`DENOISE_SHADER`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DenoiseParams {
    /// `x` width, `y` height, `z` iteration, `w` temporal floor.
    pub extent: [f32; 4],
    /// `x` phi colour, `y` phi normal, `z` phi depth, `w` variance gamma.
    pub weights: [f32; 4],
    /// `x` step, `y` variance floor, `z` max history, `w` history valid.
    pub misc: [f32; 4],
    /// `x` jitter x, `y` jitter y, `z` frame, `w` unused.
    pub frame: [f32; 4],
    /// Inverse of the current frame's view-projection matrix (for world-space
    /// camera reprojection when `object_mv` has zero coverage on static world).
    pub inv_view_projection: [[f32; 4]; 4],
    /// Previous frame's view-projection matrix for static camera reprojection.
    pub prev_view_projection: [[f32; 4]; 4],
}

impl DenoiseParams {
    pub fn pack(
        extent: (u32, u32),
        iteration: u32,
        config: &DenoiseConfig,
        params: &FrameParams,
        unjittered_vp: glam::Mat4,
        prev_view_projection: Option<glam::Mat4>,
        has_object_mv: bool,
    ) -> Self {
        let history_valid = params.history_valid > 0 && prev_view_projection.is_some();
        let prev_vp = prev_view_projection.unwrap_or(unjittered_vp);
        // Motion vectors must not carry the frame jitter. Build the
        // current-to-previous clip delta from the unjittered matrices in f64 so
        // a still camera gives exact zero motion; an f32 product (or the
        // jittered inverse) leaves sub-pixel residual motion that blurs static
        // terrain and foliage as history accumulates.
        let current_inv = params.inv_view_projection;
        Self {
            extent: [
                extent.0 as f32,
                extent.1 as f32,
                iteration as f32,
                config.temporal_floor,
            ],
            weights: [
                config.phi_colour,
                config.phi_normal,
                config.phi_depth,
                config.variance_gamma,
            ],
            misc: [
                DenoiseConfig::step(iteration) as f32,
                config.variance_floor,
                config.max_history,
                if history_valid {
                    if has_object_mv {
                        1.
                    } else {
                        2.
                    }
                } else {
                    0.
                },
            ],
            frame: [params.jitter.0, params.jitter.1, params.frame as f32, 0.],
            inv_view_projection: current_inv.to_cols_array_2d(),
            prev_view_projection: crate::reprojection::clip_to_prev_clip(unjittered_vp, prev_vp)
                .to_cols_array_2d(),
        }
    }
}

/// ReSTIR GI history record. Keep this 4-vec4 / 64-byte layout identical in WGSL and DXR HLSL.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RestirReservoir {
    /// xyz = sampled secondary position (or sky direction), w = accumulated importance weight.
    pub sample_pos_weight: [f32; 4],
    /// rgb = selected multi-bounce radiance, w = represented candidate count (M).
    pub radiance_m: [f32; 4],
    /// xyz = previous receiver position, w = selected target / proposal-PDF at that receiver.
    pub receiver_pos_target: [f32; 4],
    /// xyz = receiver normal, w = sign encodes sky sample (<0) vs surface sample (>0).
    pub receiver_normal_flags: [f32; 4],
}

fn create_restir_reservoir_buffer(
    device: &wgpu::Device,
    extent: (u32, u32),
) -> (crate::mem_stats::TrackedGpuBuffer, bool) {
    let pixels = u64::from(extent.0.max(1)) * u64::from(extent.1.max(1));
    let required = pixels
        .saturating_mul(2)
        .saturating_mul(std::mem::size_of::<RestirReservoir>() as u64);
    let limits = device.limits();
    let enabled = required <= u64::from(limits.max_storage_buffer_binding_size)
        && required <= limits.max_buffer_size;
    // Keep a harmless non-zero descriptor bound when this adapter cannot fit
    // the full two-frame history. The shader guards all reservoir accesses.
    let size = if enabled { required } else { 64 };
    let buffer = crate::mem_stats::TrackedGpuBuffer::new(
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("raywatcher ReSTIR GI reservoirs"),
            size: size.max(64),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
        crate::mem_stats::Category::Other,
    );
    (buffer, enabled)
}

/// The scene arrays as the shader sees them.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SceneCounts {
    pub triangles: u32,
    pub nodes: u32,
    pub materials: u32,
    pub _pad: u32,
}

/// Uniform parameters for [`GBUF_PREP_SHADER`]: reconstructs 1:1 world
/// position, depth-derived surface normal, water roughness, and raster colour
/// at ray-grid resolution before tracing.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GbufPrepParams {
    pub inv_view_projection: [[f32; 4]; 4],
    pub eye: [f32; 4],
    /// `x` grid_w, `y` grid_h, `z` render_w, `w` render_h.
    pub extents: [f32; 4],
    /// `x` water_count (0..=16).
    pub water_count: [f32; 4],
    /// Up to 16 active water planes: `[min_x, max_x, min_z, max_z]`.
    pub water_planes: [[f32; 4]; 16],
    /// Packed water heights for the 16 planes (4 per vec4).
    pub water_heights: [[f32; 4]; 4],
}

/// CPU mirror of [`GBUF_PREP_SHADER`]'s plane-and-height water classification
/// (`0.06` on native water, `0.92` on matte land).
pub fn classify_surface_roughness(
    normal: glam::Vec3,
    world_pos: glam::Vec3,
    water: &[super::harvest::WaterSurface],
) -> f32 {
    if water.is_empty() || normal.y.abs() <= 0.985 {
        return 0.92;
    }
    for w in water.iter().take(16) {
        let [x0, x1, z0, z1] = w.bounds;
        if world_pos.x >= x0
            && world_pos.x <= x1
            && world_pos.z >= z0
            && world_pos.z <= z1
            && (world_pos.y - w.height).abs() < 0.15
        {
            return 0.06;
        }
    }
    0.92
}

impl GbufPrepParams {
    pub fn pack(
        params: &FrameParams,
        grid: (u32, u32),
        render: (u32, u32),
        water: &[super::harvest::WaterSurface],
    ) -> Self {
        let mut planes = [[0.0f32; 4]; 16];
        let mut heights = [[0.0f32; 4]; 4];
        let count = water.len().min(16);
        for (i, w) in water.iter().take(count).enumerate() {
            planes[i] = w.bounds;
            heights[i / 4][i % 4] = w.height;
        }
        Self {
            inv_view_projection: params.inv_view_projection.to_cols_array_2d(),
            eye: params.eye.extend(1.0).to_array(),
            extents: [
                grid.0.max(1) as f32,
                grid.1.max(1) as f32,
                render.0.max(1) as f32,
                render.1.max(1) as f32,
            ],
            water_count: [count as f32, 0.0, 0.0, 0.0],
            water_planes: planes,
            water_heights: heights,
        }
    }
}

/// 1:1 raster G-buffer prep shader: reads the full-resolution reversed-Z depth
/// buffer and untouched raster colour buffer, reconstructs exact world-space
/// position and edge-preserving surface normals, and tags water pixels for
/// crisp ray-traced reflections.
pub const GBUF_PREP_SHADER: &str = r#"
struct PrepParams {
    inv_vp: mat4x4<f32>,
    eye: vec4<f32>,
    extents: vec4<f32>,
    water_count: vec4<f32>,
    water_planes: array<vec4<f32>, 16>,
    water_heights: array<vec4<f32>, 4>,
};

@group(0) @binding(0) var<uniform> prep: PrepParams;
@group(0) @binding(1) var src_depth: texture_depth_2d;
@group(0) @binding(2) var src_raster: texture_2d<f32>;
@group(0) @binding(3) var out_pos: texture_storage_2d<rgba32float, write>;
@group(0) @binding(4) var out_norm: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var out_raster: texture_storage_2d<rgba16float, write>;

const WATER_HEIGHT_TOLERANCE: f32 = 0.25;

fn reconstruct_pos(px: vec2<i32>, z: f32, render: vec2<f32>) -> vec3<f32> {
    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) / render;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let clip = prep.inv_vp * vec4<f32>(ndc, z, 1.0);
    return clip.xyz / clip.w;
}

@compute @workgroup_size(8, 8, 1)
fn gbuf_prep(@builtin(global_invocation_id) id: vec3<u32>) {
    let gw = u32(prep.extents.x);
    let gh = u32(prep.extents.y);
    if (id.x >= gw || id.y >= gh) {
        return;
    }
    let grid = prep.extents.xy;
    let render = prep.extents.zw;
    let rmax = vec2<i32>(i32(render.x) - 1, i32(render.y) - 1);
    let px = vec2<i32>(clamp((vec2<f32>(id.xy) + vec2<f32>(0.5)) / grid * render, vec2<f32>(0.0), render - vec2<f32>(1.0)));

    let z = textureLoad(src_depth, px, 0);
    let raster_rgb = textureLoad(src_raster, px, 0).rgb;

    if (z <= 1e-6) {
        textureStore(out_pos, vec2<i32>(id.xy), vec4<f32>(0.0, 0.0, 0.0, 0.0));
        textureStore(out_norm, vec2<i32>(id.xy), vec4<f32>(0.0, 1.0, 0.0, 1.0));
        textureStore(out_raster, vec2<i32>(id.xy), vec4<f32>(raster_rgb, 1.0));
        return;
    }

    let p = reconstruct_pos(px, z, render);
    // Boost #17: Reuse `dist` to compute `view_dir` (eliminates 1 sqrt per pixel).
    let to_p = p - prep.eye.xyz;
    let dist = length(to_p);
    let view_dir = to_p / max(dist, 1e-6);

    let px_l = clamp(px + vec2<i32>(-1, 0), vec2<i32>(0), rmax);
    let px_r = clamp(px + vec2<i32>(1, 0), vec2<i32>(0), rmax);
    let px_u = clamp(px + vec2<i32>(0, -1), vec2<i32>(0), rmax);
    let px_d = clamp(px + vec2<i32>(0, 1), vec2<i32>(0), rmax);

    let z_l = textureLoad(src_depth, px_l, 0);
    let z_r = textureLoad(src_depth, px_r, 0);
    let z_u = textureLoad(src_depth, px_u, 0);
    let z_d = textureLoad(src_depth, px_d, 0);

    // Phase 8: Relative depth-jump guard prevents thin geometry (fences,
    // branches, grass blades) from differentiating across background depth
    // discontinuities and producing grazing/inverted normals.
    let max_rel_dz = 0.18;
    let inv_z = 1.0 / max(z, 1e-4);
    let dz_l = abs(z_l - z);
    let dz_r = abs(z_r - z);
    let dz_u = abs(z_u - z);
    let dz_d = abs(z_d - z);
    let valid_l = z_l > 1e-6 && (dz_l * inv_z) <= max_rel_dz;
    let valid_r = z_r > 1e-6 && (dz_r * inv_z) <= max_rel_dz;
    let valid_u = z_u > 1e-6 && (dz_u * inv_z) <= max_rel_dz;
    let valid_d = z_d > 1e-6 && (dz_d * inv_z) <= max_rel_dz;

    var dpdx = vec3<f32>(0.0);
    var has_x = false;
    if (valid_r && (!valid_l || dz_r <= dz_l)) {
        dpdx = reconstruct_pos(px_r, z_r, render) - p;
        has_x = true;
    } else if (valid_l) {
        dpdx = p - reconstruct_pos(px_l, z_l, render);
        has_x = true;
    }

    var dpdy = vec3<f32>(0.0);
    var has_y = false;
    if (valid_d && (!valid_u || dz_d <= dz_u)) {
        dpdy = reconstruct_pos(px_d, z_d, render) - p;
        has_y = true;
    } else if (valid_u) {
        dpdy = p - reconstruct_pos(px_u, z_u, render);
        has_y = true;
    }

    let fallback_n = normalize(vec3<f32>(0.0, 0.6, 0.0) - view_dir * 0.8);
    var n = fallback_n;
    if (has_x && has_y) {
        // Opt #20: Squared length check + inverseSqrt eliminates redundant sqrt in GBUF normal derivation.
        let raw_n = cross(dpdy, dpdx);
        let len2 = dot(raw_n, raw_n);
        if (len2 > 1e-12) {
            n = raw_n * inverseSqrt(len2);
            if (dot(n, view_dir) > 0.0) {
                n = -n;
            }
        }
    }

    // Native water remains a flat raster surface. Identify it using the
    // active water plane footprint and height, without a second depth pass.
    var roughness = 0.92;
    let water_count = min(u32(prep.water_count.x), 16u);
    // Surface normals are oriented toward the camera above, so the underside
    // of a horizontal water plane has a negative Y normal. Classify both faces.
    if (abs(n.y) > 0.985) {
        for (var wi = 0u; wi < water_count; wi = wi + 1u) {
            let bounds = prep.water_planes[wi];
            let height = prep.water_heights[wi / 4u][wi % 4u];
            if (p.x >= bounds.x && p.x <= bounds.y
                && p.z >= bounds.z && p.z <= bounds.w
                && abs(p.y - height) < 0.15)
            {
                roughness = 0.06;
                // Keep the tagged water normal facing the camera on either side
                // of the plane; reflection/Fresnel code relies on that convention.
                n = select(
                    vec3<f32>(0.0, -1.0, 0.0),
                    vec3<f32>(0.0, 1.0, 0.0),
                    view_dir.y < 0.0,
                );
                break;
            }
        }
    }

    // Reflections are deliberately water-only. Do not infer reflectivity from
    // bright pixels, local contrast, material colour, or surface orientation:
    // those heuristics misclassify sunlit terrain and hill faces as white mirrors.
    let is_water = roughness <= 0.12;

    textureStore(out_pos, vec2<i32>(id.xy), vec4<f32>(p, dist));
    textureStore(out_norm, vec2<i32>(id.xy), vec4<f32>(n, roughness));
    textureStore(out_raster, vec2<i32>(id.xy), vec4<f32>(raster_rgb, 0.0));
}
"#;

/// The trace shader.
///
/// The traversal is an explicit-stack closest-hit walk; the shading follows
/// `shade::trace` stage by stage. Every stage is gated by an effect bit, so a
/// frame with shadows off does not spend a ray on them.
pub const RAY_SHADER: &str = r#"
const MAX_HISTORY_REPROJECTION_PIXELS: f32 = 64.0;

struct Params {
    inv_vp: mat4x4<f32>,
    vp: mat4x4<f32>,
    eye: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_colour: vec4<f32>,
    ambient: vec4<f32>,
    fog_colour: vec4<f32>,
    lens: vec4<f32>,
    extents: vec4<f32>,
    frame: vec4<f32>,
    tuning: vec4<f32>,
    effects: vec4<f32>,
    fog: vec4<f32>,
    counts: vec4<f32>,
    point_light_meta: vec4<f32>,
    point_lights_pos_rad: array<vec4<f32>, 128>,
    point_lights_col_int: array<vec4<f32>, 128>,
    point_light_bvh_meta: vec4<f32>,
    point_light_bvh_min: array<vec4<f32>, 63>,
    point_light_bvh_max: array<vec4<f32>, 63>,
    point_light_order: array<vec4<u32>, 32>,
    terrain_map_bounds: vec4<f32>,
    // Maps current-vp clip coordinates into the previous frame's clip space.
    restir_prev_clip_from_current: mat4x4<f32>,
    restir: vec4<f32>,
};

struct RestirReservoir {
    sample_pos_weight: vec4<f32>,
    radiance_m: vec4<f32>,
    receiver_pos_target: vec4<f32>,
    receiver_normal_flags: vec4<f32>,
};

// Separate integer sums and count use only atomicAdd/atomicLoad, which are
// supported by wgpu 0.19's HLSL translator. One vec4-sized cache cell.
struct RadianceCacheCell {
    r: atomic<u32>,
    g: atomic<u32>,
    b: atomic<u32>,
    count: atomic<u32>,
};

struct Tri {
    a: vec4<f32>,
    b: vec4<f32>,
    c: vec4<f32>,
    n: vec4<f32>,
};

struct Node {
    bounds_min: vec4<f32>,
    bounds_max: vec4<f32>,
};

struct Material {
    albedo: vec4<f32>,
    surface: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> tris: array<Tri>;
@group(0) @binding(2) var<storage, read> nodes: array<Node>;
@group(0) @binding(3) var<storage, read> order: array<u32>;
@group(0) @binding(4) var<storage, read> materials: array<Material>;
// rgb radiance written by whichever shading stage produced it.
@group(0) @binding(5) var out_colour: texture_storage_2d<rgba16float, write>;
// r: sky visibility (AO), g: depth in world units, b: hit distance for
// reflection, a: roughness class (0 diffuse, 1 mirror).
@group(0) @binding(6) var out_guide: texture_storage_2d<rgba16float, write>;
// rgb reflection radiance, a: reflection hit distance normalised.
@group(0) @binding(7) var out_reflection: texture_storage_2d<rgba16float, write>;
// xyz world normal, w roughness (packed for DLSS Ray Reconstruction).
@group(0) @binding(8) var out_normals: texture_storage_2d<rgba16float, write>;
// rgb diffuse albedo, a specular F0.
@group(0) @binding(9) var out_albedo: texture_storage_2d<rgba16float, write>;
// 1:1 raster-derived G-buffer (world position+dist, world normal+roughness, raster rgb).
@group(0) @binding(10) var src_gbuf_pos: texture_2d<f32>;
@group(0) @binding(11) var src_gbuf_norm: texture_2d<f32>;
@group(0) @binding(12) var src_gbuf_raster: texture_2d<f32>;
@group(0) @binding(13) var src_sky_env: texture_2d<f32>;
@group(0) @binding(14) var src_terrain_map: texture_2d<f32>;
@group(0) @binding(15) var<storage, read_write> radiance_cache: array<RadianceCacheCell>;
@group(0) @binding(16) var<storage, read_write> restir_reservoirs: array<RestirReservoir>;
// Full render-resolution raster colour: keep reflected trees/buildings crisp even
// when the tracing G-buffer is deliberately downsampled for performance.
@group(1) @binding(0) var src_screen_raster: texture_2d<f32>;

const PI: f32 = 3.14159265;

fn hash_u32(state: ptr<function, u32>) -> u32 {
    *state = *state * 747796405u + 2891336453u;
    var x = *state;
    x = x ^ (x >> 17u);
    x = x ^ (x << 5u);
    x = x ^ (x >> 13u);
    return x;
}

fn next_f32(state: ptr<function, u32>) -> f32 {
    // 24 bits of mantissa so the result is exactly representable in f32.
    return f32(hash_u32(state) >> 8u) / f32(1u << 24u);
}

fn orthonormal_basis(n: vec3<f32>) -> mat3x3<f32> {
    // Duff et al., same branch as the CPU reference.
    let sign = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    let t = vec3<f32>(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x);
    let u = vec3<f32>(b, sign + n.y * n.y * a, -n.y);
    return mat3x3<f32>(t, u, n);
}

fn cosine_hemisphere(state: ptr<function, u32>, n: vec3<f32>) -> vec3<f32> {
    let u1 = next_f32(state);
    let r = sqrt(u1);
    let phi = next_f32(state) * 2.0 * PI;
    let x = r * cos(phi);
    let y = r * sin(phi);
    let z = sqrt(max(1.0 - u1, 0.0));
    return orthonormal_basis(n) * vec3<f32>(x, y, z);
}

fn cone_direction(state: ptr<function, u32>, axis: vec3<f32>, radius: f32) -> vec3<f32> {
    let r = sqrt(next_f32(state));
    let phi = next_f32(state) * 2.0 * PI;
    let spread = r * tan(radius);
    return normalize(axis + orthonormal_basis(axis) * vec3<f32>(cos(phi) * spread, sin(phi) * spread, 0.0));
}

fn safe_inv_dir(dir: vec3<f32>) -> vec3<f32> {
    let eps = vec3<f32>(1e-12);
    let clamped = select(dir, select(vec3<f32>(-1e-12), eps, dir >= vec3<f32>(0.0)), abs(dir) < eps);
    return vec3<f32>(1.0) / clamped;
}

fn box_hit(minimum: vec3<f32>, maximum: vec3<f32>, origin: vec3<f32>, inv_dir: vec3<f32>, t_min: f32, t_max: f32) -> f32 {
    let t0s = (minimum - origin) * inv_dir;
    let t1s = (maximum - origin) * inv_dir;
    let tsmaller = min(t0s, t1s);
    let tbigger = max(t0s, t1s);
    let t0 = max(t_min, max(tsmaller.x, max(tsmaller.y, tsmaller.z)));
    let t1 = min(t_max, min(tbigger.x, min(tbigger.y, tbigger.z)));
    return select(-1.0, t0, t0 <= t1);
}

fn triangle_hit(tri: Tri, origin: vec3<f32>, dir: vec3<f32>, t_min: f32, t_max: f32) -> vec3<f32> {
    // xyz = (distance, barycentric u, barycentric v); no-hit is (-1, 0, 0).
    let a = tri.a.xyz;
    let b = tri.b.xyz;
    let c = tri.c.xyz;
    let e1 = b - a;
    let e2 = c - a;
    let p = cross(dir, e2);
    let det = dot(e1, p);
    if (abs(det) < 1e-12) {
        return vec3<f32>(-1.0, 0.0, 0.0);
    }
    let inv = 1.0 / det;
    let tv = origin - a;
    let u = dot(tv, p) * inv;
    if (u < -1e-6 || u > 1.000001) {
        return vec3<f32>(-1.0, 0.0, 0.0);
    }
    let q = cross(tv, e1);
    let v = dot(dir, q) * inv;
    if (v < -1e-6 || u + v > 1.000001) {
        return vec3<f32>(-1.0, 0.0, 0.0);
    }
    let t = dot(e2, q) * inv;
    if (t < t_min || t > t_max) {
        return vec3<f32>(-1.0, 0.0, 0.0);
    }
    return vec3<f32>(t, u, v);
}

struct Hit {
    t: f32,
    index: u32,
    normal: vec3<f32>,
};

fn closest_hit_impl(
    origin: vec3<f32>,
    dir: vec3<f32>,
    t_min: f32,
    t_max: f32,
    reject_before: f32,
) -> Hit {
    var hit: Hit;
    hit.t = t_max;
    hit.index = 0xffffffffu;
    hit.normal = vec3<f32>(0.0);
    if (params.counts.y < 1.0) {
        return hit;
    }
    let inv_dir = safe_inv_dir(dir);
    if (box_hit(nodes[0].bounds_min.xyz, nodes[0].bounds_max.xyz, origin, inv_dir, t_min, hit.t) < 0.0) {
        return hit;
    }
    // MAX_DEPTH is 40: near-first DFS needs at most one deferred sibling per
    // level, plus the active child. 42 slots preserve a safety margin while
    // cutting per-invocation private stack storage by one third.
    var stack: array<u32, 42>;
    var sp = 1u;
    stack[0] = 0u;
    loop {
        if (sp == 0u) {
            break;
        }
        sp = sp - 1u;
        let node_index = stack[sp];
        let node = nodes[node_index];
        if (node.bounds_min.w >= 0.0) {
            let count = u32(node.bounds_min.w);
            let first = u32(node.bounds_max.w);
            for (var i = 0u; i < count; i = i + 1u) {
                let tri_index = order[first + i];
                let result = triangle_hit(tris[tri_index], origin, dir, t_min, hit.t);
                if (result.x >= 0.0 && accept_opacity(tri_index, vec2<f32>(result.y, result.z), 0u)) {
                    // ReSTIR only needs to reject a hit clearly in front of
                    // its stored sample. Return immediately instead of
                    // continuing the nearest-hit traversal through the tree.
                    if (result.x < reject_before) {
                        hit.index = 0xffffffffu;
                        return hit;
                    }
                    hit.t = result.x;
                    hit.index = tri_index;
                }
            }
        } else {
            let left = node_index + 1u;
            let right = u32(node.bounds_max.w);
            let lh = box_hit(nodes[left].bounds_min.xyz, nodes[left].bounds_max.xyz, origin, inv_dir, t_min, hit.t);
            let rh = box_hit(nodes[right].bounds_min.xyz, nodes[right].bounds_max.xyz, origin, inv_dir, t_min, hit.t);
            if (lh >= 0.0 && rh >= 0.0) {
                let near = select(right, left, lh <= rh);
                let far = select(left, right, lh <= rh);
                stack[sp] = far; sp = sp + 1u;
                stack[sp] = near; sp = sp + 1u;
            } else if (lh >= 0.0) {
                stack[sp] = left; sp = sp + 1u;
            } else if (rh >= 0.0) {
                stack[sp] = right; sp = sp + 1u;
            }
        }
    }
    if (hit.index != 0xffffffffu) {
        let geo = normalize(tris[hit.index].n.xyz);
        hit.normal = select(-geo, geo, dot(geo, dir) <= 0.0);
    }
    return hit;
}

// General closest-hit query; no early-rejection threshold.
fn closest_hit(origin: vec3<f32>, dir: vec3<f32>, t_min: f32, t_max: f32) -> Hit {
    return closest_hit_impl(origin, dir, t_min, t_max, -1.0);
}

fn ign(px: vec2<u32>, frame: u32) -> f32 {
    let p = vec2<f32>(px) + vec2<f32>(f32(frame & 63u), f32((frame * 7u) & 63u)) * 5.588238;
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn unpack_alpha_mask25(f: f32) -> u32 {
    let r = bitcast<u32>(f);
    return (r & 0x00ffffffu) | ((r >> 7u) & 0x01000000u);
}

fn accept_opacity(tri_index: u32, bary: vec2<f32>, seed: u32) -> bool {
    let raw_lo = bitcast<u32>(tris[tri_index].c.w);
    let raw_hi = bitcast<u32>(tris[tri_index].n.w);
    if ((raw_lo | raw_hi) != 0u) {
        let lo25 = unpack_alpha_mask25(tris[tri_index].c.w);
        let hi24 = unpack_alpha_mask25(tris[tri_index].n.w);
        let s = clamp(bary.x, 0.0, 1.0);
        let t = clamp(bary.y / max(1.0 - s, 1e-4), 0.0, 1.0);
        let ix = min(u32(s * 7.0), 6u);
        let iy = min(u32(t * 7.0), 6u);
        let bit = iy * 7u + ix;
        let hit_bit = select((hi24 >> (bit - 25u)) & 1u, (lo25 >> bit) & 1u, bit < 25u);
        return hit_bit != 0u;
    }
    let mat_count = max(u32(params.counts.z), 1u);
    let mat_idx = min(u32(round(tris[tri_index].b.w)), mat_count - 1u);
    let opacity = materials[mat_idx].surface.w;
    if (opacity >= 0.99) {
        return true;
    }
    var h = tri_index * 747796405u ^ u32(bary.x * 4096.0) * 2891336453u ^ seed;
    h = h ^ (h >> 16u);
    return f32(h & 0xffffu) / 65536.0 < opacity;
}

fn occluded(origin: vec3<f32>, dir: vec3<f32>, t_min: f32, t_max: f32, seed: u32) -> bool {
    if (params.counts.y < 1.0) {
        return false;
    }
    let inv_dir = safe_inv_dir(dir);
    if (box_hit(nodes[0].bounds_min.xyz, nodes[0].bounds_max.xyz, origin, inv_dir, t_min, t_max) < 0.0) {
        return false;
    }
    // MAX_DEPTH is 40: near-first DFS needs at most one deferred sibling per
    // level, plus the active child. 42 slots preserve a safety margin while
    // cutting per-invocation private stack storage by one third.
    var stack: array<u32, 42>;
    var sp = 1u;
    stack[0] = 0u;
    loop {
        if (sp == 0u) {
            break;
        }
        sp = sp - 1u;
        let node_index = stack[sp];
        let node = nodes[node_index];
        if (node.bounds_min.w >= 0.0) {
            let count = u32(node.bounds_min.w);
            let first = u32(node.bounds_max.w);
            for (var i = 0u; i < count; i = i + 1u) {
                let tid = order[first + i];
                let hit_res = triangle_hit(tris[tid], origin, dir, t_min, t_max);
                if (hit_res.x >= 0.0 && accept_opacity(tid, vec2<f32>(hit_res.y, hit_res.z), seed)) {
                    return true;
                }
            }
        } else {
            // Opt #14: Near-first child ordering in software BVH occluded() hits blockers ~30% sooner.
            let left = node_index + 1u;
            let right = u32(node.bounds_max.w);
            let lh = box_hit(nodes[left].bounds_min.xyz, nodes[left].bounds_max.xyz, origin, inv_dir, t_min, t_max);
            let rh = box_hit(nodes[right].bounds_min.xyz, nodes[right].bounds_max.xyz, origin, inv_dir, t_min, t_max);
            if (lh >= 0.0 && rh >= 0.0) {
                let near = select(right, left, lh <= rh);
                let far = select(left, right, lh <= rh);
                stack[sp] = far; sp = sp + 1u;
                stack[sp] = near; sp = sp + 1u;
            } else if (lh >= 0.0) {
                stack[sp] = left; sp = sp + 1u;
            } else if (rh >= 0.0) {
                stack[sp] = right; sp = sp + 1u;
            }
        }
    }
    return false;
}

fn is_walker_surface(point: vec3<f32>) -> bool {
    if (params.fog_colour.w <= 0.5) {
        return false;
    }
    let center = vec3<f32>(params.sun_dir.w, params.sun_colour.w, params.ambient.w);
    let radius = max(params.eye.w, 0.0);
    let delta = point - center;
    return dot(delta, delta) <= radius * radius;
}

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let v = max(c, vec3<f32>(0.0));
    return select(v / 12.92, pow((v + 0.055) / 1.055, vec3<f32>(2.4)), v > vec3<f32>(0.04045));
}
fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let v = max(c, vec3<f32>(0.0));
    return select(v * 12.92, 1.055 * pow(v, vec3<f32>(1.0 / 2.4)) - 0.055, v > vec3<f32>(0.0031308));
}
fn environment() -> vec3<f32> {
    if params.fog.y > params.fog.x {
        return max(srgb_to_linear(params.fog_colour.xyz), params.ambient.xyz * 0.85);
    }
    return params.ambient.xyz * 0.85;
}

fn material_of(index: u32) -> Material {
    let mat_count = max(u32(params.counts.z), 1u);
    let mat_idx = min(u32(round(tris[index].b.w)), mat_count - 1u);
    return materials[mat_idx];
}

fn occluded_point_light_dist(origin: vec3<f32>, dir: vec3<f32>, t_min: f32, t_max: f32, terrain_skip: f32, seed: u32) -> f32 {
    let h = closest_hit(origin, dir, t_min, t_max);
    if (h.index == 0xffffffffu) {
        return -1.0;
    }
    if (terrain_skip > 0.0 && h.t < terrain_skip) {
        let k = tris[h.index].a.w;
        if (k > 1.5 && k < 2.5) {
            let next_t = h.t + 0.85;
            if (next_t < t_max) {
                let h2 = closest_hit(origin, dir, next_t, t_max);
                return select(-1.0, h2.t, h2.index != 0xffffffffu);
            }
            return -1.0;
        }
    }
    return h.t;
}

fn occluded_point_light(origin: vec3<f32>, dir: vec3<f32>, t_min: f32, t_max: f32, terrain_skip: f32, seed: u32) -> bool {
    return occluded_point_light_dist(origin, dir, t_min, t_max, terrain_skip, seed) >= 0.0;
}

fn point_light_order_at(index: u32) -> u32 {
    let packed = params.point_light_order[index >> 2u];
    return packed[index & 3u];
}

fn point_light_node_contains(node_index: u32, point: vec3<f32>) -> bool {
    let minimum = params.point_light_bvh_min[node_index].xyz;
    let maximum = params.point_light_bvh_max[node_index].xyz;
    return all(point >= minimum) && all(point <= maximum);
}

// Archetype tags matching CPU `frame::PointLightKind::as_u32`:
// 0=Lantern, 1=Torch, 2=ArcanePortal, 3=RingBeam, 4=FlightAura, 5=Wisp, 6=GeneralEffect
fn classify_point_light(radius: f32, col: vec3<f32>, intensity: f32) -> u32 {
    let r = max(radius, 0.0);
    let c = max(col, vec3<f32>(0.0));
    let max_c = max(c.r, max(c.g, c.b));
    let min_c = min(c.r, min(c.g, c.b));
    let sat = select(0.0, (max_c - min_c) / max_c, max_c > 1e-4);
    let warm = (c.r > c.b * 1.28) && (c.r >= c.g * 0.92);
    let cool_arcane = (c.b > c.r * 1.12) || (c.g > c.r * 1.08 && c.b > c.r * 0.95);
    let magenta_arcane = (c.r > c.g * 1.25) && (c.b > c.g * 1.18);
    if (r >= 24.0) {
        return select(2u, 3u, warm && sat > 0.25);
    } else if (r >= 14.0) {
        if (cool_arcane || magenta_arcane) { return 2u; }
        if (warm) { return 3u; }
        return 6u;
    } else if (r >= 6.5 && (cool_arcane || magenta_arcane || sat > 0.42) && intensity >= 0.85) {
        return 4u;
    } else if (r < 6.5 && (cool_arcane || magenta_arcane)) {
        return 5u;
    } else if (warm && sat > 0.45 && intensity <= 3.6) {
        return 1u;
    } else if (warm && r < 14.0) {
        return 0u;
    }
    return 6u;
}

// Organic per-light temporal modulation: returns (tint.rgb, intensity_mult).
fn point_light_anim(pos: vec3<f32>, kind: u32, time_phase: f32) -> vec4<f32> {
    let seed = sin(pos.x * 12.9898 + pos.y * 78.233 + pos.z * 37.719) * 43758.5453;
    let h = abs(fract(seed));
    let t = time_phase + h * 19.73;
    if (kind == 1u) {
        // Gentle warm firelight breathing without harsh frame-to-frame strobe.
        let n = (sin(t * 2.6) + sin(t * 4.9 + 1.4) * 0.45) / 1.45;
        let mult = clamp(1.0 + n * 0.075, 0.90, 1.10);
        let wd = clamp((1.0 - mult) * 1.2, -0.12, 0.22);
        return vec4<f32>(1.0 + wd * 0.18, 1.0 - wd * 0.12, 1.0 - wd * 0.28, mult);
    } else if (kind == 0u) {
        let sway = sin(t * 1.4) * 0.025;
        return vec4<f32>(1.0, 1.0, 1.0, 1.0 + sway);
    } else if (kind == 2u || kind == 3u) {
        let pulse = sin(t * 1.25) * 0.065;
        return vec4<f32>(1.0 - pulse * 0.14, 1.0 + pulse * 0.05, 1.0 + pulse * 0.16, 1.0 + pulse);
    } else if (kind == 4u) {
        let shim = sin(t * 1.9) * 0.045;
        return vec4<f32>(1.0 + shim * 0.06, 1.0 + shim * 0.03, 1.0 - shim * 0.05, 1.0 + shim);
    } else if (kind == 5u) {
        return vec4<f32>(1.0, 1.0, 1.0, 1.0 + sin(t * 1.6) * 0.06);
    }
    return vec4<f32>(1.0, 1.0, 1.0, 1.0);
}

// Unified Karis/Frostbite smooth windowed inverse-square falloff with emitter-core radius clamping.
fn point_light_falloff(dist: f32, radius: f32) -> f32 {
    if (radius <= 1e-4 || dist >= radius) {
        return 0.0;
    }
    let ratio = clamp(dist / radius, 0.0, 1.0);
    let s = 1.0 - ratio;
    // Soft extended tail fades imperceptibly into darkness instead of stamping a hard circle edge.
    let win = s * s * (3.0 - 2.0 * s);
    let r_emit = clamp(radius * 0.095, 0.65, 3.4);
    let nd = dist / max(r_emit * 2.2, 1.0);
    let phys_tail = 1.0 / (1.0 + nd * nd * 1.45);
    return (win * win) * phys_tail * exp(-ratio * 1.15);
}

// IES-inspired vertical shaping eliminates flat circular ground bullseyes.
fn point_light_ies_shape(kind: u32, l_dir: vec3<f32>) -> f32 {
    // l_dir points from surface TO light; negative y means light is above surface.
    let elev = l_dir.y;
    if (kind == 0u || kind == 1u) {
        // Lanterns & torches: natural cage/flame spread — softer straight down, richer washing walls.
        return mix(0.68, 1.22, clamp(1.0 - abs(elev), 0.0, 1.0));
    } else if (kind == 2u || kind == 3u) {
        // Portals & ring beams: broad horizontal wash across ground and nearby arches.
        return mix(0.75, 1.28, smoothstep(0.0, 0.85, 1.0 - abs(elev)));
    } else if (kind == 4u) {
        // Flight gear / mount auras: feathered downward glow following wings gently.
        return mix(0.62, 1.12, clamp(elev * 0.5 + 0.5, 0.0, 1.0));
    }
    return 1.0;
}

// World-space smooth organic scatter modulation (zero screen-space swim!) so ground light
// breaks naturally across soil, stone, and grass rather than forming sterile rings.
fn world_scatter_breakup(world_pos: vec3<f32>) -> f32 {
    let p = world_pos.xz * 0.27;
    let w1 = sin(p.x * 1.1 + sin(p.y * 0.83) * 1.35);
    let w2 = cos(p.y * 1.47 - sin(p.x * 0.91) * 1.12);
    return clamp(1.0 + (w1 * w2) * 0.14, 0.82, 1.16);
}

// Real-world Oren-Nayar rough diffuse retro-reflection for stone, soil, brick, plaster & wood.
fn eval_oren_nayar(n: vec3<f32>, v_to_cam: vec3<f32>, l_dir: vec3<f32>, roughness: f32) -> f32 {
    let ndl = max(dot(n, l_dir), 0.0);
    let ndv = max(dot(n, v_to_cam), 0.0);
    let s2 = clamp(roughness, 0.0, 1.0);
    let sigma2 = s2 * s2;
    let a = 1.0 - 0.5 * (sigma2 / (sigma2 + 0.33));
    let b = 0.45 * (sigma2 / (sigma2 + 0.09));
    let v_perp = v_to_cam - n * ndv;
    let l_perp = l_dir - n * ndl;
    let cos_phi = clamp(dot(v_perp, l_perp) * inverseSqrt(max(dot(v_perp, v_perp) * dot(l_perp, l_perp), 1e-6)), 0.0, 1.0);
    let sin_alpha = sqrt(max(1.0 - min(ndl, ndv) * min(ndl, ndv), 0.0));
    let max_c = max(ndl, ndv);
    let tan_beta = sqrt(max(1.0 - max_c * max_c, 0.0)) / max(max_c, 0.14);
    return ndl * (a + b * cos_phi * sin_alpha * min(tan_beta, 1.85));
}

// Subtle Beer-Lambert Rayleigh/Mie air extinction: blue scatters out slightly faster over distance.
fn air_extinction_rgb(dist: f32) -> vec3<f32> {
    let d = max(dist, 0.0);
    return exp(-d * vec3<f32>(0.0020, 0.0028, 0.0042));
}

// Dual-temperature core-to-rim colour shift for realistic firelight & paper lanterns.
fn thermal_core_to_rim(kind: u32, dist: f32, radius: f32) -> vec3<f32> {
    if (kind == 0u || kind == 1u) {
        let r = clamp(dist / max(radius, 1.0), 0.0, 1.0);
        // Hot golden-white core -> deep warm amber outer edge.
        return mix(vec3<f32>(1.08, 1.04, 0.94), vec3<f32>(1.06, 0.80, 0.56), smoothstep(0.05, 0.85, r));
    }
    return vec3<f32>(1.0);
}

// Karis sphere-area-light modified GGX specular microfacet lobe.
// Subtle animated ripple-normal perturbation so direct point lights shimmer across water.
fn water_ripple_normal(pos: vec3<f32>, base_n: vec3<f32>, time_phase: f32) -> vec3<f32> {
    let w1 = sin(pos.x * 0.62 + pos.z * 0.37 + time_phase * 2.1);
    let w2 = cos(pos.x * 0.41 - pos.z * 0.78 + time_phase * 1.7);
    let w3 = sin((pos.x + pos.z) * 1.15 - time_phase * 2.8);
    let dx = (w1 * 0.045 + w3 * 0.025);
    let dz = (w2 * 0.045 - w3 * 0.025);
    return normalize(base_n + vec3<f32>(dx, 0.0, dz));
}

fn eval_point_light_ggx(
    normal: vec3<f32>,
    v_to_cam: vec3<f32>,
    l_dir: vec3<f32>,
    roughness: f32,
    emit_rad: f32,
    dist: f32,
) -> f32 {
    let ndl = max(dot(normal, l_dir), 0.0);
    let ndv = max(dot(normal, v_to_cam), 1e-4);
    if (ndl <= 0.0) {
        return 0.0;
    }
    let h = normalize(v_to_cam + l_dir);
    let ndh = max(dot(normal, h), 0.0);
    let vdh = max(dot(v_to_cam, h), 0.0);
    let r = clamp(roughness, 0.08, 1.0);
    let a = r * r;
    // Sphere-area-light representative roughness broadening (energy-conserving norm).
    let a_prime = clamp(a + emit_rad / max(2.0 * dist, 1.0), a, 1.0);
    let a2 = a_prime * a_prime;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / max(PI * denom * denom, 1e-5);
    let energy_norm = (a * a) / max(a2, 1e-5);
    let fresnel = 0.04 + 0.96 * pow(clamp(1.0 - vdh, 0.0, 1.0), 5.0);
    let k = (r + 1.0) * (r + 1.0) * 0.125;
    let g_v = ndv / max(ndv * (1.0 - k) + k, 1e-4);
    let g_l = ndl / max(ndl * (1.0 - k) + k, 1e-4);
    return min(d_ggx * energy_norm * fresnel * g_v * g_l * ndl, 2.5);
}

// Phase 4: Reproject a world-space hit point into the current frame's 1:1
// raster G-buffer to fetch real textured raster colour when on-screen.
// Returns `vec4(rgb, 1.0)` on a valid on-screen match, or `vec4(0.0)` off-screen
// (off-screen hits fall back to harvested per-material baked albedo).
fn sample_screen_radiance(world_pos: vec3<f32>, ray_t: f32) -> vec4<f32> {
    let clip = params.vp * vec4<f32>(world_pos, 1.0);
    if (clip.w <= 1e-4) {
        return vec4<f32>(0.0);
    }
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.01 || uv.x > 0.99 || uv.y < 0.01 || uv.y > 0.99) {
        return vec4<f32>(0.0);
    }
    let gdim = vec2<i32>(i32(params.extents.x), i32(params.extents.y));
    let hp = clamp(vec2<i32>(uv * params.extents.xy), vec2<i32>(0), gdim - vec2<i32>(1));
    let gpos = textureLoad(src_gbuf_pos, hp, 0);
    let separation = gpos.xyz - world_pos;
    let tolerance = max(2.5, ray_t * 0.08);
    if (gpos.w > 0.0 && dot(separation, separation) < tolerance * tolerance) {
        let screen_dim = vec2<i32>(textureDimensions(src_screen_raster));
        let screen_px = clamp(
            vec2<i32>(uv * vec2<f32>(screen_dim)),
            vec2<i32>(0),
            screen_dim - vec2<i32>(1),
        );
        return vec4<f32>(textureLoad(src_screen_raster, screen_px, 0).rgb, 1.0);
    }
    return vec4<f32>(0.0);
}

// Phase 3: Sample the real rendered SkyGpu + CloudGpu 3x2 cubemap atlas.
fn sample_sky_env(dir: vec3<f32>) -> vec3<f32> {
    let d = normalize(dir);
    let ad = abs(d);
    var face = 0u;
    var uc = 0.0;
    var vc = 0.0;
    var ma = 1.0;
    if (ad.x >= ad.y && ad.x >= ad.z) {
        ma = ad.x;
        if (d.x >= 0.0) { face = 0u; uc = -d.z; vc = -d.y; }
        else            { face = 1u; uc =  d.z; vc = -d.y; }
    } else if (ad.y >= ad.x && ad.y >= ad.z) {
        ma = ad.y;
        if (d.y >= 0.0) { face = 2u; uc =  d.x; vc =  d.z; }
        else            { face = 3u; uc =  d.x; vc = -d.z; }
    } else {
        ma = ad.z;
        if (d.z >= 0.0) { face = 4u; uc =  d.x; vc = -d.y; }
        else            { face = 5u; uc = -d.x; vc = -d.y; }
    }
    let fuv = clamp(0.5 * (vec2<f32>(uc, vc) / max(ma, 1e-5) + vec2<f32>(1.0)), vec2<f32>(0.002), vec2<f32>(0.998));
    let dim = vec2<f32>(textureDimensions(src_sky_env));
    let fw = dim.x / 3.0;
    let fh = dim.y / 2.0;
    let col = face % 3u;
    let row = face / 3u;
    let fx = f32(col) * fw + fuv.x * (fw - 1.0);
    let fy = f32(row) * fh + fuv.y * (fh - 1.0);
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let x1 = min(x0 + 1, i32((col + 1u) * u32(fw)) - 1);
    let y1 = min(y0 + 1, i32((row + 1u) * u32(fh)) - 1);
    let frac_xy = vec2<f32>(fx - f32(x0), fy - f32(y0));
    let c00 = textureLoad(src_sky_env, vec2<i32>(x0, y0), 0).rgb;
    let c10 = textureLoad(src_sky_env, vec2<i32>(x1, y0), 0).rgb;
    let c01 = textureLoad(src_sky_env, vec2<i32>(x0, y1), 0).rgb;
    let c11 = textureLoad(src_sky_env, vec2<i32>(x1, y1), 0).rgb;
    return max(mix(mix(c00, c10, frac_xy.x), mix(c01, c11, frac_xy.x), frac_xy.y), vec3<f32>(0.0));
}

// Phase 3: Reflection miss ALWAYS samples the real rendered SkyGpu + CloudGpu
// environment target (analytic gradient removed from the miss path).
fn sample_sky_reflection(dir: vec3<f32>) -> vec3<f32> {
    return sample_sky_env(dir);
}

fn sample_terrain_albedo(world_pos: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    if (params.terrain_map_bounds.w <= 0.5) {
        return fallback;
    }
    let u = (world_pos.x - params.terrain_map_bounds.x) * params.terrain_map_bounds.z;
    let v = (params.terrain_map_bounds.y - world_pos.z) * params.terrain_map_bounds.z;
    if (u < 0.005 || u > 0.995 || v < 0.005 || v > 0.995) {
        return fallback;
    }
    let dim = textureDimensions(src_terrain_map);
    let fx = u * f32(dim.x - 1u);
    let fy = v * f32(dim.y - 1u);
    let x0 = i32(floor(fx));
    let y0 = i32(floor(fy));
    let x1 = min(x0 + 1, i32(dim.x) - 1);
    let y1 = min(y0 + 1, i32(dim.y) - 1);
    let fr = vec2<f32>(fx - f32(x0), fy - f32(y0));
    let c00 = textureLoad(src_terrain_map, vec2<i32>(x0, y0), 0).rgb;
    let c10 = textureLoad(src_terrain_map, vec2<i32>(x1, y0), 0).rgb;
    let c01 = textureLoad(src_terrain_map, vec2<i32>(x0, y1), 0).rgb;
    let c11 = textureLoad(src_terrain_map, vec2<i32>(x1, y1), 0).rgb;
    let col = mix(mix(c00, c10, fr.x), mix(c01, c11, fr.x), fr.y);
    if (dot(col, vec3<f32>(1.0)) < 1e-4) {
        return fallback;
    }
    return clamp(col, vec3<f32>(0.03), vec3<f32>(0.95));
}

fn ggx_sample(normal: vec3<f32>, roughness: f32, u1: f32, u2: f32) -> vec3<f32> {
    if (roughness < 0.06) {
        return normal;
    }
    let a = roughness * roughness;
    let a2 = a * a;
    let phi = 2.0 * PI * u1;
    let cos_theta = sqrt(max((1.0 - u2) / (1.0 + (a2 - 1.0) * u2), 0.0));
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    let local_h = vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
    return normalize(orthonormal_basis(normal) * local_h);
}

const RC_MASK: u32 = 65535u;

// Stable spatial hash shared with the DXR shader: world voxel, dominant
// normal direction, and near/far cache scale all contribute to the key.
fn rc_slot(world_pos: vec3<f32>, normal: vec3<f32>, cam_dist: f32) -> u32 {
    let cell_size = select(12.0, 4.0, cam_dist < 64.0);
    let cell = vec3<i32>(floor(world_pos / cell_size));
    let an = abs(normal);
    var ndir = 0u;
    if (an.x >= an.y && an.x >= an.z) {
        ndir = select(1u, 0u, normal.x >= 0.0);
    } else if (an.y >= an.x && an.y >= an.z) {
        ndir = select(3u, 2u, normal.y >= 0.0);
    } else {
        ndir = select(5u, 4u, normal.z >= 0.0);
    }
    let scale_bit = select(1u, 0u, cam_dist < 64.0);
    var h = bitcast<u32>(cell.x) * 73856093u
        ^ bitcast<u32>(cell.y) * 19349663u
        ^ bitcast<u32>(cell.z) * 83492791u
        ^ (ndir * 2654435761u)
        ^ (scale_bit * 374761393u);
    h = h ^ (h >> 16u);
    h = h * 0x85ebca6bu;
    h = h ^ (h >> 13u);
    return h & RC_MASK;
}

fn rc_query(world_pos: vec3<f32>, normal: vec3<f32>, cam_dist: f32) -> vec4<f32> {
    // Disabled: this 16-bit spatial hash stores no key/tag, so unrelated
    // world cells can alias and feed one another's radiance into GI.
    return vec4<f32>(0.0);
}

fn rc_update(world_pos: vec3<f32>, normal: vec3<f32>, cam_dist: f32, rad: vec3<f32>) {
    // Disabled until cache slots can validate the full world-cell key.
}

fn detail_offscreen_albedo(hit_pos: vec3<f32>, hit_normal: vec3<f32>, base_albedo: vec3<f32>, opacity: f32) -> vec3<f32> {
    let an = abs(hit_normal);
    if (opacity < 0.96) {
        let fc = vec3<i32>(floor(hit_pos * 1.4));
        var h = bitcast<u32>(fc.x) * 374761393u ^ bitcast<u32>(fc.y) * 668265263u ^ bitcast<u32>(fc.z) * 2147483647u;
        h = h ^ (h >> 15u);
        let v = 0.85 + 0.30 * (f32(h & 0xffu) / 255.0);
        return clamp(base_albedo * v, vec3<f32>(0.02), vec3<f32>(0.95));
    }
    if (an.y < 0.55) {
        let horiz = select(hit_pos.x, hit_pos.z, an.x > an.z);
        let row = floor(hit_pos.y * 1.25);
        let col = floor(horiz * 0.75 + fract(row * 0.5) * 0.5);
        let local_uv = vec2<f32>(fract(horiz * 0.75 + fract(row * 0.5) * 0.5), fract(hit_pos.y * 1.25));
        let mortar = select(1.0, 0.82, local_uv.x < 0.06 || local_uv.y < 0.08);
        var bh = bitcast<u32>(i32(col)) * 73856093u ^ bitcast<u32>(i32(row)) * 19349663u;
        bh = bh ^ (bh >> 13u);
        let tone = 0.88 + 0.24 * (f32(bh & 0xffu) / 255.0);
        return clamp(base_albedo * (mortar * tone), vec3<f32>(0.02), vec3<f32>(0.95));
    }
    if (an.y < 0.94) {
        let ridge = 0.90 + 0.14 * sin(hit_pos.x * 4.2 + hit_pos.z * 4.2);
        return clamp(base_albedo * ridge, vec3<f32>(0.02), vec3<f32>(0.95));
    }
    let sc = vec2<i32>(floor(hit_pos.xz * 0.5));
    var sh = bitcast<u32>(sc.x) * 73856093u ^ bitcast<u32>(sc.y) * 83492791u;
    sh = sh ^ (sh >> 14u);
    let slab = 0.91 + 0.18 * (f32(sh & 0xffu) / 255.0);
    return clamp(base_albedo * slab, vec3<f32>(0.02), vec3<f32>(0.95));
}

fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.05);
    return (1.0 - g2) / (4.0 * PI * denom * sqrt(denom));
}

// Shape-aware analytical ray-emitter intersection for reflected lanterns, portals, ring beams, and wing auras.
fn trace_effect_light_reflections(origin: vec3<f32>, dir: vec3<f32>, max_t: f32, pl_count: u32, roughness: f32, is_water: bool) -> vec3<f32> {
    var glow_sum = vec3<f32>(0.0);
    let time_phase = params.point_light_bvh_meta.y;
    let inv_dir = safe_inv_dir(dir);
    let rough_spread = mix(1.0, 2.35, clamp(roughness, 0.0, 1.0));
    let rough_energy = mix(1.0, 0.42, clamp(roughness, 0.0, 1.0));
    var stack: array<u32, 8>;
    var stack_len = 0u;
    if (pl_count > 0u && params.point_light_bvh_meta.x > 0.5) {
        stack[stack_len] = 0u;
        stack_len = stack_len + 1u;
    }
    loop {
        if (stack_len == 0u) {
            break;
        }
        stack_len = stack_len - 1u;
        let node_index = stack[stack_len];
        let node_min = params.point_light_bvh_min[node_index];
        let node_max = params.point_light_bvh_max[node_index];
        if (box_hit(node_min.xyz, node_max.xyz, origin, inv_dir, 0.8, max_t) < 0.0) {
            continue;
        }
        if (node_min.w >= 0.0) {
            let leaf_count = u32(node_min.w);
            let leaf_first = u32(node_max.w);
            for (var offset = 0u; offset < leaf_count; offset = offset + 1u) {
                let li = point_light_order_at(leaf_first + offset);
                let pr = params.point_lights_pos_rad[li];
                if (pr.w <= 0.1) {
                    continue;
                }
                let d_eye = pr.xyz - params.eye.xyz;
                if (dot(d_eye, d_eye) < 12.25) {
                    continue;
                }
                let ci = params.point_lights_col_int[li];
                if (ci.w < 0.05) {
                    continue;
                }
                let kind = classify_point_light(pr.w, ci.rgb, ci.w);
                let to_l = pr.xyz - origin;
                let t_proj = dot(to_l, dir);
                if (t_proj <= 0.8 || t_proj >= max_t) {
                    continue;
                }
                let closest = origin + dir * t_proj;
                var delta = closest - pr.xyz;
                // Shape-space anisotropic stretching: vertical capsules for RingBeam/Portal,
                // wide horizontal halo disc for FlightAura/mounts, compact orb for Torch/Lantern.
                if (kind == 2u || kind == 3u) {
                    let h_stretch = select(2.6, 3.8, kind == 3u);
                    delta.y = delta.y / h_stretch;
                } else if (kind == 4u) {
                    delta.x = delta.x * 0.62;
                    delta.z = delta.z * 0.62;
                    delta.y = delta.y * 1.45;
                }
                // Round 3 #10: Anisotropic vertical ripple shimmer streaks on water lakes & rivers.
                if (is_water) {
                    delta.y = delta.y * 0.52;
                }
                let d2 = dot(delta, delta);
                let base_core = select(clamp(pr.w * 0.09, 0.42, 2.2), clamp(pr.w * 0.13, 0.65, 3.6), kind == 2u || kind == 3u);
                let r_core = base_core * rough_spread;
                let r2_out = r_core * r_core * 6.0;
                if (d2 < r2_out) {
                    let anim = point_light_anim(pr.xyz, kind, time_phase);
                    let u = clamp(d2 / max(r2_out, 0.1), 0.0, 1.0);
                    let win = 1.0 - u;
                    let orb = (win * win * win) * exp(-u * 3.2) / (1.0 + t_proj * 0.012);
                    glow_sum = glow_sum + (ci.rgb * anim.rgb) * (ci.w * anim.a * orb * rough_energy * 0.34);
                }
            }
        } else {
            let left = node_index + 1u;
            let right = u32(node_max.w);
            stack[stack_len] = right;
            stack_len = stack_len + 1u;
            stack[stack_len] = left;
            stack_len = stack_len + 1u;
        }
    }
    return min(glow_sum, vec3<f32>(2.4));
}

// Analytical single-scattering volumetric halo integral for lanterns, portals, and wing auras.
fn eval_point_light_halos(eye: vec3<f32>, view_dir: vec3<f32>, surface_dist: f32, fog_t: f32, pl_count: u32) -> vec3<f32> {
    if (pl_count == 0u || surface_dist <= 1.2 || params.point_light_bvh_meta.x <= 0.5) {
        return vec3<f32>(0.0);
    }
    let max_t = min(surface_dist, 160.0);
    let time_phase = params.point_light_bvh_meta.y;
    let inv_dir = safe_inv_dir(view_dir);
    let tod_scale = max(params.point_light_bvh_meta.z, 0.25);
    let media_density = mix(0.010, 0.032, clamp(fog_t * 1.4, 0.0, 1.0)) * tod_scale;
    var halo = vec3<f32>(0.0);
    var stack: array<u32, 10>;
    var stack_len = 1u;
    stack[0] = 0u;
    loop {
        if (stack_len == 0u) {
            break;
        }
        stack_len = stack_len - 1u;
        let node_index = stack[stack_len];
        let node_min = params.point_light_bvh_min[node_index];
        let node_max = params.point_light_bvh_max[node_index];
        if (box_hit(node_min.xyz, node_max.xyz, eye, inv_dir, 0.4, max_t) < 0.0) {
            continue;
        }
        if (node_min.w >= 0.0) {
            let leaf_count = u32(node_min.w);
            let leaf_first = u32(node_max.w);
            for (var offset = 0u; offset < leaf_count; offset = offset + 1u) {
                let li = point_light_order_at(leaf_first + offset);
                let pr = params.point_lights_pos_rad[li];
                if (pr.w < 2.0) {
                    continue;
                }
                let to_l = pr.xyz - eye;
                let t_proj = clamp(dot(to_l, view_dir), 0.0, max_t);
                if (t_proj <= 1.2) {
                    continue;
                }
                let closest = eye + view_dir * t_proj;
                let d2 = dot(closest - pr.xyz, closest - pr.xyz);
                let halo_r = pr.w * 0.55;
                if (d2 >= halo_r * halo_r) {
                    continue;
                }
                let ci = params.point_lights_col_int[li];
                if (ci.w < 0.12) {
                    continue;
                }
                let kind = classify_point_light(pr.w, ci.rgb, ci.w);
                let anim = point_light_anim(pr.xyz, kind, time_phase);
                let d = sqrt(max(d2, 0.25));
                let soften = max(pr.w * 0.09, 0.8);
                // Closed-form airlight integral approximated along ray segment [0, max_t].
                let a_start = atan2(-t_proj, d + soften);
                let a_end = atan2(max_t - t_proj, d + soften);
                let integral = max(a_end - a_start, 0.0) / (d + soften);
                let win = 1.0 - clamp(d / halo_r, 0.0, 1.0);
                // Round 3 #3: Henyey-Greenstein forward-scatter phase asymmetry (g = 0.55) for realistic mist bloom.
                let cos_theta = clamp(dot(normalize(to_l), view_dir), -1.0, 1.0);
                let hg = clamp(henyey_greenstein(cos_theta, 0.55) * 4.0 * PI, 0.25, 2.8);
                let kind_boost = select(1.0, 1.35, kind == 2u || kind == 3u || kind == 4u);
                let dist_fade = 1.0 / (1.0 + t_proj * 0.028);
                halo = halo + (ci.rgb * anim.rgb) * (ci.w * anim.a * integral * win * win * media_density * hg * kind_boost * dist_fade);
            }
        } else {
            let left = node_index + 1u;
            let right = u32(node_max.w);
            stack[stack_len] = right;
            stack_len = stack_len + 1u;
            stack[stack_len] = left;
            stack_len = stack_len + 1u;
        }
    }
    return min(halo, vec3<f32>(0.65));
}

// Enhancement #4: High-Precision Micro-Contact Shadows (4-step depth-anchored screen-space ray).
fn trace_contact_shadow(world_pos: vec3<f32>, sun_dir: vec3<f32>, cam_dist: f32, jitter: f32) -> f32 {
    if (cam_dist > 42.0) {
        return 1.0;
    }
    let max_reach = mix(1.35, 0.55, clamp(cam_dist / 42.0, 0.0, 1.0));
    var occ = 0.0;
    let gdim = vec2<i32>(i32(params.extents.x), i32(params.extents.y));
    for (var ci = 0u; ci < 4u; ci = ci + 1u) {
        let t_c = ((f32(ci) + 0.35 + 0.55 * jitter) / 4.0) * max_reach;
        let p_c = world_pos + sun_dir * t_c;
        let clip = params.vp * vec4<f32>(p_c, 1.0);
        if (clip.w <= 1e-4) {
            continue;
        }
        let ndc = clip.xy / clip.w;
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (uv.x < 0.005 || uv.x > 0.995 || uv.y < 0.005 || uv.y > 0.995) {
            continue;
        }
        let hp = clamp(vec2<i32>(uv * params.extents.xy), vec2<i32>(0), gdim - vec2<i32>(1));
        let gpos = textureLoad(src_gbuf_pos, hp, 0);
        if (gpos.w <= 0.0) {
            continue;
        }
        let ray_cam_d = length(p_c - params.eye.xyz);
        let dz = ray_cam_d - gpos.w;
        if (dz > 0.045 && dz < 0.58) {
            occ = max(occ, 1.0 - smoothstep(0.32, 0.58, dz));
        }
    }
    let dist_fade = 1.0 - smoothstep(26.0, 42.0, cam_dist);
    return 1.0 - occ * 0.72 * dist_fade;
}

fn kind_colour(kind: f32) -> vec3<f32> {
    if (kind < 0.5) { return vec3<f32>(0.04, 0.04, 0.04); }
    if (kind < 1.5) { return vec3<f32>(0.0, 0.85, 1.0); }   // cyan: water quad
    if (kind < 2.5) { return vec3<f32>(1.0, 0.55, 0.0); }   // orange: LOD terrain
    if (kind < 3.5) { return vec3<f32>(0.15, 0.90, 0.25); } // green: real mesh
    return vec3<f32>(0.95, 0.15, 0.85);                     // magenta: instance proxy
}

fn adaptive_ray_samples(pixel: vec2<i32>, dist: f32, normal: vec3<f32>, roughness: f32, is_water: bool, base: u32) -> u32 {
    let maximum = clamp(u32(params.restir.y), base, 8u);
    if (maximum <= base || is_water) { return base; }
    let dimensions = vec2<i32>(textureDimensions(src_gbuf_pos));
    let centre_luma = luminance(textureLoad(src_gbuf_raster, pixel, 0).rgb);
    var normal_edge = 0.0;
    var depth_edge = 0.0;
    var colour_edge = 0.0;
    for (var i = 0u; i < 4u; i = i + 1u) {
        var offset = vec2<i32>(1, 0);
        if (i == 1u) { offset = vec2<i32>(-1, 0); }
        if (i == 2u) { offset = vec2<i32>(0, 1); }
        if (i == 3u) { offset = vec2<i32>(0, -1); }
        let q = clamp(pixel + offset, vec2<i32>(0), dimensions - vec2<i32>(1));
        let neighbour_pos = textureLoad(src_gbuf_pos, q, 0);
        if (neighbour_pos.w <= 0.0) {
            depth_edge = max(depth_edge, 1.0);
            continue;
        }
        let neighbour_raw_n = textureLoad(src_gbuf_norm, q, 0).xyz;
        let neighbour_n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(neighbour_raw_n), length(neighbour_raw_n) > 1e-4);
        normal_edge = max(normal_edge, 1.0 - clamp(dot(normal, neighbour_n), -1.0, 1.0));
        depth_edge = max(depth_edge, abs(neighbour_pos.w - dist) / max(dist, 1.0));
        let neighbour_luma = luminance(textureLoad(src_gbuf_raster, q, 0).rgb);
        colour_edge = max(colour_edge, abs(neighbour_luma - centre_luma));
    }
    // Avoid spiking thin geometry (grass/leaves/railings) straight to max samples,
    // which magnifies reservoir firefly variance against smoother neighbours.
    var complexity = max(normal_edge * 1.4, max(depth_edge * 2.5, colour_edge * 1.6));
    complexity = min(complexity, 0.72);
    complexity = max(complexity, (1.0 - smoothstep(0.0, 320.0, dist)) * 0.20);
    complexity = max(complexity, clamp((0.36 - roughness) / 0.36, 0.0, 1.0) * 0.20);
    let gi_enabled = (u32(round(params.effects.y)) & 16u) != 0u
        && params.frame.z >= 1.0
        && params.tuning.w > 0.0;
    if (gi_enabled) {
        complexity = max(complexity, (1.0 - smoothstep(40.0, 220.0, dist)) * 0.50);
    }
    let extra = u32(ceil(clamp(complexity, 0.0, 1.0) * f32(maximum - base)));
    return clamp(base + extra, base, maximum);
}

fn restir_empty() -> RestirReservoir {
    return RestirReservoir(
        vec4<f32>(0.0), vec4<f32>(0.0),
        vec4<f32>(0.0), vec4<f32>(0.0)
    );
}

fn restir_clear(index: u32) {
    if (params.restir.x > 0.5) {
        restir_reservoirs[index] = restir_empty();
    }
}

fn restir_update(
    reservoir: ptr<function, RestirReservoir>,
    sample_pos: vec3<f32>,
    radiance: vec3<f32>,
    target_over_pdf: f32,
    weight: f32,
    represented: f32,
    is_sky: bool,
    receiver_pos: vec3<f32>,
    receiver_normal: vec3<f32>,
    state: ptr<function, u32>
) {
    if (weight <= 0.0 || represented <= 0.0) { return; }
    var value = *reservoir;
    let sum = value.sample_pos_weight.w + weight;
    if (next_f32(state) * sum < weight) {
        value.sample_pos_weight = vec4<f32>(sample_pos, 0.0);
        value.radiance_m = vec4<f32>(radiance, value.radiance_m.w);
        // Reuse needs the old importance weight (target / proposal PDF), not
        // the un-divided target. The proposal is cosine-weighted, so storing
        // target alone would reweight history by the cosine twice.
        value.receiver_pos_target = vec4<f32>(receiver_pos, max(target_over_pdf, 1e-5));
        value.receiver_normal_flags = vec4<f32>(receiver_normal, select(1.0, -1.0, is_sky));
    }
    value.sample_pos_weight.w = sum;
    value.radiance_m.w = value.radiance_m.w + represented;
    *reservoir = value;
}

fn restir_reuse_one(
    reservoir: ptr<function, RestirReservoir>,
    source: RestirReservoir,
    receiver_pos: vec3<f32>,
    receiver_normal: vec3<f32>,
    ray_origin: vec3<f32>,
    bias: f32,
    camera_distance: f32,
    spatial: bool,
    state: ptr<function, u32>
) {
    if (source.sample_pos_weight.w <= 0.0 || source.radiance_m.w <= 0.0 || source.receiver_pos_target.w <= 1e-5) { return; }
    let receiver_delta = source.receiver_pos_target.xyz - receiver_pos;
    let receiver_plane = dot(receiver_delta, receiver_normal);
    let plane_error = abs(receiver_plane);
    let lateral = length(receiver_delta - receiver_normal * receiver_plane);
    let max_lateral = select(max(0.25, camera_distance * 0.003), max(1.25, camera_distance * 0.012), spatial);
    let max_plane = select(max(0.08, camera_distance * 0.001), max(0.16, camera_distance * 0.003), spatial);
    let normal_match = dot(normalize(source.receiver_normal_flags.xyz), receiver_normal);
    if (normal_match < 0.90 || plane_error > max_plane || lateral > max_lateral) { return; }

    let is_sky = source.receiver_normal_flags.w < 0.0;
    var direction = vec3<f32>(0.0, 1.0, 0.0);
    var sample_distance = 0.0;
    if (is_sky) {
        direction = normalize(source.sample_pos_weight.xyz);
    } else {
        let to_sample = source.sample_pos_weight.xyz - receiver_pos;
        sample_distance = length(to_sample);
        if (sample_distance <= bias) { return; }
        direction = to_sample / sample_distance;
    }
    let cosine = max(dot(receiver_normal, direction), 0.0);
    if (cosine <= 0.01) { return; }
    if (!is_sky) {
        let tolerance = max(0.35, sample_distance * 0.02);
        let min_t = max(0.05, bias * 0.25);
        let visible = closest_hit_impl(
            ray_origin, direction, min_t, sample_distance + tolerance,
            sample_distance - tolerance
        );
        if (visible.index == 0xffffffffu || abs(visible.t - sample_distance) > tolerance) { return; }
    }
    let target_density = max(luminance(source.radiance_m.xyz) * cosine, 1e-5);
    let target_over_pdf = target_density / max(cosine, 1e-5);
    let represented = clamp(source.radiance_m.w, 1.0, 32.0);
    let age_scale = represented / max(source.radiance_m.w, 1.0);
    let weight = source.sample_pos_weight.w * age_scale * target_over_pdf
        / max(source.receiver_pos_target.w, 1e-5);
    restir_update(
        reservoir, source.sample_pos_weight.xyz, source.radiance_m.xyz,
        target_over_pdf, weight, represented, is_sky,
        receiver_pos, receiver_normal, state
    );
}

fn restir_reuse_history(
    reservoir: ptr<function, RestirReservoir>,
    point: vec3<f32>,
    normal: vec3<f32>,
    ray_origin: vec3<f32>,
    bias: f32,
    distance: f32,
    pixel: vec2<u32>,
    extent: vec2<u32>,
    previous_base: u32,
    state: ptr<function, u32>
) {
    if (params.frame.w <= 0.5) { return; }
    // Reproject from current clip space using the f64-built delta. Applying the
    // previous VP directly to large world coordinates loses precision as the
    // camera turns or moves far from the world origin.
    let current_clip = params.vp * vec4<f32>(point, 1.0);
    let clip = params.restir_prev_clip_from_current * current_clip;
    if (clip.w <= 1e-5) { return; }
    let ndc = clip.xy / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.0 || uv.x >= 1.0 || uv.y < 0.0 || uv.y >= 1.0) { return; }
    let previous_pixel = vec2<i32>(uv * vec2<f32>(extent));
    let reprojection_delta = vec2<f32>(previous_pixel) - vec2<f32>(pixel);
    if dot(reprojection_delta, reprojection_delta) > MAX_HISTORY_REPROJECTION_PIXELS * MAX_HISTORY_REPROJECTION_PIXELS {
        return;
    }
    let linear = u32(previous_pixel.y) * extent.x + u32(previous_pixel.x);
    restir_reuse_one(
        reservoir, restir_reservoirs[previous_base + linear],
        point, normal, ray_origin, bias, distance, false, state
    );

    let reuse_count = min(u32(params.restir.z), 4u);
    for (var i = 0u; i < reuse_count; i = i + 1u) {
        var offset = vec2<i32>(1, 0);
        if (i == 1u) { offset = vec2<i32>(-1, 0); }
        if (i == 2u) { offset = vec2<i32>(0, 1); }
        if (i == 3u) { offset = vec2<i32>(0, -1); }
        let neighbour = previous_pixel + offset;
        if (neighbour.x < 0 || neighbour.y < 0 || neighbour.x >= i32(extent.x) || neighbour.y >= i32(extent.y)) {
            continue;
        }
        let neighbour_index = previous_base + u32(neighbour.y) * extent.x + u32(neighbour.x);
        restir_reuse_one(
            reservoir, restir_reservoirs[neighbour_index],
            point, normal, ray_origin, bias, distance, true, state
        );
    }
}

fn dlss_material_guide(
    point: vec3<f32>,
    view_dir: vec3<f32>,
    dist: f32,
    is_water: bool,
) -> vec4<f32> {
    // Contract: .rgb is diffuse albedo, .a is the specular F0 luma the
    // in-house denoiser consumes as `spec_f0` (reconstruct.rs). Water is
    // specular-only (diffuse 0) with the physical dielectric F0 for IOR~1.33,
    // ((1-1.33)/(1+1.33))^2 ~= 0.0204; the previous 0.18 read as specular
    // roughness was out of this contract and made water reflect like metal.
    if (is_water) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0204);
    }
    // This re-trace is deliberate, not a duplicate: the main trace pass has no
    // primary hit for the guide (its geometry comes from the G-buffer), so this
    // is the only primary ray the guide can build. `dist` is the radial world
    // distance written to `pos_d.w` by the compositor, and `primary.t` is
    // measured along the normalized `view_dir`, so both are radial and the
    // tolerance check rejects hits on surfaces nearer/farther than the pixel's
    // own depth (transparency or occlusion mismatches). Cost is bounded by the
    // one-tap-per-pixel BVH query plus the early-out for water.
    let primary = closest_hit(params.eye.xyz, view_dir, 0.1, params.lens.y);
    if (primary.index != 0xffffffffu
        && abs(primary.t - dist) <= max(0.75, dist * 0.02)) {
        let material = material_of(primary.index);
        var base_albedo = material.albedo.rgb;
        let kind = tris[primary.index].a.w;
        if (kind > 1.5 && kind < 2.5) {
            base_albedo = sample_terrain_albedo(point, base_albedo);
        }
        base_albedo = clamp(base_albedo, vec3<f32>(0.0), vec3<f32>(1.0));
        let metallic = clamp(material.surface.y, 0.0, 1.0);
        let diffuse = base_albedo * (1.0 - metallic);
        let f0 = mix(vec3<f32>(0.04), base_albedo, metallic);
        let specular_f0 = dot(f0, vec3<f32>(0.2126, 0.7152, 0.0722));
        return vec4<f32>(diffuse, clamp(specular_f0, 0.0, 1.0));
    }
    return vec4<f32>(0.5, 0.5, 0.5, 0.04);
}

@compute @workgroup_size(8, 8, 1)
fn trace_pass(@builtin(global_invocation_id) id: vec3<u32>) {
    let extent = vec2<u32>(u32(params.extents.x), u32(params.extents.y));
    if (id.x >= extent.x || id.y >= extent.y) {
        return;
    }
    let ip = vec2<i32>(id.xy);
    let pixel_count = extent.x * extent.y;
    let parity = u32(round(params.restir.w)) & 1u;
    let reservoir_index = parity * pixel_count + id.y * extent.x + id.x;
    let previous_base = (1u - parity) * pixel_count;
    let pos_d = textureLoad(src_gbuf_pos, ip, 0);
    let dist = pos_d.w;
    let layered = params.effects.w > 0.5;
    if (dist <= 0.0) {
        let sky_rgb = textureLoad(src_gbuf_raster, ip, 0).rgb;
        textureStore(out_colour, ip, vec4<f32>(select(sky_rgb, vec3<f32>(0.0), layered), 1.0));
        textureStore(out_guide, ip, vec4<f32>(1.0, 1.0, 0.0, 0.0));
        textureStore(out_reflection, ip, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(out_normals, ip, vec4<f32>(0.0, 1.0, 0.0, 1.0));
        if (params.point_light_meta.z > 0.5) {
            textureStore(out_albedo, ip, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        }
        restir_clear(reservoir_index);
        return;
    }

    let point = pos_d.xyz;
    let norm_r = textureLoad(src_gbuf_norm, ip, 0);
    let raw_n = norm_r.xyz;
    let base_normal = select(vec3<f32>(0.0, 1.0, 0.0), normalize(raw_n), length(raw_n) > 1e-4);
    let roughness = clamp(norm_r.w, 0.04, 1.0);
    let raster_rgba = textureLoad(src_gbuf_raster, ip, 0);
    let raster_rgb = raster_rgba.rgb;
    let view_dir = normalize(point - params.eye.xyz);
    let is_water = roughness <= 0.12;
    // Orient the flat water plane toward the camera; below the surface the
    // legacy G-buffer normal can still point +Y, placing the RT ray origin
    // above the interface and giving Schlick Fresnel the wrong incident angle.
    let normal = select(base_normal, -base_normal, is_water && dot(base_normal, view_dir) > 0.0);
    let is_glossy_trim = !is_water && roughness <= 0.36;

    let effects = u32(round(params.effects.y));
    let bits_shadows = (effects & 1u) != 0u;
    let bits_lighting = (effects & 2u) != 0u;
    let bits_reflections = (effects & 4u) != 0u;
    let bits_ao = (effects & 8u) != 0u;
    let bits_gi = (effects & 16u) != 0u;
    let bits_contact_shadows = (effects & 256u) != 0u;
    let bits_moonlit_night = (effects & 512u) != 0u;
    let bits_weather = (effects & 2048u) != 0u;
    let trace_water_reflection = bits_reflections
        && u32(round(params.counts.w)) == 0u;
    // Keep native water only when RT reflections are disabled or a debug view owns the output.
    if (is_water && !trace_water_reflection) {
        textureStore(out_colour, ip, vec4<f32>(select(raster_rgb, vec3<f32>(0.0), layered), 1.0));
        textureStore(out_guide, ip, vec4<f32>(1.0, dist / max(params.lens.y, 1e-4), 1.0, roughness));
        textureStore(out_reflection, ip, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(out_normals, ip, vec4<f32>(normal, roughness));
        if (params.point_light_meta.z > 0.5) {
            textureStore(out_albedo, ip, vec4<f32>(0.0, 0.0, 0.0, 0.0204));
        }
        restir_clear(reservoir_index);
        return;
    }

    let steepness = select(1.0 - clamp(normal.y, 0.0, 1.0), 0.0, is_water);
    let slope_bias = steepness * (0.75 + dist * 0.0065);
    let bias = max(params.effects.z, max(0.18, dist * 0.0035)) + slope_bias;
    let ray_origin = point + normal * bias + vec3<f32>(0.0, 1.0, 0.0) * (steepness * 0.55) - view_dir * (bias * 0.35);
    let shadow_t_min = max(bias * 1.15, 0.60 + steepness * 0.85);
    let ao_t_min = max(bias * 0.80, 0.40);
    let n_dot_l = max(dot(normal, params.sun_dir.xyz), 0.0);

    var fog_t = 0.0;
    let fog_start = params.fog.x;
    let fog_end = params.fog.y;
    // Match D3D table fog: distance is view-space Z (clip.w), not the
    // longer Euclidean ray length at the edges of a wide field of view.
    let fog_view_z = max((params.vp * vec4<f32>(point, 1.0)).w, 0.0);
    if (fog_end > fog_start && fog_start >= 0.0) {
        fog_t = clamp((fog_view_z - fog_start) / (fog_end - fog_start), 0.0, 1.0);
    }

    let debug_mode_early = u32(round(params.counts.w));
    if (fog_t >= 0.99 && layered && debug_mode_early == 0u) {
        textureStore(out_colour, ip, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(out_guide, ip, vec4<f32>(1.0, 1.0, dist, 1.0));
        textureStore(out_reflection, ip, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(out_normals, ip, vec4<f32>(normal, roughness));
        if (params.point_light_meta.z > 0.5) {
            textureStore(out_albedo, ip, vec4<f32>(0.5, 0.5, 0.5, 0.04));
        }
        restir_clear(reservoir_index);
        return;
    }

    let base_samples = max(u32(params.frame.y), 1u);
    let samples = adaptive_ray_samples(ip, dist, normal, roughness, is_water, base_samples);
    let max_bounces = min(u32(round(params.frame.z)), 6u);
    let pl_count = min(u32(round(params.point_light_meta.x)), 128u);
    var state = id.x * 0x9e3779b9u ^ id.y * 0x85ebca6bu ^ u32(params.frame.x) * 0xc2b2ae35u;
    var accum_shadow = 0.0;
    var accum_trans = vec3<f32>(0.0);
    var accum_open = 0.0;
    var accum_bent_n = vec3<f32>(0.0);
    var gi_sky_hits = 0.0;
    var gi_total_rays = 0.0;
    var accum_reflection = vec3<f32>(0.0);
    var accum_refl_dist = 0.0;
    var accum_gi = vec3<f32>(0.0);
    var restir_current = restir_empty();

    let ao_radius = clamp(params.fog.z, 2.0, 6.0);
    let ao_samples = select(select(1u, 2u, dist < 140.0), 3u, dist < 48.0);
    let ao_fade = 1.0 - clamp((dist - 200.0) / 40.0, 0.0, 1.0);
    let ign_v = ign(id.xy, u32(params.frame.x));
    let rot_angle = ign_v * (2.0 * PI);
    let onb = orthonormal_basis(normal);
    let sun_onb = orthonormal_basis(params.sun_dir.xyz);
    let spread_tan = select(0.0, tan(params.lens.z), params.lens.z > 1e-4);
    let sun_luma = luminance(params.sun_colour.xyz);
    let sun_strength = smoothstep(0.28, 0.48, sun_luma);
    let gi_fade = 1.0 - clamp((dist - 220.0) / 180.0, 0.0, 1.0);

    for (var s = 0u; s < samples; s = s + 1u) {
        // Feature #7 (Contact-Hardening Soft Shadows / PCSS) + Feature #4 (Foliage Transmission)
        var shadow = 1.0;
        var trans_tint = vec3<f32>(0.0);
        if (bits_shadows && !is_water && n_dot_l > 0.02 && fog_t < 0.96) {
            let sun_taps = select(1u, 2u, spread_tan > 0.0 && dist < 140.0);
            var h0 = closest_hit(ray_origin, params.sun_dir.xyz, shadow_t_min, params.lens.y);
            let terrain_self_skip = select(2.5 + steepness * 14.0 + dist * 0.025, 0.0, is_water);
            if (h0.index != 0xffffffffu && terrain_self_skip > 0.0 && h0.t < terrain_self_skip) {
                let hk = tris[h0.index].a.w;
                if (hk > 1.5 && hk < 2.5 && h0.t + 0.65 < params.lens.y) {
                    h0 = closest_hit(ray_origin, params.sun_dir.xyz, h0.t + 0.65, params.lens.y);
                }
            }
            var hit0 = h0.index != 0xffffffffu;
            if (hit0 && !accept_opacity(h0.index, vec2<f32>(0.33, 0.33), state)) {
                hit0 = occluded(ray_origin, params.sun_dir.xyz, shadow_t_min, params.lens.y, state);
            }
            var vis_sum = select(1.0, 0.0, hit0);
            if (hit0 && h0.index != 0xffffffffu) {
                let m0 = material_of(h0.index);
                if (m0.surface.w < 0.96) {
                    let tr = clamp((1.0 - m0.surface.w) * 0.42 + 0.10, 0.0, 1.0);
                    trans_tint = trans_tint + clamp(m0.albedo.rgb, vec3<f32>(0.10), vec3<f32>(0.95)) * tr;
                }
            }
            if (sun_taps > 1u) {
                let far_damp = 1.0 - smoothstep(75.0, 140.0, dist) * 0.45;
                let pcss_scale = select(0.70, clamp(h0.t / 20.0, 0.12, 1.30), hit0) * far_damp;
                let r = sqrt(0.75) * spread_tan * pcss_scale;
                let theta = 2.39996323 + rot_angle + f32(s) * 1.6180339;
                let shadow_dir1 = normalize(params.sun_dir.xyz + sun_onb * vec3<f32>(cos(theta) * r, sin(theta) * r, 0.0));
                if (!occluded(ray_origin, shadow_dir1, shadow_t_min, params.lens.y, state ^ 1u)) {
                    vis_sum = vis_sum + 1.0;
                }
            }
            shadow = vis_sum / f32(sun_taps);
            trans_tint = trans_tint / f32(sun_taps);
            // Enhancement #10: Foliage canopy depth & warm sun-dapple contrast.
            if (dot(trans_tint, vec3<f32>(1.0)) > 1e-4) {
                let tinted = trans_tint * vec3<f32>(1.06, 1.10, 0.90);
                let orig_l = max(dot(trans_tint, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
                let new_l = max(dot(tinted, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
                trans_tint = min(tinted * clamp(orig_l / new_l, 0.80, 1.15), vec3<f32>(1.0));
            }
            // Enhancement #17: Distant terrain self-shadowing beyond near BLAS bubble (460..1400u).
            if (shadow > 0.5 && dist > 260.0 && params.lens.y > 500.0) {
                let far_max_t = min(params.lens.y, 1400.0);
                if (occluded(ray_origin, params.sun_dir.xyz, 460.0, far_max_t, state ^ 7u)) {
                    shadow = 0.0;
                }
            }
            // Enhancement #4: High-precision micro-contact shadows for fine grounding.
            if (bits_contact_shadows && !is_water && shadow > 0.05 && dist < 42.0) {
                shadow = shadow * trace_contact_shadow(point, params.sun_dir.xyz, dist, ign_v);
            }
        }
        accum_shadow = accum_shadow + shadow;
        accum_trans = accum_trans + trans_tint;

        var open = 1.0;
        if (bits_ao && ao_fade > 0.01 && !is_water) {
            var occ_sum = 0.0;
            var bent = vec3<f32>(0.0);
            let inv_ao_r = 1.0 / max(ao_radius, 0.5);
            for (var i = 0u; i < ao_samples; i = i + 1u) {
                let u1 = (f32(i) + 0.32 + next_f32(&state) * 0.35) / f32(ao_samples);
                let phi = f32(i) * 2.39996323 + rot_angle + f32(s) * 0.7548776;
                let r = sqrt(u1);
                let d = onb * vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(1.0 - u1, 0.0)));
                let ao_hit = closest_hit(ray_origin, d, ao_t_min, ao_radius);
                if (ao_hit.index != 0xffffffffu) {
                    let t_norm = clamp(ao_hit.t * inv_ao_r, 0.0, 1.0);
                    let w_close = 1.0 - t_norm;
                    let crevice_w = 1.0 - smoothstep(0.1, 1.2, ao_hit.t);
                    let contact_boost = 1.0 + crevice_w * 0.24;
                    occ_sum = occ_sum + clamp(w_close * sqrt(w_close) * contact_boost, 0.0, 1.0);
                } else {
                    bent = bent + d;
                }
            }
            open = mix(1.0, 1.0 - clamp(occ_sum / f32(ao_samples), 0.0, 1.0), ao_fade);
            let bent_fallback = normalize(mix(normal, vec3<f32>(0.0, 1.0, 0.0), 0.35));
            accum_bent_n = accum_bent_n + select(bent_fallback, normalize(bent), dot(bent, bent) > 1e-4);
        } else {
            accum_bent_n = accum_bent_n + normal;
        }
        accum_open = accum_open + open;

        var refl_dist = params.lens.y;
        if (bits_reflections && is_water && roughness <= params.effects.x && s == 0u) {
            // Native game water is a flat glossy dielectric: no animated wave
            // normals. Use the raster normal for both water and non-water surfaces.
            let refl_base_n = normal;
            // Water uses the exact planar normal so the reflected scene is stable.
            let h = refl_base_n;
            var reflect_dir = reflect(view_dir, h);
            if (dot(reflect_dir, refl_base_n) <= 0.0) {
                reflect_dir = reflect(view_dir, refl_base_n);
            }
            // Air/water dielectric normal-incidence reflectance (IOR 1.333).
            let f0 = select(0.04, 0.0204, is_water);
            let m = 1.0 - clamp(dot(-view_dir, h), 0.0, 1.0);
            let m2 = m * m;
            let native_min_reflect = clamp(
                0.23 * max(params.eye.y - point.y, 0.0) / max(params.fog.w, 1e-6),
                0.11,
                0.23,
            );
            // Native water enforces an 11..23% camera-height-dependent mirror
            // floor. A physical 2.04% dielectric F0 alone makes the replaced
            // raster mirror disappear and leaves water looking transparent.
            let fresnel = max(
                f0 + (1.0 - f0) * (m2 * m2 * m),
                select(0.0, native_min_reflect, is_water),
            );
            let trim_scale = 1.0;
            let refl_max_t = select(min(params.lens.y, 180.0), min(params.lens.y, 900.0), is_water);
            let rhit = closest_hit(ray_origin, reflect_dir, bias, refl_max_t);
            let eff_max_t = select(refl_max_t, rhit.t, rhit.index != 0xffffffffu);
            var refl_col = vec3<f32>(0.0);
            if (rhit.index != 0xffffffffu) {
                let hit_pos = ray_origin + reflect_dir * rhit.t;
                let screen_col = sample_screen_radiance(hit_pos, rhit.t);
                let screen_w = clamp(screen_col.a, 0.0, 1.0);
                var lit = screen_col.rgb;
                if (screen_w < 0.99) {
                    let rmaterial = material_of(rhit.index);
                    let r_ndl = max(dot(rhit.normal, params.sun_dir.xyz), 0.0);
                    var r_shadow = 1.0;
                    if (bits_shadows && r_ndl > 0.02) {
                        let rhit_pos = hit_pos + rhit.normal * bias;
                        if (occluded(rhit_pos, params.sun_dir.xyz, bias * 0.5, params.lens.y, state ^ 0x517cc1b7u)) {
                            r_shadow = 0.0;
                        }
                    }
                    let rkind = tris[rhit.index].a.w;
                    let r_albedo = select(
                        detail_offscreen_albedo(hit_pos, rhit.normal, rmaterial.albedo.rgb, rmaterial.surface.w),
                        sample_terrain_albedo(hit_pos, rmaterial.albedo.rgb),
                        rkind > 1.5 && rkind < 2.5,
                    );
                    let offscreen_lit = r_albedo * (params.ambient.xyz * params.tuning.z + params.sun_colour.xyz * (r_ndl * r_shadow));
                    lit = mix(offscreen_lit, screen_col.rgb, screen_w);
                }
                refl_col = lit * (fresnel * trim_scale * (1.0 - fog_t));
                refl_dist = rhit.t;
            } else {
                let sky_col = sample_sky_reflection(reflect_dir);
                let sky_reflection_scale = select(0.65, 1.0, is_water);
                refl_col = sky_col * (fresnel * trim_scale * sky_reflection_scale * (1.0 - fog_t));
            }
            if (bits_lighting && pl_count > 0u && fog_t < 0.92) {
                let fx_refl = trace_effect_light_reflections(ray_origin, reflect_dir, eff_max_t, pl_count, roughness, is_water);
                refl_col = refl_col + fx_refl * (fresnel * trim_scale * (1.0 - fog_t));
            }
            // One deterministic mirror ray is enough for a flat water plane.
            // Scale it to preserve the loop's later 1/samples averaging.
            accum_reflection = accum_reflection + refl_col * select(1.0, f32(samples), is_water);
        }
        if (!is_water || s == 0u) {
            accum_refl_dist = accum_refl_dist + refl_dist * select(1.0, f32(samples), is_water);
        }

        if (bits_gi && !is_water && max_bounces >= 1u && params.tuning.w > 0.0 && gi_fade > 0.01) {
            let gi_shadow_max_t = min(params.lens.y, 200.0);
            let day_gi_scale = 0.08 + 0.92 * sun_strength;
            let bounce_norm_gain = 1.25;
            var cur_origin = ray_origin;
            var cur_onb = onb;
            var cur_bias = bias;
            var path_dist = dist;
            var cur_hit_world = point;
            var cur_normal = normal;
            var throughput = vec3<f32>(1.0);
            var gi_sample = vec3<f32>(0.0);
            var gi_first_direction = vec3<f32>(0.0, 1.0, 0.0);
            var gi_first_position = vec3<f32>(0.0);
            var gi_first_is_sky = false;
            gi_total_rays = gi_total_rays + 1.0;

            for (var bounce = 0u; bounce < max_bounces; bounce = bounce + 1u) {
                // Improvement #10: Golden-ratio decorrelated bounce azimuth + adaptive per-bounce horizon (#7).
                let cur_max_t = min(params.lens.y, select(select(38.0, 48.0, bounce == 2u), select(64.0, 90.0, bounce == 0u), bounce <= 1u));
                let inv_s = 1.0 / max(f32(samples), 1.0);
                let u1 = fract((f32(s) + 0.5) * inv_s + next_f32(&state) * (0.45 * inv_s) + f32(bounce) * 0.61803399);
                let phi = rot_angle + 1.0471975 + f32(s) * 2.39996323
                    + f32(bounce) * 1.61803399 + next_f32(&state) * 0.28;
                let r = sqrt(u1);
                let d = cur_onb * vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(1.0 - u1, 0.0)));
                if (bounce == 0u) { gi_first_direction = d; }
                let bhit = closest_hit(cur_origin, d, cur_bias, cur_max_t);
                if (bhit.index != 0xffffffffu) {
                    if (bounce == 0u) {
                        gi_first_position = cur_origin + d * bhit.t;
                        gi_first_is_sky = false;
                    }
                    let b_ndl = max(dot(bhit.normal, params.sun_dir.xyz), 0.0);
                    let bhit_world = cur_origin + d * bhit.t;
                    path_dist = path_dist + bhit.t;
                    let b_bias = max(bias, path_dist * 0.004);
                    var b_shadow = 1.0;
                    // Improvement #10: skip secondary sun shadow rays at midnight for speed & parity with DXR.
                    if (bits_shadows && sun_strength > 0.02 && b_ndl > 0.04) {
                        let bhit_pos = bhit_world + bhit.normal * b_bias;
                        if (occluded(bhit_pos, params.sun_dir.xyz, b_bias * 0.5, gi_shadow_max_t, state ^ (11u + bounce * 37u))) {
                            b_shadow = 0.0;
                        }
                    }
                    let bmaterial = material_of(bhit.index);
                    let bkind = tris[bhit.index].a.w;
                    let b_base_albedo = select(
                        detail_offscreen_albedo(bhit_world, bhit.normal, bmaterial.albedo.rgb, bmaterial.surface.w),
                        sample_terrain_albedo(bhit_world, bmaterial.albedo.rgb),
                        bkind > 1.5 && bkind < 2.5,
                    );
                    let b_avg = dot(b_base_albedo, vec3<f32>(0.3333));
                    let b_chroma = clamp(
                        vec3<f32>(b_avg) + (b_base_albedo - vec3<f32>(b_avg)) * 1.35,
                        vec3<f32>(0.05),
                        vec3<f32>(0.94));
                    var gi_pl_direct = vec3<f32>(0.0);
                    if (bits_lighting && pl_count > 0u && params.point_light_bvh_meta.x > 0.5) {
                        let gi_time = params.point_light_bvh_meta.y;
                        var gi_stack: array<u32, 12>;
                        var gi_sp = 1u;
                        gi_stack[0] = 0u;
                        var gi_hits = 0u;
                        let gi_cap = select(6u, 12u, bounce < 2u);
                        loop {
                            if (gi_sp == 0u || gi_hits >= gi_cap) {
                                break;
                            }
                            gi_sp = gi_sp - 1u;
                            let gnode = gi_stack[gi_sp];
                            let gmin = params.point_light_bvh_min[gnode];
                            let gmax = params.point_light_bvh_max[gnode];
                            if (any(bhit_world < gmin.xyz) || any(bhit_world > gmax.xyz)) {
                                continue;
                            }
                            if (gmin.w >= 0.0) {
                                let lcnt = u32(gmin.w);
                                let lfirst = u32(gmax.w);
                                for (var off = 0u; off < lcnt && gi_hits < gi_cap; off = off + 1u) {
                                    let pli = point_light_order_at(lfirst + off);
                                    let pr = params.point_lights_pos_rad[pli];
                                    let to_pl = pr.xyz - bhit_world;
                                    if (abs(to_pl.x) >= pr.w || abs(to_pl.z) >= pr.w || abs(to_pl.y) >= pr.w) {
                                        continue;
                                    }
                                    let r_ndl = dot(bhit.normal, to_pl);
                                    if (r_ndl <= 0.0) {
                                        continue;
                                    }
                                    let d2 = dot(to_pl, to_pl);
                                    if (d2 <= 1e-4 || d2 >= pr.w * pr.w) {
                                        continue;
                                    }
                                    let d_l = sqrt(d2);
                                    let att = point_light_falloff(d_l, pr.w);
                                    let ci = params.point_lights_col_int[pli];
                                    let pkind = classify_point_light(pr.w, ci.rgb, ci.w);
                                    let anim = point_light_anim(pr.xyz, pkind, gi_time);
                                    // Improvement #1: fast anti-leak visibility ray for the dominant bounce point light on bounce 0..1.
                                    var bpl_vis = 1.0;
                                    if (bits_shadows && bounce <= 1u && gi_hits == 0u && d_l > 2.0 && ci.w * att > 0.08) {
                                        let self_c = clamp(pr.w * 0.08, 1.2, 2.8);
                                        if (d_l > self_c + b_bias && occluded_point_light(bhit_world + bhit.normal * b_bias, to_pl / d_l, b_bias * 0.5, d_l - self_c, 0.0, state ^ (pli * 97u + bounce * 31u))) {
                                            bpl_vis = 0.0;
                                        }
                                    }
                                    gi_pl_direct = gi_pl_direct + (ci.rgb * anim.rgb) * (ci.w * anim.a * att * (r_ndl / d_l) * bpl_vis * 3.05);
                                    gi_hits = gi_hits + 1u;
                                }
                            } else {
                                gi_stack[gi_sp] = u32(gmax.w);
                                gi_sp = gi_sp + 1u;
                                gi_stack[gi_sp] = gnode + 1u;
                                gi_sp = gi_sp + 1u;
                            }
                        }
                        gi_pl_direct = min(gi_pl_direct, vec3<f32>(3.4));
                    }
                    // Improvement #3: Emissive mesh & glow-map indirect bounce parity across all bounces.
                    let b_max_c = max(b_base_albedo.r, max(b_base_albedo.g, b_base_albedo.b));
                    let b_min_c = min(b_base_albedo.r, min(b_base_albedo.g, b_base_albedo.b));
                    let b_sat = select(0.0, (b_max_c - b_min_c) / b_max_c, b_max_c > 1e-4);
                    var mesh_emissive = vec3<f32>(0.0);
                    if (bkind > 2.5 && b_max_c > 0.62 && b_sat > 0.38) {
                        let em_w = smoothstep(0.62, 0.90, b_max_c) * smoothstep(0.38, 0.72, b_sat);
                        let trim_boost = select(0.85, 1.45, bmaterial.surface.w < 0.92 && bmaterial.surface.w > 0.20);
                        mesh_emissive = b_base_albedo * (em_w * trim_boost * 1.35);
                    }
                    let off_in = b_chroma * (
                        params.sun_colour.xyz * (b_ndl * b_shadow * 2.40 * sun_strength)
                        + gi_pl_direct
                        + params.ambient.xyz * (params.tuning.z * 0.22)) + mesh_emissive;
                    var incoming = off_in;
                    // Improvement #2: preserve point-light & emissive bounce when mixing with on-screen radiance (even at night).
                    let b_cam_d = length(bhit_world - params.eye.xyz);
                    if (bounce == 0u && bhit.t < 28.0 && b_cam_d > 8.5) {
                        let b_screen = sample_screen_radiance(bhit_world, bhit.t);
                        let b_w = clamp(b_screen.a, 0.0, 1.0);
                        let scr_peak = max(b_screen.r, max(b_screen.g, b_screen.b));
                        let scr_min = min(b_screen.r, min(b_screen.g, b_screen.b));
                        let scr_sat = select(0.0, (scr_peak - scr_min) / scr_peak, scr_peak > 1e-4);
                        let scr_emissive = select(
                            vec3<f32>(0.0),
                            b_screen.rgb * (smoothstep(0.58, 0.95, scr_peak) * smoothstep(0.35, 0.68, scr_sat) * 1.15),
                            scr_peak > 0.58 && scr_sat > 0.35,
                        );
                        let on_in = b_screen.rgb * (b_ndl * b_shadow * 1.45 * sun_strength + 0.18 * day_gi_scale)
                            + b_chroma * gi_pl_direct + scr_emissive;
                        incoming = mix(off_in, max(on_in, mesh_emissive), b_w);
                    }
                    // Improvement #5: read radiance cache on final bounce (or early-terminated paths) and feed bounces 0..2 back.
                    let is_tail = (bounce + 1u == max_bounces) && (max_bounces >= 2u);
                    if (is_tail) {
                        let cached = rc_query(bhit_world, bhit.normal, path_dist);
                        if (cached.w >= 2.0) {
                            incoming = incoming + b_chroma * min(cached.rgb, vec3<f32>(2.4)) * 0.44;
                        }
                    }
                    // Idea #2: gentle hemisphere colour-bleed bias (grass below, warm eaves/sky above).
                    let hemi_bias = select(1.0, mix(1.08, 0.96, clamp(d.y * 0.5 + 0.5, 0.0, 1.0)), bounce == 0u);
                    if (bounce <= 5u && b_cam_d > 8.5 && luminance(incoming) > 0.025 && ((id.x + id.y + u32(params.frame.x) + bounce) & 3u) == 0u) {
                        rc_update(bhit_world, bhit.normal, path_dist, incoming * select(1.0, 0.68, bounce > 0u));
                    }
                    gi_sample = gi_sample + throughput * min(incoming * hemi_bias, vec3<f32>(3.2));
                    // Physically grounded bounce reflectance that preserves real energy across bounces 1..6.
                    let dielectric = 1.0 - clamp(bmaterial.surface.y, 0.0, 1.0) * 0.60;
                    let depth_decay = select(select(0.82, 0.86, bounce == 2u), select(0.90, 0.94, bounce == 0u), bounce <= 1u);
                    let bounce_albedo = clamp(
                        pow(max(b_chroma, vec3<f32>(0.02)), vec3<f32>(0.62)) * (depth_decay * dielectric),
                        vec3<f32>(0.18),
                        vec3<f32>(0.90));
                    throughput = throughput * bounce_albedo;
                    // Delay Russian Roulette to bounce >= 4 so bounces 1..4 are always traced when requested.
                    if (bounce >= 4u) {
                        let p_survive = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.30, 0.94);
                        if (next_f32(&state) > p_survive) {
                            let tail_c = rc_query(bhit_world, bhit.normal, path_dist);
                            if (tail_c.w >= 2.0) {
                                gi_sample = gi_sample + throughput * b_chroma * min(tail_c.rgb, vec3<f32>(2.0)) * 0.35;
                            }
                            break;
                        }
                        throughput = throughput / p_survive;
                    } else if (max(throughput.r, max(throughput.g, throughput.b)) < 0.012) {
                        break;
                    }
                    cur_origin = bhit_world + bhit.normal * b_bias;
                    cur_onb = orthonormal_basis(bhit.normal);
                    cur_bias = b_bias;
                    cur_hit_world = bhit_world;
                    cur_normal = bhit.normal;
                } else {
                    if (bounce == 0u) {
                        gi_sky_hits = gi_sky_hits + 1.0;
                        gi_first_position = d;
                        gi_first_is_sky = true;
                    }
                    let raw_sky = min(sample_sky_env(d), vec3<f32>(1.25));
                    var vivid_sky = raw_sky;
                    if (params.sun_dir.y > 0.01 && params.sun_dir.y < 0.42 && sun_strength > 0.05) {
                        let golden_w = 1.0 - smoothstep(0.10, 0.42, params.sun_dir.y);
                        let sun_align = dot(
                            normalize(vec3<f32>(d.x, 0.0, d.z) + vec3<f32>(1e-5, 0.0, 0.0)),
                            normalize(vec3<f32>(params.sun_dir.x, 0.0, params.sun_dir.z) + vec3<f32>(1e-5, 0.0, 0.0)),
                        );
                        let warm_cool = mix(vec3<f32>(0.76, 0.84, 1.22), vec3<f32>(1.26, 0.94, 0.68), sun_align * 0.5 + 0.5);
                        vivid_sky = vivid_sky * mix(vec3<f32>(1.0), warm_cool, golden_w * 0.55);
                    }
                    // Improvement #8: Preserve cool moonlit sky bounce on night scenes when open sky is hit.
                    let horizon_t = 1.0 - clamp(abs(d.y), 0.0, 1.0);
                    let moon_grad = mix(vec3<f32>(0.04, 0.06, 0.13), vec3<f32>(0.09, 0.14, 0.24), horizon_t * horizon_t);
                    let moon_floor = select(vec3<f32>(0.0), moon_grad * (1.0 - smoothstep(0.05, 0.35, sun_strength)), bits_moonlit_night);
                    let sky_gain = select(0.34, 0.36, bounce == 0u);
                    gi_sample = gi_sample + throughput * (vivid_sky * (sky_gain * day_gi_scale) + moon_floor);
                    break;
                }
            }
            // Improvement #9: Bounce-count-aware normalization + soft-shoulder rolloff to prevent multi-bounce blowout.
            gi_sample = gi_sample * (params.tuning.w * bounce_norm_gain * (1.0 - fog_t));
            let gi_peak = max(gi_sample.r, max(gi_sample.g, gi_sample.b));
            if (gi_peak > 2.2) {
                let comp = 2.2 + (gi_peak - 2.2) / (1.0 + (gi_peak - 2.2) * 0.65);
                gi_sample = gi_sample * (comp / gi_peak);
            }
            // Idea #1: distance-aware firefly clamp prevents single bright hits from hijacking ReSTIR.
            let ff_cap = mix(1.45, 2.80, smoothstep(0.0, 40.0, dist));
            let gi_candidate_raw = gi_sample * gi_fade;
            let ff_lum = luminance(gi_candidate_raw);
            let gi_candidate = select(gi_candidate_raw, gi_candidate_raw * (ff_cap / max(ff_lum, 1e-4)), ff_lum > ff_cap);
            if (params.restir.x > 0.5) {
                let candidate_cosine = max(dot(normal, gi_first_direction), 0.001);
                let candidate_target = max(luminance(gi_candidate) * candidate_cosine, 1e-5);
                let candidate_weight = candidate_target / candidate_cosine;
                restir_update(
                    &restir_current, gi_first_position, gi_candidate,
                    candidate_weight, candidate_weight, 1.0, gi_first_is_sky,
                    point, normal, &state
                );
            } else {
                accum_gi = accum_gi + gi_candidate;
            }
        }
    }

    // Feature #4: Backlit foliage SSS + translucent canopy light
    var sss_light = vec3<f32>(0.0);
    if (bits_shadows && !is_water && fog_t < 0.92 && sun_strength > 0.05) {
        let avg_trans = accum_trans / f32(samples);
        if (dot(avg_trans, vec3<f32>(1.0)) > 1e-4) {
            sss_light = sss_light + avg_trans * params.sun_colour.xyz * (n_dot_l * 0.55 * (1.0 - fog_t));
        }
        let back_dot = clamp(dot(view_dir, params.sun_dir.xyz), 0.0, 1.0);
        let is_foliage_col = (raster_rgb.g > raster_rgb.b * 1.10 && raster_rgb.g > 0.10)
            || (raster_rgb.r > raster_rgb.g * 1.15 && raster_rgb.b > raster_rgb.g * 1.02);
        if (is_foliage_col && back_dot > 0.35 && n_dot_l < 0.35) {
            let b2 = back_dot * back_dot;
            sss_light = sss_light + params.sun_colour.xyz * (b2 * b2 * 0.22 * sun_strength * (1.0 - fog_t));
        }
    }

    // Sun/moon volumetric shafts and point-light halo spheres are intentionally
    // removed. Point-light illumination still comes from ReSTIR DI below and
    // from the traced point-light reflections, so placed lights stay lit.
    let point_light_halos = vec3<f32>(0.0);

    // Enhancement #18: Water-to-Wall caustic indirect bounce onto bridges, piers & cliffs.

    // Feature #5: ReSTIR DI (2-Reservoir RIS) across up to 128 point lights & world effects
    let debug_mode = u32(round(params.counts.w));
    let pl_shadows_enabled = params.point_light_meta.y > 0.5;
    var point_lighting = vec3<f32>(0.0);
    var pl_debug_lit = vec3<f32>(0.0);
    var pl_debug_shadow = 0.0;
    var pl_w_total = 0.0;
    var pl_w_lit = 0.0;
    if (bits_lighting && pl_count > 0u) {
        var any_pl_near = false;
        var near_stack: array<u32, 16>;
        var near_sp = 0u;
        if (params.point_light_bvh_meta.x > 0.5) {
            near_stack[near_sp] = 0u;
            near_sp = near_sp + 1u;
        }
        loop {
            if (near_sp == 0u || any_pl_near) {
                break;
            }
            near_sp = near_sp - 1u;
            let node_index = near_stack[near_sp];
            let node_min = params.point_light_bvh_min[node_index];
            let node_max = params.point_light_bvh_max[node_index];
            if (any(point < node_min.xyz) || any(point > node_max.xyz)) {
                continue;
            }
            if (node_min.w >= 0.0) {
                let leaf_count = u32(node_min.w);
                let leaf_first = u32(node_max.w);
                for (var offset = 0u; offset < leaf_count; offset = offset + 1u) {
                    let pre_i = point_light_order_at(leaf_first + offset);
                    let pr = params.point_lights_pos_rad[pre_i];
                    let d_pre = pr.xyz - point;
                    if (abs(d_pre.x) < pr.w && abs(d_pre.z) < pr.w && abs(d_pre.y) < pr.w && dot(d_pre, d_pre) < pr.w * pr.w) {
                        any_pl_near = true;
                        break;
                    }
                }
            } else {
                let left = node_index + 1u;
                let right = u32(node_max.w);
                near_stack[near_sp] = right;
                near_sp = near_sp + 1u;
                near_stack[near_sp] = left;
                near_sp = near_sp + 1u;
            }
        }
        var pl_normal = normal;
        if (any_pl_near) {
            let gdim_pl = vec2<i32>(i32(params.extents.x), i32(params.extents.y));
            let cpx = vec2<i32>(id.xy);
            if (dist < 18.0) {
                let d_thresh = clamp(dist * 0.024, 0.08, 0.55);
                var offs12 = array<vec2<i32>, 12>(
                    vec2<i32>(1, 0), vec2<i32>(-1, 0), vec2<i32>(0, 1), vec2<i32>(0, -1),
                    vec2<i32>(2, 1), vec2<i32>(-2, 1), vec2<i32>(2, -1), vec2<i32>(-2, -1),
                    vec2<i32>(1, 2), vec2<i32>(-1, 2), vec2<i32>(1, -2), vec2<i32>(-1, -2)
                );
                var n_acc = normal * 0.65;
                for (var oi = 0u; oi < 12u; oi = oi + 1u) {
                    let npx = clamp(cpx + offs12[oi], vec2<i32>(0), gdim_pl - vec2<i32>(1));
                    let nd = textureLoad(src_gbuf_pos, npx, 0).w;
                    if (nd > 0.0 && abs(nd - dist) < d_thresh) {
                        var nn = textureLoad(src_gbuf_norm, npx, 0).xyz;
                        let nn_l = length(nn);
                        if (nn_l > 1e-4) {
                            nn = nn / nn_l;
                            if (dot(normal, nn) > 0.36) {
                                n_acc = n_acc + nn;
                            }
                        }
                    }
                }
                let acc_l = length(n_acc);
                if (acc_l > 1e-4) {
                    pl_normal = n_acc / acc_l;
                }
            } else {
                let d_thresh = max(0.80, dist * 0.026);
                var offs = array<vec2<i32>, 8>(
                    vec2<i32>(2, 0), vec2<i32>(-2, 0), vec2<i32>(0, 2), vec2<i32>(0, -2),
                    vec2<i32>(4, 4), vec2<i32>(-4, 4), vec2<i32>(4, -4), vec2<i32>(-4, -4)
                );
                var n_acc = normal * 1.25;
                for (var oi = 0u; oi < 8u; oi = oi + 1u) {
                    let npx = clamp(cpx + offs[oi], vec2<i32>(0), gdim_pl - vec2<i32>(1));
                    let nd = textureLoad(src_gbuf_pos, npx, 0).w;
                    if (nd > 0.0 && abs(nd - dist) < d_thresh) {
                        var nn = textureLoad(src_gbuf_norm, npx, 0).xyz;
                        let nn_l = length(nn);
                        if (nn_l > 1e-4) {
                            nn = nn / nn_l;
                            if (dot(normal, nn) > 0.56) {
                                n_acc = n_acc + nn;
                            }
                        }
                    }
                }
                let acc_l = length(n_acc);
                if (acc_l > 1e-4) {
                    pl_normal = n_acc / acc_l;
                }
            }
        }
        let pl_terrain_skip = 2.4 + steepness * 12.0 + dist * 0.020;

        var res0_idx = 0xffffffffu;
        var res0_wsum = 0.0;
        var res0_phat = 0.0;
        var res0_col = vec3<f32>(0.0);
        var res0_w = 0.0;

        var res1_idx = 0xffffffffu;
        var res1_wsum = 0.0;
        var res1_phat = 0.0;
        var res1_col = vec3<f32>(0.0);
        var res1_w = 0.0;

        var cand_count = 0u;
        var exact_idxs = array<u32, 8>(
            0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu,
            0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu,
        );
        var exact_ws = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        var exact_cols = array<vec3<f32>, 8>(
            vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0),
            vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0),
        );

        // Traverse only light-BVH leaves whose conservative influence bounds
        // contain this receiver. This preserves every exact sphere test and
        // ReSTIR candidate while avoiding a full 128-light scan per pixel.
        var light_stack: array<u32, 16>;
        var light_sp = 0u;
        if (any_pl_near && params.point_light_bvh_meta.x > 0.5) {
            light_stack[light_sp] = 0u;
            light_sp = light_sp + 1u;
        }
        loop {
            if (light_sp == 0u) {
                break;
            }
            light_sp = light_sp - 1u;
            let node_index = light_stack[light_sp];
            let node_min = params.point_light_bvh_min[node_index];
            let node_max = params.point_light_bvh_max[node_index];
            if (any(point < node_min.xyz) || any(point > node_max.xyz)) {
                continue;
            }
            if (node_min.w >= 0.0) {
                let leaf_count = u32(node_min.w);
                let leaf_first = u32(node_max.w);
                for (var offset = 0u; offset < leaf_count; offset = offset + 1u) {
                    let li = point_light_order_at(leaf_first + offset);
                    let pl_pr = params.point_lights_pos_rad[li];
                    let to_l = pl_pr.xyz - point;
                    if (abs(to_l.x) >= pl_pr.w || abs(to_l.z) >= pl_pr.w || abs(to_l.y) >= pl_pr.w) {
                        continue;
                    }
                    let pl_d2 = dot(to_l, to_l);
                    if (pl_d2 <= 1e-6 || pl_d2 >= pl_pr.w * pl_pr.w) {
                        continue;
                    }
                    let pl_dist = sqrt(pl_d2);
                    let l_dir = to_l / pl_dist;
                    let is_thin_fol = (raster_rgb.g > raster_rgb.b * 1.08 && raster_rgb.g > 0.08)
                        || (raster_rgb.r > raster_rgb.g * 1.18 && raster_rgb.b > raster_rgb.g * 1.05 && raster_rgb.r > 0.16);
                    let raw_cos = dot(pl_normal, l_dir);
                    if (!is_thin_fol && raw_cos <= -0.04) {
                        continue;
                    }
                    // Oren-Nayar rough diffuse on solid stone/wood/ground; smooth wrap on grass/thin cards.
                    let horizon_fade = clamp(1.0 + dot(normal, l_dir) * 1.45, 0.0, 1.0);
                    let on_diff = eval_oren_nayar(pl_normal, -view_dir, l_dir, roughness) * (horizon_fade * horizon_fade);
                    let pl_ndl = select(
                        on_diff,
                        clamp((raw_cos + 0.48) / 1.48, 0.18, 1.0),
                        is_thin_fol,
                    );
                    if (pl_ndl <= 0.001) {
                        continue;
                    }
                    let atten = point_light_falloff(pl_dist, pl_pr.w);
                    if (atten <= 1e-5) {
                        continue;
                    }
                    let pl_ci = params.point_lights_col_int[li];
                    let pl_kind = classify_point_light(pl_pr.w, pl_ci.rgb, pl_ci.w);
                    let pl_anim = point_light_anim(pl_pr.xyz, pl_kind, params.point_light_bvh_meta.y);
                    let eff_col = pl_ci.rgb * pl_anim.rgb * air_extinction_rgb(pl_dist) * thermal_core_to_rim(pl_kind, pl_dist, pl_pr.w);
                    let eff_int = pl_ci.w * pl_anim.a;
                    let flame_breath = select(1.0, clamp(0.86 + (pl_anim.a - 0.95) * 0.65, 0.72, 1.28), pl_kind == 0u || pl_kind == 1u);
                    let r_emit_s = clamp(pl_pr.w * 0.045, 0.20, 1.80) * flame_breath;
                    let wet_gloss = select(1.0, mix(1.0, 0.42, smoothstep(0.60, 0.92, pl_normal.y)), bits_weather);
                    let pl_rough = clamp(roughness * wet_gloss, select(0.08, 0.045, is_water), 1.0);
                    let spec_n = select(pl_normal, water_ripple_normal(point, pl_normal, params.point_light_bvh_meta.y), is_water);
                    let eff_sat = max(eff_col.r, max(eff_col.g, eff_col.b)) - min(eff_col.r, min(eff_col.g, eff_col.b));
                    let wet_fx_boost = select(1.0, 1.0 + eff_sat * 0.55, is_water || wet_gloss < 0.85);
                    // Disable high-frequency GGX spikes on grass/foliage/thin cards so they never pixelate.
                    let coat_lobe = select(
                        0.0,
                        eval_point_light_ggx(spec_n, -view_dir, l_dir, max(pl_rough * 0.45, 0.04), r_emit_s * 0.65, pl_dist) * 0.28,
                        !is_water && !is_thin_fol && pl_rough < 0.35,
                    );
                    let spec_lobe = select(
                        eval_point_light_ggx(spec_n, -view_dir, l_dir, pl_rough, r_emit_s, pl_dist) * wet_fx_boost + coat_lobe,
                        0.0,
                        is_thin_fol,
                    );
                    let k_d = max(1.0 - min(spec_lobe * 0.45, 0.65), 0.35);
                    let ies_w = point_light_ies_shape(pl_kind, l_dir);
                    let scatter_w = select(world_scatter_breakup(point), 1.0, is_water || is_thin_fol);
                    let w = eff_int * atten * ies_w * scatter_w * (pl_ndl * k_d + spec_lobe * select(0.85, 1.45, is_water));
                    let arch_boost = select(1.0, 1.25, pl_kind == 2u || pl_kind == 3u || pl_kind == 4u);
                    let p_hat = max(luminance(eff_col), 0.05) * w * arch_boost;
                    if (p_hat <= 1e-6) {
                        continue;
                    }
                    if (cand_count < 8u) {
                        exact_idxs[cand_count] = li;
                        exact_ws[cand_count] = w;
                        exact_cols[cand_count] = eff_col;
                    }
                    cand_count = cand_count + 1u;
                    // Deterministic top-2 tracking: zero floor() blocks, zero random noise, zero flicker!
                    res0_wsum = res0_wsum + p_hat;
                    res1_wsum = res1_wsum + p_hat;
                    if (p_hat > res0_phat) {
                        res1_idx = res0_idx;
                        res1_phat = res0_phat;
                        res1_col = res0_col;
                        res1_w = res0_w;
                        res0_idx = li;
                        res0_phat = p_hat;
                        res0_col = eff_col;
                        res0_w = w;
                    } else if (p_hat > res1_phat) {
                        res1_idx = li;
                        res1_phat = p_hat;
                        res1_col = eff_col;
                        res1_w = w;
                    }
                }
            } else {
                let left = node_index + 1u;
                let right = u32(node_max.w);
                light_stack[light_sp] = right;
                light_sp = light_sp + 1u;
                light_stack[light_sp] = left;
                light_sp = light_sp + 1u;
            }
        }

        if (cand_count > 0u && cand_count <= 8u) {
            for (var ci = 0u; ci < cand_count; ci = ci + 1u) {
                let idx = exact_idxs[ci];
                let pl_pr = params.point_lights_pos_rad[idx];
                let to_l = pl_pr.xyz - point;
                let pl_d2 = dot(to_l, to_l);
                let inv_pl_dist = inverseSqrt(max(pl_d2, 1e-10));
                let pl_dist = pl_d2 * inv_pl_dist;
                let l_dir = to_l * inv_pl_dist;
                var pl_vis = 1.0;
                if (bits_shadows && pl_dist > 1.8 && exact_ws[ci] > 0.025) {
                    let pl_ci_s = params.point_lights_col_int[idx];
                    let pl_kind_s = classify_point_light(pl_pr.w, pl_ci_s.rgb, pl_ci_s.w);
                    let is_area = pl_pr.w >= 14.0 || pl_kind_s == 2u || pl_kind_s == 3u;
                    let r_emit = select(clamp(pl_pr.w * 0.038, 0.18, 1.45), clamp(pl_pr.w * 0.12, 0.80, 3.60), is_area);
                    let y_spread = select(0.0, clamp(pl_pr.w * 0.08, 0.50, 2.60), is_area);
                    let l_onb = orthonormal_basis(l_dir);
                    let self_clear = clamp(pl_pr.w * 0.08, 1.4, 3.2);
                    // Continuous symmetric multi-tap disc (ZERO floor() blocks, smooth soft penumbrae!).
                    let smooth_ang = f32(idx) * 2.39996323 + f32(ci) * 1.0471975;
                    let area_taps = select(2u, 4u, is_area);
                    var vis_acc = 0.0;
                    for (var ai = 0u; ai < area_taps; ai = ai + 1u) {
                        let ang = smooth_ang + f32(ai) * (2.0 * PI / f32(area_taps));
                        let rad_s = r_emit * select(0.45, 0.78, (ai & 1u) == 0u);
                        let y_off = select(-0.32, 0.32, (ai & 1u) == 0u) * y_spread;
                        let jitter_pt = pl_pr.xyz + l_onb * vec3<f32>(cos(ang), sin(ang), 0.0) * rad_s + vec3<f32>(0.0, y_off, 0.0);
                        let j_vec = jitter_pt - ray_origin;
                        let j_dist = length(j_vec);
                        if (j_dist <= self_clear + bias || !occluded_point_light(ray_origin, j_vec / max(j_dist, 1e-4), bias * 0.5, j_dist - self_clear, pl_terrain_skip, 0u)) {
                            vis_acc = vis_acc + 1.0;
                        }
                    }
                    pl_vis = vis_acc / f32(area_taps);
                }
                pl_w_total = pl_w_total + exact_ws[ci];
                pl_w_lit = pl_w_lit + exact_ws[ci] * pl_vis;
                pl_debug_lit = pl_debug_lit + exact_cols[ci] * (exact_ws[ci] * pl_vis);
                pl_debug_shadow = pl_debug_shadow + exact_ws[ci] * (1.0 - pl_vis);
                point_lighting = point_lighting + exact_cols[ci] * (exact_ws[ci] * pl_vis * 3.25);
            }
        } else if (cand_count > 8u) {
            var r_idxs = array<u32, 2>(res0_idx, res1_idx);
            var r_wsums = array<f32, 2>(res0_wsum, res1_wsum);
            var r_phats = array<f32, 2>(res0_phat, res1_phat);
            var r_ws = array<f32, 2>(res0_w, res1_w);
            var r_cols = array<vec3<f32>, 2>(res0_col, res1_col);
            for (var ri = 0u; ri < 2u; ri = ri + 1u) {
                let idx = r_idxs[ri];
                if (idx == 0xffffffffu || r_phats[ri] <= 1e-6) {
                    continue;
                }
                let pl_pr = params.point_lights_pos_rad[idx];
                let to_l = pl_pr.xyz - point;
                let pl_d2 = dot(to_l, to_l);
                let inv_pl_dist = inverseSqrt(max(pl_d2, 1e-10));
                let pl_dist = pl_d2 * inv_pl_dist;
                let l_dir = to_l * inv_pl_dist;
                var pl_vis = 1.0;
                if (bits_shadows && pl_dist > 1.8) {
                    // Round 3 #1 & #4: Stratified area-emitter taps on ReSTIR branch + PCSS contact-hardening.
                    let r_ci_s = params.point_lights_col_int[idx];
                    let r_kind_s = classify_point_light(pl_pr.w, r_ci_s.rgb, r_ci_s.w);
                    let is_area_r = pl_pr.w >= 14.0 || r_kind_s == 2u || r_kind_s == 3u;
                    let r_emit_base = select(clamp(pl_pr.w * 0.036, 0.18, 1.40), clamp(pl_pr.w * 0.12, 0.80, 3.60), is_area_r);
                    let y_spread_r = select(0.0, clamp(pl_pr.w * 0.08, 0.45, 2.40), is_area_r);
                    let l_onb = orthonormal_basis(l_dir);
                    let self_clear = clamp(pl_pr.w * 0.08, 1.4, 3.2);
                    let smooth_ang_r = f32(idx) * 2.39996323 + f32(ri) * 1.5707963;
                    let taps_r = select(2u, 4u, is_area_r);
                    var vis_acc_r = 0.0;
                    for (var ai = 0u; ai < taps_r; ai = ai + 1u) {
                        let ang = smooth_ang_r + f32(ai) * (2.0 * PI / f32(taps_r));
                        let rad_s = r_emit_base * select(0.45, 0.78, (ai & 1u) == 0u);
                        let y_off = select(-0.32, 0.32, (ai & 1u) == 0u) * y_spread_r;
                        let jitter_pt = pl_pr.xyz + l_onb * vec3<f32>(cos(ang), sin(ang), 0.0) * rad_s + vec3<f32>(0.0, y_off, 0.0);
                        let j_vec = jitter_pt - ray_origin;
                        let j_dist = length(j_vec);
                        if (j_dist <= self_clear + bias) {
                            vis_acc_r = vis_acc_r + 1.0;
                        } else {
                            let hit_t = occluded_point_light_dist(ray_origin, j_vec / max(j_dist, 1e-4), bias * 0.5, j_dist - self_clear, pl_terrain_skip, 0u);
                            if (hit_t < 0.0) {
                                vis_acc_r = vis_acc_r + 1.0;
                            } else {
                                // Soft penumbra credit when blocker sits close to the emitter (far from receiver).
                                let penumbra = clamp(hit_t / max(j_dist, 1.0), 0.0, 1.0);
                                vis_acc_r = vis_acc_r + select(0.0, (penumbra - 0.65) * 0.55, is_area_r && penumbra > 0.65);
                            }
                        }
                    }
                    pl_vis = clamp(vis_acc_r / f32(taps_r), 0.0, 1.0);
                }
                // Balance-heuristic MIS weight with anti-firefly luminance cap.
                let other_p = select(res0_phat, res1_phat, ri == 0u);
                let mis_w = r_phats[ri] / max(r_phats[ri] + other_p, 1e-6);
                let ris_scale = min(r_wsums[ri] / max(r_phats[ri], 1e-6), 6.5) * mis_w;
                let eff_w = min(r_ws[ri] * ris_scale, 3.2);
                pl_w_total = pl_w_total + eff_w;
                pl_w_lit = pl_w_lit + eff_w * pl_vis;
                pl_debug_lit = pl_debug_lit + r_cols[ri] * (eff_w * pl_vis);
                pl_debug_shadow = pl_debug_shadow + eff_w * (1.0 - pl_vis);
                point_lighting = point_lighting + r_cols[ri] * (eff_w * pl_vis * 3.25);
            }
        }
        let pl_peak = max(point_lighting.r, max(point_lighting.g, point_lighting.b));
        if (pl_peak > 1.65) {
            let comp = 1.65 + (pl_peak - 1.65) / (1.0 + (pl_peak - 1.65) * 0.68);
            let desat = clamp((pl_peak - 1.65) * 0.22, 0.0, 0.36);
            let l_avg = dot(point_lighting, vec3<f32>(0.2126, 0.7152, 0.0722));
            point_lighting = mix(point_lighting, vec3<f32>(l_avg), desat) * (comp / pl_peak);
        }
        // Round 3 #5: Subtle albedo chromatic response so colored walls/wood/leaves react naturally to lights.
        let is_fol_tint = (raster_rgb.g > raster_rgb.b * 1.08 && raster_rgb.g > 0.08)
            || (raster_rgb.r > raster_rgb.g * 1.18 && raster_rgb.b > raster_rgb.g * 1.05 && raster_rgb.r > 0.16);
        let surf_tint = mix(vec3<f32>(1.0), clamp(raster_rgb * 2.0, vec3<f32>(0.38), vec3<f32>(1.28)), select(0.24, 0.08, is_fol_tint));
        point_lighting = min(point_lighting * surf_tint * (1.0 - fog_t), vec3<f32>(3.6));
        // Chromatic back-lit foliage/blossom subsurface glow (parity with DXR HLSL).
        let is_green_fol = raster_rgb.g > raster_rgb.b * 1.10 && raster_rgb.g > 0.10;
        let is_blos_fol = raster_rgb.r > raster_rgb.g * 1.18 && raster_rgb.b > raster_rgb.g * 1.05 && raster_rgb.r > 0.18;
        if ((is_green_fol || is_blos_fol) && luminance(point_lighting) > 0.04) {
            let f_tint = select(vec3<f32>(1.10, 0.70, 0.85), vec3<f32>(0.76, 1.08, 0.28), is_green_fol);
            let sss_dir_boost = select(0.22, 0.36, dot(view_dir, vec3<f32>(0.0, -1.0, 0.0)) > 0.2);
            sss_light = sss_light + point_lighting * f_tint * sss_dir_boost;
        }
        if (bits_gi && dist > 8.5 && luminance(point_lighting) > 0.08 && ((id.x + id.y + u32(params.frame.x)) & 7u) == 0u) {
            rc_update(point, pl_normal, dist, point_lighting * 0.55);
        }
    }
    let point_vis = select(1.0, pl_w_lit / max(pl_w_total, 1e-5), pl_w_total > 1e-4);
    let point_shadow_mod = select(1.0, 1.0 - clamp(pl_w_total, 0.0, 0.5) * (1.0 - point_vis), pl_shadows_enabled && pl_w_total > 1e-4);

    if (params.restir.x > 0.5 && bits_gi && max_bounces >= 1u && params.tuning.w > 0.0 && gi_fade > 0.01) {
        restir_reuse_history(
            &restir_current, point, normal, ray_origin, bias, dist,
            id.xy, extent, previous_base, &state
        );
        let selected_sky = restir_current.receiver_normal_flags.w < 0.0;
        var selected_dir = vec3<f32>(0.0, 1.0, 0.0);
        if (selected_sky) {
            selected_dir = normalize(restir_current.sample_pos_weight.xyz);
        } else {
            selected_dir = normalize(restir_current.sample_pos_weight.xyz - point);
        }
        let selected_cosine = max(dot(normal, selected_dir), 0.0);
        let selected_target = luminance(restir_current.radiance_m.xyz) * selected_cosine;
        if (restir_current.radiance_m.w > 0.0 && selected_target > 1e-5) {
            let normalisation = restir_current.sample_pos_weight.w
                / max(restir_current.radiance_m.w * selected_target, 1e-5);
            // The path sample stores the cosine-weighted Monte Carlo estimate
            // (Li * BRDF / pdf), which has the receiver cosine cancelled by the
            // cosine-hemisphere proposal. ReSTIR's target still contains cos(theta),
            // so restore it in the selected integrand before dividing by that target.
            let gi_estimate = restir_current.radiance_m.xyz * normalisation;
            accum_gi = gi_estimate * (f32(samples) * selected_cosine);
        } else {
            accum_gi = vec3<f32>(0.0);
        }
        restir_reservoirs[reservoir_index] = restir_current;
    } else {
        restir_clear(reservoir_index);
    }

    let inv = 1.0 / f32(samples);
    let avg_shadow = accum_shadow * inv;
    let avg_open = accum_open * inv;
    let water_ndv = max(dot(normal, -view_dir), 0.0);
    let water_edge_w = select(0.0, pow(1.0 - water_ndv, 3.0) * (1.0 - fog_t), is_water);
    let water_sss_glow = mix(vec3<f32>(0.03, 0.09, 0.12), vec3<f32>(0.12, 0.16, 0.14), sun_strength) * water_edge_w * 0.38;
    let avg_refl = accum_reflection * inv + point_light_halos + water_sss_glow;
    let bent_normal = select(normal, normalize(accum_bent_n), dot(accum_bent_n, accum_bent_n) > 1e-4);
    let avg_refl_dist = accum_refl_dist * inv;
    let cavity_boost = mix(1.22, 1.0, clamp(avg_open, 0.0, 1.0));
    var avg_gi = accum_gi * (inv * cavity_boost) + sss_light;

    // Enhancement #8: Ray-Traced Moonlit Night Sky & Starlight Hemispherical Bounce.
    let walker_center_y = params.sun_colour.w;
    let walker_ground_receiver = point.y < walker_center_y && normal.y > 0.55;
    if (bits_moonlit_night && !is_water && sun_strength < 0.35 && fog_t < 0.94 && (!is_walker_surface(point) || walker_ground_receiver)) {
        let night_w = 1.0 - smoothstep(0.05, 0.35, sun_strength);
        let sky_up = clamp(bent_normal.y * 0.65 + 0.35, 0.0, 1.0);
        let moon_align = clamp(dot(bent_normal, params.sun_dir.xyz), 0.0, 1.0) * 0.55 + 0.45;
        let night_sky = min(sample_sky_env(bent_normal), vec3<f32>(0.45, 0.55, 0.75));
        let moon_bounce = mix(vec3<f32>(0.035, 0.055, 0.105), night_sky * 0.35 + vec3<f32>(0.03, 0.05, 0.09), 0.5);
        let open_gate = avg_open * avg_open;
        avg_gi = avg_gi + moon_bounce * (night_w * sky_up * moon_align * open_gate * (1.0 - fog_t));
    }

    // Enhancement #19: Ray-Traced Shadowed Rain & Snow Lighting.
    if (bits_weather && dist < 80.0) {
        let precip_luma = luminance(raster_rgb);
        if (precip_luma > 0.45 && abs(normal.y) < 0.75) {
            let p_vis = select(1.0, avg_shadow, bits_shadows);
            let pl_glow = point_lighting * 0.45;
            avg_gi = avg_gi + (params.sun_colour.xyz * (p_vis * sun_strength * 0.14) + pl_glow) * (1.0 - clamp(dist / 80.0, 0.0, 1.0));
        }
    }

    var out_rgb = vec3<f32>(0.0);
    var out_lf = 1.0;
    if (layered) {
        let sun_e = max(luminance(params.sun_colour.xyz), 0.0) * n_dot_l;
        let amb_e = max(luminance(params.ambient.xyz) * params.tuning.z, 0.005);
        let sun_f = clamp(sun_e / max(sun_e + amb_e, 1e-4), 0.0, 1.0);
        let amb_f = 1.0 - sun_f;
        let amb_base = max(amb_f, mix(0.32, 0.42, sun_strength));
        let sun_base = 1.0 - amb_base;
        let v_sun = select(1.0, avg_shadow, bits_shadows);
        // Enhancement #7 & #16: Bent-normal sky alignment + deep interior sky-portal falloff.
        let sky_portal_vis = select(1.0, mix(0.76, 1.0, gi_sky_hits / max(gi_total_rays, 1.0)), gi_total_rays > 0.5);
        let bent_sky = mix(0.92, 1.0, clamp(bent_normal.y * 0.5 + 0.5, 0.0, 1.0));
        let v_ao = select(1.0, avg_open * bent_sky * sky_portal_vis, bits_ao);
        let gi_active = bits_gi && !is_water && max_bounces >= 1u && params.tuning.w > 0.0 && gi_fade > 0.01;
        let amb_keep = select(1.0, mix(1.0, 0.30, gi_fade), gi_active);
        let night_dark_scale = mix(0.24, 1.0, smoothstep(0.0, 0.30, sun_strength));
        let separated_lf = (amb_base * v_ao * amb_keep * night_dark_scale + sun_base * v_sun) * point_shadow_mod;
        out_lf = mix(separated_lf, 1.0, fog_t);
        let mie_align = clamp(dot(view_dir, params.sun_dir.xyz) * 0.5 + 0.5, 0.0, 1.0);
        let mie_tint = mix(vec3<f32>(0.95, 0.98, 1.05), vec3<f32>(1.06, 1.00, 0.93), mie_align * mie_align);
        let aerial_w = smoothstep(45.0, 220.0, dist) * 0.32;
        let tinted_gi = avg_gi * mix(vec3<f32>(1.0), mie_tint, aerial_w);
        // Attenuate every additive RT contribution by eye-distance transmittance.
        out_rgb = (tinted_gi + point_lighting) * (1.0 - fog_t);
    } else {
        let direct = select(vec3<f32>(0.0), params.sun_colour.xyz * (n_dot_l * avg_shadow), bits_lighting);
        let ambient = params.ambient.xyz * (avg_open * params.tuning.z);
        let relit = raster_rgb * (direct + ambient + avg_gi + point_lighting) + point_light_halos;
        // Raster fog blends in the client's encoded colour space. Convert
        // the RT-lit linear result, blend with the encoded fog bytes, then
        // return to linear so the final target matches the raster pass.
        out_rgb = srgb_to_linear(mix(linear_to_srgb(relit), params.fog_colour.xyz, fog_t));
        out_lf = 1.0;
    }

    var store_refl = avg_refl;
    if (debug_mode == 1u) {
        out_rgb = raster_rgb;
        out_lf = 1.0;
        store_refl = vec3<f32>(0.0);
    } else if (debug_mode == 2u) {
        out_rgb = vec3<f32>(avg_shadow);
        out_lf = 1.0;
        store_refl = vec3<f32>(0.0);
    } else if (debug_mode == 3u) {
        out_rgb = vec3<f32>(avg_open);
        out_lf = 1.0;
        store_refl = vec3<f32>(0.0);
    } else if (debug_mode == 4u) {
        out_rgb = avg_gi;
        out_lf = 1.0;
        store_refl = vec3<f32>(0.0);
    } else if (debug_mode == 5u) {
        out_rgb = avg_refl;
        out_lf = 1.0;
        store_refl = vec3<f32>(0.0);
    } else if (debug_mode == 6u) {
        out_rgb = pl_debug_lit * 2.0 + vec3<f32>(0.55, 0.04, 0.14) * clamp(pl_debug_shadow * 2.5, 0.0, 1.0);
        out_lf = 1.0;
        store_refl = vec3<f32>(0.0);
    } else if (debug_mode == 7u) {
        var occ_kind = 0.0;
        if (is_water) {
            occ_kind = 1.0;
        } else {
            let ph = closest_hit(params.eye.xyz, view_dir, 0.1, params.lens.y);
            if (ph.index != 0xffffffffu) {
                occ_kind = tris[ph.index].a.w;
            }
        }
        out_rgb = kind_colour(occ_kind);
        out_lf = 1.0;
        store_refl = vec3<f32>(0.0);
    } else if (debug_mode == 8u) {
        var rkind = 0.0;
        if (is_water && roughness <= params.effects.x) {
            let rdir = reflect(view_dir, normal);
            let rh = closest_hit(ray_origin, rdir, bias, params.lens.y);
            if (rh.index != 0xffffffffu) {
                rkind = tris[rh.index].a.w;
            }
        }
        out_rgb = kind_colour(rkind);
        out_lf = 1.0;
        store_refl = vec3<f32>(0.0);
    } else if (debug_mode == 9u) {
        let sun_e = max(luminance(params.sun_colour.xyz), 0.0) * n_dot_l;
        let amb_e = max(luminance(params.ambient.xyz) * params.tuning.z, 0.05);
        let sun_f = clamp(sun_e / max(sun_e + amb_e, 1e-4), 0.0, 1.0);
        out_rgb = vec3<f32>(sun_f, avg_shadow, sun_f * avg_shadow);
        out_lf = 1.0;
        store_refl = vec3<f32>(0.0);
    } else if (debug_mode == 10u) {
        // Foliage debug: visualise tree/leaf geometry and alpha-mask coverage.
        //   R = primary hit alpha coverage (1 = solid leaf, 0 = no leaf)
        //   G = shadow occluder foliage (1 = leaf blocks sun)
        //   B = reflection-hit foliage (1 = reflection hits leaf)
        var primary_leaf = 0.0;
        var shadow_leaf = 0.0;
        var refl_leaf = 0.0;

        let ph = closest_hit(params.eye.xyz, view_dir, 0.1, params.lens.y);
        if (ph.index != 0xffffffffu) {
            let raw_lo = bitcast<u32>(tris[ph.index].c.w);
            let raw_hi = bitcast<u32>(tris[ph.index].n.w);
            if ((raw_lo | raw_hi) != 0u) {
                let lo25 = unpack_alpha_mask25(tris[ph.index].c.w);
                let hi24 = unpack_alpha_mask25(tris[ph.index].n.w);
                var total_bits = 0u;
                for (var b = 0u; b < 25u; b = b + 1u) {
                    total_bits = total_bits + ((lo25 >> b) & 1u);
                }
                for (var b = 0u; b < 24u; b = b + 1u) {
                    total_bits = total_bits + ((hi24 >> b) & 1u);
                }
                primary_leaf = clamp(f32(total_bits) / 49.0, 0.0, 1.0);
            }
        }

        if (bits_shadows && n_dot_l > 0.02) {
            let sh = closest_hit(point + normal * bias, params.sun_dir.xyz, bias * 0.5, params.lens.y);
            if (sh.index != 0xffffffffu) {
                let s_lo = bitcast<u32>(tris[sh.index].c.w);
                let s_hi = bitcast<u32>(tris[sh.index].n.w);
                if ((s_lo | s_hi) != 0u) {
                    shadow_leaf = 1.0;
                }
            }
        }

        if (is_water && roughness <= params.effects.x) {
            let rdir = reflect(view_dir, normal);
            let rh = closest_hit(ray_origin, rdir, bias, params.lens.y);
            if (rh.index != 0xffffffffu) {
                let r_lo = bitcast<u32>(tris[rh.index].c.w);
                let r_hi = bitcast<u32>(tris[rh.index].n.w);
                if ((r_lo | r_hi) != 0u) {
                    refl_leaf = 1.0;
                }
            }
        }

        out_rgb = vec3<f32>(primary_leaf, shadow_leaf, refl_leaf);
        out_lf = 1.0;
        store_refl = vec3<f32>(0.0);
    }

    if (is_water && debug_mode_early == 0u) {
        out_rgb = vec3<f32>(0.0);
        out_lf = 1.0;
    }
    // Sanitize NaN/Inf/negative spikes so temporal accumulation and bloom never flash black/white.
    let safe_rgb = select(vec3<f32>(0.0), clamp(out_rgb, vec3<f32>(0.0), vec3<f32>(12.0)), (out_rgb == out_rgb));
    let safe_lf = select(1.0, clamp(out_lf, 0.0, 1.0), out_lf == out_lf);
    let safe_refl = select(vec3<f32>(0.0), clamp(store_refl, vec3<f32>(0.0), vec3<f32>(10.0)), (store_refl == store_refl));
    store_refl = safe_refl;
    textureStore(out_colour, ip, vec4<f32>(safe_rgb, safe_lf));
    textureStore(out_guide, ip, vec4<f32>(avg_open, dist / params.lens.y, avg_shadow, roughness));
    textureStore(out_reflection, ip, vec4<f32>(store_refl, avg_refl_dist / params.lens.y));
    textureStore(out_normals, ip, vec4<f32>(normal, roughness));
    if (params.point_light_meta.z > 0.5) {
        textureStore(out_albedo, ip, dlss_material_guide(point, view_dir, dist, is_water));
    }
}
"#;

/// The denoiser shader: a temporal accumulation pass and one à-trous iteration.
pub const DENOISE_SHADER: &str = r#"
struct Params {
    extent: vec4<f32>,
    weights: vec4<f32>,
    misc: vec4<f32>,
    frame: vec4<f32>,
    inv_vp: mat4x4<f32>,
    prev_vp: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> params: Params;
// Colour, guide, reflection, motion, depth of the current frame.
@group(0) @binding(1) var src_colour: texture_2d<f32>;
@group(0) @binding(2) var src_guide: texture_2d<f32>;
@group(0) @binding(3) var src_reflection: texture_2d<f32>;
@group(0) @binding(4) var src_motion: texture_2d<f32>;
@group(0) @binding(11) var src_motion_coverage: texture_2d<f32>;
@group(0) @binding(5) var src_depth: texture_depth_2d;
// History: accumulated colour and moments. The moments carry `depth` in `.z`
// and the history length in `.w`, so the temporal and atrous passes need only
// one history pair each.
@group(0) @binding(6) var history_colour: texture_2d<f32>;
@group(0) @binding(7) var history_moments: texture_2d<f32>;
// World-space normal (.xyz) + roughness (.w) from the trace pass.
@group(0) @binding(8) var src_normals: texture_2d<f32>;
// Destinations.
@group(0) @binding(9) var out_colour: texture_storage_2d<rgba16float, write>;
@group(0) @binding(10) var out_moments: texture_storage_2d<rgba16float, write>;

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Map a render-extent pixel to the ray-grid texel coordinate.
fn grid_coord(pixel: vec2<i32>, render_size: vec2<i32>, grid_dim: vec2<u32>) -> vec2<i32> {
    let g = vec2<f32>(grid_dim);
    let mapped = (vec2<f32>(pixel) + vec2<f32>(0.5)) / vec2<f32>(render_size) * g;
    return vec2<i32>(clamp(mapped, vec2<f32>(0.0), g - vec2<f32>(1.0)));
}

const MAX_HISTORY_REPROJECTION_PIXELS: f32 = 64.0;

struct ReprojectResult {
    colour: vec3<f32>,
    light_factor: f32,
    moments: vec2<f32>,
    length: f32,
    source_delta: vec2<f32>,
};

// Phase 7: Reproject using explicit object motion where written (`mv.z >= 0.5`,
// e.g. weather_gpu), and full-frame `prev_vp * inv_vp` camera reprojection for
// all static world geometry (terrain, buildings, models, trees, water). Rejects
// disocclusions with a strict 5% relative depth threshold against `prev_ndc.z`.
fn reproject(pixel: vec2<i32>, size: vec2<i32>, current_depth: f32) -> ReprojectResult {
    var empty: ReprojectResult;
    empty.colour = vec3<f32>(0.0);
    empty.light_factor = 1.0;
    empty.moments = vec2<f32>(0.0);
    empty.length = 0.0;
    empty.source_delta = vec2<f32>(0.0);

    if (current_depth <= 0.0) {
        return empty;
    }

    // Opt #15: Skip full-screen src_motion fetch when no dynamic weather/object MVs were written.
    var source = vec2<f32>(pixel) + vec2<f32>(0.5);
    var expected_prev_depth = current_depth;
    var used_obj_mv = false;
    if (params.misc.w < 1.5) {
        let mv = textureLoad(src_motion, pixel, 0);
        let coverage = textureLoad(src_motion_coverage, pixel, 0).x;
        if (coverage >= 0.5) {
            source = source - mv.xy;
            used_obj_mv = true;
        }
    }
    if (!used_obj_mv) {
        let uv = (vec2<f32>(pixel) + vec2<f32>(0.5)) / vec2<f32>(size);
        let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
        // `params.prev_vp` holds pre-multiplied `prev_vp * inv_vp` (1 mat4 mul instead of 2).
        let prev_clip = params.prev_vp * vec4<f32>(ndc, current_depth, 1.0);
        if (abs(prev_clip.w) <= 1e-5) {
            return empty;
        }
        let prev_ndc = prev_clip.xyz / prev_clip.w;
        let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
        source = prev_uv * vec2<f32>(size);
        expected_prev_depth = prev_ndc.z;
    }

    // A valid depth match is not sufficient when the camera or object moved
    // far enough that the old pixel belongs to a different part of the image.
    // Discard long reprojections rather than dragging distant history across
    // the screen during fast flight; the current ray sample remains usable.
    let source_delta = source - (vec2<f32>(pixel) + vec2<f32>(0.5));
    if dot(source_delta, source_delta) > MAX_HISTORY_REPROJECTION_PIXELS * MAX_HISTORY_REPROJECTION_PIXELS {
        return empty;
    }
    if (source.x < 0.0 || source.y < 0.0 || source.x >= f32(size.x) || source.y >= f32(size.y)) {
        return empty;
    }
    if (expected_prev_depth <= 0.0) {
        return empty;
    }

    // Bilinear history sampling in texel-centre coordinates. Reject each tap
    // independently against its stored depth so interpolation never pulls
    // colour across a disocclusion or a foreground/background boundary.
    let sample_pos = source - vec2<f32>(0.5);
    let base = vec2<i32>(floor(sample_pos));
    let fraction = fract(sample_pos);
    var colour_sum = vec3<f32>(0.0);
    var light_factor_sum = 0.0;
    var moments_sum = vec2<f32>(0.0);
    var length_sum = 0.0;
    var weight_sum = 0.0;
    for (var dy = 0; dy <= 1; dy = dy + 1) {
        for (var dx = 0; dx <= 1; dx = dx + 1) {
            let offset = vec2<i32>(dx, dy);
            let tap = clamp(base + offset, vec2<i32>(0), size - vec2<i32>(1));
            let tap_m = textureLoad(history_moments, tap, 0);
            let depth_error = abs(tap_m.z - expected_prev_depth) / max(expected_prev_depth, 1e-3);
            if (tap_m.z <= 0.0 || depth_error > 0.05) {
                continue;
            }
            let wx = select(1.0 - fraction.x, fraction.x, dx == 1);
            let wy = select(1.0 - fraction.y, fraction.y, dy == 1);
            let weight = wx * wy;
            let tap_colour = textureLoad(history_colour, tap, 0);
            colour_sum += tap_colour.rgb * weight;
            light_factor_sum += tap_colour.a * weight;
            moments_sum += tap_m.xy * weight;
            length_sum += tap_m.w * weight;
            weight_sum += weight;
        }
    }
    if (weight_sum <= 1e-4) {
        return empty;
    }
    let inv_weight = 1.0 / weight_sum;
    var out: ReprojectResult;
    out.colour = colour_sum * inv_weight;
    out.light_factor = light_factor_sum * inv_weight;
    out.moments = moments_sum * inv_weight;
    out.length = length_sum * inv_weight;
    // Measure motion in render pixels. Water reflections are view-dependent
    // signals, so surface reprojection becomes less trustworthy as the camera
    // moves the reflecting surface farther across the screen.
    out.source_delta = source_delta;
    return out;
}

@compute @workgroup_size(8, 8, 1)
fn temporal_pass(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<i32>(i32(params.extent.x), i32(params.extent.y));
    let pixel = vec2<i32>(i32(id.x), i32(id.y));
    if (id.x >= u32(size.x) || id.y >= u32(size.y)) {
        return;
    }
    let gdim = textureDimensions(src_colour);
    let gmax = vec2<i32>(i32(gdim.x) - 1, i32(gdim.y) - 1);
    let gp = grid_coord(pixel, size, gdim);
    let cur_raw = textureLoad(src_colour, gp, 0);
    // Boost #15: Skip loading src_reflection on matte land pixels (saves 8 RGBA16F loads/px).
    let is_glossy = textureLoad(src_normals, gp, 0).w <= 0.12;
    var current = cur_raw.rgb;
    if (is_glossy) {
        current = current + textureLoad(src_reflection, gp, 0).rgb;
    }
    let current_lf = cur_raw.a;
    let depth = textureLoad(src_depth, pixel, 0);
    if (depth <= 1e-6) {
        textureStore(out_colour, pixel, vec4<f32>(current, current_lf));
        textureStore(out_moments, pixel, vec4<f32>(0.0, 0.0, depth, 1.0));
        return;
    }
    // Boost #16: Pass already-loaded depth into reproject (saves 1 full-screen Depth32F fetch).
    let prev = reproject(pixel, size, depth);
    // Water's reflected scene moves independently from the water surface.
    // A short cap prevents stale mirror content from surviving many frames.
    let history_cap = select(params.misc.z, min(params.misc.z, 6.0), is_glossy);
    let n = min(prev.length, history_cap);
    let valid = params.misc.w > 0.5 && n > 0.0;
    var blended = current;
    var blended_lf = current_lf;
    var history_length = 1.0;
    var m1 = luminance(current);
    var m2 = m1 * m1;
    if (valid) {
        // Local 3x3 mean and standard deviation in ray-grid space for variance clamping.
        var sum = current;
        var sum_sq = current * current;
        var sum_lf = current_lf;
        var sum_lf_sq = current_lf * current_lf;
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                if (dx == 0 && dy == 0) {
                    continue;
                }
                let p = clamp(gp + vec2<i32>(dx, dy), vec2<i32>(0), gmax);
                let raw = textureLoad(src_colour, p, 0);
                let tap_is_glossy = textureLoad(src_normals, p, 0).w <= 0.12;
                var c = raw.rgb;
                if (tap_is_glossy) {
                    c = c + textureLoad(src_reflection, p, 0).rgb;
                }
                sum = sum + c;
                sum_sq = sum_sq + c * c;
                sum_lf = sum_lf + raw.a;
                sum_lf_sq = sum_lf_sq + raw.a * raw.a;
            }
        }
        let inv9 = 1.0 / 9.0;
        let mean = sum * inv9;
        let stddev = sqrt(max(sum_sq * inv9 - mean * mean, vec3<f32>(0.0))) * params.weights.w;
        // Water reflections are stochastic one-sample signals, but fully
        // bypassing the neighbourhood clamp lets stale reflected edges smear
        // across the moving surface. Use a wider clamp for water while keeping
        // the tighter variance clamp for diffuse lighting.
        let water_clamp_radius = max(stddev * 2.0, vec3<f32>(0.08));
        let history = select(
            clamp(prev.colour, mean - stddev, mean + stddev),
            clamp(prev.colour, mean - water_clamp_radius, mean + water_clamp_radius),
            is_glossy,
        );
        let current_clamped = min(current, mean * 1.75 + vec3<f32>(0.12));
        let mean_lf = sum_lf * inv9;
        let std_lf = sqrt(max(sum_lf_sq * inv9 - mean_lf * mean_lf, 0.0)) * params.weights.w;
        let history_lf = clamp(prev.light_factor, mean_lf - std_lf, mean_lf + std_lf);
        // Increase water's current-frame contribution with reprojection
        // distance. This approximates reflected-point motion without tracing
        // an additional reflected world position through the previous VP.
        let water_motion_alpha = clamp(length(prev.source_delta) * 0.12, 0.0, 1.0);
        let alpha = max(
            max(1.0 / (n + 1.0), params.extent.w),
            select(0.0, water_motion_alpha, is_glossy),
        );
        blended = mix(history, current_clamped, alpha);
        blended_lf = clamp(mix(history_lf, current_lf, alpha), 0.0, 1.0);
        history_length = min(n + 1.0, history_cap);
        let lum = luminance(blended);
        m1 = mix(prev.moments.x, lum, alpha);
        m2 = mix(prev.moments.y, lum * lum, alpha);
    } else {
        // SVGF spatial variance fallback on disoccluded pixels (history_len == 1):
        // estimate luminance moments from 3x3 ray-grid neighborhood so à-trous immediately
        // filters disocclusion noise cleanly without waiting 4 frames.
        var l_sum = m1;
        var l2_sum = m2;
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                if (dx == 0 && dy == 0) {
                    continue;
                }
                let p = clamp(gp + vec2<i32>(dx, dy), vec2<i32>(0), gmax);
                let raw = textureLoad(src_colour, p, 0);
                let tap_is_glossy = textureLoad(src_normals, p, 0).w <= 0.12;
                var c = raw.rgb;
                if (tap_is_glossy) {
                    c = c + textureLoad(src_reflection, p, 0).rgb;
                }
                let l = luminance(c);
                l_sum = l_sum + l;
                l2_sum = l2_sum + l * l;
            }
        }
        m1 = l_sum * (1.0 / 9.0);
        m2 = l2_sum * (1.0 / 9.0);
    }
    textureStore(out_colour, pixel, vec4<f32>(blended, blended_lf));
    textureStore(out_moments, pixel, vec4<f32>(m1, m2, depth, history_length));
}

fn variance_of(moments: vec4<f32>) -> f32 {
    let length = moments.w;
    let variance = max(moments.y - moments.x * moments.x, 0.0);
    let bias = select(1.0, 1.0 / max(sqrt(length), 0.25), length > 0.0);
    return max(variance * bias, params.misc.y);
}

fn normal_at_scaled(pixel: vec2<i32>, grid_scale: vec2<f32>, gmax: vec2<f32>) -> vec3<f32> {
    // Opt #17: src_normals is already unit-length from gbuf_prep/trace_pass (zero sqrt/div in 3x3 loop).
    let gp = vec2<i32>(clamp((vec2<f32>(pixel) + vec2<f32>(0.5)) * grid_scale, vec2<f32>(0.0), gmax));
    return textureLoad(src_normals, gp, 0).xyz;
}

fn kernel_weight(d: i32) -> f32 {
    if (d == 0) { return 0.5; }
    return 0.25;
}

@compute @workgroup_size(8, 8, 1)
fn atrous_pass(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2<i32>(i32(params.extent.x), i32(params.extent.y));
    let pixel = vec2<i32>(i32(id.x), i32(id.y));
    if (id.x >= u32(size.x) || id.y >= u32(size.y)) {
        return;
    }
    let ndim = vec2<f32>(textureDimensions(src_normals));
    let grid_scale = ndim / vec2<f32>(size);
    let gmax = ndim - vec2<f32>(1.0);
    let centre_depth = textureLoad(src_depth, pixel, 0);
    if (centre_depth <= 1e-6) {
        textureStore(out_colour, pixel, textureLoad(history_colour, pixel, 0));
        textureStore(out_moments, pixel, textureLoad(history_moments, pixel, 0));
        return;
    }
    let centre_gp = vec2<i32>(clamp(
        (vec2<f32>(pixel) + vec2<f32>(0.5)) * grid_scale,
        vec2<f32>(0.0),
        gmax
    ));
    let centre_normal_data = textureLoad(src_normals, centre_gp, 0);
    let centre_normal = centre_normal_data.xyz;
    let centre_moments = textureLoad(history_moments, pixel, 0);
    let centre_variance = variance_of(centre_moments);
    let step = i32(params.misc.x);
    let history_cap = select(
        params.misc.z,
        min(params.misc.z, 6.0),
        centre_normal_data.w <= 0.12
    );
    let centre_raw = textureLoad(history_colour, pixel, 0);
    // Once temporal history has converged and variance is near its floor, the
    // final (step >= 4) spatial pass cannot materially improve the pixel. Copy
    // its previous-pass value directly instead of fetching the 3x3 neighbourhood.
    if (step >= 4
        && centre_moments.w >= history_cap
        && centre_variance <= max(params.misc.y * 4.0, 1e-4)) {
        textureStore(out_colour, pixel, centre_raw);
        textureStore(out_moments, pixel, centre_moments);
        return;
    }
    // History-length adaptive filtering: when camera rotates and pixels are newly
    // disoccluded (`history_len < 4`), relax luminance & light-factor edge weights
    // within strict depth/normal bounds to eliminate rotation noise, then snap
    // razor-sharp as soon as temporal history converges.
    let disocc = 1.0 - clamp((centre_moments.w - 1.0) / 3.0, 0.0, 1.0);
    let inv_sigma = (1.0 / max(params.weights.x * sqrt(centre_variance), 1e-6)) * mix(0.35, 0.18, disocc);
    let lf_edge_k = mix(4.5, 2.5, disocc);
    let inv_centre_depth = 1.0 / max(centre_depth, 1e-3);
    let inv_depth_denom = 1.0 / max(params.weights.z * max(abs(centre_depth), 1e-3), 1e-6);
    let centre = centre_raw.rgb;
    let centre_lum = luminance(centre);

    // Fast 3x3 à-trous kernel (2.78x fewer texture fetches than 5x5).
    let w0 = 0.25;
    var sum = centre * w0;
    var weight_sum = w0;
    var sum_lf = centre_raw.a * w0;
    var weight_sum_lf = w0;
    var moment1 = centre_moments.x * w0;
    var moment2 = centre_moments.y * w0;
    let filter_lf = step <= 2;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        let wy = kernel_weight(dy);
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let p = pixel + vec2<i32>(dx * step, dy * step);
            if (p.x < 0 || p.y < 0 || p.x >= size.x || p.y >= size.y) {
                continue;
            }
            let d1 = textureLoad(src_depth, p, 0);
            if (d1 <= 0.0 || abs(centre_depth - d1) * inv_centre_depth > 0.05) {
                continue;
            }
            // Opt #18: Fast rational decay 1/(1+x+0.5*x^2) replaces transcendental exp() in 3x3 à-trous loop.
            let xd = abs(centre_depth - d1) * inv_depth_denom;
            let wd = 1.0 / (1.0 + xd + 0.5 * xd * xd);
            if (wd < 1e-4) {
                continue;
            }
            let n1 = normal_at_scaled(p, grid_scale, gmax);
            let ndot = dot(centre_normal, n1);
            // Zero-visual-cost Perf Boost: reject grazing/corner taps before loading colour & moments.
            if (ndot <= 0.42) {
                continue;
            }
            let curved_seam = smoothstep(0.55, 0.88, ndot);
            let n2 = ndot * ndot;
            let n4 = n2 * n2;
            let wn = curved_seam * curved_seam * (n4 * n4);
            if (wn < 1e-4) {
                continue;
            }
            let sample_raw = textureLoad(history_colour, p, 0);
            let sample = sample_raw.rgb;
            let base_w = wy * kernel_weight(dx) * wn * wd;
            let xl = abs(centre_lum - luminance(sample)) * inv_sigma;
            let w_rgb = base_w / (1.0 + xl + 0.5 * xl * xl);
            if (w_rgb > 1e-6) {
                sum = sum + sample * w_rgb;
                weight_sum = weight_sum + w_rgb;
                if (step < 2) {
                    let moments = textureLoad(history_moments, p, 0);
                    moment1 = moment1 + moments.x * w_rgb;
                    moment2 = moment2 + moments.y * w_rgb;
                }
            }
            if (filter_lf && ndot > 0.88) {
                let xlf = abs(centre_raw.a - sample_raw.a) * lf_edge_k;
                let w_lf = base_w / (1.0 + xlf + 0.5 * xlf * xlf);
                if (w_lf > 1e-6) {
                    sum_lf = sum_lf + sample_raw.a * w_lf;
                    weight_sum_lf = weight_sum_lf + w_lf;
                }
            }
        }
    }
    let inv_w = 1.0 / weight_sum;
    let out_lf = select(centre_raw.a, sum_lf / weight_sum_lf, filter_lf);
    textureStore(out_colour, pixel, vec4<f32>(sum * inv_w, out_lf));
    let out_m1 = select(centre_moments.x, moment1 * inv_w, step < 2);
    let out_m2 = select(centre_moments.y, moment2 * inv_w, step < 2);
    textureStore(out_moments, pixel, vec4<f32>(out_m1, out_m2, centre_moments.z, centre_moments.w));
}
"#;

/// Fullscreen sampling shader used to present the denoised output.
const BLIT_SHADER: &str = r#"
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_samp: sampler;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) idx: u32) -> VOut {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    var out: VOut;
    let xy = p[idx];
    out.pos = vec4<f32>(xy, 0.0, 1.0);
    out.uv = vec2<f32>(xy.x * 0.5 + 0.5, 0.5 - xy.y * 0.5);
    return out;
}

@fragment
fn fs(i: VOut) -> @location(0) vec4<f32> {
    return vec4<f32>(textureSampleLevel(src_tex, src_samp, i.uv, 0.0).rgb, 1.0);
}
"#;

/// Fullscreen layered composite shader (Phase 6): depth-aware and normal-aware
/// 3x3 joint bilateral upsampling of Raywatcher's denoised lighting layer
/// (`src_rt`) onto the untouched full-resolution raster world render
/// (`src_raster`). Replaces raw bilinear sampling so shadow/AO/GI edges snap
/// cleanly to full-resolution building and terrain silhouettes without bleeding
/// across depth discontinuities.
const COMPOSITE_SHADER: &str = r#"
@group(0) @binding(0) var src_raster: texture_2d<f32>;
@group(0) @binding(1) var src_rt: texture_2d<f32>;
@group(0) @binding(2) var src_samp: sampler;
@group(0) @binding(3) var src_depth: texture_depth_2d;
@group(0) @binding(4) var src_normals: texture_2d<f32>;
@group(0) @binding(5) var src_reflection: texture_2d<f32>;
@group(0) @binding(6) var<uniform> comp_params: vec4<f32>;
@group(0) @binding(7) var<uniform> comp_extent: vec4<f32>;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) idx: u32) -> VOut {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    var out: VOut;
    let xy = p[idx];
    out.pos = vec4<f32>(xy, 0.0, 1.0);
    out.uv = vec2<f32>(xy.x * 0.5 + 0.5, 0.5 - xy.y * 0.5);
    return out;
}

fn load_unit_normal(coord: vec2<i32>) -> vec3<f32> {
    let n = textureLoad(src_normals, coord, 0).xyz;
    let len = length(n);
    return select(vec3<f32>(0.0, 1.0, 0.0), n / len, len > 1e-4);
}

@fragment
fn fs(i: VOut) -> @location(0) vec4<f32> {
    let rdim = vec2<i32>(textureDimensions(src_raster));
    let ddim = vec2<i32>(textureDimensions(src_depth));
    let rt_dim = vec2<i32>(textureDimensions(src_rt));
    let ndim = vec2<i32>(textureDimensions(src_normals));

    // Destination may be the render-extent target or the display-extent present
    // target when DLSS RR is the upscaler. Map the destination pixel back to the
    // render extent for raster and guide loads; RR output is already at display
    // extent and is read at the destination pixel directly.
    let out_px = clamp(vec2<i32>(i.pos.xy), vec2<i32>(0), vec2<i32>(comp_extent.xy) - vec2<i32>(1));
    let out_uv = (vec2<f32>(out_px) + vec2<f32>(0.5)) / max(comp_extent.xy, vec2<f32>(1.0));
    let raster_px = clamp(
        vec2<i32>(out_uv * vec2<f32>(rdim)),
        vec2<i32>(0),
        rdim - vec2<i32>(1),
    );
    let px = select(
        raster_px,
        clamp(out_px, vec2<i32>(0), rt_dim - vec2<i32>(1)),
        comp_extent.z > 0.5,
    );
    let raster = textureLoad(src_raster, raster_px, 0);

    let dpx = clamp(
        vec2<i32>(i.uv * vec2<f32>(ddim)),
        vec2<i32>(0),
        ddim - vec2<i32>(1),
    );
    let z_center = textureLoad(src_depth, dpx, 0);
    // Sky is already passed through by the reconstruction prep stage. Keep
    // that exact result when this compositor is only restoring native water.
    if (z_center <= 0.0) {
        return select(raster, textureLoad(src_rt, px, 0), comp_params.y > 0.5);
    }

    let n_center_coord = clamp(
        vec2<i32>(i.uv * vec2<f32>(ndim)),
        vec2<i32>(0),
        ndim - vec2<i32>(1),
    );
    let norm_raw = textureLoad(src_normals, n_center_coord, 0);
    let n_len = length(norm_raw.xyz);
    let n_center = select(vec3<f32>(0.0, 1.0, 0.0), norm_raw.xyz / n_len, n_len > 1e-4);
    let center_roughness = norm_raw.w;
    let is_water = center_roughness <= 0.12;
    // Keep the native water byte-for-byte unless an RT reflection was actually
    // traced. In active mode its raster base/refraction stays and RT adds only mirror radiance.
    if (is_water && comp_params.z <= 0.5) {
        return raster;
    }
    // In this mode the ray image is already composited. DLSS RR in layered mode
    // includes the raster base; explicit replace-raster mode does not.
    if (comp_params.y > 0.5) {
        if (is_water) {
            let rt = textureLoad(src_rt, px, 0);
            let water_rgb = select(raster.rgb + rt.rgb, rt.rgb, comp_params.w > 0.5);
            return vec4<f32>(max(water_rgb, vec3<f32>(0.0)), raster.a);
        }
        return textureLoad(src_rt, px, 0);
    }

    // Boost #13: When src_rt is already full-resolution (1:1 with raster), skip the
    // 9-tap bilateral upsample (saves 27 texture fetches + 18 transcendentals per pixel!).
    var rt = vec4<f32>(0.0);
    if (rt_dim.x == rdim.x && rt_dim.y == rdim.y) {
        rt = textureLoad(src_rt, px, 0);
    } else {
        let rt_f = i.uv * vec2<f32>(rt_dim) - vec2<f32>(0.5);
        let rt_base = vec2<i32>(round(rt_f));

        var rt_sum = vec4<f32>(0.0);
        var w_sum = 0.0;
        let inv_rt_dim = vec2<f32>(1.0) / max(vec2<f32>(rt_dim), vec2<f32>(1.0));
        let inv_z_center = 1.0 / max(z_center, 1e-4);
        let inv_depth_scale = 1.0 / max(0.02 * max(z_center, 1e-4), 1e-5);

        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let tap = clamp(rt_base + vec2<i32>(dx, dy), vec2<i32>(0), rt_dim - vec2<i32>(1));
                let tap_uv = (vec2<f32>(tap) + vec2<f32>(0.5)) * inv_rt_dim;
                let tap_dpx = clamp(vec2<i32>(tap_uv * vec2<f32>(ddim)), vec2<i32>(0), ddim - vec2<i32>(1));
                let z_tap = textureLoad(src_depth, tap_dpx, 0);
                if (z_tap <= 0.0) {
                    continue;
                }
                let dz = abs(z_center - z_tap);
                if (dz * inv_z_center > 0.05) {
                    continue;
                }
                let w_depth = exp(-dz * inv_depth_scale);

                let tap_ncoord = clamp(vec2<i32>(tap_uv * vec2<f32>(ndim)), vec2<i32>(0), ndim - vec2<i32>(1));
                let tap_norm_raw = textureLoad(src_normals, tap_ncoord, 0);
                if ((tap_norm_raw.w <= 0.12) != is_water) {
                    continue;
                }
                let tap_n = select(
                    vec3<f32>(0.0, 1.0, 0.0),
                    normalize(tap_norm_raw.xyz),
                    length(tap_norm_raw.xyz) > 1e-4,
                );
                let ndot = max(dot(n_center, tap_n), 0.0);
                let n2 = ndot * ndot;
                let n4 = n2 * n2;
                let n8 = n4 * n4;
                let w_norm = n8 * n8;

                let delta = vec2<f32>(tap) - rt_f;
                let w_spatial = exp(-0.5 * dot(delta, delta));
                let w = w_spatial * w_depth * w_norm;
                if (w > 1e-5) {
                    rt_sum = rt_sum + textureLoad(src_rt, tap, 0) * w;
                    w_sum = w_sum + w;
                }
            }
        }

        let rt_fallback = textureLoad(src_rt, clamp(rt_base, vec2<i32>(0), rt_dim - vec2<i32>(1)), 0);
        rt = select(rt_fallback, rt_sum / w_sum, w_sum > 1e-5);
    }
    let light_factor = clamp(rt.a, 0.0, 1.0);
    // Water (`roughness <= 0.12`) carries additive mirror reflections in `rt.rgb`.
    // Land, buildings, and trees carry demodulated pure GI + point-light irradiance
    // in `rt.rgb`, modulated here by the crisp full-resolution original raster texture
    // so GI never stamps a blurry low-res grey copy over raster models.
    var layered = vec3<f32>(0.0);
    if (center_roughness <= 0.12) {
        layered = max(raster.rgb * light_factor + rt.rgb, vec3<f32>(0.0));
    } else {
        // Uniform per-frame scene-illumination albedo recovery (preserves dark stone/wood
        // albedo by day and reveals crisp textures under night point lights, zero grey veil).
        let scene_gain = clamp(comp_params.x, 1.0, 9.0);
        // Luminance-preserving albedo recovery: dark stone/terrain gets full night texture
        // recovery while already-lit Walker character skin/armor never blows out to 0.92 white.
        let r_lum = dot(raster.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let eff_gain = mix(scene_gain, 1.0, smoothstep(0.10, 0.36, r_lum));
        let full_albedo = clamp(raster.rgb * eff_gain, vec3<f32>(0.002), vec3<f32>(0.92));
        // Add volumetric god rays (#1) & subtle calibrated glossy trim reflections (#3)
        // directly without multiplying by wall albedo.
        let refl_dim = vec2<i32>(textureDimensions(src_reflection));
        let refl_coord = clamp(
            vec2<i32>(i.uv * vec2<f32>(refl_dim)),
            vec2<i32>(0),
            refl_dim - vec2<i32>(1),
        );
        let add_refl = textureLoad(src_reflection, refl_coord, 0).rgb;
        layered = max(raster.rgb * light_factor + full_albedo * rt.rgb + add_refl, vec3<f32>(0.0));
    }
    return vec4<f32>(layered, raster.a);
}
"#;

pub const COLOUR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// `Rg16Float` would be smaller, but storage textures cannot be 16-bit
/// single/dual channel on every backend, so the guide is RGBA like the rest.
pub const GUIDE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Edge resolution of each face in the 3x2 sky+cloud reflection cubemap atlas.
pub const SKY_ENV_FACE: u32 = 512;
pub const SKY_ENV_WIDTH: u32 = SKY_ENV_FACE * 3;
pub const SKY_ENV_HEIGHT: u32 = SKY_ENV_FACE * 2;
/// Resolution of the top-down terrain albedo guide. At a 1024-unit span,
/// 2048 texels keep the material guide at 0.5 world units per texel.
pub const TERRAIN_MAP_SIZE: u32 = 2048;
/// Half-extent (world units) covered around the camera snap anchor (1024x1024 total).
pub const TERRAIN_MAP_HALF_EXTENT: f32 = 512.0;

fn storage_texture(
    device: &wgpu::Device,
    label: &str,
    w: u32,
    h: u32,
    format: wgpu::TextureFormat,
) -> crate::mem_stats::TrackedGpuTexture {
    crate::mem_stats::TrackedGpuTexture::estimated(
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: w.max(1),
                height: h.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        }),
        crate::mem_stats::Category::RenderTarget,
    )
}

const SCREEN_RASTER_COPY_SHADER: &str = r#"
@group(0) @binding(0) var src_raster: texture_2d<f32>;
@group(0) @binding(1) var dst_raster: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn copy_fullres(@builtin(global_invocation_id) id: vec3<u32>) {
    let dim = textureDimensions(src_raster);
    if (id.x >= dim.x || id.y >= dim.y) {
        return;
    }
    let pixel = vec2<i32>(id.xy);
    textureStore(dst_raster, pixel, textureLoad(src_raster, pixel, 0));
}
"#;

/// Device-specific pipeline bundle. Core modules/layouts are created once;
/// expensive fallback shader modules and PSOs are lazy and cached on first use.
pub(crate) struct Pipelines {
    gbuf_prep: wgpu::ComputePipeline,
    gbuf_prep_layout: wgpu::BindGroupLayout,
    /// Software BVH tracing is only needed when hardware DXR is unavailable.
    /// Its very large shader is compiled on first software use, not during the
    /// normal hardware-DXR startup/prewarm path.
    trace: std::sync::Mutex<Option<wgpu::ComputePipeline>>,
    trace_pipeline_layout: wgpu::PipelineLayout,
    /// The in-house denoiser is bypassed when DLSS RR succeeds; build it only
    /// if that fallback or the non-RR reconstruction mode is actually selected.
    denoise: std::sync::Mutex<Option<(wgpu::ComputePipeline, wgpu::ComputePipeline)>>,
    denoise_pipeline_layout: wgpu::PipelineLayout,
    trace_layout: wgpu::BindGroupLayout,
    screen_raster_layout: wgpu::BindGroupLayout,
    screen_raster_copy_layout: wgpu::BindGroupLayout,
    screen_raster_copy: wgpu::ComputePipeline,
    denoise_layout: wgpu::BindGroupLayout,
    blit_module: wgpu::ShaderModule,
    blit_layout: wgpu::BindGroupLayout,
    blit_sampler: wgpu::Sampler,
    composite_module: wgpu::ShaderModule,
    composite_layout: wgpu::BindGroupLayout,
    #[cfg(windows)]
    dlss_rr_prep: Arc<super::reconstruct::DlssRrPrepPipelines>,
    // Device-specific PSOs belong to the long-lived bundle, not each scene
    // instance. Rebuilding RaywatcherGpu can now reuse the already-compiled
    // render pipelines instead of compiling the same format variants again.
    blit_render_pipelines: std::sync::Mutex<Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>>,
    composite_render_pipelines: std::sync::Mutex<Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>>,
}

impl Pipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        // Naga's SPIR-V output is a cache optimization, not a requirement for
        // Raywatcher. Some adapters/backends accept the WGSL path but reject
        // otherwise valid SPIR-V modules or their generated pipelines. Keep
        // the whole cache-backed construction inside a validation scope and
        // retry the original WGSL route before giving up on the renderer.
        let cached_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let cached = Self::build(device, true);
        // Device loss must not crash on top of an already-failing frame; log
        // and continue, since the error scope below is what actually decides.
        if let Err(error) = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        }) {
            eprintln!("[Raywatcher] cached SPIR-V pipeline poll failed: {error}");
        }
        if let Some(error) = pollster::block_on(cached_scope.pop()) {
            eprintln!(
                "[Raywatcher] cached SPIR-V pipeline path rejected ({error}); retrying with WGSL"
            );
            drop(cached);

            let fallback_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let fallback = Self::build(device, false);
            if let Err(error) = device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            }) {
                eprintln!("[Raywatcher] WGSL fallback pipeline poll failed: {error}");
            }
            if let Some(fallback_error) = pollster::block_on(fallback_scope.pop()) {
                panic!("Raywatcher WGSL pipeline fallback failed: {fallback_error}");
            }
            fallback
        } else {
            cached
        }
    }

    pub(crate) fn build(device: &wgpu::Device, use_spirv_cache: bool) -> Self {
        let pipeline_cache = super::shader_cache::pipeline_cache(device);
        if use_spirv_cache {
            let mut all_shaders = vec![
                ("raywatcher gbuf prep", GBUF_PREP_SHADER),
                (
                    "raywatcher full-resolution raster copy",
                    SCREEN_RASTER_COPY_SHADER,
                ),
                ("raywatcher blit", BLIT_SHADER),
                ("raywatcher composite", COMPOSITE_SHADER),
            ];
            all_shaders.extend_from_slice(&super::canopy::shader_sources());
            all_shaders.extend_from_slice(&super::godrays::shader_sources());
            super::shader_cache::prewarm_shaders(&all_shaders);
        }
        // These shaders reconstruct world-space positions from camera depth,
        // cast rays from those positions, and reproject results through camera
        // matrices. Keep them on the original WGSL path across Naga upgrades:
        // valid SPIR-V round-trip validation is not a pixel-equivalence test.
        let create_camera_space_shader_module =
            |label, source| super::shader_cache::create_wgsl_shader_module(device, label, source);
        let gbuf_prep_module =
            create_camera_space_shader_module("raywatcher gbuf prep", GBUF_PREP_SHADER);
        let gbuf_prep_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("raywatcher gbuf prep"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                texture_entry(1, wgpu::TextureSampleType::Depth),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: true }),
                storage_texture_entry(
                    3,
                    wgpu::StorageTextureAccess::WriteOnly,
                    wgpu::TextureFormat::Rgba32Float,
                ),
                storage_texture_entry(4, wgpu::StorageTextureAccess::WriteOnly, GUIDE_FORMAT),
                storage_texture_entry(5, wgpu::StorageTextureAccess::WriteOnly, COLOUR_FORMAT),
            ],
        });
        let gbuf_prep_pipeline = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("raywatcher gbuf prep"),
            bind_group_layouts: &[Some(&gbuf_prep_layout)],
            immediate_size: 0,
        });
        let gbuf_prep = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("raywatcher gbuf prep"),
            layout: Some(&gbuf_prep_pipeline),
            module: &gbuf_prep_module,
            entry_point: Some("gbuf_prep"),
            compilation_options: Default::default(),
            cache: pipeline_cache.as_ref(),
        });
        let screen_raster_copy_module = create_camera_space_shader_module(
            "raywatcher full-resolution raster copy",
            SCREEN_RASTER_COPY_SHADER,
        );
        let trace_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("raywatcher scene"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_texture_entry(5, wgpu::StorageTextureAccess::WriteOnly, COLOUR_FORMAT),
                storage_texture_entry(6, wgpu::StorageTextureAccess::WriteOnly, GUIDE_FORMAT),
                storage_texture_entry(7, wgpu::StorageTextureAccess::WriteOnly, COLOUR_FORMAT),
                storage_texture_entry(8, wgpu::StorageTextureAccess::WriteOnly, GUIDE_FORMAT),
                storage_texture_entry(9, wgpu::StorageTextureAccess::WriteOnly, COLOUR_FORMAT),
                texture_entry(10, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(11, wgpu::TextureSampleType::Float { filterable: true }),
                texture_entry(12, wgpu::TextureSampleType::Float { filterable: true }),
                texture_entry(13, wgpu::TextureSampleType::Float { filterable: true }),
                texture_entry(14, wgpu::TextureSampleType::Float { filterable: true }),
                wgpu::BindGroupLayoutEntry {
                    binding: 15,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 16,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let screen_raster_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("raywatcher full-resolution screen raster"),
                entries: &[texture_entry(
                    0,
                    wgpu::TextureSampleType::Float { filterable: true },
                )],
            });
        let screen_raster_copy_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("raywatcher full-resolution raster copy"),
                entries: &[
                    texture_entry(0, wgpu::TextureSampleType::Float { filterable: true }),
                    storage_texture_entry(1, wgpu::StorageTextureAccess::WriteOnly, COLOUR_FORMAT),
                ],
            });
        let screen_raster_copy_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("raywatcher full-resolution raster copy"),
                bind_group_layouts: &[Some(&screen_raster_copy_layout)],
                immediate_size: 0,
            });
        let screen_raster_copy = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("raywatcher full-resolution raster copy"),
            layout: Some(&screen_raster_copy_pipeline_layout),
            module: &screen_raster_copy_module,
            entry_point: Some("copy_fullres"),
            compilation_options: Default::default(),
            cache: pipeline_cache.as_ref(),
        });
        let denoise_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("raywatcher denoise"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                texture_entry(1, wgpu::TextureSampleType::Float { filterable: true }),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: true }),
                texture_entry(3, wgpu::TextureSampleType::Float { filterable: true }),
                texture_entry(4, wgpu::TextureSampleType::Float { filterable: true }),
                texture_entry(5, wgpu::TextureSampleType::Depth),
                texture_entry(6, wgpu::TextureSampleType::Float { filterable: true }),
                texture_entry(7, wgpu::TextureSampleType::Float { filterable: true }),
                texture_entry(8, wgpu::TextureSampleType::Float { filterable: true }),
                storage_texture_entry(9, wgpu::StorageTextureAccess::WriteOnly, COLOUR_FORMAT),
                storage_texture_entry(10, wgpu::StorageTextureAccess::WriteOnly, GUIDE_FORMAT),
                texture_entry(11, wgpu::TextureSampleType::Float { filterable: true }),
            ],
        });
        let trace_pipeline = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("raywatcher trace"),
            bind_group_layouts: &[Some(&trace_layout), Some(&screen_raster_layout)],
            immediate_size: 0,
        });
        let denoise_pipeline = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("raywatcher denoise"),
            bind_group_layouts: &[Some(&denoise_layout)],
            immediate_size: 0,
        });
        // Both expensive fallback paths are lazy: the software BVH trace is
        // unused on a working DXR adapter, and the in-house denoiser is bypassed
        // on successful DLSS RR frames. Their shader modules and PSOs are built
        // only if the selected runtime path actually needs them.
        super::shader_cache::save_pipeline_cache(pipeline_cache.as_ref());
        Self {
            gbuf_prep,
            gbuf_prep_layout,
            trace: std::sync::Mutex::new(None),
            trace_pipeline_layout: trace_pipeline,
            denoise: std::sync::Mutex::new(None),
            denoise_pipeline_layout: denoise_pipeline,
            trace_layout,
            screen_raster_layout,
            screen_raster_copy_layout,
            screen_raster_copy,
            denoise_layout,
            blit_module: create_camera_space_shader_module("raywatcher blit", BLIT_SHADER),
            blit_layout: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("raywatcher blit"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            }),
            blit_sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("raywatcher blit sampler"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            // This pass aligns ray colour/reflections with raster depth, normals,
            // and the original scene. Keep all screen-space sampling in native WGSL.
            composite_module: create_camera_space_shader_module(
                "raywatcher composite",
                COMPOSITE_SHADER,
            ),
            composite_layout: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("raywatcher composite"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            }),
            blit_render_pipelines: std::sync::Mutex::new(Vec::new()),
            composite_render_pipelines: std::sync::Mutex::new(Vec::new()),
            #[cfg(windows)]
            dlss_rr_prep: Arc::new(super::reconstruct::DlssRrPrepPipelines::new(device)),
        }
    }

    /// Return the cached in-house temporal/à-trous PSOs, compiling them only
    /// when the in-house denoiser is actually selected (DLSS RR bypasses it).
    fn denoise_pipelines(
        &self,
        device: &wgpu::Device,
    ) -> Result<(wgpu::ComputePipeline, wgpu::ComputePipeline), String> {
        let mut cached = self
            .denoise
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((temporal, atrous)) = cached.as_ref() {
            return Ok((temporal.clone(), atrous.clone()));
        }

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = super::shader_cache::create_wgsl_shader_module(
            device,
            "raywatcher denoise",
            DENOISE_SHADER,
        );
        let pipeline_cache = super::shader_cache::pipeline_cache(device);
        let (temporal, atrous) = std::thread::scope(|scope| {
            let temporal_handle = scope.spawn(|| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("raywatcher temporal"),
                    layout: Some(&self.denoise_pipeline_layout),
                    module: &module,
                    entry_point: Some("temporal_pass"),
                    compilation_options: Default::default(),
                    cache: pipeline_cache.as_ref(),
                })
            });
            let atrous = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("raywatcher atrous"),
                layout: Some(&self.denoise_pipeline_layout),
                module: &module,
                entry_point: Some("atrous_pass"),
                compilation_options: Default::default(),
                cache: pipeline_cache.as_ref(),
            });
            (
                temporal_handle
                    .join()
                    .expect("temporal pipeline worker panicked"),
                atrous,
            )
        });
        let poll_error = device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .err();
        let validation_error = pollster::block_on(scope.pop());
        if let Some(error) = validation_error {
            return Err(format!("pipeline validation failed: {error}"));
        }
        if let Some(error) = poll_error {
            return Err(format!("GPU poll failed: {error}"));
        }
        super::shader_cache::save_pipeline_cache(pipeline_cache.as_ref());
        eprintln!("[Raywatcher] in-house denoiser pipelines compiled on demand");
        *cached = Some((temporal.clone(), atrous.clone()));
        Ok((temporal, atrous))
    }

    /// Return the cached software-BVH trace PSO, compiling it only if DXR
    /// is unavailable or has failed. Hardware-DXR users never pay this shader's
    /// multi-minute driver compilation cost unless the hardware path falls back.
    fn software_trace_pipeline(
        &self,
        device: &wgpu::Device,
    ) -> Result<wgpu::ComputePipeline, String> {
        let mut cached = self
            .trace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(pipeline) = cached.as_ref() {
            return Ok(pipeline.clone());
        }

        // Keep this camera-space shader on the original WGSL route. A validated
        // SPIR-V round trip is not a pixel-equivalence guarantee for this path.
        let sw_start_msg = "[Raywatcher] Compiling software BVH trace pipeline on demand";
        eprintln!("{sw_start_msg}");
        crate::diagnostics::session(sw_start_msg);
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module =
            super::shader_cache::create_wgsl_shader_module(device, "raywatcher trace", RAY_SHADER);
        let pipeline_cache = super::shader_cache::pipeline_cache(device);
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("raywatcher trace"),
            layout: Some(&self.trace_pipeline_layout),
            module: &module,
            entry_point: Some("trace_pass"),
            compilation_options: Default::default(),
            cache: pipeline_cache.as_ref(),
        });
        let poll_error = device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .err();
        let validation_error = pollster::block_on(scope.pop());
        if let Some(error) = validation_error {
            return Err(format!("pipeline validation failed: {error}"));
        }
        if let Some(error) = poll_error {
            return Err(format!("GPU poll failed: {error}"));
        }
        super::shader_cache::save_pipeline_cache(pipeline_cache.as_ref());
        let sw_done_msg = "[Raywatcher] software BVH trace pipeline compiled on demand";
        eprintln!("{sw_done_msg}");
        crate::diagnostics::session(sw_done_msg);
        *cached = Some(pipeline.clone());
        Ok(pipeline)
    }

    fn blit_render_pipeline(
        &self,
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
    ) -> wgpu::RenderPipeline {
        let mut cached = self
            .blit_render_pipelines
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((_, pipeline)) = cached.iter().find(|(format, _)| *format == target_format) {
            return pipeline.clone();
        }
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("raywatcher blit"),
            bind_group_layouts: &[Some(&self.blit_layout)],
            immediate_size: 0,
        });
        let pipeline_cache = super::shader_cache::pipeline_cache(device);
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("raywatcher blit"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &self.blit_module,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &self.blit_module,
                entry_point: Some("fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: pipeline_cache.as_ref(),
        });
        cached.push((target_format, pipeline.clone()));
        pipeline
    }

    fn composite_render_pipeline(
        &self,
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
    ) -> wgpu::RenderPipeline {
        let mut cached = self
            .composite_render_pipelines
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((_, pipeline)) = cached.iter().find(|(format, _)| *format == target_format) {
            return pipeline.clone();
        }
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("raywatcher composite"),
            bind_group_layouts: &[Some(&self.composite_layout)],
            immediate_size: 0,
        });
        let pipeline_cache = super::shader_cache::pipeline_cache(device);
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("raywatcher composite"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &self.composite_module,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &self.composite_module,
                entry_point: Some("fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: pipeline_cache.as_ref(),
        });
        cached.push((target_format, pipeline.clone()));
        pipeline
    }
}

fn texture_entry(binding: u32, sample_type: wgpu::TextureSampleType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_texture_entry(
    binding: u32,
    access: wgpu::StorageTextureAccess,
    format: wgpu::TextureFormat,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access,
            view_dimension: wgpu::TextureViewDimension::D2,
            format,
        },
        count: None,
    }
}

/// The uploaded scene buffers. Rebuilt only when the resident set changes.
pub struct SceneBuffers {
    pub triangles: crate::mem_stats::TrackedGpuBuffer,
    pub nodes: crate::mem_stats::TrackedGpuBuffer,
    pub order: crate::mem_stats::TrackedGpuBuffer,
    pub materials: crate::mem_stats::TrackedGpuBuffer,
    pub counts: SceneCounts,
    /// The CPU copy, kept for the software path and for the tests.
    pub source: Arc<super::bvh::SceneGeometry>,
}

impl SceneBuffers {
    /// Update a resident scene snapshot without reallocating GPU storage when
    /// the new payload fits the existing buffer capacities. Queue writes are
    /// ordered after already-submitted frames, so in-flight readers finish
    /// before the replacement bytes become visible to subsequent submissions.
    fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: Arc<super::bvh::SceneGeometry>,
    ) {
        // A repeated submission of the exact same immutable snapshot needs no
        // queue writes or count updates; its GPU buffers already contain it.
        if Arc::ptr_eq(&self.source, &scene) {
            return;
        }
        let dummy_tri = [<RayTriangle as bytemuck::Zeroable>::zeroed()];
        let dummy_node = [<BvhNode as bytemuck::Zeroable>::zeroed()];
        let dummy_ord = [0u32];
        let dummy_mat = [<RayMaterial as bytemuck::Zeroable>::zeroed()];
        let dxr_only = !scene.triangles.is_empty() && scene.nodes.is_empty();
        let tri_slice = if scene.triangles.is_empty() || dxr_only {
            &dummy_tri[..]
        } else {
            &scene.triangles[..]
        };
        let node_slice = if scene.nodes.is_empty() {
            &dummy_node[..]
        } else {
            &scene.nodes[..]
        };
        let ord_slice = if scene.order.is_empty() {
            &dummy_ord[..]
        } else {
            &scene.order[..]
        };
        let mat_slice = if scene.materials.is_empty() || dxr_only {
            &dummy_mat[..]
        } else {
            &scene.materials[..]
        };

        Self::write_or_grow(
            device,
            queue,
            &mut self.triangles,
            "raywatcher triangles",
            tri_slice,
        );
        Self::write_or_grow(device, queue, &mut self.nodes, "raywatcher bvh", node_slice);
        Self::write_or_grow(
            device,
            queue,
            &mut self.order,
            "raywatcher order",
            ord_slice,
        );
        Self::write_or_grow(
            device,
            queue,
            &mut self.materials,
            "raywatcher materials",
            mat_slice,
        );
        self.counts = SceneCounts {
            triangles: scene.triangles.len() as u32,
            nodes: scene.nodes.len() as u32,
            materials: scene.materials.len() as u32,
            _pad: 0,
        };
        self.source = scene;
    }

    fn write_or_grow<T: bytemuck::Pod>(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        buffer: &mut crate::mem_stats::TrackedGpuBuffer,
        label: &'static str,
        values: &[T],
    ) {
        let bytes = bytemuck::cast_slice(values);
        let required = bytes.len() as u64;
        if buffer.size() >= required {
            queue.write_buffer(buffer, 0, bytes);
            return;
        }

        // Grow by 25% to absorb nearby resident-set changes without another
        // allocation. Keep the requested size if the growth headroom would
        // exceed the adapter's maximum storage-buffer size.
        let limits = device.limits();
        let max_size = limits
            .max_buffer_size
            .min(u64::from(limits.max_storage_buffer_binding_size));
        let grown = required.saturating_add(required / 4).saturating_add(3) & !3;
        let capacity = if grown <= max_size { grown } else { required };
        let replacement = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: capacity.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&replacement, 0, bytes);
        *buffer =
            crate::mem_stats::TrackedGpuBuffer::new(replacement, crate::mem_stats::Category::Other);
    }

    fn upload(device: &wgpu::Device, scene: Arc<super::bvh::SceneGeometry>) -> Self {
        // wgpu 0.19 rejects 0-byte storage buffers; substitute a 1-element dummy
        // buffer when a slice is empty while keeping `counts` at the real length.
        let dummy_tri = [<RayTriangle as bytemuck::Zeroable>::zeroed()];
        let dummy_node = [<BvhNode as bytemuck::Zeroable>::zeroed()];
        let dummy_ord = [0u32];
        let dummy_mat = [<RayMaterial as bytemuck::Zeroable>::zeroed()];
        // When `scene.nodes` is empty (DXR-only scene built with
        // `build_triangles_only`), DXR owns its own D3D12 BLAS/TLAS & VRAM
        // buffers, so skip uploading ~60 MB of unused wgpu storage buffers.
        let dxr_only = !scene.triangles.is_empty() && scene.nodes.is_empty();
        let tri_slice = if scene.triangles.is_empty() || dxr_only {
            &dummy_tri[..]
        } else {
            &scene.triangles[..]
        };
        let node_slice = if scene.nodes.is_empty() {
            &dummy_node[..]
        } else {
            &scene.nodes[..]
        };
        let ord_slice = if scene.order.is_empty() {
            &dummy_ord[..]
        } else {
            &scene.order[..]
        };
        let mat_slice = if scene.materials.is_empty() || dxr_only {
            &dummy_mat[..]
        } else {
            &scene.materials[..]
        };
        let triangles = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("raywatcher triangles"),
                contents: bytemuck::cast_slice(tri_slice),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            }),
            crate::mem_stats::Category::Other,
        );
        let nodes = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("raywatcher bvh"),
                contents: bytemuck::cast_slice(node_slice),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            }),
            crate::mem_stats::Category::Other,
        );
        let order = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("raywatcher order"),
                contents: bytemuck::cast_slice(ord_slice),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            }),
            crate::mem_stats::Category::Other,
        );
        let materials = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("raywatcher materials"),
                contents: bytemuck::cast_slice(mat_slice),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            }),
            crate::mem_stats::Category::Other,
        );
        Self {
            triangles,
            nodes,
            order,
            materials,
            counts: SceneCounts {
                triangles: scene.triangles.len() as u32,
                nodes: scene.nodes.len() as u32,
                materials: scene.materials.len() as u32,
                _pad: 0,
            },
            source: scene,
        }
    }
}

/// The ray pass's own render targets, at the ray grid's extent.
struct GridTargets {
    gbuf_pos: crate::mem_stats::TrackedGpuTexture,
    gbuf_norm: crate::mem_stats::TrackedGpuTexture,
    gbuf_raster: crate::mem_stats::TrackedGpuTexture,
    gbuf_pos_view: wgpu::TextureView,
    gbuf_norm_view: wgpu::TextureView,
    gbuf_raster_view: wgpu::TextureView,
    colour: crate::mem_stats::TrackedGpuTexture,
    guide: crate::mem_stats::TrackedGpuTexture,
    reflection: crate::mem_stats::TrackedGpuTexture,
    normals: crate::mem_stats::TrackedGpuTexture,
    albedo: crate::mem_stats::TrackedGpuTexture,
    colour_view: wgpu::TextureView,
    guide_view: wgpu::TextureView,
    reflection_view: wgpu::TextureView,
    normals_view: wgpu::TextureView,
    albedo_view: wgpu::TextureView,
}

impl GridTargets {
    fn new(device: &wgpu::Device, w: u32, h: u32) -> Self {
        let gbuf_pos = storage_texture(
            device,
            "raywatcher gbuf pos",
            w,
            h,
            wgpu::TextureFormat::Rgba32Float,
        );
        let gbuf_norm = storage_texture(device, "raywatcher gbuf norm", w, h, GUIDE_FORMAT);
        let gbuf_raster = storage_texture(device, "raywatcher gbuf raster", w, h, COLOUR_FORMAT);
        let gbuf_pos_view = gbuf_pos.create_view(&Default::default());
        let gbuf_norm_view = gbuf_norm.create_view(&Default::default());
        let gbuf_raster_view = gbuf_raster.create_view(&Default::default());
        let colour = storage_texture(device, "raywatcher rays", w, h, COLOUR_FORMAT);
        let guide = storage_texture(device, "raywatcher guide", w, h, GUIDE_FORMAT);
        let reflection = storage_texture(device, "raywatcher reflection", w, h, COLOUR_FORMAT);
        let normals = storage_texture(device, "raywatcher normals", w, h, GUIDE_FORMAT);
        let albedo = storage_texture(device, "raywatcher albedo", w, h, COLOUR_FORMAT);
        let colour_view = colour.create_view(&Default::default());
        let guide_view = guide.create_view(&Default::default());
        let reflection_view = reflection.create_view(&Default::default());
        let normals_view = normals.create_view(&Default::default());
        let albedo_view = albedo.create_view(&Default::default());
        Self {
            gbuf_pos,
            gbuf_norm,
            gbuf_raster,
            gbuf_pos_view,
            gbuf_norm_view,
            gbuf_raster_view,
            colour,
            guide,
            reflection,
            normals,
            albedo,
            colour_view,
            guide_view,
            reflection_view,
            normals_view,
            albedo_view,
        }
    }
}

/// Number of temporal-plus-spatial filter passes the denoiser records. The
/// settings' iteration count only changes how many of them run; the bind groups
/// always exist, so changing a slider mid-frame cannot invalidate a pass.
pub const MAX_PASSES: usize = 6;

fn plane(
    device: &wgpu::Device,
    label: &str,
    w: u32,
    h: u32,
    format: wgpu::TextureFormat,
) -> (crate::mem_stats::TrackedGpuTexture, wgpu::TextureView) {
    let texture = storage_texture(device, label, w, h, format);
    let view = texture.create_view(&Default::default());
    (texture, view)
}

fn copy_texture_plane(
    device: &wgpu::Device,
    label: &str,
    w: u32,
    h: u32,
    format: wgpu::TextureFormat,
) -> (crate::mem_stats::TrackedGpuTexture, wgpu::TextureView) {
    let texture = crate::mem_stats::TrackedGpuTexture::estimated(
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: w.max(1),
                height: h.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        }),
        crate::mem_stats::Category::RenderTarget,
    );
    let view = texture.create_view(&Default::default());
    (texture, view)
}

fn depth_plane(
    device: &wgpu::Device,
    w: u32,
    h: u32,
) -> (crate::mem_stats::TrackedGpuTexture, wgpu::TextureView) {
    let texture = crate::mem_stats::TrackedGpuTexture::estimated(
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("raywatcher depth"),
            size: wgpu::Extent3d {
                width: w.max(1),
                height: h.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        }),
        crate::mem_stats::Category::RenderTarget,
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        aspect: wgpu::TextureAspect::DepthOnly,
        usage: None,
        ..Default::default()
    });
    (texture, view)
}

/// Preserve Raywatcher's original adaptive quality ceiling. The planner's
/// ray grid is an independent spatial-quality control; it must not silently
/// clamp the shader's authored adaptive sampling based on that grid.
fn adaptive_sample_ceiling(_samples: u32) -> f32 {
    4.0
}

/// Software tracing needs a CPU BVH for every non-empty scene. Hardware-only
/// triangle snapshots deliberately omit those nodes to avoid a second
/// acceleration structure; keep native raster active until CPU fallback exists.
fn software_fallback_ready(triangle_count: u32, node_count: u32) -> bool {
    triangle_count == 0 || node_count > 0
}

/// Whether this frame can actually dispatch through DXR. During a scene
/// rebuild the previous tracer remains active and keeps producing fresh frames;
/// only first-use initialization has no tracer to dispatch.
fn hardware_trace_ready(
    hardware_mode: bool,
    dxr_failed: bool,
    dxr_ready: bool,
    _dxr_initializing: bool,
) -> bool {
    hardware_mode && !dxr_failed && dxr_ready
}

/// Everything Raywatcher owns on the GPU.
pub struct RaywatcherGpu {
    device: std::sync::Arc<wgpu::Device>,
    pipelines: Arc<Pipelines>,
    gbuf_prep_uniforms: crate::mem_stats::TrackedGpuBuffer,
    gbuf_prep_bind_group: Option<wgpu::BindGroup>,
    uniforms: crate::mem_stats::TrackedGpuBuffer,
    temporal_uniforms: crate::mem_stats::TrackedGpuBuffer,
    atrous_uniforms: Vec<crate::mem_stats::TrackedGpuBuffer>,
    scene: SceneBuffers,
    scene_geom: Arc<super::bvh::SceneGeometry>,
    dxr: Option<super::dxr::DxrTracer>,
    /// Last-known-good tracer retained while a replacement proves its first dispatch.
    dxr_previous: Option<super::dxr::DxrTracer>,
    /// True once this GPU instance has completed at least one DXR trace.
    dxr_has_successful_trace: bool,
    dxr_failed: bool,
    dxr_init: Option<std::sync::mpsc::Receiver<Result<super::dxr::DxrTracer, String>>>,
    /// Scene snapshot owned by the single in-flight DXR build. Newer scenes
    /// are coalesced and rebuilt sequentially when this worker completes.
    dxr_init_scene: Option<Arc<super::bvh::SceneGeometry>>,
    dlss_rr: Option<super::reconstruct::DlssRayReconstructor>,
    dlss_rr_failed: bool,
    dlss_rr_error: Option<String>,
    blit_pipeline: Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
    blit_bind_group: wgpu::BindGroup,
    composite_pipeline: Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
    raster_copy: Option<(
        wgpu::TextureFormat,
        (u32, u32),
        crate::mem_stats::TrackedGpuTexture,
        wgpu::TextureView,
        wgpu::BindGroup,
    )>,
    screen_raster_view: wgpu::TextureView,
    screen_raster_bind_group: wgpu::BindGroup,
    screen_raster_copy_bind_group: Option<wgpu::BindGroup>,
    grid: GridTargets,
    grid_extent: (u32, u32),
    render_extent: (u32, u32),
    trace_bind_group: wgpu::BindGroup,
    // Ping-pong planes: index 0 and 1 alternate as the filter advances.
    filter_colour: [wgpu::TextureView; 2],
    filter_moments: [wgpu::TextureView; 2],
    temporal_bind_group: wgpu::BindGroup,
    atrous_bind_groups: Vec<wgpu::BindGroup>,
    composite_uniforms: crate::mem_stats::TrackedGpuBuffer,
    /// Destination extent (x, y) and RR-display flag (z) for COMPOSITE_SHADER.
    composite_extent: crate::mem_stats::TrackedGpuBuffer,
    /// Display-resolution RGBA16F destination for DLSS RR output (RR as upscaler).
    rr_output: Option<crate::mem_stats::TrackedGpuTexture>,
    rr_output_view: Option<wgpu::TextureView>,
    /// Composite bind group reading `rr_output_view` as `src_rt`.
    rr_output_bind_group: Option<wgpu::BindGroup>,
    rr_output_extent: (u32, u32),
    radiance_cache: crate::mem_stats::TrackedGpuBuffer,
    restir_reservoirs: crate::mem_stats::TrackedGpuBuffer,
    restir_reservoirs_enabled: bool,
    last_scene_albedo_gain: f32,
    filter_colour_tex: [crate::mem_stats::TrackedGpuTexture; 2],
    filter_moments_tex: [crate::mem_stats::TrackedGpuTexture; 2],
    /// First à-trous iteration is preserved as temporal history; later passes
    /// must not feed their increasingly blurred output back into SVGF.
    history_colour: wgpu::TextureView,
    history_moments: wgpu::TextureView,
    _history_colour_tex: crate::mem_stats::TrackedGpuTexture,
    _history_moments_tex: crate::mem_stats::TrackedGpuTexture,
    temporal_colour: wgpu::TextureView,
    temporal_moments: wgpu::TextureView,
    motion: wgpu::TextureView,
    _motion_tex: crate::mem_stats::TrackedGpuTexture,
    motion_coverage: wgpu::TextureView,
    _motion_coverage_tex: crate::mem_stats::TrackedGpuTexture,
    depth: wgpu::TextureView,
    _depth_tex: crate::mem_stats::TrackedGpuTexture,
    /// 3x2 cubemap atlas (`SKY_ENV_WIDTH x SKY_ENV_HEIGHT`, `COLOUR_FORMAT`)
    /// holding the real `SkyGpu` + `CloudGpu` skybox for reflections & sky GI.
    sky_env_tex: crate::mem_stats::TrackedGpuTexture,
    sky_env_view: wgpu::TextureView,
    sky_env_face_cursor: u32,
    sky_env_initialized: bool,
    sky_env_dirty: bool,
    sky_env_scratch: Option<(
        wgpu::TextureFormat,
        crate::mem_stats::TrackedGpuTexture,
        wgpu::TextureView,
        crate::mem_stats::TrackedGpuTexture,
        wgpu::TextureView,
        wgpu::BindGroup,
    )>,
    /// Top-down real textured terrain albedo map (`TERRAIN_MAP_SIZE^2`, `COLOUR_FORMAT`).
    terrain_map_tex: crate::mem_stats::TrackedGpuTexture,
    terrain_map_view: wgpu::TextureView,
    terrain_map_anchor: Option<(f32, f32)>,
    terrain_map_dirty: bool,
    terrain_map_scratch: Option<(
        wgpu::TextureFormat,
        crate::mem_stats::TrackedGpuTexture,
        wgpu::TextureView,
        crate::mem_stats::TrackedGpuTexture,
        wgpu::TextureView,
        wgpu::BindGroup,
    )>,
    /// Interpolated result, at the render extent, for the upscaler to consume.
    pub output: crate::mem_stats::TrackedGpuTexture,
    pub output_view: wgpu::TextureView,
    /// Previous frame's unjittered VP for SVGF and DLSS RR camera reprojection.
    prev_view_projection: Option<glam::Mat4>,
    /// Previous frame's jittered VP for ReSTIR reservoir reprojection.
    prev_restir_view_projection: Option<glam::Mat4>,
    /// Lighting baseline used to invalidate temporal histories on time-of-day changes.
    last_lighting_signature: Option<[f32; 19]>,
    /// Coarser lighting baseline for resetting DLSS RR's persistent history on
    /// major time-of-day shifts (e.g. night to day) without Reset popping.
    last_dlss_rr_lighting_signature: Option<[f32; 19]>,
    /// Set by record() when lighting changed; resets only the in-house SVGF
    /// history (or its same-frame fallback), never DLSS RR's persistent history.
    temporal_reset_this_frame: bool,
    /// Set by record() when a major lighting shift requires a DLSS RR Reset.
    dlss_rr_reset_this_frame: bool,
    /// Frames rendered since the last reset, saturating, for the history bit.
    frames: u32,
    /// Whether the last frame dispatched the trace pass.
    pub traced_last_frame: bool,
    /// Actual backend used for the previous traced frame; switching backends invalidates GI history.
    last_traced_hardware: Option<bool>,
    /// Optional canopy fog resources are compiled only after the module setting is enabled.
    canopy: Option<super::canopy::CanopyFogGpu>,
    /// Independent volumetric god rays; uses shared maps when available and an unoccluded fallback otherwise.
    godrays: Option<super::godrays::GodRaysGpu>,
    /// True when this frame only recorded volumetrics over the native raster scene.
    volumetrics_only_last_frame: bool,
}

// SAFETY: the initialized value is sent once from its construction worker to
// the render thread before DLSS reconstruction contexts are created. It then
// remains exclusively owned and is never sent back to another thread.
unsafe impl Send for RaywatcherGpu {}

fn retire_dxr_async(tracer: super::dxr::DxrTracer) {
    // DxrTracer::drop waits for its native command queue. Keep that wait off
    // the render thread when a scene rebuild, resize or trace failure retires it.
    if let Err(error) = std::thread::Builder::new()
        .name("pwe-raywatcher-dxr-retire".to_string())
        .spawn(move || drop(tracer))
    {
        eprintln!(
            "[Raywatcher] could not start asynchronous DXR retirement ({error}); tracer cleanup will occur on this thread"
        );
    }
}

impl RaywatcherGpu {
    pub fn new(
        device: std::sync::Arc<wgpu::Device>,
        scene: Arc<super::bvh::SceneGeometry>,
        render_extent: (u32, u32),
        grid_extent: (u32, u32),
        output_format: wgpu::TextureFormat,
    ) -> Self {
        Self::new_with_shader_cache(
            device,
            scene,
            render_extent,
            grid_extent,
            output_format,
            true,
        )
    }

    /// Build with the original WGSL path when the adapter rejects cached SPIR-V.
    pub fn new_wgsl(
        device: std::sync::Arc<wgpu::Device>,
        scene: Arc<super::bvh::SceneGeometry>,
        render_extent: (u32, u32),
        grid_extent: (u32, u32),
        output_format: wgpu::TextureFormat,
    ) -> Self {
        Self::new_with_shader_cache(
            device,
            scene,
            render_extent,
            grid_extent,
            output_format,
            false,
        )
    }

    fn new_with_shader_cache(
        device: std::sync::Arc<wgpu::Device>,
        scene: Arc<super::bvh::SceneGeometry>,
        render_extent: (u32, u32),
        grid_extent: (u32, u32),
        output_format: wgpu::TextureFormat,
        use_spirv_cache: bool,
    ) -> Self {
        let device_handle = device;
        let device = device_handle.as_ref();
        let pipelines = Arc::new(if use_spirv_cache {
            Pipelines::new(device)
        } else {
            Pipelines::build(device, false)
        });
        Self::new_with_pipelines(
            device_handle,
            scene,
            render_extent,
            grid_extent,
            output_format,
            pipelines,
        )
    }

    /// Build per-scene targets around a pipeline bundle that was prewarmed while
    /// the viewer was loading. The shared bundle survives toggling Raywatcher
    /// off, so re-enabling it does not compile its shader/pipeline set again.
    pub(crate) fn new_with_pipelines(
        device_handle: std::sync::Arc<wgpu::Device>,
        scene: Arc<super::bvh::SceneGeometry>,
        render_extent: (u32, u32),
        grid_extent: (u32, u32),
        output_format: wgpu::TextureFormat,
        pipelines: Arc<Pipelines>,
    ) -> Self {
        let device = device_handle.as_ref();
        eprintln!(
            "[Raywatcher] Target constructor entered: render={}x{}, grid={}x{}, output={:?}",
            render_extent.0.max(1),
            render_extent.1.max(1),
            grid_extent.0.max(1),
            grid_extent.1.max(1),
            output_format
        );
        let constructor_started = std::time::Instant::now();
        // Resolve render-pipeline variants through the shared device bundle.
        // The first instance compiles each format; later scene/GPU instances
        // receive cloned handles to the same native PSOs.
        eprintln!("[Raywatcher] Target stage: resolving format-specific blit/composite PSOs");
        let blit_pipeline = pipelines.blit_render_pipeline(device, COLOUR_FORMAT);
        let blit_output_pipeline = (output_format != COLOUR_FORMAT)
            .then(|| pipelines.blit_render_pipeline(device, output_format));
        let composite_pipeline = pipelines.composite_render_pipeline(device, COLOUR_FORMAT);
        let composite_output_pipeline = (output_format != COLOUR_FORMAT)
            .then(|| pipelines.composite_render_pipeline(device, output_format));
        eprintln!(
            "[Raywatcher] Target stage: format-specific PSOs ready in {:.2}s; persisting shader cache",
            constructor_started.elapsed().as_secs_f32()
        );
        super::shader_cache::save_pipeline_cache(
            super::shader_cache::pipeline_cache(device).as_ref(),
        );
        eprintln!("[Raywatcher] Target stage: shader cache persistence completed");
        let gbuf_prep_uniforms = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("raywatcher gbuf prep params"),
                size: std::mem::size_of::<GbufPrepParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            crate::mem_stats::Category::Other,
        );
        let uniforms = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("raywatcher params"),
                size: std::mem::size_of::<RayParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            crate::mem_stats::Category::Other,
        );
        let mk_denoise_buf = |label: &str| {
            crate::mem_stats::TrackedGpuBuffer::new(
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: std::mem::size_of::<DenoiseParams>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                crate::mem_stats::Category::Other,
            )
        };
        let temporal_uniforms = mk_denoise_buf("raywatcher temporal params");
        let atrous_uniforms: Vec<crate::mem_stats::TrackedGpuBuffer> = (0..MAX_PASSES)
            .map(|_| mk_denoise_buf("raywatcher atrous params"))
            .collect();
        let scene_geom = scene.clone();
        eprintln!("[Raywatcher] Target stage: uploading scene buffers");
        let scene_buffers = SceneBuffers::upload(device, scene);
        eprintln!("[Raywatcher] Target stage: scene buffers uploaded");
        eprintln!(
            "[Raywatcher] Target stage: creating low-resolution grid targets {}x{}",
            grid_extent.0, grid_extent.1
        );
        let grid = GridTargets::new(device, grid_extent.0, grid_extent.1);
        eprintln!("[Raywatcher] Target stage: low-resolution grid targets created");
        eprintln!("[Raywatcher] Target stage: creating sky environment atlas");
        let sky_env_tex = crate::mem_stats::TrackedGpuTexture::estimated(
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("raywatcher sky env atlas"),
                size: wgpu::Extent3d {
                    width: SKY_ENV_WIDTH,
                    height: SKY_ENV_HEIGHT,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: COLOUR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            }),
            crate::mem_stats::Category::RenderTarget,
        );
        let sky_env_view = sky_env_tex.create_view(&Default::default());
        eprintln!(
            "[Raywatcher] Target stage: sky environment atlas created; creating terrain albedo map"
        );
        let terrain_map_tex = crate::mem_stats::TrackedGpuTexture::estimated(
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("raywatcher terrain albedo map"),
                size: wgpu::Extent3d {
                    width: TERRAIN_MAP_SIZE,
                    height: TERRAIN_MAP_SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: COLOUR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            }),
            crate::mem_stats::Category::RenderTarget,
        );
        let terrain_map_view = terrain_map_tex.create_view(&Default::default());
        eprintln!(
            "[Raywatcher] Target stage: static maps created; allocating full-resolution targets"
        );
        let (w, h) = (render_extent.0.max(1), render_extent.1.max(1));
        eprintln!("[Raywatcher] Target stage: allocating history/temporal/filter colour and moment planes");
        let (history_colour_tex, history_colour) = plane(
            device,
            "raywatcher temporal history colour",
            w,
            h,
            COLOUR_FORMAT,
        );
        let (history_moments_tex, history_moments) = plane(
            device,
            "raywatcher temporal history moments",
            w,
            h,
            GUIDE_FORMAT,
        );
        let (temporal_colour_tex, temporal_colour) = plane(
            device,
            "raywatcher temporal colour / à-trous colour B",
            w,
            h,
            COLOUR_FORMAT,
        );
        let (temporal_moments_tex, temporal_moments) = plane(
            device,
            "raywatcher temporal moments / à-trous moments B",
            w,
            h,
            GUIDE_FORMAT,
        );
        // The temporal output is read by à-trous pass 0. The B ping-pong plane
        // is not written until pass 1, after that read has completed. Alias the
        // exact same size/format textures instead of allocating another pair.
        let (filter_colour_a_tex, filter_colour_a) =
            plane(device, "raywatcher filter colour A", w, h, COLOUR_FORMAT);
        let filter_colour_b = temporal_colour_tex.create_view(&Default::default());
        let filter_colour_tex = [filter_colour_a_tex, temporal_colour_tex];
        let filter_colour = [filter_colour_a, filter_colour_b];
        let (filter_moments_a_tex, filter_moments_a) =
            plane(device, "raywatcher filter moments A", w, h, GUIDE_FORMAT);
        let filter_moments_b = temporal_moments_tex.create_view(&Default::default());
        let filter_moments_tex = [filter_moments_a_tex, temporal_moments_tex];
        let filter_moments = [filter_moments_a, filter_moments_b];
        eprintln!(
            "[Raywatcher] Target stage: allocating motion vectors, coverage and depth planes"
        );
        let (motion_tex, motion) = copy_texture_plane(
            device,
            "raywatcher motion vectors",
            w,
            h,
            wgpu::TextureFormat::Rg16Float,
        );
        let (motion_coverage_tex, motion_coverage) = copy_texture_plane(
            device,
            "raywatcher motion coverage",
            w,
            h,
            wgpu::TextureFormat::R8Unorm,
        );
        let (depth_tex, depth) = depth_plane(device, w, h);
        // The full-resolution raster is read only during the reflection trace.
        // The output is written later by denoising / DLSS RR. They have identical
        // extent and format and their lifetimes do not overlap, so keep separate
        // views but back both with the single output allocation.
        let (output, output_view) = plane(
            device,
            "raywatcher output / full-resolution raster",
            w,
            h,
            COLOUR_FORMAT,
        );
        eprintln!("[Raywatcher] Target stage: full-resolution textures allocated; creating raster bind group");
        let screen_raster_view = output.create_view(&Default::default());
        let screen_raster_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raywatcher full-resolution screen raster"),
            layout: &pipelines.screen_raster_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&screen_raster_view),
            }],
        });
        let composite_uniforms = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("raywatcher composite params"),
                contents: bytemuck::bytes_of(&[1.25f32, 0.0, 0.0, 0.0]),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
            crate::mem_stats::Category::Other,
        );
        let composite_extent = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("raywatcher composite extent"),
                contents: bytemuck::bytes_of(&[1.0f32, 1.0, 0.0, 0.0]),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
            crate::mem_stats::Category::Other,
        );
        // Explicitly initialise cache confidence to zero. Hardware DXR mirrors
        // this packed layout and performs its own upload-heap clear on creation.
        eprintln!("[Raywatcher] Target stage: creating radiance cache and ReSTIR buffers");
        let radiance_cache_zeroes = vec![0u8; RADIANCE_CACHE_CELLS * 16];
        let radiance_cache = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("raywatcher world-space radiance cache (packed atomic)"),
                contents: &radiance_cache_zeroes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            }),
            crate::mem_stats::Category::Other,
        );
        let (restir_reservoirs, restir_reservoirs_enabled) =
            create_restir_reservoir_buffer(device, grid_extent);

        eprintln!("[Raywatcher] Target stage: GPU buffers created; creating shader bind groups");
        let trace_bind_group = Self::trace_bindings(
            device,
            &pipelines,
            &uniforms,
            &scene_buffers,
            &grid,
            &sky_env_view,
            &terrain_map_view,
            &radiance_cache,
            &restir_reservoirs,
        );
        let temporal_bind_group = Self::temporal_binding(
            device,
            &pipelines,
            &temporal_uniforms,
            &grid,
            &motion,
            &motion_coverage,
            &depth,
            &history_colour,
            &history_moments,
            &temporal_colour,
            &temporal_moments,
        );
        let atrous_bind_groups = Self::atrous_bindings(
            device,
            &pipelines,
            &atrous_uniforms,
            &grid,
            &depth,
            &motion,
            &motion_coverage,
            &filter_colour,
            &filter_moments,
            &history_colour,
            &history_moments,
            &temporal_colour,
            &temporal_moments,
        );
        let blit_bind_group = Self::blit_binding(device, &pipelines, &output_view);
        eprintln!("[Raywatcher] Target stage: all core bind groups created; prewarming volumetric pipelines");
        // Pre-compile volumetric pipelines alongside the core renderer bundle so
        // enabling either effect never stalls on shader/PSO creation. Their
        // full-resolution targets are not needed until the first active frame:
        // start with 1x1 placeholders and let record() grow them to the real
        // extent. This keeps the PSOs warm without reserving two full-screen
        // volumetric target sets for effects the user may never enable.
        let (prewarmed_canopy, prewarmed_godrays) = std::thread::scope(|scope| {
            let canopy_h = scope.spawn(|| super::canopy::CanopyFogGpu::new(device, (1, 1), 2));
            let godrays = super::godrays::GodRaysGpu::new(
                device,
                (1, 1),
                super::godrays::GodRayQuality::Medium,
            );
            (
                canopy_h.join().expect("canopy precompile worker panicked"),
                godrays,
            )
        });
        eprintln!(
            "[Raywatcher] Target stage: volumetric prewarm completed; all targets ready in {:.2}s",
            constructor_started.elapsed().as_secs_f32()
        );
        Self {
            device: device_handle,
            pipelines,
            gbuf_prep_uniforms,
            gbuf_prep_bind_group: None,
            uniforms,
            temporal_uniforms,
            atrous_uniforms,
            scene: scene_buffers,
            scene_geom,
            dxr: None,
            dxr_previous: None,
            dxr_has_successful_trace: false,
            dxr_failed: false,
            dxr_init: None,
            dxr_init_scene: None,
            dlss_rr: None,
            dlss_rr_failed: false,
            dlss_rr_error: None,
            blit_pipeline: {
                let mut variants = vec![(COLOUR_FORMAT, blit_pipeline)];
                if let Some(pipeline) = blit_output_pipeline {
                    variants.push((output_format, pipeline));
                }
                variants
            },
            blit_bind_group,
            composite_pipeline: {
                let mut variants = vec![(COLOUR_FORMAT, composite_pipeline)];
                if let Some(pipeline) = composite_output_pipeline {
                    variants.push((output_format, pipeline));
                }
                variants
            },
            raster_copy: None,
            screen_raster_view,
            screen_raster_bind_group,
            screen_raster_copy_bind_group: None,
            grid,
            grid_extent,
            render_extent: (w, h),
            trace_bind_group,
            filter_colour,
            filter_moments,
            temporal_bind_group,
            atrous_bind_groups,
            composite_uniforms,
            composite_extent,
            rr_output: None,
            rr_output_view: None,
            rr_output_bind_group: None,
            rr_output_extent: (0, 0),
            radiance_cache,
            restir_reservoirs,
            restir_reservoirs_enabled,
            last_scene_albedo_gain: 1.25,
            filter_colour_tex,
            filter_moments_tex,
            history_colour,
            history_moments,
            _history_colour_tex: history_colour_tex,
            _history_moments_tex: history_moments_tex,
            temporal_colour,
            temporal_moments,
            motion,
            _motion_tex: motion_tex,
            motion_coverage,
            _motion_coverage_tex: motion_coverage_tex,
            depth,
            _depth_tex: depth_tex,
            sky_env_tex,
            sky_env_view,
            sky_env_face_cursor: 0,
            sky_env_initialized: false,
            sky_env_dirty: true,
            sky_env_scratch: None,
            terrain_map_tex,
            terrain_map_view,
            terrain_map_anchor: None,
            terrain_map_dirty: true,
            terrain_map_scratch: None,
            output,
            output_view,
            prev_view_projection: None,
            prev_restir_view_projection: None,
            last_lighting_signature: None,
            last_dlss_rr_lighting_signature: None,
            temporal_reset_this_frame: false,
            dlss_rr_reset_this_frame: false,
            frames: 0,
            traced_last_frame: false,
            last_traced_hardware: None,
            canopy: Some(prewarmed_canopy),
            godrays: Some(prewarmed_godrays),
            volumetrics_only_last_frame: false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn trace_bindings(
        device: &wgpu::Device,
        pipelines: &Pipelines,
        uniforms: &wgpu::Buffer,
        scene: &SceneBuffers,
        grid: &GridTargets,
        sky_env_view: &wgpu::TextureView,
        terrain_map_view: &wgpu::TextureView,
        radiance_cache: &wgpu::Buffer,
        restir_reservoirs: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raywatcher scene"),
            layout: &pipelines.trace_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scene.triangles.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: scene.nodes.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: scene.order.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: scene.materials.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&grid.colour_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&grid.guide_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&grid.reflection_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&grid.normals_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&grid.albedo_view),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(&grid.gbuf_pos_view),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: wgpu::BindingResource::TextureView(&grid.gbuf_norm_view),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: wgpu::BindingResource::TextureView(&grid.gbuf_raster_view),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: wgpu::BindingResource::TextureView(sky_env_view),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::TextureView(terrain_map_view),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: radiance_cache.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 16,
                    resource: restir_reservoirs.as_entire_binding(),
                },
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn temporal_binding(
        device: &wgpu::Device,
        pipelines: &Pipelines,
        uniforms: &wgpu::Buffer,
        grid: &GridTargets,
        motion: &wgpu::TextureView,
        motion_coverage: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        history_colour: &wgpu::TextureView,
        history_moments: &wgpu::TextureView,
        out_colour: &wgpu::TextureView,
        out_moments: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raywatcher temporal"),
            layout: &pipelines.denoise_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&grid.colour_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&grid.guide_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&grid.reflection_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(motion),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(depth),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(history_colour),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(history_moments),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&grid.normals_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(out_colour),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(out_moments),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: wgpu::BindingResource::TextureView(motion_coverage),
                },
            ],
        })
    }

    /// One bind group per filter pass, pre-wired to alternate between the two
    /// ping-pong planes. Pass `i` reads post-temporal (i == 0) or pass `i - 1`'s
    /// output, and writes the other plane.
    #[allow(clippy::too_many_arguments)]
    fn atrous_bindings(
        device: &wgpu::Device,
        pipelines: &Pipelines,
        uniforms: &[crate::mem_stats::TrackedGpuBuffer],
        grid: &GridTargets,
        depth: &wgpu::TextureView,
        motion: &wgpu::TextureView,
        motion_coverage: &wgpu::TextureView,
        colour: &[wgpu::TextureView; 2],
        moments: &[wgpu::TextureView; 2],
        history_colour: &wgpu::TextureView,
        history_moments: &wgpu::TextureView,
        temporal_colour: &wgpu::TextureView,
        temporal_moments: &wgpu::TextureView,
    ) -> Vec<wgpu::BindGroup> {
        let mut groups = Vec::new();
        for i in 0..MAX_PASSES {
            // Pass 0 reads post-temporal output and writes directly into
            // the history pair. This is the same first-filter result that used
            // to be copied into history after the dispatch, but avoids two
            // full-resolution texture copies every frame. Pass 1 reads that
            // history pair and writes plane 1; subsequent passes ping-pong.
            let (read_colour, read_moments) = if i == 0 {
                (temporal_colour, temporal_moments)
            } else if i == 1 {
                (history_colour, history_moments)
            } else {
                let index = (i - 1) % 2;
                (&colour[index], &moments[index])
            };
            let (write_colour, write_moments) = if i == 0 {
                (history_colour, history_moments)
            } else {
                let write = i % 2;
                (&colour[write], &moments[write])
            };
            groups.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raywatcher atrous"),
                layout: &pipelines.denoise_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms[i].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&grid.colour_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&grid.guide_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&grid.reflection_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(motion),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(read_colour),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(read_moments),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(&grid.normals_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: wgpu::BindingResource::TextureView(write_colour),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: wgpu::BindingResource::TextureView(write_moments),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: wgpu::BindingResource::TextureView(motion_coverage),
                    },
                ],
            }));
        }
        groups
    }

    fn blit_binding(
        device: &wgpu::Device,
        pipelines: &Pipelines,
        output_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raywatcher blit"),
            layout: &pipelines.blit_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(output_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&pipelines.blit_sampler),
                },
            ],
        })
    }

    /// Resize the render-extent targets. Returns `false` when the device refused
    /// the size, in which case the caller keeps the module disabled rather than
    /// binding stale targets.
    pub fn resize(
        &mut self,
        device: &wgpu::Device,
        render_extent: (u32, u32),
        grid_extent: (u32, u32),
    ) -> bool {
        let (w, h) = (render_extent.0.max(1), render_extent.1.max(1));
        let grid_extent = (grid_extent.0.max(1), grid_extent.1.max(1));
        if (w, h) == self.render_extent && grid_extent == self.grid_extent {
            return true;
        }
        let grid_changed = grid_extent != self.grid_extent;
        let render_changed = (w, h) != self.render_extent;
        if render_changed {
            // The full-resolution output texture is recreated below. It no
            // longer contains a completed frame, even when resize() is called
            // by the renderer before record() can observe the changed extent.
            // Keep the native raster path enabled until a new RT frame lands.
            self.traced_last_frame = false;
            self.last_traced_hardware = None;
        }
        if grid_changed {
            self.grid = GridTargets::new(device, grid_extent.0, grid_extent.1);
            self.grid_extent = grid_extent;
            let (reservoirs, enabled) = create_restir_reservoir_buffer(device, grid_extent);
            self.restir_reservoirs = reservoirs;
            self.restir_reservoirs_enabled = enabled;
            self.prev_view_projection = None;
            self.prev_restir_view_projection = None;
            self.frames = 0;
        }
        let dxr_resize_error = self
            .dxr
            .as_mut()
            .and_then(|dxr| dxr.resize(device, self.grid_extent, (w, h)).err());
        if let Some(err) = dxr_resize_error {
            self.recover_dxr_after_failure("DXR resize", &err);
        }
        if !render_changed {
            let pipelines = &self.pipelines;
            self.trace_bind_group = Self::trace_bindings(
                device,
                pipelines,
                &self.uniforms,
                &self.scene,
                &self.grid,
                &self.sky_env_view,
                &self.terrain_map_view,
                &self.radiance_cache,
                &self.restir_reservoirs,
            );
            self.temporal_bind_group = Self::temporal_binding(
                device,
                pipelines,
                &self.temporal_uniforms,
                &self.grid,
                &self.motion,
                &self.motion_coverage,
                &self.depth,
                &self.history_colour,
                &self.history_moments,
                &self.temporal_colour,
                &self.temporal_moments,
            );
            self.atrous_bind_groups = Self::atrous_bindings(
                device,
                pipelines,
                &self.atrous_uniforms,
                &self.grid,
                &self.depth,
                &self.motion,
                &self.motion_coverage,
                &self.filter_colour,
                &self.filter_moments,
                &self.history_colour,
                &self.history_moments,
                &self.temporal_colour,
                &self.temporal_moments,
            );
            if self
                .dlss_rr
                .as_ref()
                .is_some_and(|rr| rr.extents() != (self.render_extent, self.rr_output_extent))
            {
                self.dlss_rr = None;
            } else if let Some(rr) = self.dlss_rr.as_mut() {
                rr.invalidate_prep();
            }
            self.gbuf_prep_bind_group = None;
            self.raster_copy = None;
            self.rr_output_bind_group = None;
            self.screen_raster_copy_bind_group = None;
            self.prev_view_projection = None;
            self.prev_restir_view_projection = None;
            self.frames = 0;
            return true;
        }
        let pipelines = &self.pipelines;
        self.render_extent = (w, h);
        let (history_colour_tex, history_colour) = plane(
            device,
            "raywatcher temporal history colour",
            w,
            h,
            COLOUR_FORMAT,
        );
        let (history_moments_tex, history_moments) = plane(
            device,
            "raywatcher temporal history moments",
            w,
            h,
            GUIDE_FORMAT,
        );
        let (temporal_colour_tex, temporal_colour) = plane(
            device,
            "raywatcher temporal colour / à-trous colour B",
            w,
            h,
            COLOUR_FORMAT,
        );
        let (temporal_moments_tex, temporal_moments) = plane(
            device,
            "raywatcher temporal moments / à-trous moments B",
            w,
            h,
            GUIDE_FORMAT,
        );
        // The temporal output is read by à-trous pass 0. The B ping-pong plane
        // is not written until pass 1, after that read has completed. Alias the
        // exact same size/format textures instead of allocating another pair.
        let (filter_colour_a_tex, filter_colour_a) =
            plane(device, "raywatcher filter colour A", w, h, COLOUR_FORMAT);
        let filter_colour_b = temporal_colour_tex.create_view(&Default::default());
        let filter_colour_tex = [filter_colour_a_tex, temporal_colour_tex];
        let filter_colour = [filter_colour_a, filter_colour_b];
        let (filter_moments_a_tex, filter_moments_a) =
            plane(device, "raywatcher filter moments A", w, h, GUIDE_FORMAT);
        let filter_moments_b = temporal_moments_tex.create_view(&Default::default());
        let filter_moments_tex = [filter_moments_a_tex, temporal_moments_tex];
        let filter_moments = [filter_moments_a, filter_moments_b];
        let (motion_tex, motion) = copy_texture_plane(
            device,
            "raywatcher motion vectors",
            w,
            h,
            wgpu::TextureFormat::Rg16Float,
        );
        let (motion_coverage_tex, motion_coverage) = copy_texture_plane(
            device,
            "raywatcher motion coverage",
            w,
            h,
            wgpu::TextureFormat::R8Unorm,
        );
        let (depth_tex, depth) = depth_plane(device, w, h);
        // The full-resolution raster is read only during the reflection trace.
        // The output is written later by denoising / DLSS RR. They have identical
        // extent and format and their lifetimes do not overlap, so keep separate
        // views but back both with the single output allocation.
        let (output, output_view) = plane(
            device,
            "raywatcher output / full-resolution raster",
            w,
            h,
            COLOUR_FORMAT,
        );
        let screen_raster_view = output.create_view(&Default::default());
        let screen_raster_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raywatcher full-resolution screen raster"),
            layout: &pipelines.screen_raster_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&screen_raster_view),
            }],
        });
        self.trace_bind_group = Self::trace_bindings(
            device,
            pipelines,
            &self.uniforms,
            &self.scene,
            &self.grid,
            &self.sky_env_view,
            &self.terrain_map_view,
            &self.radiance_cache,
            &self.restir_reservoirs,
        );
        self.temporal_bind_group = Self::temporal_binding(
            device,
            pipelines,
            &self.temporal_uniforms,
            &self.grid,
            &motion,
            &motion_coverage,
            &depth,
            &history_colour,
            &history_moments,
            &temporal_colour,
            &temporal_moments,
        );
        self.atrous_bind_groups = Self::atrous_bindings(
            device,
            pipelines,
            &self.atrous_uniforms,
            &self.grid,
            &depth,
            &motion,
            &motion_coverage,
            &filter_colour,
            &filter_moments,
            &history_colour,
            &history_moments,
            &temporal_colour,
            &temporal_moments,
        );
        if let Some(rr) = self.dlss_rr.as_mut() {
            if rr.extents() != ((w, h), (w, h)) {
                self.dlss_rr = None;
            } else {
                // Grid or depth views were recreated; rebuild cached prep bindings.
                rr.invalidate_prep();
            }
        }
        self.filter_colour = filter_colour;
        self.filter_moments = filter_moments;
        self.filter_colour_tex = filter_colour_tex;
        self.filter_moments_tex = filter_moments_tex;
        self.history_colour = history_colour;
        self.history_moments = history_moments;
        self._history_colour_tex = history_colour_tex;
        self._history_moments_tex = history_moments_tex;
        self.temporal_colour = temporal_colour;
        self.temporal_moments = temporal_moments;
        self.motion = motion;
        self._motion_tex = motion_tex;
        self.motion_coverage = motion_coverage;
        self._motion_coverage_tex = motion_coverage_tex;
        self.depth = depth;
        self._depth_tex = depth_tex;
        self.blit_bind_group = Self::blit_binding(device, &self.pipelines, &output_view);
        self.raster_copy = None;
        self.screen_raster_view = screen_raster_view;
        self.screen_raster_bind_group = screen_raster_bind_group;
        self.screen_raster_copy_bind_group = None;
        self.rr_output_bind_group = None;
        self.gbuf_prep_bind_group = None;
        self.output = output;
        self.output_view = output_view;
        // A resize invalidates every reprojection.
        self.prev_view_projection = None;
        self.prev_restir_view_projection = None;
        self.frames = 0;
        true
    }

    /// Initialize DXR on the startup worker before moving this GPU state to the render thread.
    pub fn initialize_hardware(&mut self) {
        if self.dxr.is_some() || self.dxr_failed {
            return;
        }
        let started = std::time::Instant::now();
        match super::dxr::DxrTracer::new(
            &self.device,
            &self.scene_geom,
            self.grid_extent,
            self.render_extent,
        ) {
            Ok(tracer) => {
                self.dxr = Some(tracer);
                let msg = format!(
                    "[Raywatcher] Hardware backend prepared in {:.1}s on initialization worker",
                    started.elapsed().as_secs_f32()
                );
                eprintln!("{msg}");
                crate::diagnostics::session(&msg);
            }
            Err(err) => {
                let msg =
                    format!("[Raywatcher] DXR 1.1 init failed ({err}); falling back to Software");
                eprintln!("{msg}");
                crate::diagnostics::session(&msg);
                self.dxr_failed = true;
            }
        }
    }

    /// Rebuild an existing DXR tracer for the newest scene. At most one DXR
    /// worker is allowed in flight; its result is tagged with the Arc snapshot
    /// it built so intermediate scene changes can be coalesced.
    fn begin_dxr_scene_rebuild(
        &mut self,
        existing: Option<super::dxr::DxrTracer>,
        scene: Arc<super::bvh::SceneGeometry>,
    ) {
        debug_assert!(self.dxr_init.is_none());
        if self.dxr_init.is_some() {
            // The in-flight worker already owns the serialized rebuild slot.
            // Its completion path detects stale scene snapshots and queues the
            // newest one; an overlapping request must not disable a live tracer.
            eprintln!(
                "[Raywatcher] Ignoring overlapping DXR scene rebuild request; the in-flight worker will reconcile the newest scene"
            );
            return;
        }
        let worker_device = std::sync::Arc::clone(&self.device);
        let grid_extent = self.grid_extent;
        let render_extent = self.render_extent;
        let worker_scene = scene.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        let spawn = std::thread::Builder::new()
            .name("pwe-raywatcher-dxr-scene".to_string())
            .spawn(move || {
                let started = std::time::Instant::now();
                let result = match existing {
                    Some(mut tracer) => tracer.set_scene(&worker_scene).map(|()| tracer),
                    None => super::dxr::DxrTracer::new(
                        &worker_device,
                        &worker_scene,
                        grid_extent,
                        render_extent,
                    ),
                };
                let msg = format!(
                    "[Raywatcher] Background DXR scene/AS rebuild took {:.1}s ({} triangles, success={})",
                    started.elapsed().as_secs_f32(),
                    worker_scene.triangles.len(),
                    result.is_ok()
                );
                eprintln!("{msg}");
                crate::diagnostics::session(&msg);
                if tx.send(result).is_err() {
                    eprintln!(
                        "[Raywatcher] DXR scene rebuild result receiver was retired; dropping the completed result"
                    );
                }
            });
        match spawn {
            Ok(_) => {
                self.dxr_init = Some(rx);
                self.dxr_init_scene = Some(scene);
            }
            Err(err) => {
                self.handle_dxr_build_failure("DXR scene rebuild worker spawn", err);
            }
        }
    }

    fn begin_dxr_initialization(&mut self) {
        if self.dxr.is_some() || self.dxr_failed || self.dxr_init.is_some() {
            return;
        }
        let worker_device = std::sync::Arc::clone(&self.device);
        let scene = self.scene_geom.clone();
        let grid_extent = self.grid_extent;
        let render_extent = self.render_extent;
        let triangle_count = scene.triangles.len();
        let (tx, rx) = std::sync::mpsc::channel();
        let worker_scene = scene.clone();
        let spawn = std::thread::Builder::new()
            .name("pwe-raywatcher-dxr-init".to_string())
            .spawn(move || {
                let started = std::time::Instant::now();
                let result = super::dxr::DxrTracer::new(
                    &worker_device,
                    &worker_scene,
                    grid_extent,
                    render_extent,
                );
                let msg = format!(
                    "[Raywatcher] Background DXR build finished in {:.1}s ({} triangles, success={})",
                    started.elapsed().as_secs_f32(),
                    triangle_count,
                    result.is_ok()
                );
                eprintln!("{msg}");
                crate::diagnostics::session(&msg);
                if tx.send(result).is_err() {
                    eprintln!(
                        "[Raywatcher] DXR initialization result receiver was retired; dropping the completed result"
                    );
                }
            });
        match spawn {
            Ok(_) => {
                self.dxr_init = Some(rx);
                self.dxr_init_scene = Some(scene);
            }
            Err(err) => {
                self.dxr_init_scene = None;
                self.dxr_failed = true;
                eprintln!("[Raywatcher] Could not start DXR initialization worker ({err}); using Software");
            }
        }
    }

    /// End a failed background DXR build without discarding a tracer that
    /// already produced valid frames. Replacement scenes are speculative: a
    /// failed replacement must leave the last complete acceleration structure
    /// available. Only a failed first-use build (no previous tracer) disables
    /// Hardware and permits the Software fallback policy to take over.
    fn handle_dxr_build_failure(&mut self, stage: &str, error: impl std::fmt::Display) {
        self.dxr_init = None;
        self.dxr_init_scene = None;
        if let Some(previous) = self.dxr_previous.take() {
            if let Some(candidate) = self.dxr.replace(previous) {
                retire_dxr_async(candidate);
            }
        }
        if self.dxr.is_some() {
            eprintln!(
                "[Raywatcher] {stage} failed ({error}); retaining the previous working DXR tracer and its last complete acceleration structure"
            );
        } else {
            self.dxr_failed = true;
            self.dxr_has_successful_trace = false;
            eprintln!(
                "[Raywatcher] {stage} failed ({error}); no previous DXR tracer is available, falling back to Software"
            );
        }
    }

    /// Recover from a DXR operation failure. If a candidate scene failed its
    /// first dispatch, immediately restore the tracer that was producing valid
    /// frames before the scene swap. Keeping the failed candidate active would
    /// leave Hardware with no CPU-BVH fallback and make the missing effects
    /// persist indefinitely.
    fn recover_dxr_after_failure(&mut self, stage: &str, error: &str) -> bool {
        if let Some(previous) = self.dxr_previous.take() {
            if let Some(candidate) = self.dxr.replace(previous) {
                retire_dxr_async(candidate);
            }
            self.dxr_has_successful_trace = true;
            self.last_traced_hardware = Some(true);
            eprintln!(
                "[Raywatcher] {stage} failed on the replacement scene ({error}); restored the previous working DXR tracer"
            );
            return true;
        }
        if self.dxr.is_some() && self.dxr_has_successful_trace {
            eprintln!(
                "[Raywatcher] {stage} failed ({error}); keeping the previously working DXR tracer and retrying next frame"
            );
            return true;
        }
        if let Some(failed) = self.dxr.take() {
            retire_dxr_async(failed);
        }
        self.dxr_failed = true;
        self.dxr_has_successful_trace = false;
        self.last_traced_hardware = None;
        eprintln!(
            "[Raywatcher] {stage} failed ({error}); no validated DXR tracer is available, falling back to Software"
        );
        false
    }

    /// false means the sole in-flight worker is still running, or a stale
    /// result was immediately queued against the latest scene.
    fn poll_dxr_initialization(&mut self, device: &wgpu::Device) -> bool {
        let Some(rx) = self.dxr_init.as_ref() else {
            return true;
        };
        let built_scene = self.dxr_init_scene.clone();
        match rx.try_recv() {
            Ok(Ok(mut tracer)) => {
                self.dxr_init = None;
                self.dxr_init_scene = None;
                if !built_scene
                    .as_ref()
                    .is_some_and(|built| std::sync::Arc::ptr_eq(built, &self.scene_geom))
                {
                    // The camera/world changed during the build. Reuse the now
                    // initialised tracer, but build only the latest scene; do
                    // not throw away the expensive tracer or start another
                    // independent DxrTracer::new() worker.
                    self.begin_dxr_scene_rebuild(Some(tracer), self.scene_geom.clone());
                    return false;
                }
                if let Err(err) = tracer.resize(device, self.grid_extent, self.render_extent) {
                    // The candidate was not usable, but the old tracer may still
                    // be rendering the previous complete scene. Retire only the
                    // candidate; handle_dxr_build_failure keeps the old one alive.
                    retire_dxr_async(tracer);
                    self.handle_dxr_build_failure("DXR replacement target resize", err);
                } else {
                    // The candidate has finished AS construction, but its first
                    // DXR dispatch can still fail (for example after a device-side
                    // resource/state problem). Keep the previous working tracer
                    // until this candidate has produced one complete trace.
                    if let Some(old) = self.dxr.replace(tracer) {
                        if self.dxr_previous.is_none() {
                            self.dxr_previous = Some(old);
                        } else {
                            // The retained backup is the original known-good tracer.
                            // This current tracer is only an unvalidated candidate.
                            retire_dxr_async(old);
                        }
                    }
                }
                true
            }
            Ok(Err(err)) => {
                self.handle_dxr_build_failure("DXR background initialization / scene rebuild", err);
                true
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => false,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.handle_dxr_build_failure(
                    "DXR background worker",
                    "worker exited without returning a result",
                );
                true
            }
        }
    }

    pub fn hardware_initializing(&self) -> bool {
        self.dxr_init.is_some()
    }

    /// Clear view-dependent canopy shafts and temporal fog when the harvested
    /// scene is replaced or the feature has been idle. The expensive tracer,
    /// acceleration structures and render resources remain resident.
    pub fn invalidate_canopy(&mut self) {
        if let Some(canopy) = self.canopy.as_mut() {
            canopy.invalidate_history();
        }
        if let Some(godrays) = self.godrays.as_mut() {
            godrays.invalidate_history();
        }
    }

    /// DXR failed and the renderer must harvest a CPU-BVH scene before the
    /// Software fallback can safely replace native raster lighting.
    pub fn hardware_failed(&self) -> bool {
        self.dxr_failed
    }

    /// Whether the previous frame produced a complete RT output. A
    /// triangles-only Hardware scene is not a valid Software replacement after
    /// DXR failure: it has no CPU BVH to provide occlusion or shadows.
    pub fn can_replace_raster_effects(&self) -> bool {
        self.traced_last_frame
            && (!self.dxr_failed
                || software_fallback_ready(self.scene.counts.triangles, self.scene.counts.nodes))
    }

    /// Preflight whether the backend can dispatch a new trace on this frame.
    /// During a scene rebuild the old DXR tracer remains available; first-use
    /// initialization and missing software BVHs correctly report not-ready.
    pub fn can_trace_this_frame(&self, hardware_mode: bool) -> bool {
        if hardware_mode && !self.dxr_failed {
            self.dxr.is_some()
        } else {
            software_fallback_ready(self.scene.counts.triangles, self.scene.counts.nodes)
        }
    }

    pub fn can_replace_water_reflections(&self) -> bool {
        self.can_replace_raster_effects()
    }

    /// Replace the scene. Called when the resident terrain set, tree set or
    /// water areas change.
    pub fn set_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: Arc<super::bvh::SceneGeometry>,
    ) {
        // Duplicate notifications for the same immutable snapshot are common
        // around asynchronous harvest completion. Skip buffer uploads, canopy
        // invalidation, bind-group recreation and DXR worker scheduling.
        if Arc::ptr_eq(&self.scene_geom, &scene) {
            return;
        }
        let previous_triangle_count = self.scene_geom.triangles.len();
        let incoming_triangle_count = scene.triangles.len();
        // A transient harvest can publish an empty snapshot while nearby world
        // pages are changing. Swapping that into DXR would produce a valid but
        // completely unoccluded trace, permanently replacing the last useful
        // scene. Treat an empty replacement as incomplete while a real scene is
        // already resident; the next non-empty harvest can still be adopted.
        if previous_triangle_count > 0 && incoming_triangle_count == 0 {
            eprintln!(
                "[Raywatcher] Rejecting empty scene replacement; keeping the previous {}-triangle DXR scene",
                previous_triangle_count
            );
            return;
        }
        eprintln!(
            "[Raywatcher] Scene replacement requested: {} -> {} triangles",
            previous_triangle_count, incoming_triangle_count
        );
        // Do not drop dxr_init: dropping the receiver does not stop its detached
        // worker, and the next frame would start another full acceleration-
        // structure build. Keep the sole worker and let poll_dxr_initialization
        // notice that its scene snapshot is stale, then rebuild the newest one.
        self.invalidate_canopy();
        self.scene_geom = scene.clone();
        self.scene.update(device, queue, scene.clone());
        // Keep the temporal reprojection state across scene swaps. The depth
        // validation rejects disoccluded pixels; camera cuts still reset history
        // through the explicit camera_jumped path.
        // Keep a previously useful tracer live while a replacement scene is
        // built in the background. During first-use bootstrap, however, the
        // tracer has never produced a frame and is backed only by the temporary
        // empty scene: move that tracer into the worker and rebuild its AS in
        // place, reusing its already-compiled DXR PSO, command ring, targets,
        // and grow-only scratch/instance buffers instead of creating a second
        // complete DxrTracer.
        if self.dxr_init.is_none() {
            let reusable = if self.dxr_has_successful_trace {
                None
            } else {
                self.dxr.take()
            };
            if reusable.is_some() || self.dxr.is_some() {
                self.begin_dxr_scene_rebuild(reusable, scene);
            }
        }
        self.trace_bind_group = Self::trace_bindings(
            device,
            &self.pipelines,
            &self.uniforms,
            &self.scene,
            &self.grid,
            &self.sky_env_view,
            &self.terrain_map_view,
            &self.radiance_cache,
            &self.restir_reservoirs,
        );
    }

    /// Record one frame's ray pass and denoiser into `encoder`.
    ///
    /// `motion` and `depth` are the scene's own motion vectors and depth, so the
    /// denoiser reprojects with the same data the upscaler will — that is what
    /// keeps the denoised image and the reconstructed image aligned.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        params: &FrameParams,
        plan: &super::plan::Plan,
        settings: &super::plan::Settings,
        timestamp_queries: Option<&wgpu::QuerySet>,
        hardware_mode: bool,
        transport: &super::shade::TransportConfig,
        config: &DenoiseConfig,
        motion: &wgpu::Texture,
        motion_coverage: &wgpu::Texture,
        depth: &wgpu::Texture,
        water: &[super::harvest::WaterSurface],
        point_lights: &[super::frame::PointLight],
        unjittered_vp: glam::Mat4,
        has_object_mv: bool,
        walker_pos: Option<(glam::Vec3, bool)>,
        walker_character_rt_verts: &[[f32; 3]],
        walker_rt_verts: &[[f32; 3]],
    ) {
        self.traced_last_frame = false;
        self.volumetrics_only_last_frame = false;
        self.temporal_reset_this_frame = false;
        self.dlss_rr_reset_this_frame = false;
        if !plan.trace {
            // A disabled Raywatcher plan must not leave last frame's retained
            // volumetric layers marked active for composite_to().
            if let Some(canopy) = self.canopy.as_mut() {
                canopy.invalidate_history();
            }
            if let Some(godrays) = self.godrays.as_mut() {
                godrays.invalidate_history();
            }
            return;
        }
        // Copy hardware depth FIRST so both the 1:1 G-buffer prep pass and the
        // denoiser/DLSS RR consume the exact raster depth from the world pass.
        // WebGPU/wgpu requires depth-texture copies to cover the ENTIRE source
        // texture (`Transfer(InvalidDepthTextureExtent)` otherwise). Resize
        // internal render targets first if the incoming depth extent differs.
        let depth_ext = (depth.width().max(1), depth.height().max(1));
        let resized = depth_ext != self.render_extent;
        if resized {
            self.resize(device, depth_ext, plan.grid);
        }
        // Camera continuity alone is not enough for temporal reuse: the same
        // pixel can receive entirely different direct light and shadow values
        // while the camera remains still as the world clock advances.
        let lighting_signature = lighting_history_signature(params);
        if lighting_history_changed(self.last_lighting_signature, lighting_signature) {
            self.last_lighting_signature = Some(lighting_signature);
            // ReSTIR reservoirs and SVGF's local temporal accumulation are
            // tied to the current lighting. Reset those histories, but retain
            // the camera's previous VP when RR is active: NGX's temporal model
            // is designed to persist across ordinary lighting changes, and a
            // hard Reset on every small day/night step produces blur/no-blur
            // popping instead of gradual adaptation.
            self.temporal_reset_this_frame = true;
            self.frames = 0;
            self.prev_restir_view_projection = None;
            if plan.reconstruction != super::plan::RayReconstruction::DlssRayReconstruction {
                self.prev_view_projection = None;
            }
            if let Some(dxr) = self.dxr.as_mut() {
                dxr.invalidate_restir_history();
            }
        } else if self.last_lighting_signature.is_none() {
            self.last_lighting_signature = Some(lighting_signature);
        }
        if major_lighting_history_changed(self.last_dlss_rr_lighting_signature, lighting_signature)
        {
            self.last_dlss_rr_lighting_signature = Some(lighting_signature);
            self.dlss_rr_reset_this_frame = true;
        } else if self.last_dlss_rr_lighting_signature.is_none() {
            self.last_dlss_rr_lighting_signature = Some(lighting_signature);
        }
        // Build/poll DXR before recording the G-buffer or trace dispatch. While
        // Hardware is preparing a new AS, retain the previous complete RT image
        // (or leave the raster untouched on first use) instead of doubling the
        // load with a Software trace on every frame.
        // Volumetrics are independent layers inside Raywatcher. If Hardware
        // tracing is still building its first acceleration structure, do not
        // return before recording them: use the raster depth plus the CPU BVH
        // visibility maps already harvested for the volumetric consumers.
        // Core ray replacements remain disabled until a complete DXR frame is
        // ready; the host's RasterOverrides readiness gate keeps native terms.
        let mut hardware_trace_pending = false;
        if hardware_mode && !self.dxr_failed {
            if self.dxr_init.is_some() {
                if !self.poll_dxr_initialization(device) && self.dxr.is_none() {
                    hardware_trace_pending = true;
                }
                // On a scene swap the old tracer remains live. Continue tracing
                // it every frame while the replacement AS builds in parallel.
            } else if self.dxr.is_none() {
                self.begin_dxr_initialization();
                if !self.poll_dxr_initialization(device) {
                    hardware_trace_pending = true;
                }
            }
        }
        // A failed DXR backend can leave a triangles-only snapshot; a pending
        // first-use hardware build can also make transport unavailable. In both
        // cases, keep the independent volumetric pass alive over raster depth.
        let volumetric_fallback = (hardware_trace_pending
            || (self.dxr_failed
                && !software_fallback_ready(self.scene.counts.triangles, self.scene.counts.nodes)))
            && settings.volumetrics_active();
        if (hardware_trace_pending
            || (self.dxr_failed
                && !software_fallback_ready(self.scene.counts.triangles, self.scene.counts.nodes)))
            && !volumetric_fallback
        {
            return;
        }
        let (rw, rh) = self.render_extent;
        let skip_inhouse =
            plan.reconstruction == super::plan::RayReconstruction::DlssRayReconstruction;
        // Both `gbuf_prep` (binding 1) and `composite_rr_to_view` (binding 3)
        // read `self.depth`, which views `self._depth_tex`. Always refresh the
        // internal depth copy when DLSS RR is selected so effects never go
        // blank (zeroed depth) or lock shadows to the camera (stale depth)
        // when volumetrics are disabled.
        let depth_copied = true;
        if depth_copied {
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: depth,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::DepthOnly,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self._depth_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::DepthOnly,
                },
                wgpu::Extent3d {
                    width: rw,
                    height: rh,
                    depth_or_array_layers: 1,
                },
            );
        }

        // A god-ray-only plan leaves the native raster scene intact and
        // skips the core path tracer entirely. It still prepares the shared
        // light-space visibility maps and records the independent volume pass.
        if (plan.effects.count() == 0 || volumetric_fallback) && settings.volumetrics_active() {
            if has_object_mv {
                encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: motion,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: &self._motion_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d {
                        width: rw.min(motion.width()),
                        height: rh.min(motion.height()),
                        depth_or_array_layers: 1,
                    },
                );
                encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: motion_coverage,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: &self._motion_coverage_tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d {
                        width: rw.min(motion_coverage.width()),
                        height: rh.min(motion_coverage.height()),
                        depth_or_array_layers: 1,
                    },
                );
            }
            let run_fog = settings.canopy_fog_active();
            // God rays can still scatter along celestial directions without a
            // BVH; their shader bypasses visibility sampling in that case.
            let run_godrays = settings.godrays_active();
            if run_fog || run_godrays {
                let render_extent = self.render_extent;
                let canopy = self.canopy.get_or_insert_with(|| {
                    super::canopy::CanopyFogGpu::new(
                        device,
                        render_extent,
                        settings.canopy_resolution_scale,
                    )
                });
                // Ambient fog is independent of the compute BVH. Canopy's
                // directional shafts require visibility maps; god rays fall back
                // to unoccluded scattering while those maps are unavailable.
                canopy.record(
                    device,
                    queue,
                    encoder,
                    &self.scene,
                    params,
                    settings,
                    run_fog,
                    has_object_mv,
                    walker_rt_verts,
                    &self.depth,
                    &self.motion,
                    &self.motion_coverage,
                    unjittered_vp,
                    timestamp_queries,
                );
                if run_godrays {
                    let visibility = canopy.visibility_views();
                    let godrays = self.godrays.get_or_insert_with(|| {
                        super::godrays::GodRaysGpu::new(
                            device,
                            render_extent,
                            settings.godrays_quality,
                        )
                    });
                    godrays.record(
                        device,
                        queue,
                        encoder,
                        params,
                        settings,
                        timestamp_queries,
                        &self.depth,
                        &self.motion,
                        &self.motion_coverage,
                        has_object_mv,
                        unjittered_vp,
                        &visibility,
                    );
                } else if let Some(godrays) = self.godrays.as_mut() {
                    godrays.invalidate_history();
                }
            } else {
                if let Some(canopy) = self.canopy.as_mut() {
                    canopy.invalidate_history();
                }
                if let Some(godrays) = self.godrays.as_mut() {
                    godrays.invalidate_history();
                }
            }
            self.frames = 0;
            self.prev_view_projection = None;
            self.prev_restir_view_projection = None;
            self.last_traced_hardware = None;
            self.volumetrics_only_last_frame = true;
            // The host compositor is gated by traced_last_frame(). Volumetrics
            // do not run the core path tracer, but they still produce a complete
            // raster-plus-volume frame that must reach composite_to().
            self.traced_last_frame = true;
            return;
        }

        // Build the 1:1 depth-anchored G-buffer (world pos, normal, water
        // roughness, and untouched raster colour) at ray-grid resolution.
        if self.gbuf_prep_bind_group.is_none() {
            let raster_view = self
                .raster_copy
                .as_ref()
                .map(|(_, _, _, v, _)| v)
                .unwrap_or(&self.output_view);
            self.gbuf_prep_bind_group =
                Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("raywatcher gbuf prep"),
                    layout: &self.pipelines.gbuf_prep_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.gbuf_prep_uniforms.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&self.depth),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(raster_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&self.grid.gbuf_pos_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(&self.grid.gbuf_norm_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::TextureView(
                                &self.grid.gbuf_raster_view,
                            ),
                        },
                    ],
                }));
        }
        let prep_packed = GbufPrepParams::pack(params, plan.grid, self.render_extent, water);
        queue.write_buffer(
            &self.gbuf_prep_uniforms,
            0,
            bytemuck::bytes_of(&prep_packed),
        );
        if let Some(queries) = timestamp_queries {
            encoder.write_timestamp(queries, crate::gpu::GPU_QUERY_RAY_GBUF_START);
        }
        if let Some(ref bg) = self.gbuf_prep_bind_group {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("raywatcher gbuf prep"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines.gbuf_prep);
            pass.set_bind_group(0, bg, &[]);
            let (gw, gh) = plan.grid;
            pass.dispatch_workgroups(gw.div_ceil(8), gh.div_ceil(8), 1);
        }

        if let Some(queries) = timestamp_queries {
            encoder.write_timestamp(queries, crate::gpu::GPU_QUERY_RAY_GBUF_END);
        }
        let mut packed = RayParams::pack(
            params,
            plan,
            transport,
            [
                self.scene.counts.triangles,
                self.scene.counts.nodes,
                self.scene.counts.materials,
            ],
            point_lights,
        );
        // This slice contains only Walker vertices; Populator actors are appended
        // afterwards and must not enlarge the character's receiver mask.
        let has_walker_bounds = walker_geometry_sphere(walker_character_rt_verts)
            .map(|(center, radius)| {
                packed.sun_direction[3] = center.x;
                packed.sun_colour[3] = center.y;
                packed.ambient[3] = center.z;
                packed.eye[3] = radius;
                packed.fog_colour[3] = 1.0;
            })
            .is_some();
        packed.restir_prev_clip_from_current = restir_clip_to_previous_jittered(
            params.view_projection,
            self.prev_restir_view_projection,
        );
        packed.frame[3] = if restir_history_valid_for_frame(
            params.history_valid,
            self.frames,
            self.prev_restir_view_projection.is_some(),
        ) {
            1.0
        } else {
            0.0
        };
        // This is an allocation-valid bit, not the GI effect toggle. If GI is
        // disabled, the shader clears valid history rather than reusing stale light.
        packed.restir[0] = if self.restir_reservoirs_enabled {
            1.0
        } else {
            0.0
        };
        // Keep the original adaptive ray quality; performance is addressed
        // through the asynchronous scene/AS path and reduced redundant work,
        // never by lowering the per-pixel adaptive sample ceiling.
        packed.restir[1] = adaptive_sample_ceiling(plan.samples);
        packed.restir[2] = 4.0;
        packed.restir[3] = (self.frames & 1) as f32;
        if has_object_mv {
            packed.effects[1] = (packed.effects[1] as u32 | 2048u32) as f32;
        }
        if let Some((wpos, flying)) = walker_pos {
            if !has_walker_bounds {
                packed.sun_direction[3] = wpos.x;
                packed.sun_colour[3] = wpos.y;
                packed.ambient[3] = wpos.z;
            }
            packed.fog_colour[3] = if flying { 2.0 } else { 1.0 };
        }
        packed.terrain_map_bounds = self.terrain_map_bounds();
        let scene_albedo_gain = compute_scene_albedo_gain(
            params.sun.colour,
            params.sun.intensity,
            transport.lighting.ambient,
            transport.ambient_strength,
        );
        self.last_scene_albedo_gain = scene_albedo_gain;
        queue.write_buffer(
            &self.composite_uniforms,
            0,
            bytemuck::bytes_of(&[scene_albedo_gain, 0.0, 0.0, 0.0]),
        );

        // The frame-level caller invokes reconstruct_dlss_rr after this trace
        // pass and records the in-house denoiser immediately if RR returns
        // false. This deliberately skips the local pass only while RR is
        // selected, avoiding a duplicate denoise on successful RR frames while
        // preserving same-frame fallback (including the first RR frame).
        if let Some(queries) = timestamp_queries {
            encoder.write_timestamp(queries, crate::gpu::GPU_QUERY_RAY_TRACE_START);
        }
        let mut traced_hw = false;

        // Track the backend actually used for this frame, not the requested
        // mode. A scene rebuild keeps the previous tracer active, so the
        // backend does not change and valid temporal history is preserved.
        let requested_hardware = hardware_trace_ready(
            hardware_mode,
            self.dxr_failed,
            self.dxr.is_some(),
            self.dxr_init.is_some(),
        );
        if self
            .last_traced_hardware
            .is_some_and(|previous| previous != requested_hardware)
        {
            self.frames = 0;
            self.prev_view_projection = None;
            self.prev_restir_view_projection = None;
            if let Some(dxr) = self.dxr.as_mut() {
                dxr.invalidate_restir_history();
            }
        }

        let mut dynamic_update_error = None;
        let mut dxr_trace_error = None;
        let mut dynamic_update_cpu_ms = 0.0f64;
        let mut dxr_gbuf_submit_cpu_ms = 0.0f64;
        let mut dxr_trace_encode_cpu_ms = 0.0f64;
        if requested_hardware {
            if let Some(dxr) = self.dxr.as_mut() {
                let dynamic_started = std::time::Instant::now();
                if let Err(error) = dxr.update_dynamic_character(walker_rt_verts) {
                    dynamic_update_error = Some(error);
                }
                dynamic_update_cpu_ms = dynamic_started.elapsed().as_secs_f64() * 1000.0;
                if dynamic_update_error.is_none() {
                    // Copy the freshly built G-buffer planes into the shared DX12
                    // inputs and submit the wgpu encoder so the world pass +
                    // G-buffer prep complete on the GPU before DXR dispatches.
                    let gbuf_submit_started = std::time::Instant::now();
                    dxr.copy_gbuf_inputs(
                        encoder,
                        &self.grid.gbuf_pos,
                        &self.grid.gbuf_norm,
                        &self.grid.gbuf_raster,
                        &self.output,
                        plan.effects.reflections || plan.effects.global_illumination,
                        &self.sky_env_tex,
                        self.sky_env_dirty,
                        &self.terrain_map_tex,
                        self.terrain_map_dirty,
                    );
                    self.sky_env_dirty = false;
                    self.terrain_map_dirty = false;
                    let pending = std::mem::replace(
                        encoder,
                        device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("raywatcher post-dxr"),
                        }),
                    );
                    queue.submit(Some(pending.finish()));
                    dxr_gbuf_submit_cpu_ms = gbuf_submit_started.elapsed().as_secs_f64() * 1000.0;
                    // Opt #16: Nothing consumes grid.guide after compose_pass elimination; skip UAV write & copy.
                    let dst_guide: Option<&wgpu::Texture> = None;
                    let dst_albedo: Option<&wgpu::Texture> =
                        skip_inhouse.then_some(&*self.grid.albedo);
                    packed.point_light_meta[2] = if dst_albedo.is_some() { 1.0 } else { 0.0 };
                    packed.point_light_meta[3] = if dst_guide.is_some() { 1.0 } else { 0.0 };
                    let dxr_trace_started = std::time::Instant::now();
                    match dxr.trace(
                        encoder,
                        &packed,
                        plan.grid,
                        &self.grid.colour,
                        dst_guide,
                        &self.grid.reflection,
                        &self.grid.normals,
                        dst_albedo,
                    ) {
                        Ok(()) => traced_hw = true,
                        Err(err) => {
                            dxr_trace_error = Some(err);
                        }
                    }
                    dxr_trace_encode_cpu_ms = dxr_trace_started.elapsed().as_secs_f64() * 1000.0;
                }
            }
        }
        if traced_hw {
            // A new acceleration structure is trusted only after it has completed
            // an actual trace, not merely because its BLAS/TLAS build succeeded.
            self.dxr_has_successful_trace = true;
            if let Some(previous) = self.dxr_previous.take() {
                retire_dxr_async(previous);
            }
        }
        if let Some(error) = dxr_trace_error {
            let recovered = self.recover_dxr_after_failure("DXR trace", &error);
            if !software_fallback_ready(self.scene.counts.triangles, self.scene.counts.nodes) {
                // The hardware scene deliberately skipped its CPU BVH. Keep a
                // known-good tracer for the next frame or leave native raster
                // effects enabled; never permanently disable the RT stack on a
                // single failed dispatch from a previously working tracer.
                if recovered {
                    self.last_traced_hardware = Some(true);
                }
                return;
            }
        }
        if requested_hardware && self.frames % 120 == 0 {
            eprintln!(
                "[Timing][Raywatcher DXR CPU] dynamic BLAS/TLAS update={:.3} ms; G-buffer copy+submit={:.3} ms; DXR trace encode={:.3} ms",
                dynamic_update_cpu_ms,
                dxr_gbuf_submit_cpu_ms,
                dxr_trace_encode_cpu_ms,
            );
        }
        if let Some(error) = dynamic_update_error {
            let recovered =
                self.recover_dxr_after_failure("dynamic character BLAS/TLAS update", &error);
            if !software_fallback_ready(self.scene.counts.triangles, self.scene.counts.nodes) {
                if recovered {
                    self.last_traced_hardware = Some(true);
                }
                return;
            }
        }

        if !traced_hw {
            let trace_pipeline = match self.pipelines.software_trace_pipeline(device) {
                Ok(pipeline) => pipeline,
                Err(error) => {
                    eprintln!(
                        "[Raywatcher] software trace fallback could not be prepared: {error}"
                    );
                    self.last_traced_hardware = None;
                    self.traced_last_frame = false;
                    return;
                }
            };
            queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&packed));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("raywatcher trace"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&trace_pipeline);
            pass.set_bind_group(0, &self.trace_bind_group, &[]);
            pass.set_bind_group(1, &self.screen_raster_bind_group, &[]);
            let (w, h) = plan.grid;
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }

        if let Some(queries) = timestamp_queries {
            encoder.write_timestamp(queries, crate::gpu::GPU_QUERY_RAY_TRACE_END);
        }
        if !skip_inhouse {
            if let Some(queries) = timestamp_queries {
                encoder.write_timestamp(queries, crate::gpu::GPU_QUERY_RAY_DENOISE_START);
            }
            self.record_denoise(
                device,
                queue,
                encoder,
                params,
                config,
                motion,
                motion_coverage,
                depth,
                depth_copied,
                unjittered_vp,
                has_object_mv,
                timestamp_queries,
            );
            if let Some(queries) = timestamp_queries {
                encoder.write_timestamp(queries, crate::gpu::GPU_QUERY_RAY_DENOISE_END);
            }
        } else if settings.volumetrics_active() && has_object_mv {
            // DLSS RR bypasses the in-house denoiser (and its motion-copy step).
            // Both volumetric consumers still need current-frame object vectors.
            let (rw, rh) = self.render_extent;
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: motion,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self._motion_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: rw.min(motion.width()),
                    height: rh.min(motion.height()),
                    depth_or_array_layers: 1,
                },
            );
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: motion_coverage,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self._motion_coverage_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: rw.min(motion_coverage.width()),
                    height: rh.min(motion_coverage.height()),
                    depth_or_array_layers: 1,
                },
            );
        }

        // The shared visibility-map owner is lazy and exists whenever either
        // volumetric effect needs it. Fog may be disabled while god rays continue
        // to use the exact same static and current-frame dynamic occluder maps.
        if settings.volumetrics_active() {
            let render_extent = self.render_extent;
            let resolution_scale = settings.canopy_resolution_scale;
            let canopy = self.canopy.get_or_insert_with(|| {
                super::canopy::CanopyFogGpu::new(device, render_extent, resolution_scale)
            });
            canopy.record(
                device,
                queue,
                encoder,
                &self.scene,
                params,
                settings,
                settings.canopy_fog_active(),
                has_object_mv,
                walker_rt_verts,
                &self.depth,
                &self.motion,
                &self.motion_coverage,
                unjittered_vp,
                timestamp_queries,
            );
            if settings.godrays_active() {
                let visibility = canopy.visibility_views();
                let godrays = self.godrays.get_or_insert_with(|| {
                    super::godrays::GodRaysGpu::new(
                        device,
                        self.render_extent,
                        settings.godrays_quality,
                    )
                });
                godrays.record(
                    device,
                    queue,
                    encoder,
                    params,
                    settings,
                    timestamp_queries,
                    &self.depth,
                    &self.motion,
                    &self.motion_coverage,
                    has_object_mv,
                    unjittered_vp,
                    &visibility,
                );
            } else if let Some(godrays) = self.godrays.as_mut() {
                godrays.invalidate_history();
            }
        } else {
            if let Some(canopy) = self.canopy.as_mut() {
                canopy.invalidate_history();
            }
            if let Some(godrays) = self.godrays.as_mut() {
                godrays.invalidate_history();
            }
        }

        // The next frame's ReSTIR reservoirs index the ray grid as it was
        // jittered for this frame. Keep this separate from the unjittered
        // matrix consumed by SVGF and DLSS RR.
        self.prev_restir_view_projection = Some(params.view_projection);
        self.frames = self.frames.saturating_add(1);
        self.last_traced_hardware = Some(traced_hw);
        self.traced_last_frame = true;
    }

    /// Record the in-house temporal + à-trous denoiser passes.
    pub fn record_denoise(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        params: &FrameParams,
        config: &DenoiseConfig,
        motion: &wgpu::Texture,
        motion_coverage: &wgpu::Texture,
        depth: &wgpu::Texture,
        depth_already_copied: bool,
        unjittered_vp: glam::Mat4,
        has_object_mv: bool,
        timestamp_queries: Option<&wgpu::QuerySet>,
    ) {
        let (temporal_pipeline, atrous_pipeline) = match self.pipelines.denoise_pipelines(device) {
            Ok(pipelines) => pipelines,
            Err(error) => {
                eprintln!("[Raywatcher] in-house denoiser could not be prepared: {error}");
                return;
            }
        };
        let (rw, rh) = self.render_extent;
        if !depth_already_copied {
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: depth,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::DepthOnly,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self._depth_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::DepthOnly,
                },
                wgpu::Extent3d {
                    width: rw,
                    height: rh,
                    depth_or_array_layers: 1,
                },
            );
        }
        // Opt #15: Skip full-resolution RGBA16F motion-vector texture copy when no weather/object MVs exist.
        if has_object_mv {
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: motion,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self._motion_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: rw.min(motion.width()),
                    height: rh.min(motion.height()),
                    depth_or_array_layers: 1,
                },
            );
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: motion_coverage,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self._motion_coverage_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: rw.min(motion_coverage.width()),
                    height: rh.min(motion_coverage.height()),
                    depth_or_array_layers: 1,
                },
            );
        }
        let prev_vp = if self.temporal_reset_this_frame {
            None
        } else {
            self.prev_view_projection
        };
        queue.write_buffer(
            &self.temporal_uniforms,
            0,
            bytemuck::bytes_of(&DenoiseParams::pack(
                self.render_extent,
                0,
                config,
                params,
                unjittered_vp,
                prev_vp,
                has_object_mv,
            )),
        );
        if let Some(queries) = timestamp_queries {
            encoder.write_timestamp(queries, crate::gpu::GPU_QUERY_RAY_TEMPORAL_START);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("raywatcher temporal"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&temporal_pipeline);
            pass.set_bind_group(0, &self.temporal_bind_group, &[]);
            pass.dispatch_workgroups(rw.div_ceil(8), rh.div_ceil(8), 1);
        }
        if let Some(queries) = timestamp_queries {
            encoder.write_timestamp(queries, crate::gpu::GPU_QUERY_RAY_TEMPORAL_END);
            encoder.write_timestamp(queries, crate::gpu::GPU_QUERY_RAY_ATROUS_START);
        }
        let iterations = config.iterations.clamp(1, MAX_PASSES as u32);
        for iteration in 0..iterations {
            queue.write_buffer(
                &self.atrous_uniforms[iteration as usize],
                0,
                bytemuck::bytes_of(&DenoiseParams::pack(
                    self.render_extent,
                    iteration,
                    config,
                    params,
                    unjittered_vp,
                    prev_vp,
                    has_object_mv,
                )),
            );
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("raywatcher atrous"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&atrous_pipeline);
            pass.set_bind_group(0, &self.atrous_bind_groups[iteration as usize], &[]);
            pass.dispatch_workgroups(rw.div_ceil(8), rh.div_ceil(8), 1);
            drop(pass);
        }
        if let Some(queries) = timestamp_queries {
            encoder.write_timestamp(queries, crate::gpu::GPU_QUERY_RAY_ATROUS_END);
        }
        let final_colour = if iterations == 1 {
            // With one iteration the first pass writes directly to history.
            &self._history_colour_tex
        } else {
            &self.filter_colour_tex[((iterations - 1) % 2) as usize]
        };
        // Opt #16: Replace full-screen compose_pass compute shader (4 loads + 2 stores + barrier)
        // with a direct hardware DMA copy from the final à-trous plane to `self.output`.
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: final_colour,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: &self.output,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: rw,
                height: rh,
                depth_or_array_layers: 1,
            },
        );
        self.prev_view_projection = Some(unjittered_vp);
    }

    /// Last runtime DLSS Ray Reconstruction failure diagnostic, if any.
    pub fn dlss_rr_error(&self) -> Option<&str> {
        self.dlss_rr_error.as_deref()
    }

    /// Run NVIDIA DLSS Ray Reconstruction (`nvngx_dlssd.dll`) over the freshly
    /// traced ray grid, overwriting `self.output` with the reconstructed image.
    /// Returns `true` when DLSS RR ran; falls back silently to the in-house
    /// denoiser output already in `self.output` on failure.
    #[allow(clippy::too_many_arguments)]
    pub fn reconstruct_dlss_rr(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        post_encoder: &mut wgpu::CommandEncoder,
        sdk_dir: &std::path::Path,
        params: &FrameParams,
        motion: &wgpu::TextureView,
        motion_coverage: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        reset: bool,
        layered: bool,
        reflections_enabled: bool,
        unjittered_vp: glam::Mat4,
        world_to_view: [[f32; 4]; 4],
        view_to_clip: [[f32; 4]; 4],
        display_extent: (u32, u32),
    ) -> bool {
        if self.dlss_rr_failed {
            return false;
        }
        // Combine explicit camera/scene discontinuities with major lighting shifts
        // (e.g. night <-> day) so DLSS RR does not retain stale dark history on
        // a still camera until the user moves.
        let reset = reset || self.dlss_rr_reset_this_frame;
        self.dlss_rr_reset_this_frame = false;
        let display_extent = (display_extent.0.max(1), display_extent.1.max(1));
        // RR replaces the regular upscaler: it takes the render-resolution
        // guides and reconstructs directly to display resolution. Running RR at
        // input == output and then a second upscaler over its result accumulated
        // temporal history twice (softness/blur while standing still) and paid
        // for two neural passes.
        if self
            .dlss_rr
            .as_ref()
            .is_some_and(|rr| rr.extents() != (self.render_extent, display_extent))
        {
            self.dlss_rr = None;
        }
        self.ensure_rr_output(device, display_extent);
        if self.dlss_rr.is_none() {
            #[cfg(windows)]
            let rr_result = super::reconstruct::DlssRayReconstructor::new(
                device,
                sdk_dir,
                self.render_extent,
                display_extent,
                Arc::clone(&self.pipelines.dlss_rr_prep),
            );
            #[cfg(not(windows))]
            let rr_result = super::reconstruct::DlssRayReconstructor::new(
                device,
                sdk_dir,
                self.render_extent,
                display_extent,
            );
            match rr_result {
                Ok(rr) => self.dlss_rr = Some(rr),
                Err(err) => {
                    let nvngx = if super::reconstruct::driver_store_has_nvngx() {
                        "present"
                    } else {
                        "missing"
                    };
                    let msg = format!("{err} (DriverStore nvngx.dll: {nvngx})");
                    eprintln!("[Raywatcher] DLSS Ray Reconstruction init failed: {msg}; keeping in-house denoiser");
                    self.dlss_rr_error = Some(msg);
                    self.dlss_rr_failed = true;
                    return false;
                }
            }
        }
        let Some(output) = self.rr_output.as_ref() else {
            return false;
        };
        let Some(rr) = self.dlss_rr.as_mut() else {
            return false;
        };
        let history_valid = !reset && self.prev_view_projection.is_some();
        let prev_vp = self.prev_view_projection.unwrap_or(unjittered_vp);
        // Exact f64 clip-space delta: with a still camera this is the exact
        // identity, so DLSS RR receives zero motion vectors and its history
        // does not smear while the view stands still.
        let prev_vp_inv_vp = if reset || !history_valid {
            glam::Mat4::IDENTITY
        } else {
            crate::reprojection::clip_to_prev_clip(unjittered_vp, prev_vp)
        }
        .to_cols_array_2d();
        let inputs = super::reconstruct::DlssRrInputs {
            reflections_enabled,
            grid_colour: &self.grid.colour_view,
            grid_position: &self.grid.gbuf_pos_view,
            grid_reflection: &self.grid.reflection_view,
            grid_normals: &self.grid.normals_view,
            grid_albedo: &self.grid.albedo_view,
            depth,
            raster: self.raster_copy.as_ref().map(|r| &r.3),
            layered,
            scene_albedo_gain: self.last_scene_albedo_gain,
            far: params.far,
            motion,
            motion_coverage,
            prev_vp_inv_vp,
            prev_unjittered_vp: prev_vp.to_cols_array_2d(),
            inv_unjittered_vp: unjittered_vp.inverse().to_cols_array_2d(),
            history_valid,
            jitter: params.jitter,
            reset,
            world_to_view,
            view_to_clip,
        };
        match rr.evaluate(device, queue, post_encoder, &inputs, output) {
            Ok(()) => {
                self.prev_view_projection = Some(unjittered_vp);
                self.dlss_rr_error = None;
                true
            }
            Err(err) => {
                eprintln!("[Raywatcher] DLSS Ray Reconstruction evaluate failed ({err}); falling back to in-house denoiser");
                self.dlss_rr_error = Some(err);
                self.dlss_rr = None;
                self.dlss_rr_failed = true;
                false
            }
        }
    }

    /// Snapshot the untouched full raster world target into an internal copy so
    /// Raywatcher can composite shadows, reflections, AO and GI on top of it
    /// (and feed it into DLSS Ray Reconstruction) without overwriting it.
    /// Phase 3: Render the real game sky (`SkyGpu`) and cloud billboards
    /// (`CloudGpu`) into the 3x2 cubemap environment atlas (`self.sky_env_tex`).
    /// On the first frame all 6 faces are populated; subsequent frames refresh
    /// one face per frame so clouds and time-of-day stay live at minimal cost.
    #[allow(clippy::too_many_arguments)]
    /// World-space bounds `[min_x, max_z, inv_diameter, valid]` of the top-down
    /// real textured terrain albedo map.
    pub fn terrain_map_bounds(&self) -> [f32; 4] {
        match self.terrain_map_anchor {
            Some((ax, az)) => [
                ax - TERRAIN_MAP_HALF_EXTENT,
                az + TERRAIN_MAP_HALF_EXTENT,
                1.0 / (2.0 * TERRAIN_MAP_HALF_EXTENT),
                1.0,
            ],
            None => [0.0; 4],
        }
    }

    /// Returns `Some((anchor_x, anchor_z))` when the top-down terrain albedo map
    /// should be refreshed (initial frame or camera moved > 192u from last anchor).
    pub fn terrain_map_refresh_anchor(&self, eye_x: f32, eye_z: f32) -> Option<(f32, f32)> {
        let snap = 192.0f32;
        let ax = (eye_x / snap).round() * snap;
        let az = (eye_z / snap).round() * snap;
        match self.terrain_map_anchor {
            Some((old_x, old_z)) if (old_x - ax).abs() < 1.0 && (old_z - az).abs() < 1.0 => None,
            _ => Some((ax, az)),
        }
    }

    /// Prepare scratch render targets (`surface_format` + `Depth32Float`) for
    /// rendering the top-down terrain pass into `terrain_map_tex`.
    pub fn prepare_terrain_map_targets(
        &mut self,
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
    ) -> (&wgpu::TextureView, &wgpu::TextureView) {
        let need_alloc = self
            .terrain_map_scratch
            .as_ref()
            .is_none_or(|(fmt, ..)| *fmt != surface_format);
        if need_alloc {
            let color = crate::mem_stats::TrackedGpuTexture::estimated(
                device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("raywatcher terrain map scratch color"),
                    size: wgpu::Extent3d {
                        width: TERRAIN_MAP_SIZE,
                        height: TERRAIN_MAP_SIZE,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: surface_format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                }),
                crate::mem_stats::Category::RenderTarget,
            );
            let color_view = color.create_view(&Default::default());
            let depth = crate::mem_stats::TrackedGpuTexture::estimated(
                device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("raywatcher terrain map scratch depth"),
                    size: wgpu::Extent3d {
                        width: TERRAIN_MAP_SIZE,
                        height: TERRAIN_MAP_SIZE,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Depth32Float,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                }),
                crate::mem_stats::Category::RenderTarget,
            );
            let depth_view = depth.create_view(&Default::default());
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raywatcher terrain map blit"),
                layout: &self.pipelines.blit_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&color_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.pipelines.blit_sampler),
                    },
                ],
            });
            self.terrain_map_scratch =
                Some((surface_format, color, color_view, depth, depth_view, bg));
        }
        let (_, _, ref cview, _, ref dview, _) = self.terrain_map_scratch.as_ref().unwrap();
        (cview, dview)
    }

    /// Blit the rendered scratch top-down terrain map into `self.terrain_map_tex`
    /// (`COLOUR_FORMAT`) and record its world-space anchor.
    pub fn finish_terrain_map_blit(
        &mut self,
        _device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        anchor: (f32, f32),
    ) {
        let Some((_, pipe)) = self
            .blit_pipeline
            .iter()
            .find(|(fmt, _)| *fmt == COLOUR_FORMAT)
        else {
            return;
        };
        let Some((_, _, _, _, _, bg)) = self.terrain_map_scratch.as_ref() else {
            return;
        };
        let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("raywatcher terrain map blit"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.terrain_map_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rp.set_pipeline(pipe);
        rp.set_bind_group(0, bg, &[]);
        rp.draw(0..3, 0..1);
        drop(rp);
        self.terrain_map_anchor = Some(anchor);
        self.terrain_map_dirty = true;
    }

    pub fn update_sky_env(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        sky: &crate::sky_gpu::SkyGpu,
        cloud: Option<&crate::cloud_gpu::CloudGpu>,
        sky_format: wgpu::TextureFormat,
        sky_frame: crate::sky_gpu::SkyFrame,
        sky_sets: (i32, i32, f32),
        camera_pos: glam::Vec3,
        cloud_detail: bool,
        daylight: f32,
        fog: crate::fog_matrix::Fog,
    ) {
        let needs_alloc = self
            .sky_env_scratch
            .as_ref()
            .is_none_or(|(fmt, ..)| *fmt != sky_format);
        if needs_alloc {
            let scratch_tex = crate::mem_stats::TrackedGpuTexture::estimated(
                device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("raywatcher sky env scratch"),
                    size: wgpu::Extent3d {
                        width: SKY_ENV_FACE,
                        height: SKY_ENV_FACE,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: sky_format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                }),
                crate::mem_stats::Category::RenderTarget,
            );
            let scratch_view = scratch_tex.create_view(&Default::default());
            let scratch_depth = crate::mem_stats::TrackedGpuTexture::estimated(
                device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("raywatcher sky env depth"),
                    size: wgpu::Extent3d {
                        width: SKY_ENV_FACE,
                        height: SKY_ENV_FACE,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Depth32Float,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                }),
                crate::mem_stats::Category::RenderTarget,
            );
            let scratch_depth_view = scratch_depth.create_view(&wgpu::TextureViewDescriptor {
                aspect: wgpu::TextureAspect::DepthOnly,
                usage: None,
                ..Default::default()
            });
            let blit_bg = Self::blit_binding(device, &self.pipelines, &scratch_view);
            self.sky_env_scratch = Some((
                sky_format,
                scratch_tex,
                scratch_view,
                scratch_depth,
                scratch_depth_view,
                blit_bg,
            ));
        }

        // 6 cubemap face directions matching `sample_sky_env` (faces 0..5 = +X, -X, +Y, -Y, +Z, -Z).
        const FACES: [(glam::Vec3, glam::Vec3, f32, f32); 6] = [
            (
                glam::Vec3::X,
                glam::Vec3::Y,
                std::f32::consts::FRAC_PI_2,
                0.0,
            ),
            (
                glam::Vec3::NEG_X,
                glam::Vec3::Y,
                -std::f32::consts::FRAC_PI_2,
                0.0,
            ),
            (
                glam::Vec3::Y,
                glam::Vec3::NEG_Z,
                0.0,
                std::f32::consts::FRAC_PI_2 * 0.99,
            ),
            (
                glam::Vec3::NEG_Y,
                glam::Vec3::Z,
                0.0,
                -std::f32::consts::FRAC_PI_2 * 0.99,
            ),
            (glam::Vec3::Z, glam::Vec3::Y, std::f32::consts::PI, 0.0),
            (glam::Vec3::NEG_Z, glam::Vec3::Y, 0.0, 0.0),
        ];

        let (face_buf, face_count): ([u32; 6], usize) = if !self.sky_env_initialized {
            self.sky_env_initialized = true;
            self.sky_env_dirty = true;
            ([0, 1, 2, 3, 4, 5], 6)
        } else if self.frames % 24 == 0 {
            // Opt #25: Skip downward -Y face (face 3, occluded by terrain) & amortize to 24 frames (>50% fewer offscreen sky passes).
            const LIVE_FACES: [u32; 5] = [0, 1, 2, 4, 5];
            let f = LIVE_FACES[(self.sky_env_face_cursor as usize) % 5];
            self.sky_env_face_cursor = self.sky_env_face_cursor.wrapping_add(1);
            self.sky_env_dirty = true;
            ([f, 0, 0, 0, 0, 0], 1)
        } else {
            return;
        };
        let faces_to_render = &face_buf[..face_count];

        let multi_face = faces_to_render.len() > 1;
        let sky_proj = glam::Mat4::from_scale(glam::Vec3::new(-1.0, 1.0, 1.0))
            * ::glam::camera::rh::proj::directx::perspective(
                90.0f32.to_radians(),
                1.0,
                1.0,
                16000.0,
            );
        let cloud_proj = ::glam::camera::rh::proj::directx::perspective_infinite_reverse(
            90.0f32.to_radians(),
            1.0,
            0.5,
        );

        for &face in faces_to_render {
            let (dir, up, yaw, pitch) = FACES[face as usize];
            let view = ::glam::camera::rh::view::look_to_mat4(glam::Vec3::ZERO, dir, up);
            sky.update_custom(queue, view, sky_proj, SKY_ENV_FACE, sky_frame, sky_sets);

            let mut local_enc = if multi_face {
                Some(
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("raywatcher sky env face"),
                    }),
                )
            } else {
                None
            };
            let enc: &mut wgpu::CommandEncoder = match local_enc.as_mut() {
                Some(e) => e,
                None => encoder,
            };

            let Some((_, _, ref scratch_view, _, ref scratch_depth_view, ref blit_bg)) =
                self.sky_env_scratch
            else {
                return;
            };
            let Some((_, blit_pipe)) = self
                .blit_pipeline
                .iter()
                .find(|(fmt, _)| *fmt == COLOUR_FORMAT)
            else {
                return;
            };
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("raywatcher sky env draw"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: scratch_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: scratch_depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                sky.draw(&mut pass, false);
            }
            if let Some(cloud) = cloud {
                let cloud_view = ::glam::camera::rh::view::look_to_mat4(camera_pos, dir, up);
                let cloud_mat = cloud_proj * cloud_view;
                cloud.draw(
                    queue,
                    enc,
                    scratch_view,
                    scratch_depth_view,
                    cloud_mat,
                    yaw,
                    pitch,
                    cloud_detail,
                    daylight,
                    fog,
                    [0.0; 4],
                    false,
                    None,
                );
            }
            let col = face % 3;
            let row = face / 3;
            let mut blit_pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("raywatcher sky env atlas blit"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.sky_env_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            blit_pass.set_viewport(
                (col * SKY_ENV_FACE) as f32,
                (row * SKY_ENV_FACE) as f32,
                SKY_ENV_FACE as f32,
                SKY_ENV_FACE as f32,
                0.0,
                1.0,
            );
            blit_pass.set_pipeline(blit_pipe);
            blit_pass.set_bind_group(0, blit_bg, &[]);
            blit_pass.draw(0..3, 0..1);
            drop(blit_pass);

            if let Some(e) = local_enc {
                queue.submit(Some(e.finish()));
            }
        }
    }

    pub fn capture_raster(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        source: &wgpu::Texture,
        need_screen_raster: bool,
    ) {
        let fmt = source.format();
        let ext = (source.width().max(1), source.height().max(1));
        if ext != self.render_extent && !self.resize(device, ext, self.grid_extent) {
            return;
        }
        let needs_alloc = self
            .raster_copy
            .as_ref()
            .is_none_or(|(f, e, _, _, _)| *f != fmt || *e != ext);
        if needs_alloc {
            let tex = crate::mem_stats::TrackedGpuTexture::estimated(
                device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("raywatcher raster snapshot"),
                    size: wgpu::Extent3d {
                        width: ext.0,
                        height: ext.1,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: fmt,
                    usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                }),
                crate::mem_stats::Category::RenderTarget,
            );
            let view = tex.create_view(&Default::default());
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raywatcher composite"),
                layout: &self.pipelines.composite_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&self.output_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.pipelines.blit_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&self.depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&self.grid.gbuf_norm_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&self.grid.reflection_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: self.composite_uniforms.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: self.composite_extent.as_entire_binding(),
                    },
                ],
            });
            self.raster_copy = Some((fmt, ext, tex, view, bg));
            self.screen_raster_copy_bind_group = None;
            self.rr_output_bind_group = None;
            self.gbuf_prep_bind_group = None;
            if let Some(rr) = self.dlss_rr.as_mut() {
                rr.invalidate_prep();
            }
        }
        if let Some((_, _, ref tex, _, _)) = self.raster_copy {
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: source,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: ext.0,
                    height: ext.1,
                    depth_or_array_layers: 1,
                },
            );
        }
        // Only the reflection and GI paths sample the linear 1:1 screen raster;
        // when both are off the full-resolution conversion pass is dead work.
        if !need_screen_raster {
            return;
        }
        if self.screen_raster_copy_bind_group.is_none() {
            let Some((_, _, _, raster_view, _)) = self.raster_copy.as_ref() else {
                return;
            };
            self.screen_raster_copy_bind_group =
                Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("raywatcher full-resolution raster copy"),
                    layout: &self.pipelines.screen_raster_copy_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(raster_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&self.screen_raster_view),
                        },
                    ],
                }));
        }
        let mut copy_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("raywatcher full-resolution raster conversion"),
            timestamp_writes: None,
        });
        copy_pass.set_pipeline(&self.pipelines.screen_raster_copy);
        copy_pass.set_bind_group(0, self.screen_raster_copy_bind_group.as_ref().unwrap(), &[]);
        copy_pass.dispatch_workgroups(ext.0.div_ceil(8), ext.1.div_ceil(8), 1);
    }

    /// Composite the Raywatcher output, or preserve the native raster image
    /// for a volumetrics-only frame. The latter deliberately bypasses the core
    /// ray-traced output and applies only the independent volumetric layers.
    fn blit_raster_copy_to(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        destination: &wgpu::Texture,
    ) {
        let Some((_, extent, _, source_view, _)) = self.raster_copy.as_ref() else {
            return;
        };
        let width = destination.width().min(extent.0);
        let height = destination.height().min(extent.1);
        if width == 0 || height == 0 {
            return;
        }

        let target_format = destination.format();
        if !self
            .blit_pipeline
            .iter()
            .any(|(format, _)| *format == target_format)
        {
            let pipeline = self.pipelines.blit_render_pipeline(device, target_format);
            self.blit_pipeline.push((target_format, pipeline));
        }
        let Some((_, pipeline)) = self
            .blit_pipeline
            .iter()
            .find(|(format, _)| *format == target_format)
        else {
            return;
        };
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raywatcher raster-copy blit bindings"),
            layout: &self.pipelines.blit_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(source_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.pipelines.blit_sampler),
                },
            ],
        });
        let destination_view = destination.create_view(&Default::default());
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("raywatcher raster-copy blit"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &destination_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
    }

    fn ensure_rr_output(&mut self, device: &wgpu::Device, display_extent: (u32, u32)) {
        let ext = (display_extent.0.max(1), display_extent.1.max(1));
        if self.rr_output.is_some() && self.rr_output_extent == ext {
            return;
        }
        let (texture, view) = copy_texture_plane(
            device,
            "raywatcher dlss-rr display output",
            ext.0,
            ext.1,
            COLOUR_FORMAT,
        );
        self.rr_output = Some(texture);
        self.rr_output_view = Some(view);
        self.rr_output_extent = ext;
        self.rr_output_bind_group = None;
    }

    fn ensure_rr_output_bind_group(&mut self, device: &wgpu::Device) {
        if self.rr_output_bind_group.is_some() {
            return;
        }
        let Some((_, _, _, raster_view, _)) = self.raster_copy.as_ref() else {
            return;
        };
        let Some(rr_view) = self.rr_output_view.as_ref() else {
            return;
        };
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raywatcher composite with dlss-rr display output"),
            layout: &self.pipelines.composite_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(raster_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(rr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.pipelines.blit_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.depth),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&self.grid.gbuf_norm_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&self.grid.reflection_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: self.composite_uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: self.composite_extent.as_entire_binding(),
                },
            ],
        });
        self.rr_output_bind_group = Some(bg);
    }

    fn ensure_composite_pipeline(
        &mut self,
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
    ) {
        if self
            .composite_pipeline
            .iter()
            .any(|(fmt, _)| *fmt == target_format)
        {
            return;
        }
        let pipe = self
            .pipelines
            .composite_render_pipeline(device, target_format);
        self.composite_pipeline.push((target_format, pipe));
    }

    /// Present a display-resolution DLSS RR output plus the volumetric layers
    /// straight into the display-resolution scene target. The regular upscaler
    /// is skipped on this frame because RR already upscaled and reconstructed.
    #[allow(clippy::too_many_arguments)]
    pub fn composite_rr_to_view(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        destination: &wgpu::TextureView,
        destination_format: wgpu::TextureFormat,
        destination_extent: (u32, u32),
        layered: bool,
        rt_water_reflections: bool,
    ) {
        if self.raster_copy.is_none() || self.rr_output_view.is_none() {
            return;
        }
        let extent = (destination_extent.0.max(1), destination_extent.1.max(1));
        queue.write_buffer(
            &self.composite_uniforms,
            0,
            bytemuck::bytes_of(&[
                self.last_scene_albedo_gain,
                1.0,
                if rt_water_reflections { 1.0 } else { 0.0 },
                if layered { 1.0 } else { 0.0 },
            ]),
        );
        queue.write_buffer(
            &self.composite_extent,
            0,
            bytemuck::bytes_of(&[extent.0 as f32, extent.1 as f32, 1.0, 0.0]),
        );
        self.ensure_composite_pipeline(device, destination_format);
        self.ensure_rr_output_bind_group(device);
        let bg = match self.rr_output_bind_group.as_ref() {
            Some(bg) => bg,
            None => return,
        };
        if let Some((_, pipe)) = self
            .composite_pipeline
            .iter()
            .find(|(fmt, _)| *fmt == destination_format)
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("raywatcher composite (DLSS RR display output)"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: destination,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        // The fullscreen triangle writes every pixel, so the old
                        // target contents need no clear pass.
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rp.set_pipeline(pipe);
            rp.set_bind_group(0, bg, &[]);
            rp.draw(0..3, 0..1);
        }
        if let Some(canopy) = self.canopy.as_mut() {
            canopy.composite(
                device,
                queue,
                encoder,
                destination,
                destination_format,
                extent,
                &self.depth,
            );
        }
        if let Some(godrays) = self.godrays.as_mut() {
            godrays.composite(
                device,
                queue,
                encoder,
                destination,
                destination_format,
                extent,
                &self.depth,
            );
        }
    }

    pub fn composite_to(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        destination: &wgpu::Texture,
        layered: bool,
        dlss_rr_ran: bool,
        rt_water_reflections: bool,
    ) {
        let dst_format = destination.format();
        let dst_extent = (destination.width().max(1), destination.height().max(1));
        if self.volumetrics_only_last_frame {
            self.volumetrics_only_last_frame = false;
            self.blit_raster_copy_to(device, encoder, destination);
            let dst_view = destination.create_view(&Default::default());
            if let Some(canopy) = self.canopy.as_mut() {
                canopy.composite(
                    device,
                    queue,
                    encoder,
                    &dst_view,
                    dst_format,
                    dst_extent,
                    &self.depth,
                );
            }
            if let Some(godrays) = self.godrays.as_mut() {
                godrays.composite(
                    device,
                    queue,
                    encoder,
                    &dst_view,
                    dst_format,
                    dst_extent,
                    &self.depth,
                );
            }
            return;
        }
        if self.raster_copy.is_none() {
            self.blit_to(device, encoder, destination);
            let dst_view = destination.create_view(&Default::default());
            if let Some(canopy) = self.canopy.as_mut() {
                canopy.composite(
                    device,
                    queue,
                    encoder,
                    &dst_view,
                    dst_format,
                    dst_extent,
                    &self.depth,
                );
            }
            if let Some(godrays) = self.godrays.as_mut() {
                godrays.composite(
                    device,
                    queue,
                    encoder,
                    &dst_view,
                    dst_format,
                    dst_extent,
                    &self.depth,
                );
            }
            return;
        }
        // For DLSS RR and replace-raster mode, the RT output is already a full
        // image. Still run the native-water bypass so animated PW water remains
        // byte-for-byte raster output rather than being temporally reconstructed.
        let already_composited = !layered || dlss_rr_ran;
        queue.write_buffer(
            &self.composite_uniforms,
            0,
            bytemuck::bytes_of(&[
                self.last_scene_albedo_gain,
                if already_composited { 1.0 } else { 0.0 },
                if rt_water_reflections { 1.0 } else { 0.0 },
                if dlss_rr_ran && layered { 1.0 } else { 0.0 },
            ]),
        );
        queue.write_buffer(
            &self.composite_extent,
            0,
            bytemuck::bytes_of(&[dst_extent.0 as f32, dst_extent.1 as f32, 0.0, 0.0]),
        );
        self.ensure_composite_pipeline(device, dst_format);
        let Some((_, _, _, _, bg)) = self.raster_copy.as_ref() else {
            return;
        };
        let dst_view = destination.create_view(&Default::default());
        if let Some((_, pipe)) = self
            .composite_pipeline
            .iter()
            .find(|(fmt, _)| *fmt == dst_format)
        {
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("raywatcher composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &dst_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        // Fullscreen triangle: no clear needed before the draw.
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rp.set_pipeline(pipe);
            rp.set_bind_group(0, bg, &[]);
            rp.draw(0..3, 0..1);
        }
        if let Some(canopy) = self.canopy.as_mut() {
            canopy.composite(
                device,
                queue,
                encoder,
                &dst_view,
                dst_format,
                dst_extent,
                &self.depth,
            );
        }
        if let Some(godrays) = self.godrays.as_mut() {
            godrays.composite(
                device,
                queue,
                encoder,
                &dst_view,
                dst_format,
                dst_extent,
                &self.depth,
            );
        }
    }

    /// Copy or blit `self.output` (`Rgba16Float`) into `destination`, converting
    /// pixel formats cleanly when `destination` uses a swapchain format such as
    /// `Bgra8UnormSrgb`.
    pub fn blit_to(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        destination: &wgpu::Texture,
    ) {
        let (w, h) = (
            destination.width().min(self.output.width()),
            destination.height().min(self.output.height()),
        );
        if w == 0 || h == 0 {
            return;
        }
        if destination.format() == COLOUR_FORMAT {
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.output,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: destination,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            return;
        }
        let target_format = destination.format();
        if !self
            .blit_pipeline
            .iter()
            .any(|(fmt, _)| *fmt == target_format)
        {
            let pipe = self.pipelines.blit_render_pipeline(device, target_format);
            self.blit_pipeline.push((target_format, pipe));
        }
        let Some((_, pipe)) = self
            .blit_pipeline
            .iter()
            .find(|(fmt, _)| *fmt == target_format)
        else {
            return;
        };
        let dst_view = destination.create_view(&Default::default());
        let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("raywatcher blit"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &dst_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rp.set_pipeline(pipe);
        rp.set_bind_group(0, &self.blit_bind_group, &[]);
        rp.draw(0..3, 0..1);
    }

    /// Number of history frames accumulated. Zero after [`Self::reset`].
    /// Returns `true` when DXR hardware ray tracing is active on this device.
    pub fn dxr_active(&self) -> bool {
        self.dxr.is_some()
    }

    pub fn frames(&self) -> u32 {
        self.frames
    }

    /// Forget the temporal history: a camera cut, a resize, or the module being
    /// switched off and on again.
    pub fn reset(&mut self) {
        self.prev_view_projection = None;
        self.prev_restir_view_projection = None;
        self.frames = 0;
    }

    /// The render extent this instance filters into.
    pub fn render_extent(&self) -> (u32, u32) {
        self.render_extent
    }

    /// The ray grid the trace pass runs at.
    pub fn grid_extent(&self) -> (u32, u32) {
        self.grid_extent
    }
}

#[cfg(test)]
mod canopy_lifecycle_tests {
    #[test]
    fn replacing_the_scene_invalidates_canopy_map_and_history_cache() {
        let source = include_str!("gpu.rs");
        let set_scene = source
            .split("pub fn set_scene(")
            .nth(1)
            .expect("Raywatcher scene replacement")
            .split("pub fn record(")
            .next()
            .expect("set_scene body");
        assert!(set_scene.contains("self.invalidate_canopy();"));
        assert!(source.contains("pub fn invalidate_canopy(&mut self)"));
    }
}

#[cfg(test)]
mod software_trace_startup_policy_tests {
    #[test]
    fn unused_software_and_in_house_fallback_psos_are_deferred_from_rr_prewarm() {
        let source = include_str!("gpu.rs");
        let build = source
            .split("pub(crate) fn build(device: &wgpu::Device, use_spirv_cache: bool)")
            .nth(1)
            .expect("pipeline bundle builder")
            .split("/// Return the cached in-house temporal/à-trous PSOs")
            .next()
            .expect("lazy denoiser pipeline method");
        assert!(!build.contains("RAY_SHADER"));
        assert!(!build.contains("DENOISE_SHADER"));
        assert!(!build.contains("label: Some(\"raywatcher temporal\")"));
        assert!(source.contains("trace: std::sync::Mutex::new(None)"));
        assert!(source.contains("denoise: std::sync::Mutex::new(None)"));
        assert!(source.contains("fn software_trace_pipeline("));
        assert!(source.contains("fn denoise_pipelines("));
    }
}

#[cfg(test)]
mod software_bvh_stack_tests {
    use super::*;

    #[test]
    fn restir_software_visibility_rejects_blockers_during_nearest_hit_traversal() {
        assert!(RAY_SHADER.contains("fn closest_hit_impl("));
        assert!(RAY_SHADER.contains("if (result.x < reject_before)"));
        assert!(RAY_SHADER.contains("sample_distance - tolerance"));
        assert!(RAY_SHADER.contains("return closest_hit_impl(origin, dir, t_min, t_max, -1.0)"));
        // DXR keeps the exact target-hit validation; the software-only
        // early-reject optimisation must not silently weaken hardware reuse.
        let hardware = include_str!("dxr_trace.hlsl");
        assert!(hardware.contains("Hit visible = closest_hit(ray_origin, direction"));
    }

    #[test]
    fn software_shader_stack_covers_the_maximum_bvh_depth() {
        const STACK_SIZE: usize = super::super::bvh::MAX_DEPTH as usize + 2;
        assert_eq!(STACK_SIZE, 42);
        assert_eq!(RAY_SHADER.matches("var stack: array<u32, 42>;").count(), 2);
        assert!(
            !RAY_SHADER.contains("sp < 42u"),
            "depth-bounded stack pushes must not branch on a redundant capacity check"
        );
    }
}

#[cfg(test)]
mod phase_r1_tests {
    use super::*;

    #[test]
    fn native_water_is_tagged_only_inside_a_flat_active_water_plane() {
        let water = [super::super::harvest::WaterSurface {
            bounds: [-100.0, 100.0, -100.0, 100.0],
            height: 10.0,
        }];
        let flat_normal = glam::Vec3::Y;
        let underside_normal = glam::Vec3::NEG_Y;
        let slope_normal = glam::Vec3::new(0.2, 0.97, 0.0);
        assert_eq!(
            classify_surface_roughness(flat_normal, glam::Vec3::new(0.0, 10.0, 0.0), &water),
            0.06
        );
        assert_eq!(
            classify_surface_roughness(underside_normal, glam::Vec3::new(0.0, 10.0, 0.0), &water),
            0.06,
            "the underside of native water must stay tagged when viewed underwater"
        );
        assert!(
            GBUF_PREP_SHADER.contains("if (abs(n.y) > 0.985)"),
            "the GPU classifier must accept both sides of a horizontal water plane"
        );
        assert!(
            GBUF_PREP_SHADER.contains("view_dir.y < 0.0"),
            "the water normal must face the camera from above and below"
        );
        assert_eq!(
            classify_surface_roughness(flat_normal, glam::Vec3::new(101.0, 10.0, 0.0), &water),
            0.92
        );
        assert_eq!(
            classify_surface_roughness(flat_normal, glam::Vec3::new(0.0, 10.2, 0.0), &water),
            0.92
        );
        assert_eq!(
            classify_surface_roughness(slope_normal, glam::Vec3::new(0.0, 10.0, 0.0), &water),
            0.92
        );
        assert_eq!(
            classify_surface_roughness(flat_normal, glam::Vec3::new(0.0, 10.0, 0.0), &[]),
            0.92
        );
    }

    #[test]
    fn phase_r4_water_excluded_from_occluder_bvh_while_water_pixels_trace_reflections() {
        use super::super::harvest::{HarvestConfig, Harvester, WaterSurface, KIND_WATER};
        let water = [WaterSurface {
            bounds: [-50.0, 50.0, -50.0, 50.0],
            height: 10.0,
        }];
        let mut harvester = Harvester::new();
        let flat_ground = |_x: f32, _z: f32| -> f32 { 5.0 };
        let scene = harvester.scene_frustum(
            HarvestConfig {
                radius: 64.0,
                chunk_size: 64.0,
                max_distance: 64.0,
                ..HarvestConfig::default()
            },
            glam::Vec3::new(0.0, 20.0, 0.0),
            glam::Vec3::NEG_Z,
            glam::Mat4::IDENTITY,
            64.0,
            2.0,
            1,
            1,
            Some(&flat_ground),
            &[],
            &[],
            &water,
        );
        assert!(
            scene.triangles.iter().all(|t| t.kind() != KIND_WATER),
            "occluder BVH must contain zero KIND_WATER triangles"
        );
        // The flat water plane is tagged for the native-water bypass.
        let cutoff = 0.35_f32;
        let water_r =
            classify_surface_roughness(glam::Vec3::Y, glam::Vec3::new(0.0, 10.0, 0.0), &water);
        assert!(
            water_r <= cutoff,
            "water pixel roughness {water_r} must qualify for the native-water bypass (<= {cutoff})"
        );
        // A surface above the plane remains matte and is not mistaken for water.
        let land_r =
            classify_surface_roughness(glam::Vec3::Y, glam::Vec3::new(0.0, 11.0, 0.0), &water);
        assert!(
            land_r > cutoff,
            "land pixel roughness {land_r} must not qualify for reflections (> {cutoff})"
        );
    }

    #[test]
    fn scene_albedo_gain_preserves_dark_day_walls_and_recovers_night_textures() {
        let day_gain = compute_scene_albedo_gain(
            glam::Vec3::new(1.0, 0.96, 0.90),
            1.0,
            glam::Vec3::new(0.28, 0.30, 0.35),
            0.85,
        );
        // At bright daylight, gain stays near 1.1..1.4 so dark stone walls (0.12) stay dark (~0.15)
        // instead of blowing up to 0.75 chalky grey under GI / DLSS RR.
        assert!(
            day_gain >= 1.0 && day_gain <= 1.5,
            "daytime scene_albedo_gain should be mild (1.0..=1.5), got {day_gain}"
        );
        let night_gain = compute_scene_albedo_gain(
            glam::Vec3::new(0.10, 0.14, 0.24),
            0.15,
            glam::Vec3::new(0.06, 0.08, 0.14),
            0.85,
        );
        // At night, gain scales up (6.0..=9.0) so point lights & effects reveal crisp textures.
        assert!(
            night_gain >= 6.0 && night_gain <= 9.0,
            "nighttime scene_albedo_gain should recover textures (6.0..=9.0), got {night_gain}"
        );
    }

    #[test]
    fn restir_reservoir_matches_the_64_byte_shader_record() {
        assert_eq!(std::mem::size_of::<RestirReservoir>(), 64);
        assert_eq!(std::mem::align_of::<RestirReservoir>(), 4);
    }

    #[test]
    fn restir_di_packs_up_to_128_point_and_effect_lights() {
        let lights: Vec<super::super::frame::PointLight> = (0..150)
            .map(|i| super::super::frame::PointLight {
                position: glam::Vec3::new(i as f32, 2.0, 0.0),
                colour: glam::Vec3::new(1.0, 0.5, 0.2),
                radius: 20.0,
                intensity: 3.0,
                casts_shadow: true,
            })
            .collect();
        let settings = super::super::plan::Settings::default();
        let plan = super::super::plan::Plan::decide(&settings, (640, 360), false, |_| false);
        let lighting = super::super::frame::LightingRecord::default();
        let params = super::super::frame::FrameParams {
            eye: glam::Vec3::ZERO,
            inv_view_projection: glam::Mat4::IDENTITY,
            view_projection: glam::Mat4::IDENTITY,
            extent: (640, 360),
            grid: (640, 360),
            near: 0.1,
            far: 1000.0,
            jitter: (0.0, 0.0),
            frame: 0,
            history_valid: 0,
            sun: super::super::frame::Sun::from_lighting(&lighting),
            celestial_shafts: super::super::frame::CelestialShafts::default(),
            fog_ambient: lighting.environment(),
            water_fog_end: 500.0,
            lighting,
            bounces: 2,
            samples: 1,
        };
        let config = super::super::shade::TransportConfig::default();
        let packed = RayParams::pack(&params, &plan, &config, [1, 1, 1], &lights);
        assert_eq!(packed.point_light_meta[0] as usize, MAX_RAY_LIGHTS);
        assert_eq!(packed.point_lights_pos_rad[127][0], 127.0);
        assert_eq!(packed.point_lights_col_int[127][3], 3.0);
        assert_eq!(packed.point_light_bvh_meta[0] as usize, 63);
        assert_eq!(packed.point_light_bvh_meta[3], params.water_fog_end);
        let mut packed_indices = Vec::new();
        for group in packed.point_light_order {
            packed_indices.extend(group);
        }
        packed_indices.truncate(MAX_RAY_LIGHTS);
        packed_indices.sort_unstable();
        assert_eq!(
            packed_indices,
            (0..MAX_RAY_LIGHTS as u32).collect::<Vec<_>>()
        );
    }

    #[test]
    fn point_light_bvh_handles_empty_and_partial_light_sets_without_heap_storage() {
        let positions = [[0.0f32; 4]; MAX_RAY_LIGHTS];
        let empty = build_point_light_bvh(&positions, 0);
        assert!(empty.nodes().is_empty());
        assert!(empty.order().is_empty());

        for count in [1usize, 4, 5, 17, MAX_RAY_LIGHTS] {
            let mut positions = positions;
            for (index, light) in positions.iter_mut().take(count).enumerate() {
                *light = [index as f32 * 3.0, index as f32, -(index as f32), 2.0];
            }
            let bvh = build_point_light_bvh(&positions, count);
            assert_eq!(bvh.order().len(), count);
            assert!(bvh.nodes().len() <= 63);
            let mut sorted = bvh.order().to_vec();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..count as u32).collect::<Vec<_>>());
        }
    }

    #[test]
    fn point_light_bvh_clamps_oversized_counts_to_the_fixed_light_capacity() {
        let mut positions = [[0.0f32; 4]; MAX_RAY_LIGHTS];
        for (index, light) in positions.iter_mut().enumerate() {
            *light = [index as f32, 0.0, 0.0, 1.0];
        }
        let bvh = build_point_light_bvh(&positions, MAX_RAY_LIGHTS + 1);
        assert_eq!(bvh.order().len(), MAX_RAY_LIGHTS);
        assert!(bvh.nodes().len() <= MAX_POINT_LIGHT_BVH_NODES);
    }

    #[test]
    fn point_light_bvh_is_conservative_and_covers_each_packed_light_once() {
        let mut positions = [[0.0f32; 4]; MAX_RAY_LIGHTS];
        for (i, light) in positions.iter_mut().enumerate() {
            let x = (i as f32 * 17.0).sin() * 90.0;
            let y = (i as f32 * 7.0).cos() * 35.0;
            let z = (i as f32 * 13.0).sin() * 75.0;
            let radius = 2.0 + (i % 11) as f32 * 1.75;
            *light = [x, y, z, radius];
        }
        let bvh = build_point_light_bvh(&positions, MAX_RAY_LIGHTS);
        let nodes = bvh.nodes();
        let order = bvh.order();
        assert_eq!(order.len(), MAX_RAY_LIGHTS);
        assert!(nodes.len() <= 63);
        let mut seen = [false; MAX_RAY_LIGHTS];
        for node in nodes {
            if node.min[3] < 0.0 {
                continue;
            }
            let first = node.max[3] as usize;
            let count = node.min[3] as usize;
            for &index in &order[first..first + count] {
                let index = index as usize;
                assert!(!seen[index], "light {index} appears in more than one leaf");
                seen[index] = true;
                let light = positions[index];
                let influence_radius =
                    light[3].max((light[3] * 0.11).clamp(0.5, 3.2) * 6.0f32.sqrt());
                for axis in 0..3 {
                    assert!(node.min[axis] <= light[axis] - influence_radius);
                    assert!(node.max[axis] >= light[axis] + influence_radius);
                }
            }
        }
        assert!(seen.into_iter().all(|covered| covered));

        // Every internal bound must enclose both children; this is the
        // conservative-pruning invariant that guarantees no light is lost.
        for (index, node) in nodes.iter().enumerate() {
            if node.min[3] >= 0.0 {
                continue;
            }
            let children = [index + 1, node.max[3] as usize];
            for child_index in children {
                let child = &nodes[child_index];
                for axis in 0..3 {
                    assert!(child.min[axis] >= node.min[axis] - 1e-5);
                    assert!(child.max[axis] <= node.max[axis] + 1e-5);
                }
            }
        }

        // Exercise the same point-query traversal as the shaders and compare
        // its candidate superset against every exact sphere intersection.
        for sample in 0..128 {
            let point = glam::Vec3::new(
                (sample as f32 * 0.37).sin() * 110.0,
                (sample as f32 * 0.19).cos() * 48.0,
                (sample as f32 * 0.53).sin() * 96.0,
            );
            let mut candidates = Vec::new();
            let mut stack = vec![0usize];
            while let Some(index) = stack.pop() {
                let node = &nodes[index];
                if (0..3).any(|axis| point[axis] < node.min[axis] || point[axis] > node.max[axis]) {
                    continue;
                }
                if node.min[3] >= 0.0 {
                    let first = node.max[3] as usize;
                    let count = node.min[3] as usize;
                    candidates.extend_from_slice(&order[first..first + count]);
                } else {
                    stack.push(node.max[3] as usize);
                    stack.push(index + 1);
                }
            }
            candidates.sort_unstable();
            let mut expected: Vec<u32> = positions
                .iter()
                .enumerate()
                .filter_map(|(index, light)| {
                    let delta = point - glam::Vec3::new(light[0], light[1], light[2]);
                    (delta.length_squared() < light[3] * light[3]).then_some(index as u32)
                })
                .collect();
            expected.sort_unstable();
            for light in expected {
                assert!(
                    candidates.binary_search(&light).is_ok(),
                    "BVH pruned contributing light {light}"
                );
            }
        }
    }

    #[test]
    fn point_light_bvh_ray_queries_preserve_every_reflection_glow_candidate() {
        let mut positions = [[0.0f32; 4]; MAX_RAY_LIGHTS];
        for (i, light) in positions.iter_mut().enumerate() {
            *light = [
                (i as f32 * 17.0).sin() * 90.0,
                (i as f32 * 7.0).cos() * 35.0,
                (i as f32 * 13.0).sin() * 75.0,
                0.2 + (i % 17) as f32 * 1.2,
            ];
        }
        let bvh = build_point_light_bvh(&positions, MAX_RAY_LIGHTS);
        let nodes = bvh.nodes();
        let order = bvh.order();
        let mut seed = 0x91e1_0da5u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as f32 / u32::MAX as f32 * 2.0 - 1.0
        };
        let mut exercised = 0usize;
        for _ in 0..256 {
            let origin = glam::Vec3::new(next() * 45.0, next() * 24.0, next() * 45.0);
            let direction = glam::Vec3::new(next(), next(), next()).normalize();
            let max_t = 360.0f32;
            let mut candidates = Vec::new();
            let mut stack = vec![0usize];
            while let Some(index) = stack.pop() {
                let node = &nodes[index];
                let mut entry = 0.8f32;
                let mut exit = max_t;
                let mut intersects = true;
                for axis in 0..3 {
                    let minimum = node.min[axis];
                    let maximum = node.max[axis];
                    let ray_origin = origin[axis];
                    let ray_direction = direction[axis];
                    if ray_direction.abs() < 1e-12 {
                        if ray_origin < minimum || ray_origin > maximum {
                            intersects = false;
                            break;
                        }
                    } else {
                        let inv = 1.0 / ray_direction;
                        let t0 = (minimum - ray_origin) * inv;
                        let t1 = (maximum - ray_origin) * inv;
                        entry = entry.max(t0.min(t1));
                        exit = exit.min(t0.max(t1));
                        if entry > exit {
                            intersects = false;
                            break;
                        }
                    }
                }
                if !intersects {
                    continue;
                }
                if node.min[3] >= 0.0 {
                    let first = node.max[3] as usize;
                    let count = node.min[3] as usize;
                    candidates.extend_from_slice(&order[first..first + count]);
                } else {
                    stack.push(node.max[3] as usize);
                    stack.push(index + 1);
                }
            }
            candidates.sort_unstable();
            for (index, light) in positions.iter().enumerate() {
                if light[3] <= 0.1 {
                    continue;
                }
                let to_light = glam::Vec3::new(light[0], light[1], light[2]) - origin;
                let t_proj = to_light.dot(direction);
                if t_proj <= 0.8 || t_proj >= max_t {
                    continue;
                }
                let d2 = (to_light.length_squared() - t_proj * t_proj).max(0.0);
                let core = (light[3] * 0.11).clamp(0.5, 3.2);
                if d2 < core * core * 6.0 {
                    exercised += 1;
                    assert!(
                        candidates.binary_search(&(index as u32)).is_ok(),
                        "reflection BVH pruned glow candidate {index}"
                    );
                }
            }
        }
        assert!(
            exercised > 0,
            "the test rays must exercise reflection glow candidates"
        );
    }

    #[test]
    fn point_light_pack_culls_only_lights_outside_the_far_influence_sphere() {
        let lighting = super::super::frame::LightingRecord::default();
        let params = super::super::frame::FrameParams {
            eye: glam::Vec3::ZERO,
            inv_view_projection: glam::Mat4::IDENTITY,
            view_projection: glam::Mat4::IDENTITY,
            extent: (64, 64),
            grid: (64, 64),
            near: 0.1,
            far: 100.0,
            jitter: (0.0, 0.0),
            frame: 0,
            history_valid: 0,
            sun: super::super::frame::Sun::from_lighting(&lighting),
            celestial_shafts: super::super::frame::CelestialShafts::default(),
            fog_ambient: lighting.environment(),
            water_fog_end: 500.0,
            lighting,
            bounces: 1,
            samples: 1,
        };
        let lights = vec![
            super::super::frame::PointLight {
                position: glam::Vec3::new(1000.0, 0.0, 0.0),
                colour: glam::Vec3::ONE,
                radius: 10.0,
                intensity: 1.0,
                casts_shadow: true,
            },
            super::super::frame::PointLight {
                position: glam::Vec3::new(50.0, 0.0, 0.0),
                colour: glam::Vec3::ONE,
                radius: 5.0,
                intensity: 2.0,
                casts_shadow: true,
            },
            super::super::frame::PointLight {
                position: glam::Vec3::new(108.0, 0.0, 0.0),
                colour: glam::Vec3::ONE,
                radius: 10.0,
                intensity: 3.0,
                casts_shadow: true,
            },
        ];
        let plan = super::super::plan::Plan::decide(
            &super::super::plan::Settings::default(),
            (64, 64),
            false,
            |_| false,
        );
        let packed = RayParams::pack(
            &params,
            &plan,
            &super::super::shade::TransportConfig::default(),
            [1, 1, 1],
            &lights,
        );
        assert_eq!(packed.point_light_meta[0], 2.0);
        assert_eq!(packed.point_lights_pos_rad[0][0], 50.0);
        assert_eq!(packed.point_lights_pos_rad[1][0], 108.0);
    }

    #[test]
    fn all_wgsl_shaders_parse_and_validate() {
        let shaders = [
            ("GBUF_PREP_SHADER", GBUF_PREP_SHADER),
            ("RAY_SHADER", RAY_SHADER),
            ("DENOISE_SHADER", DENOISE_SHADER),
            ("BLIT_SHADER", BLIT_SHADER),
            ("COMPOSITE_SHADER", COMPOSITE_SHADER),
        ];
        let mut validator = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        );
        for (name, source) in shaders {
            let module = wgpu::naga::front::wgsl::parse_str(source).unwrap_or_else(|err| {
                panic!("{name} WGSL parse failed:\n{}", err.emit_to_string(source))
            });
            validator.validate(&module).unwrap_or_else(|err| {
                panic!(
                    "{name} WGSL validation failed:\n{}",
                    err.emit_to_string(source)
                )
            });
        }
    }
}

#[cfg(test)]
mod shader_optimization_regression_tests {
    use super::{COMPOSITE_SHADER, RAY_SHADER};

    #[test]
    fn moon_bounce_excludes_the_walker_using_its_dynamic_geometry_bounds() {
        let dxr = include_str!("dxr_trace.hlsl");
        let source = include_str!("gpu.rs");
        assert!(RAY_SHADER.contains("fn is_walker_surface(point: vec3<f32>) -> bool"));
        assert!(dxr.contains("bool is_walker_surface(float3 receiver_world_position)"));
        assert!(RAY_SHADER.contains(
            "let center = vec3<f32>(params.sun_dir.w, params.sun_colour.w, params.ambient.w);"
        ));
        assert!(dxr.contains(
            "float3 center = float3(params.sun_dir.w, params.sun_colour.w, params.ambient.w);"
        ));
        assert!(RAY_SHADER.contains("let radius = max(params.eye.w, 0.0);"));
        assert!(dxr.contains("float radius = max(params.eye.w, 0.0);"));
        assert!(RAY_SHADER.contains("dot(delta, delta) <= radius * radius"));
        assert!(dxr.contains("dot(offset_from_walker, offset_from_walker) <= radius * radius"));
        assert!(RAY_SHADER.contains("!is_walker_surface(point) || walker_ground_receiver"));
        assert!(dxr.contains("!is_walker_surface(world_pos) || walker_ground_receiver"));
        assert!(source.contains("walker_geometry_sphere(walker_character_rt_verts)"));
        assert!(source.contains("packed.eye[3] = radius;"));
        assert!(source.contains("packed.fog_colour[3] = 1.0;"));
        let host = include_str!("../../gpu.rs");
        assert!(host.contains("let walker_rt_vertex_count = self.raywatcher_dyn_rt_verts.len();"));
        assert!(host.contains("&self.raywatcher_dyn_rt_verts[..walker_rt_vertex_count]"));
    }

    #[test]
    fn walker_geometry_sphere_encloses_finite_vertices_and_ignores_invalid_data() {
        let vertices = [[-2.0, 0.0, 1.0], [2.0, 2.0, -1.0]];
        let (center, radius) = super::walker_geometry_sphere(&vertices).unwrap();
        assert_eq!(center, super::Vec3::new(0.0, 1.0, 0.0));
        assert!((radius - 2.4494898).abs() < 1e-5);
        for vertex in &vertices {
            assert!(super::Vec3::from_array(*vertex).distance(center) <= radius);
        }
        assert!(super::walker_geometry_sphere(&[]).is_none());
        assert!(super::walker_geometry_sphere(&[[f32::NAN, 0.0, 0.0]]).is_none());
    }

    #[test]
    fn gi_adaptive_sampling_increases_near_field_rays_on_both_backends() {
        let dxr = include_str!("dxr_trace.hlsl");
        assert!(RAY_SHADER.contains("(1.0 - smoothstep(40.0, 220.0, dist)) * 0.50"));
        assert!(dxr.contains("(1.0 - smoothstep(40.0, 220.0, dist)) * 0.50"));
    }

    #[test]
    fn flat_water_avoids_duplicate_stochastic_reflection_samples_on_both_backends() {
        let dxr = include_str!("dxr_trace.hlsl");
        assert!(RAY_SHADER.contains("maximum <= base || is_water"));
        assert!(dxr.contains("max_samples <= base || is_water"));
        assert!(RAY_SHADER
            .contains("adaptive_ray_samples(ip, dist, normal, roughness, is_water, base_samples)"));
        assert!(dxr.contains(
            "adaptive_ray_samples(id.xy, dist, normal, roughness, is_water, base_samples)"
        ));
        assert!(RAY_SHADER.contains("(!is_water || s == 0u)"));
        assert!(dxr.contains("(!is_water || s == 0u)"));
    }

    #[test]
    fn native_water_uses_a_stable_planar_mirror_ray_and_physical_dielectric_fresnel() {
        let dxr = include_str!("dxr_trace.hlsl");
        assert!(RAY_SHADER.contains("maximum <= base || is_water"));
        assert!(RAY_SHADER.contains("let h = refl_base_n;"));
        assert!(RAY_SHADER
            .contains("if (bits_reflections && is_water && roughness <= params.effects.x"));
        assert!(RAY_SHADER.contains("is_water && dot(base_normal, view_dir) > 0.0"));
        assert!(RAY_SHADER.contains("select(0.04, 0.0204, is_water)"));
        // The WGSL layout stores the regional water-fog end in fog.w;
        // the DXR parameter layout keeps it in point_light_bvh_meta.w.
        assert!(RAY_SHADER.contains("max(params.fog.w, 1e-6)"));
        assert!(RAY_SHADER.contains("select(0.0, native_min_reflect, is_water)"));
        assert!(RAY_SHADER.contains("select(0.65, 1.0, is_water)"));
        assert!(!RAY_SHADER.contains("complexity = max(complexity, 0.42)"));
        assert!(dxr.contains("if (is_water && !trace_water_reflection)"));
        assert!(dxr.contains("float3 h = refl_base_n;"));
        assert!(dxr.contains("if (!is_water)"));
        assert!(dxr.contains("if (is_water && dot(normal, view_dir) > 0.0)"));
        assert!(dxr.contains("is_water ? 0.0204"));
        assert!(dxr.contains("params.point_light_bvh_meta.w"));
        assert!(dxr.contains("is_water ? native_min_reflect : 0.0"));
        assert!(dxr.contains("is_water ? 1.0 : 0.65"));
        assert!(!dxr.contains("complexity = max(complexity, 0.42)"));
    }

    #[test]
    fn restir_gi_reconstructs_the_cosine_weighted_integrand_without_grazing_blowup() {
        let dxr = include_str!("dxr_trace.hlsl");
        let radiance = glam::Vec3::new(0.8, 0.35, 0.12);
        let luminance = radiance.dot(glam::Vec3::new(0.2126, 0.7152, 0.0722));

        // One candidate: W = target / proposal_pdf, with both target and
        // proposal containing cos(theta). The selected integrand must restore
        // that cosine before the 1 / target normalisation is applied.
        for cosine in [1.0_f32, 0.5, 0.1, 0.01, 0.001] {
            let target = luminance * cosine;
            let candidate_weight = target / cosine;
            let normalisation = candidate_weight / target;
            let estimate = radiance * (normalisation * cosine);
            assert!(
                (estimate - radiance).length() < 1e-4,
                "cosine {cosine} changed an otherwise identical one-candidate estimate: {estimate:?}"
            );
        }

        assert!(RAY_SHADER.contains("accum_gi = gi_estimate * (f32(samples) * selected_cosine);"));
        assert!(dxr.contains("normalisation * float(samples) * selected_cosine"));
    }

    #[test]
    fn composite_keeps_native_water_until_rt_reflections_are_ready() {
        let dxr = include_str!("dxr_trace.hlsl");
        assert!(COMPOSITE_SHADER.contains("if (is_water && comp_params.z <= 0.5)"));
        assert!(COMPOSITE_SHADER.contains("if (comp_params.y > 0.5)"));
        assert!(COMPOSITE_SHADER.contains("(tap_norm_raw.w <= 0.12) != is_water"));
        assert!(COMPOSITE_SHADER.contains("raster.rgb + rt.rgb"));
        assert!(COMPOSITE_SHADER.contains("return raster;"));
        assert!(COMPOSITE_SHADER.contains("return textureLoad(src_rt, px, 0);"));
        assert!(RAY_SHADER.contains("(!is_water || s == 0u)"));
        assert!(RAY_SHADER.contains("select(1.0, f32(samples), is_water)"));
        assert!(dxr.contains("(!is_water || s == 0u)"));
    }

    #[test]
    fn planar_water_reflects_into_the_camera_side_above_and_below_the_surface() {
        let incoming_above = glam::Vec3::new(0.3, -0.8, 0.5).normalize();
        let incoming_below = glam::Vec3::new(0.3, 0.8, 0.5).normalize();
        let normal_above = glam::Vec3::Y;
        let normal_below = glam::Vec3::NEG_Y;
        let reflected_above =
            incoming_above - 2.0 * incoming_above.dot(normal_above) * normal_above;
        let reflected_below =
            incoming_below - 2.0 * incoming_below.dot(normal_below) * normal_below;
        assert!(reflected_above.dot(normal_above) > 0.0);
        assert!(reflected_below.dot(normal_below) > 0.0);
    }

    #[test]
    fn water_reflections_use_rt_mirror_rays_on_both_sides_and_replace_the_native_mirror() {
        let dxr = include_str!("dxr_trace.hlsl");
        let water = include_str!("../../water_gpu.rs");
        assert!(!RAY_SHADER.contains("params.eye.y > point.y + 0.05"));
        assert!(!dxr.contains("params.eye.y > world_pos.y + 0.05"));
        assert!(RAY_SHADER.contains("if (is_water && debug_mode_early == 0u)"));
        assert!(dxr.contains("if (is_water && debug_mode_early == 0u)"));
        assert!(water.contains("w.fog.w>0.5"));
        assert!(COMPOSITE_SHADER.contains("comp_params.z <= 0.5"));
        assert!(COMPOSITE_SHADER.contains("raster.rgb + rt.rgb"));
    }

    #[test]
    fn temporal_reprojection_rejects_distant_history_during_fast_motion() {
        let shader = include_str!("gpu.rs");
        assert!(shader.contains("const MAX_HISTORY_REPROJECTION_PIXELS: f32 = 64.0;"));
        assert!(shader.contains(
            "if dot(source_delta, source_delta) > MAX_HISTORY_REPROJECTION_PIXELS * MAX_HISTORY_REPROJECTION_PIXELS"
        ));
        assert!(shader.contains("out.source_delta = source_delta;"));
    }

    #[test]
    fn restir_reuse_rejects_large_screen_space_history_carryover_in_both_backends() {
        let dxr = include_str!("dxr_trace.hlsl");
        assert!(RAY_SHADER
            .contains("let reprojection_delta = vec2<f32>(previous_pixel) - vec2<f32>(pixel);"));
        assert!(dxr.contains("float2 reprojection_delta = float2(previous_pixel) - float2(pixel);"));
        assert!(RAY_SHADER.contains(
            "dot(reprojection_delta, reprojection_delta) > MAX_HISTORY_REPROJECTION_PIXELS * MAX_HISTORY_REPROJECTION_PIXELS"
        ));
        assert!(dxr.contains("dot(reprojection_delta, reprojection_delta) >"));
        assert!(dxr.contains("MAX_HISTORY_REPROJECTION_PIXELS * MAX_HISTORY_REPROJECTION_PIXELS"));
    }

    #[test]
    fn restir_history_uses_precision_safe_clip_delta_in_both_backends() {
        let dxr = include_str!("dxr_trace.hlsl");
        assert!(RAY_SHADER.contains("let current_clip = params.vp * vec4<f32>(point, 1.0);"));
        assert!(
            RAY_SHADER.contains("let clip = params.restir_prev_clip_from_current * current_clip;")
        );
        assert!(
            dxr.contains("float4 current_clip = mul(params.vp, float4(receiver_position, 1.0));")
        );
        assert!(
            dxr.contains("float4 clip = mul(params.restir_prev_clip_from_current, current_clip);")
        );
    }

    #[test]
    fn restir_history_requires_the_host_camera_reset_flag() {
        assert!(!super::restir_history_valid_for_frame(0, 12, true));
        assert!(!super::restir_history_valid_for_frame(1, 0, true));
        assert!(!super::restir_history_valid_for_frame(1, 12, false));
        assert!(super::restir_history_valid_for_frame(1, 12, true));
    }

    #[test]
    fn restir_history_reweighting_uses_target_over_cosine_pdf() {
        let dxr = include_str!("dxr_trace.hlsl");
        let radiance_luma = 0.42_f32;
        let old_cosine = 0.8_f32;
        let new_cosine = 0.2_f32;
        let old_target = radiance_luma * old_cosine;
        let new_target = radiance_luma * new_cosine;

        // q = luminance * cosine and p = cosine / PI; PI cancels in
        // the ratio. Identical radiance therefore has the same q/p at both
        // receivers. Reweighting by q alone would incorrectly scale history
        // by new_cosine / old_cosine (= 0.25).
        let old_target_over_pdf = old_target / old_cosine;
        let new_target_over_pdf = new_target / new_cosine;
        let reuse_scale = new_target_over_pdf / old_target_over_pdf;
        assert!((reuse_scale - 1.0).abs() < 1e-6);
        assert!((new_target / old_target - 0.25).abs() < 1e-6);

        assert!(RAY_SHADER.contains("let target_over_pdf = target_density / max(cosine, 1e-5);"));
        assert!(RAY_SHADER.contains("target_over_pdf, weight, represented, is_sky"));
        assert!(dxr.contains("float target_over_pdf = target / max(cosine, 1e-5);"));
        assert!(dxr.contains("target_over_pdf, weight, represented, is_sky"));
    }

    #[test]
    fn collision_prone_radiance_cache_is_disabled_in_both_backends() {
        let dxr = include_str!("dxr_trace.hlsl");
        assert!(RAY_SHADER.contains("fn rc_query("));
        assert!(RAY_SHADER.contains("Disabled: this 16-bit spatial hash stores no key/tag"));
        assert!(!RAY_SHADER.contains("atomicLoad(&radiance_cache"));
        assert!(!RAY_SHADER.contains("atomicAdd(&radiance_cache"));
        assert!(dxr.contains("float4 rc_query("));
        assert!(dxr.contains("Disabled: this 16-bit spatial hash stores no key/tag"));
        assert!(!dxr.contains("InterlockedAdd(radiance_cache[slot]"));
        assert_eq!(super::RADIANCE_CACHE_CELLS * 16, 16);
    }

    #[test]
    fn point_light_bvh_layout_and_traversal_match_in_software_and_dxr() {
        let dxr = include_str!("dxr_trace.hlsl");
        for source in [RAY_SHADER, dxr] {
            assert!(source.contains("point_light_bvh_meta"));
            assert!(source.contains("point_light_bvh_min"));
            assert!(source.contains("point_light_bvh_max"));
            assert!(source.contains("point_light_order"));
            assert!(source.contains("point_light_order_at"));
            assert!(
                source.contains("near_stack[near_sp++] = 0u")
                    || source.contains("near_stack[near_sp] = 0u")
            );
        }
        assert!(RAY_SHADER.contains("light_stack: array<u32, 16>"));
        assert!(dxr.contains("uint light_stack[16]"));
        assert!(RAY_SHADER.contains("var stack: array<u32, 8>"));
        assert!(dxr.contains("uint stack[8]"));
        assert!(
            RAY_SHADER.contains("box_hit(node_min.xyz, node_max.xyz, origin, inv_dir, 0.8, max_t)")
        );
        assert!(dxr.contains(
            "light_bvh_box_hit(node_min.xyz, node_max.xyz, origin, inv_dir, 0.8, max_reach)"
        ));
        assert!(RAY_SHADER.contains("let leaf_count = u32(node_min.w)"));
        assert!(dxr.contains("uint leaf_count = (uint)node_min.w"));
    }

    #[test]
    fn sun_moon_volumetric_shafts_stay_disabled_while_celestial_sprites_render() {
        let dxr = include_str!("dxr_trace.hlsl");
        assert!(!RAY_SHADER.contains("True World-Space Ray-Marched Volumetric God-Rays"));
        assert!(!dxr.contains("True World-Space Ray-Marched Volumetric God-Rays"));
        assert!(RAY_SHADER.contains("point_light_halos"));
        assert!(dxr.contains("point_light_halos"));

        let sky_source = include_str!("../../sky_gpu.rs");
        let shader = sky_source
            .split("pub(crate) const SHADER: &str = r#\"")
            .nth(1)
            .and_then(|tail| tail.split("\"#;").next())
            .expect("sky shader literal");
        assert!(shader.contains("textureSampleLevel(skies,smp,uv,disc,0.)"));
        assert!(shader.contains("shine_ramp("));
        assert!(shader.contains("textureSampleLevel(skies,smp,suv,glow,0.)"));
        assert!(shader.contains("p.moon_glow.z>0.5"));
        assert!(shader.contains("textureSampleLevel(skies,smp,halo_uv,glow,0.)"));
        assert!(shader.contains("flare_chain("));
        assert!(shader.contains("textureSampleLevel(skies,smp,sunflare_uv,ring,0.)"));
        assert!(shader.contains("textureSampleLevel(skies,smp,uv,flare,0.)"));
    }

    #[test]
    fn software_and_dxr_point_lights_reuse_one_inverse_square_root() {
        let dxr = include_str!("dxr_trace.hlsl");
        assert_eq!(
            RAY_SHADER
                .matches("let inv_pl_dist = inverseSqrt(max(pl_d2, 1e-10));")
                .count(),
            2
        );
        assert_eq!(
            dxr.matches("float inv_pl_dist = rsqrt(max(pl_d2, 1e-10));")
                .count(),
            2
        );
    }

    #[test]
    fn software_screen_radiance_uses_squared_distance_like_dxr() {
        let dxr = include_str!("dxr_trace.hlsl");
        assert!(RAY_SHADER.contains("dot(separation, separation) < tolerance * tolerance"));
        assert!(
            dxr.contains("dot(screen_delta, screen_delta) < screen_tolerance * screen_tolerance")
        );
    }

    #[test]
    fn dxr_integer_sky_powers_use_multiplication_chains() {
        let dxr = include_str!("dxr_trace.hlsl");
        assert!(dxr.contains("float sun_cos2 = sun_cos * sun_cos;"));
        assert!(dxr.contains("float sun_cos4 = sun_cos2 * sun_cos2;"));
        assert!(dxr.contains("float mie_glow = sun_cos4 * sun_cos2 * 0.85 + sun_cos2 * 0.35;"));
        assert!(!dxr.contains("pow(sun_cos, 6.0)"));
        assert!(!dxr.contains("pow(sun_cos, 2.0)"));
    }
}

#[cfg(test)]
mod dxr_backend_selection_tests {
    use super::{adaptive_sample_ceiling, hardware_trace_ready, software_fallback_ready};

    #[test]
    fn adaptive_ray_ceiling_preserves_original_visual_quality() {
        for samples in [0, 1, 2, 4, 8, 16] {
            assert_eq!(adaptive_sample_ceiling(samples), 4.0);
        }
    }

    #[test]
    fn software_fallback_requires_a_cpu_bvh_for_non_empty_scenes() {
        assert!(software_fallback_ready(0, 0));
        assert!(software_fallback_ready(32, 1));
        assert!(!software_fallback_ready(32, 0));
    }

    #[test]
    fn hardware_scene_rebuild_keeps_the_previous_tracer_active() {
        assert!(!hardware_trace_ready(true, false, false, true));
        assert!(hardware_trace_ready(true, false, true, true));
        assert!(hardware_trace_ready(true, false, true, false));
        assert!(!hardware_trace_ready(true, true, true, true));
        assert!(!hardware_trace_ready(false, false, true, true));
    }
}

#[cfg(test)]
mod reflection_sampling_regression_tests {
    use super::*;

    const DXR_SHADER: &str = include_str!("dxr_trace.hlsl");
    const GPU_SOURCE: &str = include_str!("gpu.rs");

    #[test]
    fn volumetrics_only_frames_are_marked_ready_for_the_host_compositor() {
        assert!(GPU_SOURCE.contains("let mut hardware_trace_pending = false;"));
        assert!(GPU_SOURCE.contains("let volumetric_fallback = (hardware_trace_pending"));
        assert!(GPU_SOURCE.contains("|| (self.dxr_failed"));
        assert!(GPU_SOURCE.contains("&& settings.volumetrics_active();"));
        let hardware_wait = GPU_SOURCE
            .split("let mut hardware_trace_pending = false;")
            .nth(1)
            .expect("hardware pending state")
            .split("let volumetric_fallback =")
            .next()
            .expect("hardware pending decision");
        assert!(hardware_wait.contains("hardware_trace_pending = true;"));
        assert!(
            !hardware_wait.contains("self.traced_last_frame = false;\n                    return;"),
            "a pending first-use DXR build must not return before the volumetric pass"
        );
        let marker = "if (plan.effects.count() == 0 || volumetric_fallback) && settings.volumetrics_active() {";
        let branch = GPU_SOURCE
            .split(&marker)
            .nth(1)
            .expect("volumetrics-only or DXR-fallback record path")
            .split("// Build the 1:1 depth-anchored G-buffer")
            .next()
            .expect("volumetrics-only branch body");
        assert!(branch.contains("let run_fog = settings.canopy_fog_active();"));
        assert!(branch.contains("let run_godrays = settings.godrays_active();"));
        assert!(GPU_SOURCE.contains("if settings.godrays_active() {"));
        assert!(branch.contains("if run_fog || run_godrays {"));
        assert!(branch.contains("run_fog,"));
        assert!(branch.contains("has_object_mv,"));
        assert!(branch.contains("walker_rt_verts,"));
        assert!(branch.contains("self.volumetrics_only_last_frame = true;"));
        assert!(branch.contains("self.traced_last_frame = true;"));
        let pending_guard = GPU_SOURCE
            .split("let volumetric_fallback = (hardware_trace_pending")
            .nth(1)
            .expect("volumetric fallback")
            .split("let (rw, rh) = self.render_extent;")
            .next()
            .expect("pending DXR early return guard");
        assert!(
            pending_guard.contains("if (hardware_trace_pending")
                && pending_guard.contains("&& !volumetric_fallback"),
            "a pending DXR build without volumetrics must return instead of compiling RAY_SHADER"
        );
        assert!(branch.contains("return;"));
    }

    #[test]
    fn temporal_reprojection_uses_bilinear_depth_validated_history() {
        assert!(DENOISE_SHADER.contains("let sample_pos = source - vec2<f32>(0.5)"));
        assert!(DENOISE_SHADER.contains("depth_error > 0.05"));
        assert!(DENOISE_SHADER.contains("weight_sum <= 1e-4"));
        assert!(DENOISE_SHADER.contains("water_motion_alpha"));
        assert!(DENOISE_SHADER.contains("min(params.misc.z, 6.0)"));
    }

    #[test]
    fn final_atrous_iteration_skips_converged_low_variance_pixels() {
        assert!(DENOISE_SHADER.contains("step >= 4"));
        assert!(DENOISE_SHADER.contains("centre_moments.w >= history_cap"));
        assert!(DENOISE_SHADER.contains("centre_variance <= max(params.misc.y * 4.0, 1e-4)"));
    }

    #[test]
    fn temporal_history_copies_first_atrous_output_before_later_ping_pong_writes() {
        assert!(GPU_SOURCE.contains("temporal history colour"));
        assert!(GPU_SOURCE.contains("temporal history moments"));
        assert!(GPU_SOURCE.contains("texture: &self._history_colour_tex"));
        assert!(GPU_SOURCE.contains("texture: &self._history_moments_tex"));
        assert!(GPU_SOURCE.contains("if iteration == 0"));
        assert!(GPU_SOURCE.contains("texture: &self.filter_colour_tex[0]"));
        assert!(GPU_SOURCE.contains("texture: &self.filter_moments_tex[0]"));
        let first_copy = GPU_SOURCE
            .find("texture: &self._history_colour_tex")
            .expect("first-iteration colour history copy");
        let dispatch = GPU_SOURCE
            .find("label: Some(\"raywatcher atrous\"),\n                timestamp_writes: None,")
            .expect("à-trous dispatch");
        assert!(
            dispatch < first_copy,
            "copy iteration 0 only after its dispatch has completed"
        );
    }

    #[test]
    fn temporal_reprojection_uses_an_f64_clip_delta() {
        // Exclude the test modules: this assertion's own search strings would
        // otherwise match inside the test source.
        let production_source = GPU_SOURCE
            .split("#[cfg(test)]\nmod reflection_sampling_regression_tests")
            .next()
            .unwrap_or(GPU_SOURCE);
        let reconstruction_source = include_str!("reconstruct.rs");
        let reprojection_source = include_str!("../../reprojection.rs");
        assert!(production_source.contains("crate::reprojection::clip_to_prev_clip("));
        // reconstruct.rs receives the precomputed delta from RaywatcherGpu and
        // writes it into the RR prep uniform; the WGSL uses that matrix for
        // finite-depth camera motion rather than recomputing f32 products.
        assert!(reconstruction_source.contains("prev_vp_inv_vp: inputs.prev_vp_inv_vp"));
        assert!(reconstruction_source.contains("prep_u.prev_vp_inv_vp * vec4<f32>(ndc, d, 1.0)"));
        assert!(reprojection_source.contains("use glam::{DMat4, Mat4};"));
        assert!(reprojection_source
            .contains("narrow(widen(previous_vp) * widen(current_vp).inverse())"));
    }

    #[test]
    fn reflections_fetch_colour_from_full_resolution_raster() {
        assert!(RAY_SHADER.contains("@group(1) @binding(0) var src_screen_raster"));
        assert!(RAY_SHADER.contains("textureLoad(src_screen_raster, screen_px, 0)"));
        assert!(!RAY_SHADER.contains("textureLoad(src_gbuf_raster, hp, 0).rgb"));
        assert!(DXR_SHADER.contains("src_screen_raster : register(t8)"));
        assert!(DXR_SHADER.contains("src_screen_raster.GetDimensions"));
        assert!(DXR_SHADER.contains("src_screen_raster.Load(int3(screen_px, 0))"));
    }

    #[test]
    fn full_resolution_raster_surface_aliases_the_later_output() {
        // Exclude the test modules themselves: the assertion's own search
        // string otherwise counts as a third production allocation/view.
        let production_source = GPU_SOURCE
            .split("#[cfg(test)]\nmod reflection_sampling_regression_tests")
            .next()
            .unwrap_or(GPU_SOURCE);
        assert_eq!(
            production_source
                .matches("\"raywatcher output / full-resolution raster\"")
                .count(),
            2,
            "constructor and resize must each allocate only the shared surface"
        );
        assert_eq!(
            production_source
                .matches("let screen_raster_view = output.create_view")
                .count(),
            2,
            "constructor and resize must sample the shared output allocation for the trace"
        );
        assert!(
            !production_source.contains("screen_raster_tex: crate::mem_stats::TrackedGpuTexture")
        );
        let trace = GPU_SOURCE
            .find("label: Some(\"raywatcher trace\"),\n                timestamp_writes: None,")
            .expect("trace dispatch");
        let temporal = GPU_SOURCE
            .find("label: Some(\"raywatcher temporal\"),\n                timestamp_writes: None,")
            .expect("temporal dispatch");
        assert!(
            trace < temporal,
            "trace must finish reading the raster surface before denoising overwrites it"
        );
    }

    #[test]
    fn reflections_are_water_only_and_distant_dxr_keeps_alpha_tested_foliage() {
        assert!(!GBUF_PREP_SHADER.contains("spec_contrast > 0.14"));
        assert!(!GBUF_PREP_SHADER.contains("roughness = clamp(0.34"));
        assert!(
            RAY_SHADER.contains("bits_reflections && is_water && roughness <= params.effects.x")
        );
        assert!(
            DXR_SHADER.contains("bits_reflections && is_water && roughness <= params.effects.x")
        );
        assert!(!DXR_SHADER.contains("if (is_water && dist > 560.0)"));
        assert!(
            DXR_SHADER.contains("Hit rhit = closest_hit(ray_origin, reflect_dir, bias, refl_max_t")
        );
        // Both distant and near DXR shadow paths must preserve alpha-tested
        // foliage. A forced-opaque first-hit shortcut produces rectangular
        // leaf-card shadows even though the near path has an alpha mask.
        let distant_shadow = DXR_SHADER
            .split("if (fast_mode) {")
            .nth(1)
            .and_then(|tail| tail.split("    // Enhancement #10: Track foliage").next())
            .expect("distant shadow branch");
        assert!(distant_shadow.contains("CANDIDATE_NON_OPAQUE_TRIANGLE"));
        assert!(distant_shadow.contains("accept_opacity("));
        assert!(!distant_shadow.contains("RAY_FLAG_FORCE_OPAQUE"));
        let fast_occlusion = DXR_SHADER
            .split("bool occluded_fast(")
            .nth(1)
            .and_then(|tail| tail.split("// Opacity-aware boolean occlusion").next())
            .expect("fast occlusion helper");
        assert!(fast_occlusion.contains("accept_opacity("));
        assert!(!fast_occlusion.contains("RAY_FLAG_FORCE_OPAQUE"));
        assert!(!DXR_SHADER
            .contains("RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES>"));
        let point_shadow = DXR_SHADER
            .split("bool occluded_point_light(")
            .nth(1)
            .and_then(|tail| tail.split("uint point_light_order_at").next())
            .unwrap_or_else(|| {
                DXR_SHADER
                    .split("bool occluded_point_light(")
                    .nth(1)
                    .unwrap()
            });
        assert!(point_shadow.contains("accept_opacity("));
        assert!(!point_shadow.contains("RAY_FLAG_FORCE_OPAQUE"));
    }

    #[test]
    fn dlss_rr_material_guides_use_primary_material_in_software_and_dxr() {
        assert!(RAY_SHADER.contains("fn dlss_material_guide("));
        assert!(RAY_SHADER.contains("let material = material_of(primary.index);"));
        assert!(DXR_SHADER.contains("float4 dlss_material_guide("));
        assert!(DXR_SHADER.contains("Material material = material_of(primary.index);"));
        assert!(RAY_SHADER.contains("dlss_material_guide(point, view_dir, dist, is_water)"));
        assert!(DXR_SHADER.contains("dlss_material_guide("));
    }

    #[test]
    fn sky_and_cloud_reflection_atlas_uses_four_times_the_previous_edge_resolution() {
        assert_eq!(SKY_ENV_FACE, 512);
        assert!(DXR_SHADER.contains("SKY_ENV_FACE_F = 512.0"));
    }

    #[test]
    fn layered_rt_radiance_is_attenuated_by_client_fog() {
        assert!(RAY_SHADER.contains("out_rgb = (avg_gi + point_lighting) * (1.0 - fog_t)"));
    }

    #[test]
    fn water_reflection_history_uses_a_loose_neighbourhood_clamp() {
        assert!(DENOISE_SHADER.contains("water_clamp_radius"));
        assert!(DENOISE_SHADER.contains("mean - water_clamp_radius"));
        assert!(DENOISE_SHADER.contains("mean + water_clamp_radius"));
        assert!(DENOISE_SHADER.contains("is_glossy"));
    }

    #[test]
    fn steep_terrain_depth_gradients_are_not_rejected_as_discontinuities() {
        assert!(GBUF_PREP_SHADER.contains("let max_rel_dz = 0.18;"));
    }
}

#[cfg(test)]
mod persistent_shader_cache_tests {
    use super::*;

    #[test]
    fn all_raywatcher_compute_and_fullscreen_shaders_emit_spirv() {
        for (label, source) in [
            ("gbuf prep", GBUF_PREP_SHADER),
            ("trace", RAY_SHADER),
            ("denoiser", DENOISE_SHADER),
            ("raster copy", SCREEN_RASTER_COPY_SHADER),
            ("blit", BLIT_SHADER),
            ("composite", COMPOSITE_SHADER),
        ] {
            let words =
                super::super::shader_cache::compile_wgsl_to_spirv(source).unwrap_or_else(|error| {
                    panic!("{label} shader did not compile to SPIR-V: {error}")
                });
            assert_eq!(words.first().copied(), Some(0x0723_0203), "{label}");
        }
    }
}

#[cfg(test)]
mod retained_render_pipeline_tests {
    #[test]
    fn blit_and_composite_format_variants_live_in_the_shared_device_bundle() {
        let source = include_str!("gpu.rs");
        assert!(source.contains(
            "blit_render_pipelines: std::sync::Mutex<Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>>"
        ));
        assert!(source.contains(
            "composite_render_pipelines: std::sync::Mutex<Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>>"
        ));
        assert!(source.contains("pipelines.blit_render_pipeline(device, COLOUR_FORMAT)"));
        assert!(source.contains("pipelines.composite_render_pipeline(device, COLOUR_FORMAT)"));
        assert!(source.contains("self.pipelines.blit_render_pipeline(device, target_format)"));
        assert!(source.contains("self.pipelines.composite_render_pipeline(device, target_format)"));
        assert!(source.contains("dlss_rr_prep: Arc<super::reconstruct::DlssRrPrepPipelines>"));
        assert!(source.contains("DlssRrPrepPipelines::new(device)"));
        assert!(source.contains("Arc::clone(&self.pipelines.dlss_rr_prep)"));
    }
}

#[cfg(test)]
mod terrain_albedo_guide_resolution_tests {
    #[test]
    fn high_resolution_terrain_material_guide_matches_the_dxr_shader() {
        assert_eq!(super::TERRAIN_MAP_SIZE, 2048);
        assert_eq!(super::TERRAIN_MAP_HALF_EXTENT, 512.0);
        let dxr = include_str!("dxr_trace.hlsl");
        assert!(dxr.contains("TERRAIN_MAP_SIZE_F = 2048.0;"));
        assert!(!dxr.contains("min(x0 + 1, 511)"));
        assert!(!dxr.contains("clamp(int(u * (TERRAIN_MAP_SIZE_F - 1.0) + 0.5), 0, 511)"));
    }
}
#[cfg(test)]
mod dlss_rr_depth_copy_regression_tests {
    #[test]
    fn record_always_copies_depth_before_gbuf_prep_and_rr_composite() {
        let source = include_str!("gpu.rs");
        let start = source
            .find("pub fn record(")
            .expect("RaywatcherGpu::record must exist");
        let record_src = &source[start..];
        let gbuf_pos = record_src
            .find("if self.gbuf_prep_bind_group.is_none()")
            .expect("gbuf_prep bind group setup must exist in record()");
        let prefix = &record_src[..gbuf_pos];
        assert!(
            !prefix.contains("let depth_copied = settings.volumetrics_active() || !skip_inhouse;"),
            "DLSS RR must not skip copying self._depth_tex because gbuf_prep and composite_rr_to_view read self.depth"
        );
        assert!(
            prefix.contains("let depth_copied = true;"),
            "record() must refresh self._depth_tex unconditionally before gbuf_prep"
        );
    }
}

#[cfg(test)]
mod dxr_scene_rebuild_failure_tests {
    #[test]
    fn failed_replacement_does_not_retire_the_previous_working_tracer() {
        let source = include_str!("gpu.rs");
        let handler = source
            .split("fn handle_dxr_build_failure")
            .nth(1)
            .expect("background DXR build failure handler")
            .split("/// Recover from a DXR operation failure")
            .next()
            .expect("failure handler body");
        assert!(handler.contains("self.dxr_previous.take()"));
        assert!(handler.contains("self.dxr.replace(previous)"));
        assert!(handler.contains("retaining the previous working DXR tracer"));

        let recovery = source
            .split("fn recover_dxr_after_failure")
            .nth(1)
            .expect("DXR operation failure recovery")
            .split("/// false means the sole in-flight worker")
            .next()
            .expect("recovery body");
        assert!(recovery.contains("self.dxr_previous.take()"));
        assert!(recovery.contains("self.dxr.replace(previous)"));
        assert!(recovery.contains("restored the previous working DXR tracer"));

        let poll = source
            .split("fn poll_dxr_initialization")
            .nth(1)
            .expect("DXR build completion handler")
            .split("pub fn hardware_initializing")
            .next()
            .expect("DXR build completion body");
        assert!(poll.contains("self.handle_dxr_build_failure"));
        assert!(poll.contains("if self.dxr_previous.is_none()"));
        assert!(poll.contains("self.dxr_previous = Some(old)"));
        assert!(source.contains("if traced_hw {"));
        assert!(source.contains("self.recover_dxr_after_failure(\"DXR trace\""));
        assert!(source.contains("self.dxr_has_successful_trace"));
        let scene = source
            .split("pub fn set_scene(")
            .nth(1)
            .expect("scene replacement path")
            .split("/// Record one frame")
            .next()
            .expect("scene replacement body");
        assert!(scene.contains("incoming_triangle_count == 0"));
        assert!(scene.contains("Rejecting empty scene replacement"));
    }
}
