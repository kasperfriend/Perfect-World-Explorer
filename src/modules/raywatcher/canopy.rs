//! Independent ambient volumetric fog and occlusion-defined Sun/Moon god rays.
//!
//! The fog layer is isotropic. The shaft layer emits only through illuminated
//! light-space openings bordered by blocked samples; fully open space contributes
//! no shaft radiance. Both use the same bounded world-sample march but keep their
//! radiance and history independent.

#[cfg(not(target_arch = "wasm32"))]
use glam::{Mat4, Vec3};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

pub const SHAFT_MAP_SIZE: u32 = 512;
const SHAFT_MAP_COVERAGE: f32 = 2048.0;
const SHAFT_MAX_DISTANCE: f32 = 4096.0;
const MAX_GOD_RAY_LENGTH: f32 = 128.0;
const MAX_FOG_START_DISTANCE: f32 = 1024.0;
const MAX_HISTORY_MOTION_PIXELS: f32 = 64.0;
const SHAFT_MAP_CENTER_REFRESH_DISTANCE: f32 = 16.0;
const SHAFT_MAP_DIRECTION_REFRESH_DOT: f32 = 0.99999;

/// The shader rejects reprojects longer than this render-pixel displacement.
pub fn motion_reprojection_rejected(delta_x: f32, delta_y: f32) -> bool {
    !delta_x.is_finite()
        || !delta_y.is_finite()
        || delta_x * delta_x + delta_y * delta_y
            > MAX_HISTORY_MOTION_PIXELS * MAX_HISTORY_MOTION_PIXELS
}

/// A finite first solid hit blocks samples on the receiver side of that hit;
/// samples beyond it, toward the light, are not shadowed by that surface.
pub fn solid_hit_blocks_sample(
    sample_depth: f32,
    first_solid_depth: f32,
    max_distance: f32,
) -> bool {
    first_solid_depth.is_finite()
        && sample_depth.is_finite()
        && first_solid_depth < max_distance
        && sample_depth < first_solid_depth
}

/// Resolve the fog integration limit without changing the former 4096-unit
/// cap: the user limit, camera far plane and shader safety limit all apply.
pub fn effective_fog_distance(requested: f32, camera_far: f32) -> f32 {
    let requested = if requested.is_finite() {
        requested.clamp(0.0, SHAFT_MAX_DISTANCE)
    } else {
        SHAFT_MAX_DISTANCE
    };
    let camera_far = if camera_far.is_finite() {
        camera_far.max(0.0)
    } else {
        SHAFT_MAX_DISTANCE
    };
    requested.min(camera_far).min(SHAFT_MAX_DISTANCE)
}

/// Clamp the near-camera fog start to both the UI range and the actual ray end.
pub fn effective_fog_start_distance(requested: f32, fog_end: f32) -> f32 {
    let requested = if requested.is_finite() {
        requested.clamp(0.0, MAX_FOG_START_DISTANCE)
    } else {
        0.0
    };
    let fog_end = if fog_end.is_finite() {
        fog_end.max(0.0).min(SHAFT_MAX_DISTANCE)
    } else {
        0.0
    };
    requested.min(fog_end)
}

/// Apply contrast only to a real directly illuminated canopy opening.
pub fn shaft_visibility_with_strength(visibility: f32, strength: f32) -> f32 {
    let exponent = if strength.is_finite() {
        strength.clamp(0.001, 8.0)
    } else {
        1.0
    };
    visibility.clamp(0.0, 1.0).powf(exponent)
}

fn smoothstep_reference(edge0: f32, edge1: f32, value: f32) -> f32 {
    if !value.is_finite() || edge1 <= edge0 {
        return 0.0;
    }
    let t = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Blocked neighbours identify an aperture; they never contribute radiance.
/// The centre and the dynamic centre path must both receive direct light.
pub fn shaft_aperture_visibility(
    center_visibility: f32,
    blocked_neighbour_fraction: f32,
    dynamic_visibility: f32,
    strength: f32,
) -> f32 {
    let center = if center_visibility.is_finite() { center_visibility.clamp(0.0, 1.0) } else { 0.0 };
    let blocked = if blocked_neighbour_fraction.is_finite() { blocked_neighbour_fraction.clamp(0.0, 1.0) } else { 0.0 };
    let dynamic = if dynamic_visibility.is_finite() { dynamic_visibility.clamp(0.0, 1.0) } else { 0.0 };
    if center <= 1e-4 || dynamic <= 1e-4 {
        return 0.0;
    }
    let aperture = smoothstep_reference(0.125, 0.625, blocked);
    shaft_visibility_with_strength(center * dynamic * aperture, strength)
}

/// Beam falloff measured from a real canopy aperture, clipped before receivers.
pub fn shaft_depth_falloff(
    aperture_depth: f32,
    sample_depth: f32,
    max_length: f32,
    receiver_distance: f32,
) -> f32 {
    if !aperture_depth.is_finite()
        || !sample_depth.is_finite()
        || !max_length.is_finite()
        || !receiver_distance.is_finite()
        || max_length <= 24.0
        || receiver_distance <= 0.0
    {
        return 0.0;
    }
    let distance = aperture_depth - sample_depth;
    if distance <= 8.0 || distance >= max_length {
        return 0.0;
    }
    let fade_in = smoothstep_reference(8.0, 24.0, distance);
    let fade_out = 1.0 - smoothstep_reference(max_length * 0.70, max_length, distance);
    let receiver = smoothstep_reference(0.0, 24.0, receiver_distance);
    (fade_in * fade_out * receiver).clamp(0.0, 1.0)
}
const HISTORY_DEPTH_RELATIVE_LIMIT: f32 = 0.02;
const WORLD_UNIT_COEFFICIENT_UNIT: f32 = 0.001;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShaftQuality {
    Low,
    #[default]
    Medium,
    High,
}

impl ShaftQuality {
    pub const ALL: [Self; 3] = [Self::Low, Self::Medium, Self::High];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
        }
    }

    pub const fn token(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "low" => Some(Self::Low),
            "medium" | "med" => Some(Self::Medium),
            "high" => Some(Self::High),
            _ => None,
        }
    }

    /// Shared march budget; high quality has enough deterministic samples for short beams.
    pub const fn volume_steps(self) -> u32 {
        match self {
            Self::Low => 24,
            Self::Medium => 40,
            Self::High => 64,
        }
    }

    /// Sun map cadence. Refreshes were doubled: Low=2, Medium/High=1 frame.
    pub const fn sun_refresh_frames(self) -> u32 {
        match self {
            Self::Low => 2,
            Self::Medium => 1,
            Self::High => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransmittanceHit {
    pub distance: f32,
    /// Surface opacity in [0, 1], used only for canopy/transparent hits.
    pub opacity: f32,
    /// Non-canopy opaque surfaces (terrain/buildings) terminate the ray.
    pub solid: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransmittanceResult {
    pub transmittance: f32,
    pub first_solid_depth: f32,
}

/// CPU reference for the canopy rule: each leaf multiplies T by (1 - alpha),
/// while the first solid surface records its depth and terminates the ray.
pub fn accumulate_transmittance(
    hits: impl IntoIterator<Item = TransmittanceHit>,
    max_distance: f32,
) -> TransmittanceResult {
    let mut transmittance = 1.0f32;
    let mut first_solid_depth = max_distance.max(0.0);
    for hit in hits {
        if !hit.distance.is_finite() || hit.distance < 0.0 {
            continue;
        }
        if hit.solid {
            first_solid_depth = hit.distance;
            break;
        }
        transmittance *= 1.0 - hit.opacity.clamp(0.0, 1.0);
        if transmittance <= 0.01 {
            transmittance = 0.0;
            break;
        }
    }
    TransmittanceResult {
        transmittance: transmittance.clamp(0.0, 1.0),
        first_solid_depth,
    }
}

/// Convert the fog-density or ray-energy slider into a per-world-unit coefficient.
/// A slider value of 1.0 maps to 0.001.
pub fn world_unit_coefficient(slider_value: f32) -> f32 {
    slider_value.clamp(0.0, 3.0) * WORLD_UNIT_COEFFICIENT_UNIT
}

/// Dense-near / sparse-far normalized raymarch position.
/// Choose a per-ray sample count from the clipped medium path length.
/// The quality setting is a hard ceiling; short paths retain at least six
/// samples to avoid coarse integration across the density transition.
pub fn adaptive_volume_steps(path_length: f32, quality_steps: u32) -> u32 {
    let quality_steps = quality_steps.max(1);
    let desired = if path_length.is_finite() {
        (path_length.max(0.0) / 128.0).ceil() as u32
    } else {
        quality_steps
    };
    desired.max(6).min(quality_steps)
}

pub fn step_distribution(step: u32, jitter: f32, steps: u32) -> f32 {
    let count = steps.max(1) as f32;
    let u = ((step as f32 + jitter.clamp(0.0, 0.999_999)) / count).clamp(0.0, 1.0);
    u.powf(1.65)
}

pub const fn sun_term_enabled(sun_visible: bool) -> bool {
    sun_visible
}

/// A change between day, night, or a no-celestial-light state invalidates the
/// fog history so old sunlight cannot linger after the Sun drops below horizon.
pub fn celestial_sources_changed(previous: Option<(bool, bool)>, current: (bool, bool)) -> bool {
    previous.is_some_and(|old| old != current)
}

pub const fn moon_term_enabled(moon_visible: bool, moon_shafts: bool) -> bool {
    moon_visible && moon_shafts
}

/// CPU reference for the shader dispatch cadence. The first frame, a forced
/// refresh (camera relocation), or a wrapped frame delta at the interval refreshes.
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

/// Refresh a cached light-space map only after its camera anchor or light
/// direction has moved enough to change the represented static visibility.
pub fn shaft_map_transform_changed(
    previous_center: [f32; 3],
    previous_direction: [f32; 3],
    current_center: [f32; 3],
    current_direction: [f32; 3],
) -> bool {
    let center_delta = [
        current_center[0] - previous_center[0],
        current_center[1] - previous_center[1],
        current_center[2] - previous_center[2],
    ];
    let center_distance_squared = center_delta[0] * center_delta[0]
        + center_delta[1] * center_delta[1]
        + center_delta[2] * center_delta[2];
    let direction_dot = previous_direction[0] * current_direction[0]
        + previous_direction[1] * current_direction[1]
        + previous_direction[2] * current_direction[2];
    !center_distance_squared.is_finite()
        || !direction_dot.is_finite()
        || center_distance_squared > SHAFT_MAP_CENTER_REFRESH_DISTANCE.powi(2)
        || direction_dot < SHAFT_MAP_DIRECTION_REFRESH_DOT
}

/// Reject stale fog history at cuts, invalid history, sky/depth discontinuities,
/// or a relative depth mismatch above the renderer's two-percent threshold.
pub fn history_rejected(
    current_depth: f32,
    expected_previous_depth: f32,
    stored_previous_depth: f32,
    history_valid: bool,
    camera_teleported: bool,
) -> bool {
    if !history_valid
        || camera_teleported
        || !current_depth.is_finite()
        || !expected_previous_depth.is_finite()
        || !stored_previous_depth.is_finite()
        || current_depth <= 0.0
        || expected_previous_depth <= 0.0
        || stored_previous_depth <= 0.0
    {
        return true;
    }
    let relative_error =
        (stored_previous_depth - expected_previous_depth).abs() / expected_previous_depth.max(1e-3);
    relative_error > HISTORY_DEPTH_RELATIVE_LIMIT
}

#[cfg(not(target_arch = "wasm32"))]
mod gpu {
    use super::*;

    /// Parameters shared with the shaft-map compute entry points.
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct ShaftParams {
        eye: [f32; 4],
        light_dir: [f32; 4],
        right: [f32; 4],
        up: [f32; 4],
        map: [f32; 4], // coverage, max distance, material count, BVH node count
    }

    /// Params for the shared low-resolution fog and directional-shaft integration.
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct FogParams {
        inv_view_projection: [[f32; 4]; 4],
        eye: [f32; 4],
        sun_dir: [f32; 4],
        moon_dir: [f32; 4],
        sun_colour: [f32; 4],
        ambient_colour: [f32; 4],
        right: [f32; 4],
        up: [f32; 4],
        sun_map_center: [f32; 4],
        moon_right: [f32; 4],
        moon_up: [f32; 4],
        moon_map_center: [f32; 4],
        map_data: [f32; 4], // coverage, max shaft distance, shared volume start distance, unused
        fog: [f32; 4], // fog density, shared volume top, shaft occlusion contrast, max view distance
        shaft: [f32; 4], // ray energy, brightness, dynamic occluders present, max ray length
        extents: [u32; 4], // render width/height, fog width/height
        quality: [u32; 4], // frame, steps, moon enabled, scale
        celestial: [u32; 4], // sun visible, moon visible, fog enabled, shafts enabled
    }

    /// Params for motion-vector reprojection, depth rejection and colour clamping.
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct TemporalParams {
        previous_vp_times_current_inverse: [[f32; 4]; 4],
        extents: [u32; 4],     // render width/height, fog width/height
        flags: [u32; 4],       // fog history valid, scale, frame, has_object_motion
        shaft_flags: [u32; 4], // shaft history valid, fog active, shafts active, reserved
    }

    #[derive(Clone, Copy)]
    struct LightMapTransform {
        center: Vec3,
        direction: Vec3,
        right: Vec3,
        up: Vec3,
    }

    fn light_map_transform(center: Vec3, direction: Vec3) -> LightMapTransform {
        let direction = if direction.length_squared() > 0.5 {
            direction.normalize()
        } else {
            Vec3::Y
        };
        let axis = if direction.y.abs() > 0.95 {
            Vec3::X
        } else {
            Vec3::Y
        };
        let right = direction.cross(axis).normalize_or_zero();
        let up = right.cross(direction).normalize_or_zero();
        LightMapTransform {
            center,
            direction,
            right,
            up,
        }
    }

    fn cached_map_transform_changed(
        previous: Option<LightMapTransform>,
        current: LightMapTransform,
    ) -> bool {
        previous.is_none_or(|old| {
            shaft_map_transform_changed(
                old.center.to_array(),
                old.direction.to_array(),
                current.center.to_array(),
                current.direction.to_array(),
            )
        })
    }

    struct Targets {
        sun: crate::mem_stats::TrackedGpuTexture,
        sun_view: wgpu::TextureView,
        moon: crate::mem_stats::TrackedGpuTexture,
        moon_view: wgpu::TextureView,
        dynamic_sun_depth: crate::mem_stats::TrackedGpuTexture,
        dynamic_sun_depth_view: wgpu::TextureView,
        dynamic_moon_depth: crate::mem_stats::TrackedGpuTexture,
        dynamic_moon_depth_view: wgpu::TextureView,
        raw: crate::mem_stats::TrackedGpuTexture,
        raw_view: wgpu::TextureView,
        raw_shafts: crate::mem_stats::TrackedGpuTexture,
        raw_shafts_view: wgpu::TextureView,
        history: [crate::mem_stats::TrackedGpuTexture; 2],
        history_shafts: [crate::mem_stats::TrackedGpuTexture; 2],
        history_shafts_views: [wgpu::TextureView; 2],
        history_views: [wgpu::TextureView; 2],
        history_depth: [crate::mem_stats::TrackedGpuTexture; 2],
        history_depth_views: [wgpu::TextureView; 2],
    }

    fn tracked_texture(
        device: &wgpu::Device,
        label: &str,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> crate::mem_stats::TrackedGpuTexture {
        crate::mem_stats::TrackedGpuTexture::estimated(
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: width.max(1),
                    height: height.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            }),
            crate::mem_stats::Category::RenderTarget,
        )
    }

    fn tracked_depth_texture(
        device: &wgpu::Device,
        label: &str,
    ) -> crate::mem_stats::TrackedGpuTexture {
        crate::mem_stats::TrackedGpuTexture::estimated(
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: SHAFT_MAP_SIZE,
                    height: SHAFT_MAP_SIZE,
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
        )
    }

    fn make_targets(
        device: &wgpu::Device,
        render: (u32, u32),
        scale: u32,
    ) -> (Targets, (u32, u32)) {
        let fog = (
            render.0.div_ceil(scale).max(1),
            render.1.div_ceil(scale).max(1),
        );
        let sun = tracked_texture(
            device,
            "raywatcher canopy sun transmittance 512",
            SHAFT_MAP_SIZE,
            SHAFT_MAP_SIZE,
            wgpu::TextureFormat::Rgba16Float,
        );
        let moon = tracked_texture(
            device,
            "raywatcher canopy moon transmittance 512",
            SHAFT_MAP_SIZE,
            SHAFT_MAP_SIZE,
            wgpu::TextureFormat::Rgba16Float,
        );
        let dynamic_sun_depth =
            tracked_depth_texture(device, "raywatcher canopy dynamic sun occluders");
        let dynamic_moon_depth =
            tracked_depth_texture(device, "raywatcher canopy dynamic moon occluders");
        let raw = tracked_texture(
            device,
            "raywatcher canopy fog raw quarter",
            fog.0,
            fog.1,
            wgpu::TextureFormat::Rgba16Float,
        );
        let history = [
            tracked_texture(
                device,
                "raywatcher canopy fog history A",
                fog.0,
                fog.1,
                wgpu::TextureFormat::Rgba16Float,
            ),
            tracked_texture(
                device,
                "raywatcher canopy fog history B",
                fog.0,
                fog.1,
                wgpu::TextureFormat::Rgba16Float,
            ),
        ];
        let raw_shafts = tracked_texture(
            device,
            "raywatcher canopy directional shafts raw",
            fog.0,
            fog.1,
            wgpu::TextureFormat::Rgba16Float,
        );
        let history_shafts = [
            tracked_texture(
                device,
                "raywatcher canopy directional shafts history A",
                fog.0,
                fog.1,
                wgpu::TextureFormat::Rgba16Float,
            ),
            tracked_texture(
                device,
                "raywatcher canopy directional shafts history B",
                fog.0,
                fog.1,
                wgpu::TextureFormat::Rgba16Float,
            ),
        ];
        let history_depth = [
            tracked_texture(
                device,
                "raywatcher canopy fog depth history A",
                fog.0,
                fog.1,
                wgpu::TextureFormat::R32Float,
            ),
            tracked_texture(
                device,
                "raywatcher canopy fog depth history B",
                fog.0,
                fog.1,
                wgpu::TextureFormat::R32Float,
            ),
        ];
        let targets = Targets {
            sun_view: sun.create_view(&Default::default()),
            moon_view: moon.create_view(&Default::default()),
            dynamic_sun_depth_view: dynamic_sun_depth.create_view(&Default::default()),
            dynamic_moon_depth_view: dynamic_moon_depth.create_view(&Default::default()),
            raw_view: raw.create_view(&Default::default()),
            raw_shafts_view: raw_shafts.create_view(&Default::default()),
            history_shafts_views: [
                history_shafts[0].create_view(&Default::default()),
                history_shafts[1].create_view(&Default::default()),
            ],
            history_views: [
                history[0].create_view(&Default::default()),
                history[1].create_view(&Default::default()),
            ],
            history_depth_views: [
                history_depth[0].create_view(&Default::default()),
                history_depth[1].create_view(&Default::default()),
            ],
            sun,
            moon,
            dynamic_sun_depth,
            dynamic_moon_depth,
            raw,
            raw_shafts,
            history,
            history_shafts,
            history_depth,
        };
        (targets, fog)
    }

    fn uniform_buffer<T: bytemuck::Pod>(device: &wgpu::Device, label: &str) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: std::mem::size_of::<T>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    fn storage_buffer_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    fn texture_entry(
        binding: u32,
        visibility: wgpu::ShaderStages,
        sample_type: wgpu::TextureSampleType,
    ) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }
    }

    fn storage_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        }
    }

    pub(crate) struct CanopyFogGpu {
        shaft_sun_layout: wgpu::BindGroupLayout,
        shaft_moon_layout: wgpu::BindGroupLayout,
        fog_layout: wgpu::BindGroupLayout,
        temporal_layout: wgpu::BindGroupLayout,
        dynamic_layout: wgpu::BindGroupLayout,
        shaft_sun_pipeline: wgpu::ComputePipeline,
        shaft_moon_pipeline: wgpu::ComputePipeline,
        dynamic_pipeline: wgpu::RenderPipeline,
        dynamic_vertex_buffer: wgpu::Buffer,
        dynamic_vertex_capacity: u64,
        fog_pipeline: wgpu::ComputePipeline,
        temporal_pipeline: wgpu::ComputePipeline,
        composite_layout: wgpu::BindGroupLayout,
        composite_module: wgpu::ShaderModule,
        composite_pipelines: Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
        shaft_sun_params: wgpu::Buffer,
        shaft_moon_params: wgpu::Buffer,
        fog_params: wgpu::Buffer,
        temporal_params: wgpu::Buffer,
        targets: Targets,
        render_extent: (u32, u32),
        fog_extent: (u32, u32),
        scale: u32,
        history_index: usize,
        previous_view_projection: Option<Mat4>,
        previous_eye: Option<Vec3>,
        last_sun_refresh: Option<u32>,
        last_moon_refresh: Option<u32>,
        sun_map_transform: Option<LightMapTransform>,
        moon_map_transform: Option<LightMapTransform>,
        previous_celestial_sources: Option<(bool, bool)>,
        previous_fog_contributing: bool,
        previous_shafts_contributing: bool,
        pipeline_compile_ms: f64,
        active: bool,
    }

    impl CanopyFogGpu {
        /// Pipelines are created only when either volumetric layer is first enabled.
        /// This is intentionally not part of Raywatcher's boot bundle.
        pub(crate) fn new(device: &wgpu::Device, render_extent: (u32, u32), scale: u32) -> Self {
            let compile_started = Instant::now();
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("raywatcher canopy transmittance shafts"),
                source: wgpu::ShaderSource::Wgsl(CANOPY_SHADER.into()),
            });
            // Shaft-map dispatches get layouts that contain only their storage
            // output and BVH inputs. They must not also bind the same map as a
            // sampled texture: wgpu forbids RESOURCE + STORAGE usage for one
            // texture subresource inside a single dispatch.
            let shaft_sun_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("raywatcher canopy sun shaft-only bindings"),
                    entries: &[
                        uniform_entry(0),
                        storage_buffer_entry(3),
                        storage_buffer_entry(4),
                        storage_buffer_entry(5),
                        storage_buffer_entry(6),
                        storage_entry(15, wgpu::TextureFormat::Rgba16Float),
                    ],
                });
            let shaft_moon_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("raywatcher canopy moon shaft-only bindings"),
                    entries: &[
                        uniform_entry(0),
                        storage_buffer_entry(3),
                        storage_buffer_entry(4),
                        storage_buffer_entry(5),
                        storage_buffer_entry(6),
                        storage_entry(16, wgpu::TextureFormat::Rgba16Float),
                    ],
                });
            let fog_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("raywatcher canopy volumetric-media bindings"),
                entries: &[
                    uniform_entry(1),
                    texture_entry(
                        7,
                        wgpu::ShaderStages::COMPUTE,
                        wgpu::TextureSampleType::Depth,
                    ),
                    texture_entry(
                        8,
                        wgpu::ShaderStages::COMPUTE,
                        wgpu::TextureSampleType::Float { filterable: false },
                    ),
                    texture_entry(
                        9,
                        wgpu::ShaderStages::COMPUTE,
                        wgpu::TextureSampleType::Float { filterable: false },
                    ),
                    texture_entry(
                        20,
                        wgpu::ShaderStages::COMPUTE,
                        wgpu::TextureSampleType::Depth,
                    ),
                    texture_entry(
                        21,
                        wgpu::ShaderStages::COMPUTE,
                        wgpu::TextureSampleType::Depth,
                    ),
                    storage_entry(17, wgpu::TextureFormat::Rgba16Float),
                    storage_entry(22, wgpu::TextureFormat::Rgba16Float),
                ],
            });
            let dynamic_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("raywatcher canopy dynamic occluder vertex bindings"),
                    entries: &[wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    }],
                });
            let temporal_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("raywatcher canopy temporal-only bindings"),
                    entries: &[
                        uniform_entry(2),
                        texture_entry(
                            7,
                            wgpu::ShaderStages::COMPUTE,
                            wgpu::TextureSampleType::Depth,
                        ),
                        texture_entry(
                            10,
                            wgpu::ShaderStages::COMPUTE,
                            wgpu::TextureSampleType::Float { filterable: false },
                        ),
                        texture_entry(
                            11,
                            wgpu::ShaderStages::COMPUTE,
                            wgpu::TextureSampleType::Float { filterable: false },
                        ),
                        texture_entry(
                            12,
                            wgpu::ShaderStages::COMPUTE,
                            wgpu::TextureSampleType::Float { filterable: false },
                        ),
                        texture_entry(
                            13,
                            wgpu::ShaderStages::COMPUTE,
                            wgpu::TextureSampleType::Float { filterable: false },
                        ),
                        texture_entry(
                            14,
                            wgpu::ShaderStages::COMPUTE,
                            wgpu::TextureSampleType::Float { filterable: false },
                        ),
                        storage_entry(18, wgpu::TextureFormat::Rgba16Float),
                        storage_entry(19, wgpu::TextureFormat::R32Float),
                        texture_entry(
                            25,
                            wgpu::ShaderStages::COMPUTE,
                            wgpu::TextureSampleType::Float { filterable: false },
                        ),
                        texture_entry(
                            26,
                            wgpu::ShaderStages::COMPUTE,
                            wgpu::TextureSampleType::Float { filterable: false },
                        ),
                        storage_entry(27, wgpu::TextureFormat::Rgba16Float),
                    ],
                });

            let shaft_sun_pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("raywatcher canopy sun shaft pipeline layout"),
                    bind_group_layouts: &[&shaft_sun_layout],
                    push_constant_ranges: &[],
                });
            let shaft_moon_pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("raywatcher canopy moon shaft pipeline layout"),
                    bind_group_layouts: &[&shaft_moon_layout],
                    push_constant_ranges: &[],
                });
            let fog_pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("raywatcher canopy fog pipeline layout"),
                    bind_group_layouts: &[&fog_layout],
                    push_constant_ranges: &[],
                });
            let temporal_pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("raywatcher canopy temporal pipeline layout"),
                    bind_group_layouts: &[&temporal_layout],
                    push_constant_ranges: &[],
                });

            let shaft_sun_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("raywatcher canopy sun shaft map"),
                    layout: Some(&shaft_sun_pipeline_layout),
                    module: &shader,
                    entry_point: "shaft_map_sun",
                });
            let shaft_moon_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("raywatcher canopy moon shaft map"),
                    layout: Some(&shaft_moon_pipeline_layout),
                    module: &shader,
                    entry_point: "shaft_map_moon",
                });
            let dynamic_pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("raywatcher canopy dynamic occluder pipeline layout"),
                    bind_group_layouts: &[&dynamic_layout],
                    push_constant_ranges: &[],
                });
            let dynamic_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("raywatcher canopy dynamic occluder depth pass"),
                layout: Some(&dynamic_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: "dynamic_occluder_vs",
                    buffers: &[wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<[f32; 3]>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![0 => Float32x3],
                    }],
                },
                fragment: None,
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::LessEqual,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
            });
            let dynamic_vertex_capacity = std::mem::size_of::<[f32; 3]>() as u64;
            let dynamic_vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("raywatcher canopy dynamic occluder vertices"),
                size: dynamic_vertex_capacity,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let fog_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("raywatcher canopy independent volumetric media march"),
                layout: Some(&fog_pipeline_layout),
                module: &shader,
                entry_point: "fog_march",
            });
            let temporal_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("raywatcher canopy temporal reprojection"),
                    layout: Some(&temporal_pipeline_layout),
                    module: &shader,
                    entry_point: "temporal_fog",
                });

            let composite_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("raywatcher canopy bilateral composite"),
                    entries: &[
                        texture_entry(
                            0,
                            wgpu::ShaderStages::FRAGMENT,
                            wgpu::TextureSampleType::Float { filterable: false },
                        ),
                        texture_entry(
                            1,
                            wgpu::ShaderStages::FRAGMENT,
                            wgpu::TextureSampleType::Float { filterable: false },
                        ),
                        texture_entry(
                            2,
                            wgpu::ShaderStages::FRAGMENT,
                            wgpu::TextureSampleType::Depth,
                        ),
                        texture_entry(
                            3,
                            wgpu::ShaderStages::FRAGMENT,
                            wgpu::TextureSampleType::Float { filterable: false },
                        ),
                    ],
                });
            let composite_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("raywatcher canopy bilateral composite shader"),
                source: wgpu::ShaderSource::Wgsl(CANOPY_COMPOSITE_SHADER.into()),
            });
            let pipeline_compile_ms = compile_started.elapsed().as_secs_f64() * 1000.0;

            let allocation_scale = if matches!(scale, 1 | 2 | 4 | 8) {
                scale
            } else {
                4
            };
            let (targets, fog_extent) = make_targets(device, render_extent, allocation_scale);
            let shaft_sun_params = uniform_buffer::<ShaftParams>(device, "canopy sun shaft params");
            let shaft_moon_params =
                uniform_buffer::<ShaftParams>(device, "canopy moon shaft params");
            let fog_params = uniform_buffer::<FogParams>(device, "canopy fog params");
            let temporal_params =
                uniform_buffer::<TemporalParams>(device, "canopy temporal params");
            eprintln!(
                "[Raywatcher][Canopy] pipeline_compile_ms={pipeline_compile_ms:.3} (lazy first-enable pipeline creation)"
            );
            Self {
                shaft_sun_layout,
                shaft_moon_layout,
                fog_layout,
                temporal_layout,
                dynamic_layout,
                shaft_sun_pipeline,
                shaft_moon_pipeline,
                dynamic_pipeline,
                dynamic_vertex_buffer,
                dynamic_vertex_capacity,
                fog_pipeline,
                temporal_pipeline,
                composite_layout,
                composite_module,
                composite_pipelines: Vec::new(),
                shaft_sun_params,
                shaft_moon_params,
                fog_params,
                temporal_params,
                targets,
                render_extent,
                fog_extent,
                scale: if matches!(scale, 1 | 2 | 4 | 8) {
                    scale
                } else {
                    4
                },
                history_index: 0,
                previous_view_projection: None,
                previous_eye: None,
                last_sun_refresh: None,
                last_moon_refresh: None,
                sun_map_transform: None,
                moon_map_transform: None,
                previous_celestial_sources: None,
                previous_fog_contributing: false,
                previous_shafts_contributing: false,
                pipeline_compile_ms,
                active: false,
            }
        }
        fn resize(&mut self, device: &wgpu::Device, render_extent: (u32, u32), scale: u32) {
            let scale = match scale {
                1 | 2 | 4 | 8 => scale,
                _ => 4,
            };
            if self.render_extent == render_extent && self.scale == scale {
                return;
            }
            let (targets, fog_extent) = make_targets(device, render_extent, scale);
            self.targets = targets;
            self.render_extent = render_extent;
            self.fog_extent = fog_extent;
            self.scale = scale;
            self.history_index = 0;
            self.previous_view_projection = None;
            self.previous_eye = None;
            self.last_sun_refresh = None;
            self.last_moon_refresh = None;
            self.sun_map_transform = None;
            self.moon_map_transform = None;
            self.previous_celestial_sources = None;
            self.previous_fog_contributing = false;
            self.previous_shafts_contributing = false;
            self.active = false;
        }

        pub(crate) fn invalidate_history(&mut self) {
            // This is also called when the feature is switched OFF. Clear the
            // active flag so the retained CanopyFogGpu cannot composite its
            // previous frame over the scene after the checkbox is disabled.
            self.active = false;
            self.previous_view_projection = None;
            self.previous_eye = None;
            self.history_index = 0;
            self.last_sun_refresh = None;
            self.last_moon_refresh = None;
            self.sun_map_transform = None;
            self.moon_map_transform = None;
            self.previous_celestial_sources = None;
            self.previous_fog_contributing = false;
            self.previous_shafts_contributing = false;
        }

        fn shaft_bind_group(
            &self,
            device: &wgpu::Device,
            scene: &super::super::gpu::SceneBuffers,
            layout: &wgpu::BindGroupLayout,
            shaft_params: &wgpu::Buffer,
            output_binding: u32,
            output_view: &wgpu::TextureView,
            label: &str,
        ) -> wgpu::BindGroup {
            let output_entry = wgpu::BindGroupEntry {
                binding: output_binding,
                resource: wgpu::BindingResource::TextureView(output_view),
            };
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: shaft_params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: scene.triangles.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: scene.nodes.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: scene.order.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: scene.materials.as_entire_binding(),
                    },
                    output_entry,
                ],
            })
        }

        fn fog_bind_group(
            &self,
            device: &wgpu::Device,
            depth: &wgpu::TextureView,
        ) -> wgpu::BindGroup {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raywatcher canopy fog-march bindings"),
                layout: &self.fog_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.fog_params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(&self.targets.sun_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: wgpu::BindingResource::TextureView(&self.targets.moon_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 20,
                        resource: wgpu::BindingResource::TextureView(
                            &self.targets.dynamic_sun_depth_view,
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 21,
                        resource: wgpu::BindingResource::TextureView(
                            &self.targets.dynamic_moon_depth_view,
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 17,
                        resource: wgpu::BindingResource::TextureView(&self.targets.raw_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 22,
                        resource: wgpu::BindingResource::TextureView(&self.targets.raw_shafts_view),
                    },
                ],
            })
        }

        fn dynamic_occluder_bind_group(
            &self,
            device: &wgpu::Device,
            params: &wgpu::Buffer,
        ) -> wgpu::BindGroup {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raywatcher canopy dynamic occluder params"),
                layout: &self.dynamic_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                }],
            })
        }

        fn draw_dynamic_occluder_map(
            &self,
            device: &wgpu::Device,
            encoder: &mut wgpu::CommandEncoder,
            params: &wgpu::Buffer,
            depth_view: &wgpu::TextureView,
            vertex_count: u32,
            label: &'static str,
        ) {
            let bind_group = self.dynamic_occluder_bind_group(device, params);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if vertex_count > 0 {
                pass.set_pipeline(&self.dynamic_pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.set_vertex_buffer(0, self.dynamic_vertex_buffer.slice(..));
                pass.draw(0..vertex_count, 0..1);
            }
        }

        fn temporal_bind_group(
            &self,
            device: &wgpu::Device,
            depth: &wgpu::TextureView,
            motion: &wgpu::TextureView,
            motion_coverage: &wgpu::TextureView,
            history_read: usize,
            history_write: usize,
        ) -> wgpu::BindGroup {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raywatcher canopy fog-and-shaft temporal bindings"),
                layout: &self.temporal_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.temporal_params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: wgpu::BindingResource::TextureView(motion),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: wgpu::BindingResource::TextureView(motion_coverage),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: wgpu::BindingResource::TextureView(&self.targets.raw_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 13,
                        resource: wgpu::BindingResource::TextureView(
                            &self.targets.history_views[history_read],
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: wgpu::BindingResource::TextureView(
                            &self.targets.history_depth_views[history_read],
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 18,
                        resource: wgpu::BindingResource::TextureView(
                            &self.targets.history_views[history_write],
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 19,
                        resource: wgpu::BindingResource::TextureView(
                            &self.targets.history_depth_views[history_write],
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 25,
                        resource: wgpu::BindingResource::TextureView(&self.targets.raw_shafts_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 26,
                        resource: wgpu::BindingResource::TextureView(
                            &self.targets.history_shafts_views[history_read],
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 27,
                        resource: wgpu::BindingResource::TextureView(
                            &self.targets.history_shafts_views[history_write],
                        ),
                    },
                ],
            })
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn record(
            &mut self,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            encoder: &mut wgpu::CommandEncoder,
            scene: &super::super::gpu::SceneBuffers,
            frame: &super::super::frame::FrameParams,
            settings: &super::super::plan::Settings,
            has_object_motion: bool,
            dynamic_vertices: &[[f32; 3]],
            depth: &wgpu::TextureView,
            motion: &wgpu::TextureView,
            motion_coverage: &wgpu::TextureView,
            unjittered_view_projection: Mat4,
            timestamp_queries: Option<&wgpu::QuerySet>,
        ) {
            self.resize(device, frame.extent, settings.canopy_resolution_scale);
            self.active = false;
            if scene.counts.nodes == 0 || scene.counts.triangles == 0 {
                self.invalidate_history();
                eprintln!(
                    "[Raywatcher][Canopy] skipped: compute BVH is unavailable for this scene"
                );
                return;
            }
            let eye = frame.eye;
            let sun_dir = frame.celestial_shafts.sun_direction.normalize_or_zero();
            let moon_dir = frame.celestial_shafts.moon_direction.normalize_or_zero();
            let dynamic_vertex_count = (dynamic_vertices.len() / 3 * 3) as u32;
            let dynamic_occluders_present = dynamic_vertex_count > 0;
            let fog_contributes_cpu = settings.canopy_fog_enabled
                && world_unit_coefficient(settings.canopy_fog_density) > 1e-6;
            let sun_candidate = light_map_transform(eye, sun_dir);
            let moon_candidate = light_map_transform(eye, moon_dir);
            let moved_far = self
                .previous_eye
                .is_some_and(|old| old.distance(eye) > 192.0);
            let force_map_refresh = self.previous_eye.is_none() || moved_far;
            let shafts_contribute = settings.canopy_shafts_enabled
                && world_unit_coefficient(settings.canopy_shaft_density) > 1e-6
                && settings.canopy_shaft_brightness > 0.0;
            let sun_active = shafts_contribute
                && sun_term_enabled(frame.celestial_shafts.sun_visible)
                && sun_dir.y > super::super::frame::SUN_SHAFT_MIN_DIRECTION_Y;
            let moon_active = shafts_contribute
                && moon_term_enabled(
                    frame.celestial_shafts.moon_visible,
                    settings.canopy_moon_shafts,
                )
                && moon_dir.y > super::super::frame::CELESTIAL_SHAFT_MIN_DIRECTION_Y;
            let celestial_sources = (sun_active, moon_active);
            if !settings.canopy_fog_enabled && !sun_active && !moon_active {
                // Nothing contributes this frame (for example, shafts enabled
                // at night with Moon shafts off). Avoid the entire volume march.
                self.invalidate_history();
                return;
            }
            let celestial_changed =
                celestial_sources_changed(self.previous_celestial_sources, celestial_sources);

            let quality = settings.canopy_sun_quality;
            // Static BVH maps are scene-stable (scene replacement invalidates
            // this cache). Keep the previous map/transform until either the
            // camera anchor or celestial direction has materially changed,
            // while retaining each quality tier's maximum refresh cadence.
            let sun_refresh = cached_map_transform_changed(self.sun_map_transform, sun_candidate)
                && should_refresh_map(
                    frame.frame,
                    self.last_sun_refresh,
                    force_map_refresh,
                    quality.sun_refresh_frames(),
                );
            let moon_refresh =
                cached_map_transform_changed(self.moon_map_transform, moon_candidate)
                    && should_refresh_map(
                        frame.frame,
                        self.last_moon_refresh,
                        force_map_refresh,
                        2,
                    );

            let make_shaft_params = |transform: LightMapTransform| ShaftParams {
                eye: transform.center.extend(1.0).to_array(),
                light_dir: transform.direction.extend(0.0).to_array(),
                right: transform.right.extend(0.0).to_array(),
                up: transform.up.extend(0.0).to_array(),
                map: [
                    SHAFT_MAP_COVERAGE,
                    SHAFT_MAX_DISTANCE,
                    scene.counts.materials as f32,
                    scene.counts.nodes as f32,
                ],
            };
            if sun_active {
                if sun_refresh {
                    self.sun_map_transform = Some(sun_candidate);
                    queue.write_buffer(
                        &self.shaft_sun_params,
                        0,
                        bytemuck::bytes_of(&make_shaft_params(sun_candidate)),
                    );
                }
            } else {
                self.last_sun_refresh = None;
            }
            if moon_active {
                if moon_refresh {
                    self.moon_map_transform = Some(moon_candidate);
                    queue.write_buffer(
                        &self.shaft_moon_params,
                        0,
                        bytemuck::bytes_of(&make_shaft_params(moon_candidate)),
                    );
                }
            } else {
                self.last_moon_refresh = None;
            }

            // Keep each cached texture paired with the exact projection that generated it.
            let sun_map = self.sun_map_transform.unwrap_or(sun_candidate);
            let moon_map = self.moon_map_transform.unwrap_or(moon_candidate);
            let scale = self.scale;
            let (fw, fh) = self.fog_extent;
            let fog_params = FogParams {
                inv_view_projection: frame.inv_view_projection.to_cols_array_2d(),
                eye: eye.extend(1.0).to_array(),
                sun_dir: sun_map.direction.extend(0.0).to_array(),
                moon_dir: moon_map.direction.extend(0.0).to_array(),
                // FrameParams::sun tracks the active directional light, which
                // becomes the Moon at night. Never let moon radiance leak into
                // the independent solar term, even if a future shader edit
                // accidentally weakens the source flag.
                sun_colour: (if sun_active {
                    frame.sun.colour * frame.sun.intensity
                } else {
                    Vec3::ZERO
                })
                .extend(0.0)
                .to_array(),
                // A non-directional environment term keeps ordinary volumetric
                // fog visible across the full camera view. Sun/Moon sources below
                // add directional shafts on top; they do not create the base fog.
                ambient_colour: frame.fog_ambient.extend(0.0).to_array(),
                right: sun_map.right.extend(0.0).to_array(),
                up: sun_map.up.extend(0.0).to_array(),
                sun_map_center: sun_map.center.extend(1.0).to_array(),
                moon_right: moon_map.right.extend(0.0).to_array(),
                moon_up: moon_map.up.extend(0.0).to_array(),
                moon_map_center: moon_map.center.extend(1.0).to_array(),
                map_data: [
                    SHAFT_MAP_COVERAGE,
                    SHAFT_MAX_DISTANCE,
                    effective_fog_start_distance(
                        settings.canopy_fog_start_distance,
                        effective_fog_distance(settings.canopy_fog_distance, frame.far),
                    ),
                    0.0,
                ],
                fog: [
                    world_unit_coefficient(settings.canopy_fog_density),
                    settings.canopy_fog_top_height,
                    settings.canopy_shaft_strength,
                    effective_fog_distance(settings.canopy_fog_distance, frame.far),
                ],
                shaft: [
                    world_unit_coefficient(settings.canopy_shaft_density),
                    settings.canopy_shaft_brightness,
                    if dynamic_occluders_present { 1.0 } else { 0.0 },
                    MAX_GOD_RAY_LENGTH,
                ],
                extents: [frame.extent.0, frame.extent.1, fw, fh],
                quality: [
                    frame.frame,
                    quality.volume_steps(),
                    u32::from(settings.canopy_moon_shafts),
                    scale,
                ],
                celestial: [
                    u32::from(sun_active),
                    u32::from(moon_active),
                    u32::from(settings.canopy_fog_enabled),
                    u32::from(settings.canopy_shafts_enabled),
                ],
            };
            queue.write_buffer(&self.fog_params, 0, bytemuck::bytes_of(&fog_params));

            let history_read = self.history_index;
            let history_write = 1 - history_read;
            let camera_reset = frame.history_valid == 0 || moved_far;
            // Ambient fog is independent of celestial source changes. Only the
            // directional shaft history is rejected when the Sun/Moon source switches.
            let shafts_contributing_cpu = sun_active || moon_active;
            let fog_history_valid = self.previous_view_projection.is_some()
                && !camera_reset
                && self.previous_fog_contributing
                && fog_contributes_cpu;
            let shaft_history_valid = self.previous_view_projection.is_some()
                && !camera_reset
                && !celestial_changed
                && self.previous_shafts_contributing
                && shafts_contributing_cpu;
            let previous_vp = self
                .previous_view_projection
                .unwrap_or(unjittered_view_projection);
            let previous_vp_times_current_inverse = previous_vp * frame.inv_view_projection;
            let temporal_params = TemporalParams {
                previous_vp_times_current_inverse: previous_vp_times_current_inverse
                    .to_cols_array_2d(),
                extents: [frame.extent.0, frame.extent.1, fw, fh],
                flags: [
                    u32::from(fog_history_valid),
                    scale,
                    frame.frame,
                    u32::from(has_object_motion),
                ],
                shaft_flags: [
                    u32::from(shaft_history_valid),
                    u32::from(fog_contributes_cpu),
                    u32::from(shafts_contributing_cpu),
                    0,
                ],
            };
            queue.write_buffer(
                &self.temporal_params,
                0,
                bytemuck::bytes_of(&temporal_params),
            );

            let required_vertex_bytes =
                (dynamic_vertex_count as u64) * std::mem::size_of::<[f32; 3]>() as u64;
            if required_vertex_bytes > self.dynamic_vertex_capacity {
                self.dynamic_vertex_capacity = required_vertex_bytes.next_power_of_two();
                self.dynamic_vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("raywatcher canopy dynamic occluder vertices"),
                    size: self.dynamic_vertex_capacity,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
            }
            if dynamic_vertex_count > 0 {
                queue.write_buffer(
                    &self.dynamic_vertex_buffer,
                    0,
                    bytemuck::cast_slice(&dynamic_vertices[..dynamic_vertex_count as usize]),
                );
            }
            let bind_fog = self.fog_bind_group(device, depth);
            let bind_temporal = self.temporal_bind_group(
                device,
                depth,
                motion,
                motion_coverage,
                history_read,
                history_write,
            );

            let mut shaft_cpu_ms = 0.0;
            if let Some(queries) = timestamp_queries {
                encoder.write_timestamp(queries, crate::gpu::GPU_QUERY_CANOPY_SHAFT_START);
            }
            if !sun_active {
                self.last_sun_refresh = None;
            }
            if !moon_active {
                self.last_moon_refresh = None;
            }
            if sun_active && sun_refresh {
                let bind_sun_shaft = self.shaft_bind_group(
                    device,
                    scene,
                    &self.shaft_sun_layout,
                    &self.shaft_sun_params,
                    15,
                    &self.targets.sun_view,
                    "raywatcher canopy sun shaft-only bind group",
                );
                let started = Instant::now();
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("raywatcher canopy sun shaft map 512x512"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.shaft_sun_pipeline);
                pass.set_bind_group(0, &bind_sun_shaft, &[]);
                pass.dispatch_workgroups(SHAFT_MAP_SIZE.div_ceil(8), SHAFT_MAP_SIZE.div_ceil(8), 1);
                drop(pass);
                shaft_cpu_ms += started.elapsed().as_secs_f64() * 1000.0;
                self.last_sun_refresh = Some(frame.frame);
            }
            if moon_active && moon_refresh {
                let bind_moon_shaft = self.shaft_bind_group(
                    device,
                    scene,
                    &self.shaft_moon_layout,
                    &self.shaft_moon_params,
                    16,
                    &self.targets.moon_view,
                    "raywatcher canopy moon shaft-only bind group",
                );
                let started = Instant::now();
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("raywatcher canopy moon shaft map 512x512"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.shaft_moon_pipeline);
                pass.set_bind_group(0, &bind_moon_shaft, &[]);
                pass.dispatch_workgroups(SHAFT_MAP_SIZE.div_ceil(8), SHAFT_MAP_SIZE.div_ceil(8), 1);
                drop(pass);
                shaft_cpu_ms += started.elapsed().as_secs_f64() * 1000.0;
                self.last_moon_refresh = Some(frame.frame);
            }
            let dynamic_started = Instant::now();
            if sun_active {
                self.draw_dynamic_occluder_map(
                    device,
                    encoder,
                    &self.shaft_sun_params,
                    &self.targets.dynamic_sun_depth_view,
                    dynamic_vertex_count,
                    "raywatcher canopy dynamic sun occluder depth map",
                );
            }
            if moon_active {
                self.draw_dynamic_occluder_map(
                    device,
                    encoder,
                    &self.shaft_moon_params,
                    &self.targets.dynamic_moon_depth_view,
                    dynamic_vertex_count,
                    "raywatcher canopy dynamic moon occluder depth map",
                );
            }
            shaft_cpu_ms += dynamic_started.elapsed().as_secs_f64() * 1000.0;
            if let Some(queries) = timestamp_queries {
                encoder.write_timestamp(queries, crate::gpu::GPU_QUERY_CANOPY_SHAFT_END);
                encoder.write_timestamp(queries, crate::gpu::GPU_QUERY_CANOPY_FOG_START);
            }

            let fog_started = Instant::now();
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("raywatcher canopy volumetric fog quarter-resolution"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.fog_pipeline);
                pass.set_bind_group(0, &bind_fog, &[]);
                pass.dispatch_workgroups(fw.div_ceil(8), fh.div_ceil(8), 1);
            }
            if let Some(queries) = timestamp_queries {
                encoder.write_timestamp(queries, crate::gpu::GPU_QUERY_CANOPY_FOG_END);
            }
            let fog_cpu_ms = fog_started.elapsed().as_secs_f64() * 1000.0;
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("raywatcher canopy motion-reprojected temporal accumulation"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.temporal_pipeline);
                pass.set_bind_group(0, &bind_temporal, &[]);
                pass.dispatch_workgroups(fw.div_ceil(8), fh.div_ceil(8), 1);
            }

            self.history_index = history_write;
            self.previous_view_projection = Some(unjittered_view_projection);
            self.previous_eye = Some(eye);
            self.previous_celestial_sources = Some(celestial_sources);
            self.previous_fog_contributing = fog_contributes_cpu;
            self.previous_shafts_contributing = shafts_contributing_cpu;
            self.active = true;
            if frame.frame % 60 == 0 {
                eprintln!(
                    "[Raywatcher][Canopy] frame={} volume_encode_cpu_ms={:.3} shaft_map_encode_cpu_ms={:.3} pipeline_compile_ms={:.3} (GPU pass durations are in TimingFrame telemetry when timestamp queries are available)",
                    frame.frame, fog_cpu_ms, shaft_cpu_ms, self.pipeline_compile_ms
                );
            }
        }

        pub(crate) fn composite(
            &mut self,
            device: &wgpu::Device,
            encoder: &mut wgpu::CommandEncoder,
            destination: &wgpu::Texture,
            depth: &wgpu::TextureView,
        ) {
            if !self.active {
                return;
            }
            let format = destination.format();
            if !self
                .composite_pipelines
                .iter()
                .any(|(known, _)| *known == format)
            {
                let pipeline_started = Instant::now();
                let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("raywatcher canopy composite layout"),
                    bind_group_layouts: &[&self.composite_layout],
                    push_constant_ranges: &[],
                });
                let blend = wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                        operation: wgpu::BlendOperation::Add,
                    },
                };
                // Fog and shafts are combined in the fragment shader. The
                // output alpha carries fog opacity while RGB contains fog
                // radiance plus shaft radiance, which is algebraically equal
                // to the former fog blend followed by ONE/ONE shaft addition.
                let composite_pipeline =
                    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some("raywatcher combined volumetric fog and shafts composite"),
                        layout: Some(&layout),
                        vertex: wgpu::VertexState {
                            module: &self.composite_module,
                            entry_point: "vs",
                            buffers: &[],
                        },
                        fragment: Some(wgpu::FragmentState {
                            module: &self.composite_module,
                            entry_point: "fs",
                            targets: &[Some(wgpu::ColorTargetState {
                                format,
                                blend: Some(blend),
                                write_mask: wgpu::ColorWrites::ALL,
                            })],
                        }),
                        primitive: wgpu::PrimitiveState::default(),
                        depth_stencil: None,
                        multisample: wgpu::MultisampleState::default(),
                        multiview: None,
                    });
                self.composite_pipelines.push((format, composite_pipeline));
                self.pipeline_compile_ms += pipeline_started.elapsed().as_secs_f64() * 1000.0;
                eprintln!(
                    "[Raywatcher][Canopy] output_pipeline_created total_pipeline_compile_ms={:.3}",
                    self.pipeline_compile_ms
                );
            }
            let Some((_, composite_pipeline)) = self
                .composite_pipelines
                .iter()
                .find(|(known, _)| *known == format)
            else {
                return;
            };
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raywatcher canopy bilateral upsample bindings"),
                layout: &self.composite_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(
                            &self.targets.history_views[self.history_index],
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(
                            &self.targets.history_depth_views[self.history_index],
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(
                            &self.targets.history_shafts_views[self.history_index],
                        ),
                    },
                ],
            });
            let view = destination.create_view(&Default::default());
            // One fullscreen draw combines both layers without changing their
            // established fog-transmittance plus additive-shaft blend result.
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("raywatcher combined fog and shafts composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_bind_group(0, &bind_group, &[]);
            pass.set_pipeline(composite_pipeline);
            pass.draw(0..3, 0..1);
        }
    }

    pub(super) const CANOPY_SHADER: &str = r#"
struct ShaftParams {
    eye: vec4<f32>,
    light_dir: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    map: vec4<f32>,
};
struct FogParams {
    inv_view_projection: mat4x4<f32>,
    eye: vec4<f32>,
    sun_dir: vec4<f32>,
    moon_dir: vec4<f32>,
    sun_colour: vec4<f32>,
    ambient_colour: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    sun_map_center: vec4<f32>,
    moon_right: vec4<f32>,
    moon_up: vec4<f32>,
    moon_map_center: vec4<f32>,
    map_data: vec4<f32>,
    fog: vec4<f32>,
    shaft: vec4<f32>,
    extents: vec4<u32>,
    quality: vec4<u32>,
    celestial: vec4<u32>,
};
struct TemporalParams {
    previous_vp_times_current_inverse: mat4x4<f32>,
    extents: vec4<u32>,
    flags: vec4<u32>, // fog history valid, scale, frame, has_object_motion
    shaft_flags: vec4<u32>, // shaft history valid, reserved
};
struct Tri { a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, n: vec4<f32>, };
struct Node { bounds_min: vec4<f32>, bounds_max: vec4<f32>, };
struct Material { albedo: vec4<f32>, surface: vec4<f32>, };

// Match the CPU history clamp: reject any reprojection over 64 render pixels.
// The caller also checks source_pixel bounds, which rejects NaN/Inf coordinates.
fn motion_reprojection_rejected(delta_x: f32, delta_y: f32) -> bool {
    return delta_x * delta_x + delta_y * delta_y > 4096.0;
}

@group(0) @binding(0) var<uniform> shaft: ShaftParams;
@group(0) @binding(1) var<uniform> fog: FogParams;
@group(0) @binding(2) var<uniform> temporal: TemporalParams;
@group(0) @binding(3) var<storage, read> tris: array<Tri>;
@group(0) @binding(4) var<storage, read> nodes: array<Node>;
@group(0) @binding(5) var<storage, read> order: array<u32>;
@group(0) @binding(6) var<storage, read> materials: array<Material>;
@group(0) @binding(7) var src_depth: texture_depth_2d;
@group(0) @binding(8) var sun_map: texture_2d<f32>;
@group(0) @binding(9) var moon_map: texture_2d<f32>;
@group(0) @binding(10) var src_motion: texture_2d<f32>;
@group(0) @binding(11) var src_motion_coverage: texture_2d<f32>;
@group(0) @binding(12) var raw_fog: texture_2d<f32>;
@group(0) @binding(13) var history_fog: texture_2d<f32>;
@group(0) @binding(14) var history_depth: texture_2d<f32>;
@group(0) @binding(15) var out_sun: texture_storage_2d<rgba16float, write>;
@group(0) @binding(16) var out_moon: texture_storage_2d<rgba16float, write>;
@group(0) @binding(17) var out_raw_fog: texture_storage_2d<rgba16float, write>;
@group(0) @binding(22) var out_shafts: texture_storage_2d<rgba16float, write>;
@group(0) @binding(18) var out_history_fog: texture_storage_2d<rgba16float, write>;
@group(0) @binding(19) var out_history_depth: texture_storage_2d<r32float, write>;
@group(0) @binding(20) var dynamic_sun_map: texture_depth_2d;
@group(0) @binding(21) var dynamic_moon_map: texture_depth_2d;
@group(0) @binding(25) var raw_shafts: texture_2d<f32>;
@group(0) @binding(26) var history_shafts: texture_2d<f32>;
@group(0) @binding(27) var out_history_shafts: texture_storage_2d<rgba16float, write>;

@vertex
fn dynamic_occluder_vs(@location(0) world_position: vec3<f32>) -> @builtin(position) vec4<f32> {
    let relative = world_position - shaft.eye.xyz;
    let ndc_x = dot(relative, shaft.right.xyz) * (2.0 / shaft.map.x);
    // Render-target rows increase downward, while the light-map compute grid
    // increases with +up, so invert NDC Y to keep the two projections identical.
    let ndc_y = -dot(relative, shaft.up.xyz) * (2.0 / shaft.map.x);
    let light_distance = dot(relative, shaft.light_dir.xyz);
    let depth = light_distance / max(shaft.map.y, 1.0);
    // Leave off-map coordinates intact so the hardware clipper trims triangles
    // crossing the orthographic bounds instead of warping their outside vertices.
    return vec4<f32>(ndc_x, ndc_y, depth, 1.0);
}

fn safe_inv_dir(dir: vec3<f32>) -> vec3<f32> {
    let eps = vec3<f32>(1e-12);
    let clamped = select(dir, select(vec3<f32>(-1e-12), eps, dir >= vec3<f32>(0.0)), abs(dir) < eps);
    return vec3<f32>(1.0) / clamped;
}

fn box_hit(minimum: vec3<f32>, maximum: vec3<f32>, origin: vec3<f32>, inv_dir: vec3<f32>, t_min: f32, t_max: f32) -> f32 {
    let t0s = (minimum - origin) * inv_dir;
    let t1s = (maximum - origin) * inv_dir;
    let small = min(t0s, t1s);
    let large = max(t0s, t1s);
    let near_t = max(t_min, max(small.x, max(small.y, small.z)));
    let far_t = min(t_max, min(large.x, min(large.y, large.z)));
    return select(-1.0, near_t, near_t <= far_t);
}

fn triangle_hit(tri: Tri, origin: vec3<f32>, dir: vec3<f32>, t_min: f32, t_max: f32) -> vec3<f32> {
    let a = tri.a.xyz;
    let e1 = tri.b.xyz - a;
    let e2 = tri.c.xyz - a;
    let p = cross(dir, e2);
    let det = dot(e1, p);
    if abs(det) < 1e-12 { return vec3<f32>(-1.0, 0.0, 0.0); }
    let inv = 1.0 / det;
    let tv = origin - a;
    let u = dot(tv, p) * inv;
    if u < -1e-6 || u > 1.000001 { return vec3<f32>(-1.0, 0.0, 0.0); }
    let q = cross(tv, e1);
    let v = dot(dir, q) * inv;
    if v < -1e-6 || u + v > 1.000001 { return vec3<f32>(-1.0, 0.0, 0.0); }
    let t = dot(e2, q) * inv;
    if t < t_min || t > t_max { return vec3<f32>(-1.0, 0.0, 0.0); }
    return vec3<f32>(t, u, v);
}

struct Hit { t: f32, index: u32, bary: vec2<f32>, };
struct BvhStackEntry { node_index: u32, near_t: f32, };

fn closest_hit(origin: vec3<f32>, direction: vec3<f32>, t_min: f32, t_max: f32) -> Hit {
    var result: Hit;
    result.t = t_max;
    result.index = 0xffffffffu;
    result.bary = vec2<f32>(0.0);
    if shaft.map.w < 1.0 { return result; }
    let inv_dir = safe_inv_dir(direction);
    let root_near = box_hit(nodes[0].bounds_min.xyz, nodes[0].bounds_max.xyz, origin, inv_dir, t_min, t_max);
    if root_near < 0.0 { return result; }
    var stack: array<BvhStackEntry, 42>;
    var sp = 1u;
    stack[0] = BvhStackEntry(0u, root_near);
    loop {
        if sp == 0u { break; }
        sp = sp - 1u;
        let entry = stack[sp];
        // A nearer hit may have shortened result.t since this node was queued.
        // Its cached entry distance lets us discard the now-hidden subtree
        // without repeating the node's AABB intersection test.
        if entry.near_t > result.t { continue; }
        let node_index = entry.node_index;
        let node = nodes[node_index];
        if node.bounds_min.w >= 0.0 {
            let count = u32(node.bounds_min.w);
            let first = u32(node.bounds_max.w);
            for (var i = 0u; i < count; i = i + 1u) {
                let tri_index = order[first + i];
                let h = triangle_hit(tris[tri_index], origin, direction, t_min, result.t);
                if h.x >= 0.0 {
                    result.t = h.x;
                    result.index = tri_index;
                    result.bary = h.yz;
                }
            }
        } else {
            let left = node_index + 1u;
            let right = u32(node.bounds_max.w);
            let lh = box_hit(nodes[left].bounds_min.xyz, nodes[left].bounds_max.xyz, origin, inv_dir, t_min, result.t);
            let rh = box_hit(nodes[right].bounds_min.xyz, nodes[right].bounds_max.xyz, origin, inv_dir, t_min, result.t);
            if lh >= 0.0 && rh >= 0.0 {
                if lh <= rh {
                    stack[sp] = BvhStackEntry(right, rh); sp = sp + 1u;
                    stack[sp] = BvhStackEntry(left, lh); sp = sp + 1u;
                } else {
                    stack[sp] = BvhStackEntry(left, lh); sp = sp + 1u;
                    stack[sp] = BvhStackEntry(right, rh); sp = sp + 1u;
                }
            } else if lh >= 0.0 {
                stack[sp] = BvhStackEntry(left, lh); sp = sp + 1u;
            } else if rh >= 0.0 {
                stack[sp] = BvhStackEntry(right, rh); sp = sp + 1u;
            }
        }
    }
    return result;}

fn alpha_mask_filled(index: u32, bary: vec2<f32>) -> bool {
    let low = bitcast<u32>(tris[index].c.w);
    let high = bitcast<u32>(tris[index].n.w);
    if (low | high) == 0u { return true; }
    let lo25 = (low & 0x00ffffffu) | ((low >> 7u) & 0x01000000u);
    let hi24 = (high & 0x00ffffffu) | ((high >> 7u) & 0x01000000u);
    let s = clamp(bary.x, 0.0, 1.0);
    let t = clamp(bary.y / max(1.0 - s, 1e-4), 0.0, 1.0);
    let x = min(u32(s * 7.0), 6u);
    let y = min(u32(t * 7.0), 6u);
    let bit = y * 7u + x;
    let value = select((hi24 >> (bit - 25u)) & 1u, (lo25 >> bit) & 1u, bit < 25u);
    return value != 0u;
}

fn trace_shaft(origin: vec3<f32>) -> vec4<f32> {
    // The CPU light-map transform normalizes and safely falls back to +Y.
    let direction = shaft.light_dir.xyz;
    var transmission = 1.0;
    var first_solid = shaft.map.y;
    var first_cutout = shaft.map.y;
    var t_min = 0.04;
    for (var layer = 0u; layer < 12u; layer = layer + 1u) {
        let hit = closest_hit(origin, direction, t_min, shaft.map.y);
        if hit.index == 0xffffffffu { break; }
        let mask_low = bitcast<u32>(tris[hit.index].c.w);
        let mask_high = bitcast<u32>(tris[hit.index].n.w);
        let has_leaf_mask = (mask_low | mask_high) != 0u;
        if has_leaf_mask && !alpha_mask_filled(hit.index, hit.bary) {
            t_min = hit.t + 0.06;
            continue;
        }
        let mat_index = min(u32(round(tris[hit.index].b.w)), max(u32(shaft.map.z), 1u) - 1u);
        let material_opacity = clamp(materials[mat_index].surface.w, 0.0, 1.0);
        if has_leaf_mask || material_opacity < 0.99 {
            // Preserve the first alpha-cutout depth separately from the first
            // solid hit so real canopy holes can be found without colouring leaves.
            first_cutout = min(first_cutout, hit.t);
            // Alpha-cutout geometry is the harvested foliage proxy. If its
            // source material did not preserve scalar alpha, use a conservative
            // 0.55 leaf opacity rather than treating it as a solid wall.
            let opacity = select(0.55, material_opacity, material_opacity < 0.99);
            transmission = transmission * (1.0 - opacity);
            t_min = hit.t + 0.08;
            if transmission <= 0.01 { transmission = 0.0; break; }
        } else {
            first_solid = hit.t;
            break;
        }
    }
    return vec4<f32>(clamp(transmission, 0.0, 1.0), first_solid, first_cutout, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn shaft_map_sun(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= 512u || id.y >= 512u { return; }
    let uv = (vec2<f32>(id.xy) + vec2<f32>(0.5)) / 512.0;
    let origin = shaft.eye.xyz
        + shaft.right.xyz * ((uv.x - 0.5) * shaft.map.x)
        + shaft.up.xyz * ((uv.y - 0.5) * shaft.map.x);
    textureStore(out_sun, vec2<i32>(id.xy), trace_shaft(origin));
}

@compute @workgroup_size(8, 8, 1)
fn shaft_map_moon(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= 512u || id.y >= 512u { return; }
    let uv = (vec2<f32>(id.xy) + vec2<f32>(0.5)) / 512.0;
    let origin = shaft.eye.xyz
        + shaft.right.xyz * ((uv.x - 0.5) * shaft.map.x)
        + shaft.up.xyz * ((uv.y - 0.5) * shaft.map.x);
    textureStore(out_moon, vec2<i32>(id.xy), trace_shaft(origin));
}

fn hash_noise(p: vec3<f32>, frame_index: u32) -> f32 {
    let phase = f32(frame_index & 255u) * 0.013;
    let wave = sin(p.x * 0.0021 + phase) * sin(p.z * 0.0017 - phase * 0.7)
        * sin(p.y * 0.0028 + phase * 0.31);
    return 0.80 + 0.20 * (0.5 + 0.5 * wave);
}

fn map_uv(world: vec3<f32>, center: vec3<f32>, right: vec3<f32>, up: vec3<f32>) -> vec2<f32> {
    let rel = world - center;
    return vec2<f32>(
        dot(rel, right) / fog.map_data.x + 0.5,
        dot(rel, up) / fog.map_data.x + 0.5
    );
}

fn map_texel_visibility(
    map_tex: texture_2d<f32>,
    coord: vec2<i32>,
    dim: vec2<i32>,
    sample_depth: f32,
) -> f32 {
    // Samples beyond the finite map footprint are intentionally unoccluded.
    if any(coord < vec2<i32>(0)) || any(coord >= dim) {
        return 1.0;
    }
    let shaft_data = textureLoad(map_tex, coord, 0);
    // Opaque hits block only on the receiver side of the solid. Alpha-cutout
    // foliage attenuates only before its first hit; samples between leaf layers
    // and the light are clear again. Apply this per tap before bilinear filtering.
    if sample_depth < shaft_data.y && shaft_data.y < fog.map_data.y {
        return 0.0;
    }
    if sample_depth < shaft_data.z && shaft_data.z < fog.map_data.y {
        return clamp(shaft_data.x, 0.0, 1.0);
    }
    return 1.0;
}

fn map_visibility(map_tex: texture_2d<f32>, uv: vec2<f32>, sample_depth: f32) -> f32 {
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) {
        return 1.0;
    }
    let dim = vec2<i32>(textureDimensions(map_tex));
    let sample_pos = uv * vec2<f32>(dim) - vec2<f32>(0.5);
    let base = vec2<i32>(floor(sample_pos));
    let frac = fract(sample_pos);
    let top_left = map_texel_visibility(map_tex, base, dim, sample_depth);
    let top_right = map_texel_visibility(map_tex, base + vec2<i32>(1, 0), dim, sample_depth);
    let bottom_left = map_texel_visibility(map_tex, base + vec2<i32>(0, 1), dim, sample_depth);
    let bottom_right = map_texel_visibility(map_tex, base + vec2<i32>(1, 1), dim, sample_depth);
    let top = mix(top_left, top_right, frac.x);
    let bottom = mix(bottom_left, bottom_right, frac.x);
    return clamp(mix(top, bottom, frac.y), 0.0, 1.0);
}

// Centre transmission determines whether direct light reaches this sample.
// Eight wider neighbouring taps locate the canopy opening and its source depth.
// Crucially, a blocked centre can never become a light source.
fn map_aperture(map_tex: texture_2d<f32>, uv: vec2<f32>, sample_depth: f32) -> vec3<f32> {
    let dim = vec2<i32>(textureDimensions(map_tex));
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) {
        return vec3<f32>(1.0, 0.0, fog.map_data.y);
    }
    let base = vec2<i32>(round(uv * vec2<f32>(dim) - vec2<f32>(0.5)));
    let radius = 5;
    let last = dim - vec2<i32>(1);
    let c0 = base + vec2<i32>(-radius, 0);
    let c1 = base + vec2<i32>( radius, 0);
    let c2 = base + vec2<i32>(0, -radius);
    let c3 = base + vec2<i32>(0,  radius);
    let c4 = base + vec2<i32>(-radius, -radius);
    let c5 = base + vec2<i32>( radius, -radius);
    let c6 = base + vec2<i32>(-radius,  radius);
    let c7 = base + vec2<i32>( radius,  radius);
    let p0 = textureLoad(map_tex, clamp(c0, vec2<i32>(0), last), 0);
    let p1 = textureLoad(map_tex, clamp(c1, vec2<i32>(0), last), 0);
    let p2 = textureLoad(map_tex, clamp(c2, vec2<i32>(0), last), 0);
    let p3 = textureLoad(map_tex, clamp(c3, vec2<i32>(0), last), 0);
    let p4 = textureLoad(map_tex, clamp(c4, vec2<i32>(0), last), 0);
    let p5 = textureLoad(map_tex, clamp(c5, vec2<i32>(0), last), 0);
    let p6 = textureLoad(map_tex, clamp(c6, vec2<i32>(0), last), 0);
    let p7 = textureLoad(map_tex, clamp(c7, vec2<i32>(0), last), 0);
    let in0 = all(c0 >= vec2<i32>(0)) && all(c0 < dim);
    let in1 = all(c1 >= vec2<i32>(0)) && all(c1 < dim);
    let in2 = all(c2 >= vec2<i32>(0)) && all(c2 < dim);
    let in3 = all(c3 >= vec2<i32>(0)) && all(c3 < dim);
    let in4 = all(c4 >= vec2<i32>(0)) && all(c4 < dim);
    let in5 = all(c5 >= vec2<i32>(0)) && all(c5 < dim);
    let in6 = all(c6 >= vec2<i32>(0)) && all(c6 < dim);
    let in7 = all(c7 >= vec2<i32>(0)) && all(c7 < dim);
    let solid0 = in0 && sample_depth < p0.y && p0.y < fog.map_data.y;
    let solid1 = in1 && sample_depth < p1.y && p1.y < fog.map_data.y;
    let solid2 = in2 && sample_depth < p2.y && p2.y < fog.map_data.y;
    let solid3 = in3 && sample_depth < p3.y && p3.y < fog.map_data.y;
    let solid4 = in4 && sample_depth < p4.y && p4.y < fog.map_data.y;
    let solid5 = in5 && sample_depth < p5.y && p5.y < fog.map_data.y;
    let solid6 = in6 && sample_depth < p6.y && p6.y < fog.map_data.y;
    let solid7 = in7 && sample_depth < p7.y && p7.y < fog.map_data.y;
    let leaf0 = in0 && sample_depth < p0.z && p0.z < fog.map_data.y && p0.x < 0.999;
    let leaf1 = in1 && sample_depth < p1.z && p1.z < fog.map_data.y && p1.x < 0.999;
    let leaf2 = in2 && sample_depth < p2.z && p2.z < fog.map_data.y && p2.x < 0.999;
    let leaf3 = in3 && sample_depth < p3.z && p3.z < fog.map_data.y && p3.x < 0.999;
    let leaf4 = in4 && sample_depth < p4.z && p4.z < fog.map_data.y && p4.x < 0.999;
    let leaf5 = in5 && sample_depth < p5.z && p5.z < fog.map_data.y && p5.x < 0.999;
    let leaf6 = in6 && sample_depth < p6.z && p6.z < fog.map_data.y && p6.x < 0.999;
    let leaf7 = in7 && sample_depth < p7.z && p7.z < fog.map_data.y && p7.x < 0.999;
    let b0 = max(select(0.0, 1.0, solid0), select(0.0, 1.0 - p0.x, leaf0));
    let b1 = max(select(0.0, 1.0, solid1), select(0.0, 1.0 - p1.x, leaf1));
    let b2 = max(select(0.0, 1.0, solid2), select(0.0, 1.0 - p2.x, leaf2));
    let b3 = max(select(0.0, 1.0, solid3), select(0.0, 1.0 - p3.x, leaf3));
    let b4 = max(select(0.0, 1.0, solid4), select(0.0, 1.0 - p4.x, leaf4));
    let b5 = max(select(0.0, 1.0, solid5), select(0.0, 1.0 - p5.x, leaf5));
    let b6 = max(select(0.0, 1.0, solid6), select(0.0, 1.0 - p6.x, leaf6));
    let b7 = max(select(0.0, 1.0, solid7), select(0.0, 1.0 - p7.x, leaf7));
    let d0 = select(p0.y, p0.z, leaf0 && (!solid0 || p0.z < p0.y));
    let d1 = select(p1.y, p1.z, leaf1 && (!solid1 || p1.z < p1.y));
    let d2 = select(p2.y, p2.z, leaf2 && (!solid2 || p2.z < p2.y));
    let d3 = select(p3.y, p3.z, leaf3 && (!solid3 || p3.z < p3.y));
    let d4 = select(p4.y, p4.z, leaf4 && (!solid4 || p4.z < p4.y));
    let d5 = select(p5.y, p5.z, leaf5 && (!solid5 || p5.z < p5.y));
    let d6 = select(p6.y, p6.z, leaf6 && (!solid6 || p6.z < p6.y));
    let d7 = select(p7.y, p7.z, leaf7 && (!solid7 || p7.z < p7.y));
    let blocked = b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7;
    let source_depth = (d0*b0 + d1*b1 + d2*b2 + d3*b3 + d4*b4 + d5*b5 + d6*b6 + d7*b7) / max(blocked, 1e-4);
    return vec3<f32>(map_visibility(map_tex, uv, sample_depth), blocked * 0.125, source_depth);
}

fn beam_depth_fade(distance_from_aperture: f32, max_length: f32, receiver_distance: f32) -> f32 {
    if distance_from_aperture <= 8.0 || distance_from_aperture >= max_length || receiver_distance <= 0.0 {
        return 0.0;
    }
    let fade_in = smoothstep(8.0, 24.0, distance_from_aperture);
    let fade_out = 1.0 - smoothstep(max_length * 0.70, max_length, distance_from_aperture);
    return fade_in * fade_out * smoothstep(0.0, 24.0, receiver_distance);
}

fn dynamic_depth_visibility(map_tex: texture_depth_2d, uv: vec2<f32>, sample_depth: f32) -> vec2<f32> {
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) {
        return vec2<f32>(1.0);
    }
    let dim = vec2<i32>(textureDimensions(map_tex));
    let sample_pos = uv * vec2<f32>(dim) - vec2<f32>(0.5);
    let base = vec2<i32>(floor(sample_pos));
    let frac = fract(sample_pos);
    let last = dim - vec2<i32>(1);
    let c00 = clamp(base, vec2<i32>(0), last);
    let c10 = clamp(base + vec2<i32>(1, 0), vec2<i32>(0), last);
    let c01 = clamp(base + vec2<i32>(0, 1), vec2<i32>(0), last);
    let c11 = clamp(base + vec2<i32>(1, 1), vec2<i32>(0), last);
    let d00 = textureLoad(map_tex, c00, 0);
    let d10 = textureLoad(map_tex, c10, 0);
    let d01 = textureLoad(map_tex, c01, 0);
    let d11 = textureLoad(map_tex, c11, 0);
    let v00 = select(0.0, 1.0, d00 >= 1.0 || sample_depth >= d00 * fog.map_data.y);
    let v10 = select(0.0, 1.0, d10 >= 1.0 || sample_depth >= d10 * fog.map_data.y);
    let v01 = select(0.0, 1.0, d01 >= 1.0 || sample_depth >= d01 * fog.map_data.y);
    let v11 = select(0.0, 1.0, d11 >= 1.0 || sample_depth >= d11 * fog.map_data.y);
    let top = mix(v00, v10, frac.x);
    let bottom = mix(v01, v11, frac.x);
    let center = clamp(mix(top, bottom, frac.y), 0.0, 1.0);
    let neighborhood = (v00 + v10 + v01 + v11) * 0.25;
    return vec2<f32>(center, neighborhood);
}

@compute @workgroup_size(8, 8, 1)
fn fog_march(@builtin(global_invocation_id) id: vec3<u32>) {
    let rw = fog.extents.x;
    let rh = fog.extents.y;
    let fw = fog.extents.z;
    let fh = fog.extents.w;
    if id.x >= fw || id.y >= fh { return; }
    let scale = max(fog.quality.w, 1u);
    let full_pixel = min(
        id.xy * scale + vec2<u32>(scale / 2u),
        vec2<u32>(rw - 1u, rh - 1u)
    );
    let depth = textureLoad(src_depth, vec2<i32>(full_pixel), 0);
    let uv = (vec2<f32>(full_pixel) + vec2<f32>(0.5)) / vec2<f32>(f32(rw), f32(rh));
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    // Reversed-Z has its far plane at zero. A tiny positive depth avoids the
    // w=0 direction-at-infinity singularity on infinite-far projections.
    let far_h = fog.inv_view_projection * vec4<f32>(ndc, 0.0001, 1.0);
    let far_world = far_h.xyz / max(abs(far_h.w), 1e-5) * sign(far_h.w);
    let ray_dir = normalize(far_world - fog.eye.xyz);
    var max_distance = min(fog.fog.w, 4096.0);
    if depth > 0.0 {
        let world_h = fog.inv_view_projection * vec4<f32>(ndc, depth, 1.0);
        let world = world_h.xyz / max(abs(world_h.w), 1e-5) * sign(world_h.w);
        max_distance = min(max_distance, distance(world, fog.eye.xyz));
    }
    max_distance = max(max_distance, 0.0);
    // Fog starts at a user-controlled distance from the camera, not at the
    // camera plane. This keeps nearby/foreground objects crisp and unobscured.
    var start_distance = clamp(fog.map_data.z, 0.0, max_distance);
    // The medium is exactly zero above its configured top plane. Clip the
    // ray to that half-space before distributing samples, rather than spending
    // fixed quality steps in empty sky. This changes neither density nor the
    // quality-tier step ceiling; existing transmittance termination still
    // shortens dense rays further.
    if abs(ray_dir.y) > 1e-5 {
        let top_crossing = (fog.fog.y - fog.eye.y) / ray_dir.y;
        if ray_dir.y > 0.0 {
            max_distance = min(max_distance, max(top_crossing, 0.0));
        } else {
            start_distance = max(start_distance, max(top_crossing, 0.0));
        }
    } else if fog.eye.y >= fog.fog.y {
        max_distance = start_distance;
    }
    max_distance = max(max_distance, start_distance);
    if max_distance <= start_distance {
        textureStore(out_raw_fog, vec2<i32>(id.xy), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(out_shafts, vec2<i32>(id.xy), vec4<f32>(0.0));
        return;
    }
    // Scale the per-ray sample count with the actual in-medium path length.
    // Quality remains a strict upper bound, while short clipped rays avoid
    // paying for samples that a long view ray needs.
    let path_length = max_distance - start_distance;
    let adaptive_steps = u32(ceil(path_length / 32.0));
    let steps = min(max(adaptive_steps, 8u), max(fog.quality.y, 1u));
    // Interleaved-gradient (blue-noise-style) screen jitter, decorrelated each frame.
    let phase = f32(fog.quality.x & 63u) * vec2<f32>(0.754877666, 0.569840296);
    let jitter = fract(52.9829189 * fract(dot(vec2<f32>(id.xy) + phase, vec2<f32>(0.06711056, 0.00583715))));
    var previous_t = start_distance;
    var fog_transmittance = 1.0;
    var fog_scatter = vec3<f32>(0.0);
    var shaft_scatter = vec3<f32>(0.0);
    var shaft_coverage = 0.0;
    // These gates are deliberately independent: shafts do not require fog,
    // and ambient fog never inherits the directional source's shadow mask.
    let fog_enabled = fog.celestial.z != 0u;
    let shafts_enabled = fog.celestial.w != 0u;
    let sun_on = fog.celestial.x != 0u && shafts_enabled;
    let moon_on = fog.quality.z != 0u && fog.celestial.y != 0u && shafts_enabled;
    let fog_contributes = fog_enabled && fog.fog.x > 1e-6;
    let shafts_contribute = (sun_on || moon_on)
        && fog.shaft.x > 1e-6
        && fog.shaft.y > 0.0;
    if !fog_contributes && !shafts_contribute {
        textureStore(out_raw_fog, vec2<i32>(id.xy), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(out_shafts, vec2<i32>(id.xy), vec4<f32>(0.0));
        return;
    }
    // God rays are generated solely from world-space light visibility contrast;
    // ambient fog remains a separate isotropic layer.
    for (var step = 0u; step < steps; step = step + 1u) {
        // Jitter the sample *inside* this step, but integrate the complete
        // interval up to its deterministic boundary. In particular the last
        // boundary is exactly max_distance, so no jittered tail is discarded.
        let u = (f32(step) + jitter) / f32(steps);
        let segment_u = f32(step + 1u) / f32(steps);
        let t = start_distance
            + (max_distance - start_distance) * pow(clamp(u, 0.0, 1.0), 1.65);
        let segment_end = start_distance
            + (max_distance - start_distance) * pow(segment_u, 1.65);
        let segment = max(segment_end - previous_t, 0.0);
        previous_t = segment_end;
        let world = fog.eye.xyz + ray_dir * t;
        let height = smoothstep(0.0, 180.0, fog.fog.y - world.y);
        let medium_noise = hash_noise(world, fog.quality.x);
        let fog_density = select(0.0, fog.fog.x * height * medium_noise, fog_contributes);
        // Ray positions are deterministic and independent of fog's noisy jitter.
        let shaft_u = (f32(step) + 0.5) / f32(steps);
        let shaft_t = start_distance + path_length * shaft_u;
        let shaft_world = fog.eye.xyz + ray_dir * shaft_t;
        let shaft_height = smoothstep(0.0, 180.0, fog.fog.y - shaft_world.y);
        let ray_energy_per_unit = select(0.0, fog.shaft.x * shaft_height, shafts_contribute);
        if fog_density <= 1e-6 && ray_energy_per_unit <= 1e-6 { continue; }

        // Fog is a separate isotropic environment layer.
        if fog_density > 1e-6 {
            let fog_attenuation = exp(-fog_density * segment);
            fog_scatter += fog_transmittance * (1.0 - fog_attenuation) * fog.ambient_colour.rgb;
            fog_transmittance *= fog_attenuation;
        }

        // Directional light is integrated into its own additive radiance layer.
        // Its energy control and brightness are independent of the fog controls.
        if ray_energy_per_unit > 1e-6 {
            var directional_source = vec3<f32>(0.0);
            if sun_on {
                let sun_uv = map_uv(shaft_world, fog.sun_map_center.xyz, fog.right.xyz, fog.up.xyz);
                let sun_origin = fog.sun_map_center.xyz
                    + fog.right.xyz * ((sun_uv.x - 0.5) * fog.map_data.x)
                    + fog.up.xyz * ((sun_uv.y - 0.5) * fog.map_data.x);
                let sun_sample_depth = dot(shaft_world - sun_origin, fog.sun_dir.xyz);
                let aperture = map_aperture(sun_map, sun_uv, sun_sample_depth);
                // Centre transmission must be positive; blockers only identify
                // the aperture edge and are never themselves rendered as rays.
                if aperture.x > 1e-4 && aperture.y >= 0.125 {
                    var dynamic_visibility = 1.0;
                    if fog.shaft.z > 0.5 {
                        dynamic_visibility = dynamic_depth_visibility(dynamic_sun_map, sun_uv, sun_sample_depth).x;
                    }
                    let aperture_gain = smoothstep(0.125, 0.625, aperture.y);
                    let direct_visibility = aperture.x * dynamic_visibility;
                    let direct_beam = pow(
                        clamp(direct_visibility * aperture_gain, 0.0, 1.0),
                        max(fog.fog.z, 0.001),
                    );
                    let beam_fade = beam_depth_fade(
                        aperture.z - sun_sample_depth,
                        fog.shaft.w,
                        max_distance - shaft_t,
                    );
                    let beam = direct_beam * beam_fade;
                    directional_source += fog.sun_colour.rgb * beam;
                    shaft_coverage = max(shaft_coverage, beam);
                }
            }
            if moon_on {
                let moon_uv = map_uv(shaft_world, fog.moon_map_center.xyz, fog.moon_right.xyz, fog.moon_up.xyz);
                let moon_origin = fog.moon_map_center.xyz
                    + fog.moon_right.xyz * ((moon_uv.x - 0.5) * fog.map_data.x)
                    + fog.moon_up.xyz * ((moon_uv.y - 0.5) * fog.map_data.x);
                let moon_sample_depth = dot(shaft_world - moon_origin, fog.moon_dir.xyz);
                let aperture = map_aperture(moon_map, moon_uv, moon_sample_depth);
                if aperture.x > 1e-4 && aperture.y >= 0.125 {
                    var dynamic_visibility = 1.0;
                    if fog.shaft.z > 0.5 {
                        dynamic_visibility = dynamic_depth_visibility(dynamic_moon_map, moon_uv, moon_sample_depth).x;
                    }
                    let aperture_gain = smoothstep(0.125, 0.625, aperture.y);
                    let direct_visibility = aperture.x * dynamic_visibility;
                    let direct_beam = pow(
                        clamp(direct_visibility * aperture_gain, 0.0, 1.0),
                        max(fog.fog.z, 0.001),
                    );
                    let beam_fade = beam_depth_fade(
                        aperture.z - moon_sample_depth,
                        fog.shaft.w,
                        max_distance - shaft_t,
                    );
                    let beam = direct_beam * beam_fade;
                    directional_source += vec3<f32>(0.30, 0.48, 1.0) * (0.12 * beam);
                    shaft_coverage = max(shaft_coverage, beam);
                }
            }
            let ray_segment = path_length / f32(steps);
            let ray_energy = 1.0 - exp(-ray_energy_per_unit * ray_segment);
            shaft_scatter += ray_energy * directional_source * fog.shaft.y;
        }
        if fog_contributes && fog_transmittance < 0.01 && !shafts_contribute {
            break;
        }
    }
    textureStore(out_raw_fog, vec2<i32>(id.xy), vec4<f32>(fog_scatter, fog_transmittance));
    textureStore(out_shafts, vec2<i32>(id.xy), vec4<f32>(shaft_scatter, shaft_coverage));
}

@compute @workgroup_size(8, 8, 1)
fn temporal_fog(@builtin(global_invocation_id) id: vec3<u32>) {
    let rw = temporal.extents.x;
    let rh = temporal.extents.y;
    let fw = temporal.extents.z;
    let fh = temporal.extents.w;
    if id.x >= fw || id.y >= fh { return; }
    let scale = max(temporal.flags.y, 1u);
    let fog_pixel = vec2<i32>(id.xy);
    let full_pixel = min(
        id.xy * scale + vec2<u32>(scale / 2u),
        vec2<u32>(rw - 1u, rh - 1u)
    );
    let current_depth = textureLoad(src_depth, vec2<i32>(full_pixel), 0);
    let fog_current_enabled = temporal.shaft_flags.y != 0u;
    let shaft_current_enabled = temporal.shaft_flags.z != 0u;
    let fog_history_enabled = temporal.flags.x != 0u;
    let shaft_history_enabled = temporal.shaft_flags.x != 0u;
    var current = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    var current_shafts = vec4<f32>(0.0);
    if fog_current_enabled {
        current = textureLoad(raw_fog, fog_pixel, 0);
    }
    if shaft_current_enabled {
        current_shafts = textureLoad(raw_shafts, fog_pixel, 0);
    }
    var result = current;
    let shaft_has_current_beam = current_shafts.a > 1e-4;
    let shaft_history_for_pixel = shaft_history_enabled && shaft_has_current_beam;
    var shaft_result = select(vec4<f32>(0.0), current_shafts, shaft_has_current_beam);

    if (temporal.flags.x != 0u || shaft_history_for_pixel) && current_depth > 0.0 {
        let center = vec2<f32>(full_pixel) + vec2<f32>(0.5);
        var source_pixel = center;
        var expected_depth = current_depth;
        var used_object_motion = false;
        if temporal.flags.w != 0u {
            let coverage = textureLoad(src_motion_coverage, vec2<i32>(full_pixel), 0).x;
            if coverage >= 0.5 {
                // The shared object-motion target stores a render-pixel displacement.
                let motion = textureLoad(src_motion, vec2<i32>(full_pixel), 0);
                source_pixel = center - motion.xy;
                used_object_motion = true;
            }
        }
        if !used_object_motion {
            let uv = center / vec2<f32>(f32(rw), f32(rh));
            let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
            let previous_clip = temporal.previous_vp_times_current_inverse
                * vec4<f32>(ndc, current_depth, 1.0);
            if abs(previous_clip.w) > 1e-5 {
                let previous_ndc = previous_clip.xyz / previous_clip.w;
                source_pixel = vec2<f32>(
                    (previous_ndc.x * 0.5 + 0.5) * f32(rw),
                    (0.5 - previous_ndc.y * 0.5) * f32(rh)
                );
                expected_depth = previous_ndc.z;
            } else {
                source_pixel = vec2<f32>(-1.0);
            }
        }
        let displacement = source_pixel - center;
        let in_bounds = all(source_pixel >= vec2<f32>(0.0))
            && source_pixel.x < f32(rw) && source_pixel.y < f32(rh);
        if in_bounds && !motion_reprojection_rejected(displacement.x, displacement.y) {
            let old_pixel = clamp(
                vec2<i32>(source_pixel / vec2<f32>(f32(rw), f32(rh)) * vec2<f32>(f32(fw), f32(fh))),
                vec2<i32>(0),
                vec2<i32>(i32(fw) - 1, i32(fh) - 1)
            );
            let old_depth = textureLoad(history_depth, old_pixel, 0).x;
            let relative_depth_error = abs(old_depth - expected_depth) / max(expected_depth, 1e-3);
            if old_depth > 0.0 && expected_depth > 0.0 && relative_depth_error <= 0.02 {
                var lo = vec4<f32>(1e20);
                var hi = vec4<f32>(-1e20);
                var shaft_lo = vec4<f32>(1e20);
                var shaft_hi = vec4<f32>(-1e20);
                for (var dy = -1; dy <= 1; dy = dy + 1) {
                    for (var dx = -1; dx <= 1; dx = dx + 1) {
                        let tap = clamp(fog_pixel + vec2<i32>(dx, dy), vec2<i32>(0), vec2<i32>(i32(fw) - 1, i32(fh) - 1));
                        // Only fetch and clamp the history neighbourhoods that
                        // are active. Fog-only and shafts-only modes avoid the
                        // other layer's nine texture reads per output pixel.
                        if fog_history_enabled {
                            let sample_value = textureLoad(raw_fog, tap, 0);
                            lo = min(lo, sample_value);
                            hi = max(hi, sample_value);
                        }
                        if shaft_history_for_pixel {
                            let sample_shafts = textureLoad(raw_shafts, tap, 0);
                            shaft_lo = min(shaft_lo, sample_shafts);
                            shaft_hi = max(shaft_hi, sample_shafts);
                        }
                    }
                }
                if fog_history_enabled {
                    let old_value = textureLoad(history_fog, old_pixel, 0);
                    let clamped_old = clamp(old_value, lo - vec4<f32>(0.025), hi + vec4<f32>(0.025));
                    result = mix(current, clamped_old, 0.80);
                }
                if shaft_history_for_pixel {
                    let old_shafts = textureLoad(history_shafts, old_pixel, 0);
                    let clamped_old_shafts = clamp(old_shafts, shaft_lo, shaft_hi);
                    shaft_result = mix(current_shafts, clamped_old_shafts, 0.55);
                }
            }
        }
    }
    textureStore(out_history_fog, fog_pixel, result);
    textureStore(out_history_shafts, fog_pixel, shaft_result);
    textureStore(out_history_depth, fog_pixel, vec4<f32>(current_depth, 0.0, 0.0, 0.0));
}
"#;

    pub(super) const CANOPY_COMPOSITE_SHADER: &str = r#"
@group(0) @binding(0) var fog_layer: texture_2d<f32>;
@group(0) @binding(1) var fog_depth: texture_2d<f32>;
@group(0) @binding(2) var src_depth: texture_depth_2d;
@group(0) @binding(3) var shaft_layer: texture_2d<f32>;

struct VOut { @builtin(position) pos: vec4<f32>, };

@vertex
fn vs(@builtin(vertex_index) index: u32) -> VOut {
    // Avoid dynamically indexing a function-local constant array. Naga/wgpu
    // 0.19 only permits constant indexing for this expression in a vertex
    // entry point, so select the fullscreen-triangle corner explicitly.
    var position = vec2<f32>(-1.0, 1.0);
    switch index {
        case 0u: {
            position = vec2<f32>(-1.0, -3.0);
        }
        case 1u: {
            position = vec2<f32>(3.0, 1.0);
        }
        case 2u: {
            position = vec2<f32>(-1.0, 1.0);
        }
        default: {
            position = vec2<f32>(0.0, 0.0);
        }
    }
    var out: VOut;
    out.pos = vec4<f32>(position, 0.0, 1.0);
    return out;
}

@fragment
fn fs(input: VOut) -> @location(0) vec4<f32> {
    let full_dim = vec2<i32>(textureDimensions(src_depth));
    let fog_dim = vec2<i32>(textureDimensions(fog_layer));
    let pixel = clamp(vec2<i32>(input.pos.xy), vec2<i32>(0), full_dim - vec2<i32>(1));
    let center_depth = textureLoad(src_depth, pixel, 0);
    // Full resolution has a one-to-one fog/depth mapping; sample the exact
    // pixel instead of filtering across neighboring foliage silhouettes.
    if all(full_dim == fog_dim) {
        let fog_value = textureLoad(fog_layer, pixel, 0);
        let shaft_value = textureLoad(shaft_layer, pixel, 0);
        return vec4<f32>(
            fog_value.rgb + shaft_value.rgb,
            clamp(1.0 - fog_value.a, 0.0, 1.0)
        );
    }
    let fog_pos = (vec2<f32>(pixel) + vec2<f32>(0.5)) / vec2<f32>(full_dim) * vec2<f32>(fog_dim) - vec2<f32>(0.5);
    let base = vec2<i32>(round(fog_pos));
    var fog_scatter = vec3<f32>(0.0);
    var shaft_scatter = vec3<f32>(0.0);
    var transmittance = 0.0;
    var weight_sum = 0.0;
    var shaft_weight_sum = 0.0;
    var best_error = 1e20;
    var best_fog_value = vec4<f32>(0.0);
    var best_shaft_value = vec4<f32>(0.0);
    let center_shaft = textureLoad(shaft_layer, clamp(base, vec2<i32>(0), fog_dim - vec2<i32>(1)), 0);
    let center_has_beam = center_shaft.a > 1e-4;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let tap = clamp(base + vec2<i32>(dx, dy), vec2<i32>(0), fog_dim - vec2<i32>(1));
            let tap_depth = textureLoad(fog_depth, tap, 0).x;
            if (center_depth > 0.0 && tap_depth > 0.0) {
                let depth_error = abs(center_depth - tap_depth) / max(center_depth, 1e-3);
                if depth_error < best_error {
                    best_error = depth_error;
                    best_fog_value = textureLoad(fog_layer, tap, 0);
                    best_shaft_value = textureLoad(shaft_layer, tap, 0);
                }
                if depth_error > 0.02 { continue; }
            } else if (center_depth <= 0.0 && tap_depth > 0.0) {
                continue;
            } else if (center_depth > 0.0 && tap_depth <= 0.0) {
                continue;
            }
            let delta = vec2<f32>(tap) - fog_pos;

            // One depth-aware scan and one shared weight for both independent
            // radiance layers. Their final blend is exactly equivalent to
            // premultiplied fog followed by additive shaft radiance.
            let depth_penalty = select(0.0, abs(center_depth - tap_depth) * 80.0, center_depth > 0.0);
            let weight = exp(-0.5 * dot(delta, delta) - depth_penalty);
            let fog_value = textureLoad(fog_layer, tap, 0);
            let shaft_value = textureLoad(shaft_layer, tap, 0);
            fog_scatter += fog_value.rgb * weight;
            if center_has_beam && shaft_value.a > 1e-4 {
                let shaft_weight = weight * clamp(shaft_value.a, 0.0, 1.0);
                shaft_scatter += shaft_value.rgb * shaft_weight;
                shaft_weight_sum += shaft_weight;
            }
            transmittance += fog_value.a * weight;
            weight_sum += weight;
        }
    }
    if weight_sum <= 1e-5 {
        // Reuse the nearest valid-depth pair from the primary 3x3 scan.
        if center_depth > 0.0 && best_error < 1e19 {
            let fallback_shafts = select(vec3<f32>(0.0), best_shaft_value.rgb, center_has_beam && best_shaft_value.a > 1e-4);
            return vec4<f32>(
                best_fog_value.rgb + fallback_shafts,
                clamp(1.0 - best_fog_value.a, 0.0, 1.0)
            );
        }
        return vec4<f32>(0.0);
    }
    let fog_opacity = clamp(1.0 - transmittance / weight_sum, 0.0, 1.0);
    let fog_radiance = fog_scatter / weight_sum;
    let shaft_radiance = select(vec3<f32>(0.0), shaft_scatter / max(shaft_weight_sum, 1e-5), center_has_beam && shaft_weight_sum > 1e-5);
    let radiance = fog_radiance + shaft_radiance;
    // ONE / ONE_MINUS_SRC_ALPHA applies fog transmittance to the scene while
    // adding both premultiplied fog scatter and independent shaft radiance.
    return vec4<f32>(radiance, fog_opacity);
}
"#;
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use gpu::CanopyFogGpu;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_volume_steps_scale_with_path_and_respect_quality_caps() {
        assert_eq!(adaptive_volume_steps(0.0, 12), 6);
        assert_eq!(adaptive_volume_steps(300.0, 12), 6);
        assert_eq!(adaptive_volume_steps(640.0, 12), 6);
        assert_eq!(adaptive_volume_steps(2048.0, 12), 12);
        assert_eq!(adaptive_volume_steps(2048.0, 16), 16);
        assert_eq!(adaptive_volume_steps(2048.0, 8), 8);
        assert_eq!(adaptive_volume_steps(f32::INFINITY, 12), 12);
    }

    #[test]
    fn step_distribution_is_dense_near_and_sparse_far() {
        let steps = 16;
        let first = step_distribution(0, 0.5, steps);
        let second = step_distribution(1, 0.5, steps);
        let middle = step_distribution(7, 0.5, steps);
        let last = step_distribution(15, 0.5, steps);
        assert!(first < 0.01);
        assert!(second - first < last - middle);
        assert!(last < 1.0 && last > 0.8);
        assert!(
            include_str!("canopy.rs").contains("let segment_u = f32(step + 1u) / f32(steps);"),
            "the WGSL march must integrate through the exact far boundary"
        );
    }

    #[test]
    fn target_allocation_preserves_full_resolution_scale() {
        assert!(include_str!("canopy.rs").contains(
            "let allocation_scale = if matches!(scale, 1 | 2 | 4 | 8) { scale } else { 4 };"
        ));
    }

    #[test]
    fn fog_and_ray_energy_controls_map_to_world_unit_coefficients() {
        assert_eq!(world_unit_coefficient(0.0), 0.0);
        assert!((world_unit_coefficient(1.0) - 0.001).abs() < 1e-7);
        assert!((world_unit_coefficient(3.0) - 0.003).abs() < 1e-7);
        assert_eq!(world_unit_coefficient(-1.0), 0.0);
        assert!((world_unit_coefficient(9.0) - 0.003).abs() < 1e-7);
    }

    #[test]
    fn quality_selects_a_bounded_high_sample_budget_and_refresh_rate() {
        assert_eq!(ShaftQuality::Low.volume_steps(), 24);
        assert_eq!(ShaftQuality::Medium.volume_steps(), 40);
        assert_eq!(ShaftQuality::High.volume_steps(), 64);
        assert_eq!(ShaftQuality::Low.sun_refresh_frames(), 2);
        assert_eq!(ShaftQuality::Medium.sun_refresh_frames(), 1);
        assert_eq!(ShaftQuality::High.sun_refresh_frames(), 1);
        assert_eq!(ShaftQuality::parse("HIGH"), Some(ShaftQuality::High));
        assert_eq!(ShaftQuality::parse("unknown"), None);
    }

    #[test]
    fn shaft_map_refresh_obeys_quality_and_wraparound_cadence() {
        assert!(should_refresh_map(10, None, false, 2));
        assert!(should_refresh_map(11, Some(10), false, 1));
        assert!(should_refresh_map(12, Some(10), false, 2));
        assert!(!should_refresh_map(11, Some(10), false, 2));
        assert!(should_refresh_map(12, Some(10), false, 2));
        assert!(should_refresh_map(11, Some(10), true, 4));
        assert!(should_refresh_map(1, Some(u32::MAX), false, 2));
    }

    #[test]
    fn shaft_map_refresh_waits_for_meaningful_transform_changes() {
        let center = [0.0, 10.0, 0.0];
        let direction = [0.0, 1.0, 0.0];
        assert!(!shaft_map_transform_changed(
            center,
            direction,
            [8.0, 10.0, 0.0],
            direction
        ));
        assert!(shaft_map_transform_changed(
            center,
            direction,
            [17.0, 10.0, 0.0],
            direction
        ));
        assert!(shaft_map_transform_changed(
            center,
            direction,
            center,
            [0.01, 0.99995, 0.0]
        ));
        assert!(shaft_map_transform_changed(
            center,
            direction,
            [f32::NAN, 0.0, 0.0],
            direction
        ));
    }

    #[test]
    fn celestial_source_switches_invalidate_shaft_history() {
        assert!(!celestial_sources_changed(None, (true, false)));
        assert!(!celestial_sources_changed(
            Some((true, false)),
            (true, false)
        ));
        assert!(celestial_sources_changed(
            Some((true, false)),
            (false, true)
        ));
        assert!(celestial_sources_changed(
            Some((true, false)),
            (false, false)
        ));
        assert!(celestial_sources_changed(
            Some((false, true)),
            (false, false)
        ));
    }

    #[test]
    fn sun_and_moon_terms_are_mutually_gated_by_the_horizon() {
        assert!(sun_term_enabled(true));
        assert!(!sun_term_enabled(false));
        assert!(
            !moon_term_enabled(false, true),
            "moon is gated while the sun is up"
        );
        assert!(moon_term_enabled(true, true));
        assert!(!moon_term_enabled(true, false));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn temporal_shader_uses_object_motion_and_camera_reprojection_safely() {
        assert!(gpu::CANOPY_SHADER.contains("temporal.flags.w != 0u"));
        assert!(gpu::CANOPY_SHADER.contains("source_pixel = center - motion.xy"));
        assert!(gpu::CANOPY_SHADER.contains("previous_vp_times_current_inverse"));
        assert!(gpu::CANOPY_SHADER.contains("relative_depth_error <= 0.02"));
        assert!(gpu::CANOPY_SHADER
            .contains("fn motion_reprojection_rejected(delta_x: f32, delta_y: f32) -> bool"));
        assert!(gpu::CANOPY_SHADER
            .contains("motion_reprojection_rejected(displacement.x, displacement.y)"));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn shaft_map_bindings_cannot_alias_the_sampled_maps() {
        let source = include_str!("canopy.rs");
        let shaft_group = source
            .split("fn shaft_bind_group(")
            .nth(1)
            .expect("shaft-only bind-group builder")
            .split("fn fog_bind_group(")
            .next()
            .expect("shaft-only bind-group builder body");
        assert!(!shaft_group.contains("binding: 8"));
        assert!(!shaft_group.contains("binding: 9"));

        let shaft_layouts = source
            .split("let shaft_sun_layout")
            .nth(1)
            .expect("dedicated sun shaft layout")
            .split("let fog_layout")
            .next()
            .expect("dedicated shaft layouts");
        assert!(
            !shaft_layouts.contains("texture_entry("),
            "shaft dispatch layouts must not expose sampled textures"
        );
        assert!(shaft_layouts.contains("storage_entry(15"));
        assert!(shaft_layouts.contains("storage_entry(16"));

        let fog_layout = source
            .split("let fog_layout")
            .nth(1)
            .expect("dedicated fog layout")
            .split("let temporal_layout")
            .next()
            .expect("fog layout body");
        assert!(fog_layout.contains("texture_entry("));
        assert!(fog_layout.contains("\n                        20,"));
        assert!(fog_layout.contains("\n                        21,"));
        assert!(fog_layout.contains("storage_entry(17"));
        assert!(!fog_layout.contains("storage_entry(15"));
        assert!(!fog_layout.contains("storage_entry(16"));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn disabling_the_feature_prevents_the_retained_composite_from_drawing() {
        let source = include_str!("canopy.rs");
        let invalidate = source
            .split("pub(crate) fn invalidate_history(&mut self)")
            .nth(1)
            .expect("Canopy deactivation path")
            .split("fn shaft_bind_group(")
            .next()
            .expect("Canopy invalidation body");
        assert!(invalidate.contains("self.active = false"));

        let composite = source
            .split("pub(crate) fn composite(")
            .nth(1)
            .expect("Canopy composite path");
        assert!(composite.contains("if !self.active"));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn full_resolution_composite_uses_a_one_to_one_texel_mapping() {
        assert!(gpu::CANOPY_COMPOSITE_SHADER.contains("if all(full_dim == fog_dim)"));
        assert!(gpu::CANOPY_COMPOSITE_SHADER.contains("textureLoad(fog_layer, pixel, 0)"));
        assert!(gpu::CANOPY_COMPOSITE_SHADER.contains("if depth_error > 0.02 { continue; }"));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn low_resolution_composite_falls_back_to_nearest_depth_at_thin_geometry_edges() {
        let shader = gpu::CANOPY_COMPOSITE_SHADER;
        assert!(shader.contains("best_error = 1e20"));
        assert!(shader.contains("best_fog_value = textureLoad(fog_layer, tap, 0)"));
        assert!(shader.contains("best_shaft_value = textureLoad(shaft_layer, tap, 0)"));
        assert!(shader.contains("Reuse the nearest valid-depth pair from the primary 3x3 scan"));
        let source = include_str!("canopy.rs");
        let composite = source
            .split("pub(crate) fn composite(")
            .nth(1)
            .expect("composite function")
            .split("pub(super) const CANOPY_SHADER")
            .next()
            .expect("composite function body");
        assert!(composite.contains("raywatcher combined fog and shafts composite"));
        assert!(composite.contains("pass.set_pipeline(composite_pipeline);"));
        assert_eq!(composite.matches("encoder.begin_render_pass").count(), 1);
        assert_eq!(composite.matches("pass.draw(0..3, 0..1)").count(), 1);
        assert!(!composite.contains("shaft_pass"));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn shaft_map_visibility_uses_subtexel_bilinear_filtering() {
        assert!(gpu::CANOPY_SHADER.contains("fn map_texel_visibility("));
        assert!(
            gpu::CANOPY_SHADER.contains("let sample_pos = uv * vec2<f32>(dim) - vec2<f32>(0.5)")
        );
        assert!(gpu::CANOPY_SHADER.contains("mix(top, bottom, frac.y)"));
        assert!(gpu::CANOPY_SHADER.contains("sample_depth < shaft_data.y"));
        assert!(gpu::CANOPY_SHADER.contains("sample_depth < shaft_data.z"));
        assert!(gpu::CANOPY_SHADER.contains("return 1.0;"));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn dynamic_occlusion_uses_current_posed_character_and_populator_triangles() {
        let integration = include_str!("gpu.rs");
        let canopy = include_str!("canopy.rs");
        let host = include_str!("../../gpu.rs");
        assert!(integration.contains("walker_rt_verts,"));
        assert!(canopy.contains("fn draw_dynamic_occluder_map("));
        assert!(canopy.contains("dynamic_sun_depth_view"));
        assert!(canopy.contains("dynamic_moon_depth_view"));
        assert!(host.contains("walker_rt_triangles"));
        assert!(host.contains("populator_rt_triangles"));
        assert!(host.contains("raywatcher_dyn_rt_verts"));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn fog_and_directional_shafts_keep_separate_histories_with_fused_composite() {
        let source = include_str!("canopy.rs");
        assert!(source.contains("raw_shafts: crate::mem_stats::TrackedGpuTexture"));
        assert!(source.contains("history_shafts: [crate::mem_stats::TrackedGpuTexture; 2]"));
        assert!(gpu::CANOPY_SHADER.contains("@binding(22) var out_shafts"));
        assert!(gpu::CANOPY_SHADER.contains("@binding(25) var raw_shafts"));
        assert!(gpu::CANOPY_SHADER.contains("@binding(26) var history_shafts"));
        assert!(gpu::CANOPY_SHADER.contains("@binding(27) var out_history_shafts"));
        assert!(source.contains("shaft_flags: [u32; 4]"));
        assert!(gpu::CANOPY_SHADER.contains("temporal.shaft_flags.x"));
        assert!(gpu::CANOPY_SHADER.contains("if fog_history_enabled {"));
        assert!(gpu::CANOPY_COMPOSITE_SHADER.contains("shaft_scatter += shaft_value.rgb * shaft_weight"));
        assert!(gpu::CANOPY_COMPOSITE_SHADER.contains("let center_has_beam = center_shaft.a > 1e-4;"));
        assert!(gpu::CANOPY_COMPOSITE_SHADER.contains("let radiance = fog_radiance + shaft_radiance;"));
        assert!(gpu::CANOPY_COMPOSITE_SHADER.contains("fog_value.rgb + shaft_value.rgb"));
        assert!(gpu::CANOPY_COMPOSITE_SHADER
            .contains("let fog_opacity = clamp(1.0 - transmittance / weight_sum, 0.0, 1.0);"));
        assert!(gpu::CANOPY_COMPOSITE_SHADER.contains("let fog_radiance = fog_scatter / weight_sum;"));
        assert!(gpu::CANOPY_COMPOSITE_SHADER.contains("let shaft_radiance = select(vec3<f32>(0.0), shaft_scatter / max(shaft_weight_sum, 1e-5), center_has_beam && shaft_weight_sum > 1e-5);"));
        assert!(gpu::CANOPY_COMPOSITE_SHADER.contains("return vec4<f32>(radiance, fog_opacity)"));
        assert!(source.contains("entry_point: \"fs\""));
        assert!(source.contains("composite_pipeline"));
        assert!(source.contains(
            "pass.set_pipeline(composite_pipeline);\n            pass.draw(0..3, 0..1);"
        ));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn all_canopy_wgsl_shaders_parse_and_validate() {
        // CanopyFogGpu::new creates both modules together. Keep both shader
        // sources in this test so either module fails before runtime use.
        for (label, source) in [
            ("canopy transmittance/fog compute", gpu::CANOPY_SHADER),
            ("canopy bilateral composite", gpu::CANOPY_COMPOSITE_SHADER),
        ] {
            let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|error| {
                panic!(
                    "{label} WGSL parse failed: {}",
                    error.emit_to_string(source)
                )
            });
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|error| panic!("{label} WGSL validation failed: {error:?}"));
        }
    }

    #[test]
    fn temporal_history_rejects_invalid_cuts_and_sharp_depth_changes() {
        assert!(history_rejected(0.5, 0.5, 0.5, false, false));
        assert!(history_rejected(0.5, 0.5, 0.5, true, true));
        assert!(history_rejected(0.5, 0.5, 0.7, true, false));
        assert!(history_rejected(0.0, 0.5, 0.5, true, false));
        assert!(history_rejected(0.5, 0.5, 0.52, true, false));
        assert!(!history_rejected(0.5, 0.5, 0.51, true, false));
    }

    #[test]
    fn motion_reprojection_rejects_unbounded_or_invalid_history_offsets() {
        assert!(!motion_reprojection_rejected(0.0, 0.0));
        assert!(!motion_reprojection_rejected(12.0, 12.0));
        assert!(motion_reprojection_rejected(64.0, 1.0));
        assert!(motion_reprojection_rejected(f32::NAN, 0.0));
    }

    #[test]
    fn fog_distance_is_clamped_by_the_user_camera_and_shader_limits() {
        assert_eq!(effective_fog_distance(4096.0, 1800.0), 1800.0);
        assert_eq!(effective_fog_distance(1200.0, 1800.0), 1200.0);
        assert_eq!(effective_fog_distance(0.0, 1800.0), 0.0);
        assert_eq!(effective_fog_distance(9000.0, 9000.0), 4096.0);
        assert_eq!(effective_fog_distance(f32::NAN, 1800.0), 1800.0);
    }

    #[test]
    fn fog_start_distance_is_bounded_by_the_actual_ray_end() {
        assert_eq!(effective_fog_start_distance(64.0, 1800.0), 64.0);
        assert_eq!(effective_fog_start_distance(1024.0, 700.0), 700.0);
        assert_eq!(effective_fog_start_distance(-5.0, 700.0), 0.0);
        assert_eq!(effective_fog_start_distance(9000.0, 1800.0), 1024.0);
        assert_eq!(effective_fog_start_distance(f32::NAN, 1800.0), 0.0);
    }

    #[test]
    fn shaft_occlusion_contrast_never_scales_open_path_brightness() {
        assert_eq!(shaft_visibility_with_strength(1.0, 8.0), 1.0);
        assert_eq!(shaft_visibility_with_strength(0.0, 8.0), 0.0);
        assert!((shaft_visibility_with_strength(0.5, 1.0) - 0.5).abs() < 1e-6);
        assert!((shaft_visibility_with_strength(0.5, 2.0) - 0.25).abs() < 1e-6);
        assert!((shaft_visibility_with_strength(0.5, 4.0) - 0.0625).abs() < 1e-6);
        assert!(shaft_visibility_with_strength(0.5, 0.0) > 0.999);
        assert_eq!(shaft_visibility_with_strength(0.0, 0.0), 0.0);
    }

    #[test]
    fn beams_require_a_lit_center_and_are_bounded_before_the_receiver() {
        assert_eq!(shaft_aperture_visibility(1.0, 0.0, 1.0, 1.0), 0.0);
        assert_eq!(shaft_aperture_visibility(0.0, 1.0, 1.0, 1.0), 0.0);
        assert_eq!(shaft_aperture_visibility(1.0, 1.0, 1.0, 1.0), 1.0);
        assert_eq!(shaft_aperture_visibility(0.5, 0.625, 1.0, 1.0), 0.5);
        assert_eq!(shaft_aperture_visibility(1.0, 1.0, 0.0, 1.0), 0.0);
        assert_eq!(shaft_aperture_visibility(f32::NAN, 1.0, 1.0, 1.0), 0.0);
        assert_eq!(shaft_depth_falloff(100.0, 84.0, 128.0, 64.0), 0.5);
        assert_eq!(shaft_depth_falloff(100.0, 60.0, 128.0, 64.0), 1.0);
        assert_eq!(shaft_depth_falloff(300.0, 60.0, 128.0, 64.0), 0.0);
        assert_eq!(shaft_depth_falloff(100.0, 60.0, 128.0, 0.0), 0.0);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn shafts_only_accumulate_in_lit_gaps_next_to_occlusion() {
        let shader = gpu::CANOPY_SHADER;
        let rust_source = include_str!("canopy.rs");
        let loop_start = shader
            .find("for (var step = 0u; step < steps")
            .expect("volumetric march loop");
        let before_loop = &shader[..loop_start];
        let loop_body = &shader[loop_start..];
        assert!(!before_loop.contains("sun_phase"));
        assert!(!before_loop.contains("moon_phase"));
        assert!(!before_loop.contains("phase_hg(dot(ray_dir"));
        assert!(!before_loop.contains("shaft_angular_gate"));
        assert!(before_loop.contains("let fog_enabled = fog.celestial.z != 0u;"));
        assert!(before_loop.contains("let shafts_enabled = fog.celestial.w != 0u;"));
        assert!(loop_body.contains(
            "let fog_density = select(0.0, fog.fog.x * height * medium_noise, fog_contributes);"
        ));
        assert!(loop_body.contains("fog.shaft.x * shaft_height, shafts_contribute"));
        assert!(!loop_body.contains("shaft_transmittance"));
        assert!(shader.contains("fn map_aperture("));
        assert!(loop_body.contains("if aperture.x > 1e-4 && aperture.y >= 0.125"));
        assert!(loop_body.contains("let direct_visibility = aperture.x * dynamic_visibility;"));
        assert!(loop_body.contains("aperture.z - sun_sample_depth"));
        assert!(loop_body.contains("fog.shaft.w"));
        assert!(loop_body.contains("let shaft_u = (f32(step) + 0.5) / f32(steps);"));
        assert!(loop_body.contains("let ray_segment = path_length / f32(steps);"));
        assert!(loop_body.contains("shaft_scatter += ray_energy * directional_source"));
        assert!(!loop_body.contains("hash_noise(shaft_world"));
        assert!(loop_body.contains("fog_scatter += fog_transmittance"));
        assert!(loop_body.contains("textureStore(out_raw_fog"));
        assert!(loop_body.contains("textureStore(out_shafts"));
        assert!(rust_source.contains("ambient_colour: frame.fog_ambient"));
        assert!(rust_source.contains("settings.canopy_shaft_density"));
        assert!(rust_source.contains("settings.canopy_shaft_brightness"));
        assert!(shader.contains("let aperture = map_aperture(sun_map"));
        assert!(shader.contains("let aperture = map_aperture(moon_map"));
        assert!(shader.contains("return vec3<f32>(map_visibility(map_tex, uv, sample_depth), blocked * 0.125, source_depth);"));
        assert!(shader.contains("var first_cutout = shaft.map.y;"));
        assert!(shader.contains("first_cutout = min(first_cutout, hit.t);"));
        assert!(shader.contains("first_solid, first_cutout, 1.0"));
        assert!(rust_source.contains("const MAX_GOD_RAY_LENGTH: f32 = 128.0;"));
        assert!(shader.contains("if aperture.x > 1e-4 && aperture.y >= 0.125"));
        assert!(shader.contains("let sun_on = fog.celestial.x != 0u && shafts_enabled;"));
        assert!(shader.contains(
            "let moon_on = fog.quality.z != 0u && fog.celestial.y != 0u && shafts_enabled;"
        ));
        assert!(shader.contains("dynamic_depth_visibility(dynamic_sun_map"));
        assert!(shader.contains("dynamic_depth_visibility(dynamic_moon_map"));
        assert!(shader.contains("shaft_coverage = max(shaft_coverage, beam);"));
        assert!(shader.contains("let shaft_history_for_pixel = shaft_history_enabled && shaft_has_current_beam;"));
        assert!(shader.contains("let fade_out = 1.0 - smoothstep(max_length * 0.70, max_length, distance_from_aperture);"));
        assert!(shader.contains("if fog.shaft.z > 0.5"));
        assert!(shader.contains("let direction = shaft.light_dir.xyz;"));
        assert!(!shader.contains("normalize(shaft.light_dir.xyz)"));
        assert!(shader.contains("struct BvhStackEntry { node_index: u32, near_t: f32, }"));
        assert!(shader.contains("if entry.near_t > result.t { continue; }"));
        assert!(shader.contains("stack[sp] = BvhStackEntry(right, rh)"));
        assert!(shader.contains("let top_crossing = (fog.fog.y - fog.eye.y) / ray_dir.y;"));
        assert!(shader.contains("max_distance = min(max_distance, max(top_crossing, 0.0));"));
        assert!(shader.contains("start_distance = max(start_distance, max(top_crossing, 0.0));"));
        assert!(shader.contains("let adaptive_steps = u32(ceil(path_length / 32.0));"));
        assert!(
            shader.contains("let steps = min(max(adaptive_steps, 8u), max(fog.quality.y, 1u));")
        );
        let temporal_start = shader
            .split("fn temporal_fog(")
            .nth(1)
            .expect("temporal accumulation shader");
        assert!(temporal_start.contains("if fog_current_enabled {"));
        assert!(temporal_start.contains("if shaft_current_enabled {"));
        assert!(temporal_start.contains("temporal.shaft_flags.y"));
        assert!(temporal_start.contains("temporal.shaft_flags.z"));
        assert!(rust_source.contains("&& self.previous_fog_contributing"));
        assert!(rust_source.contains("&& self.previous_shafts_contributing"));
        assert!(rust_source.contains("self.previous_fog_contributing = false;"));
        assert!(rust_source.contains("self.previous_shafts_contributing = false;"));
        assert!(shader.contains("fn dynamic_occluder_vs("));
        assert!(shader.contains("let ndc_y = -dot(relative, shaft.up.xyz)"));
        assert!(shader.contains("Leave off-map coordinates intact"));
        assert!(shader.contains("let c00 = clamp(base, vec2<i32>(0), last)"));
        let temporal = shader
            .split("fn temporal_fog(")
            .nth(1)
            .expect("temporal accumulation shader");
        assert!(temporal.contains("if fog_history_enabled {"));
        assert!(temporal.contains("if shaft_history_for_pixel {"));
        assert!(temporal.contains("textureLoad(raw_fog, tap, 0)"));
        assert!(temporal.contains("textureLoad(raw_shafts, tap, 0)"));
    }

    #[test]
    fn first_solid_hit_blocks_only_the_receiver_side_of_the_hit() {
        assert!(solid_hit_blocks_sample(2.0, 8.0, 100.0));
        assert!(solid_hit_blocks_sample(-2.0, 8.0, 100.0));
        assert!(!solid_hit_blocks_sample(12.0, 8.0, 100.0));
        assert!(!solid_hit_blocks_sample(2.0, 100.0, 100.0));
    }

    #[test]
    fn leaf_opacity_multiplies_transmittance_and_solids_stop_it() {
        let result = accumulate_transmittance(
            [
                TransmittanceHit {
                    distance: 2.0,
                    opacity: 0.25,
                    solid: false,
                },
                TransmittanceHit {
                    distance: 4.0,
                    opacity: 0.40,
                    solid: false,
                },
                TransmittanceHit {
                    distance: 8.0,
                    opacity: 1.0,
                    solid: true,
                },
                TransmittanceHit {
                    distance: 9.0,
                    opacity: 0.9,
                    solid: false,
                },
            ],
            100.0,
        );
        assert!((result.transmittance - (0.75 * 0.60)).abs() < 1e-6);
        assert_eq!(result.first_solid_depth, 8.0);
    }

    #[test]
    fn no_solid_hit_keeps_the_ray_open_to_max_distance() {
        let result = accumulate_transmittance(
            [TransmittanceHit {
                distance: 5.0,
                opacity: 0.5,
                solid: false,
            }],
            64.0,
        );
        assert_eq!(result.first_solid_depth, 64.0);
        assert_eq!(result.transmittance, 0.5);
    }
}
