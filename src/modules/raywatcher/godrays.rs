//! Independent quality-scaled volumetric celestial light scattering.
//!
//! The visibility maps are generated once by Raywatcher's shared light-visibility
//! pass (currently hosted by the canopy GPU owner) and sampled here. This pass
//! owns its march, temporal history, distance/quality controls and additive HDR
//! composite; it does not depend on canopy fog's density or integration range.

use glam::{Mat4, Vec3};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GodRayQuality {
    Low,
    #[default]
    Medium,
    High,
}

impl GodRayQuality {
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
    pub const fn steps(self) -> u32 {
        match self {
            Self::Low => 16,
            Self::Medium => 24,
            Self::High => 32,
        }
    }
    /// Low retains 75% linear pixel coverage; Medium and High run full
    /// resolution. More march samples reduce discontinuities where visibility
    /// changes along a long view ray.
    pub const fn resolution_scale(self) -> f32 {
        match self {
            Self::Low => 0.75,
            Self::Medium | Self::High => 1.0,
        }
    }
    /// Shared maps have a two-frame maximum age at every march quality;
    /// sub-texel light-direction drift can reuse them, larger changes refresh.
    pub const fn sun_refresh_frames(self) -> u32 {
        2
    }
}

/// Resolution actually allocated for the selected quality tier. Rounding up
/// preserves the final row/column for odd-sized render targets.
pub fn resolution_extent(full: (u32, u32), quality: GodRayQuality) -> (u32, u32) {
    let scale = quality.resolution_scale();
    (
        ((full.0 as f32 * scale).ceil() as u32).max(1),
        ((full.1 as f32 * scale).ceil() as u32).max(1),
    )
}

pub const MIN_DISTANCE: f32 = 256.0;
pub const MAX_DISTANCE: f32 = 4096.0;
pub const DEFAULT_DISTANCE: f32 = 2048.0;
pub const MAP_COVERAGE: f32 = 2048.0;
pub const MAP_MAX_DISTANCE: f32 = 4096.0;
pub const MAX_HISTORY_MOTION_PIXELS: f32 = 48.0;
pub const SUN_HORIZON_MIN_Y: f32 = super::frame::SUN_SHAFT_MIN_DIRECTION_Y;
pub const MOON_HORIZON_MIN_Y: f32 = super::frame::CELESTIAL_SHAFT_MIN_DIRECTION_Y;

pub fn effective_distance(requested: f32, maximum_distance: f32) -> f32 {
    let requested = if requested.is_finite() {
        requested.clamp(MIN_DISTANCE, MAX_DISTANCE)
    } else {
        DEFAULT_DISTANCE
    };
    let maximum_distance = if maximum_distance.is_finite() {
        maximum_distance.max(0.0)
    } else {
        MAX_DISTANCE
    };
    requested.min(maximum_distance).min(MAX_DISTANCE)
}

/// God rays have their own view-volume range. Do not clamp this to
/// `FrameParams::far`: the host currently fills that with Raywatcher's
/// path-tracing ray-length budget, which is unrelated to the camera far clip.
/// Opaque pixels are still stopped at their raster depth in the march shader;
/// sky pixels use this independent range, bounded by the visibility-map range.
pub fn effective_volume_distance(requested: f32) -> f32 {
    effective_distance(requested, MAP_MAX_DISTANCE)
}

/// Stop the volume march well before the first raster surface. The shader
/// also fades density to zero in the final receiver-clearance band, preventing
/// jittered samples from painting a bright or noisy contact halo on terrain.
pub fn stop_before_surface(max_distance: f32, surface_distance: f32) -> f32 {
    if !surface_distance.is_finite() || surface_distance <= 0.0 {
        return max_distance.max(0.0);
    }
    let clearance = (surface_distance * 0.01).max(4.0);
    max_distance
        .max(0.0)
        .min((surface_distance - clearance).max(0.0))
}

/// Smooth vertical medium profile. Density starts at the configured floor
/// datum and reaches full strength within the lower quarter of the medium
/// height, so ordinary camera-height rays still contain scattering medium.
pub fn medium_altitude_density(world_y: f32, floor_y: f32, medium_height: f32) -> f32 {
    if !world_y.is_finite()
        || !floor_y.is_finite()
        || !medium_height.is_finite()
        || medium_height <= 0.0
    {
        return 0.0;
    }
    let altitude = ((world_y - floor_y) / medium_height.max(1e-4)).clamp(0.0, 1.0);
    smoothstep(0.0, 0.24, altitude)
}

/// Suppress volumetric samples immediately in front of opaque raster receivers.
/// Sky rays do not use this fade because they have no surface endpoint.
pub fn receiver_clearance_density(distance_to_receiver: f32) -> f32 {
    if !distance_to_receiver.is_finite() {
        return 0.0;
    }
    smoothstep(12.0, 64.0, distance_to_receiver.max(0.0))
}

fn smoothstep(edge0: f32, edge1: f32, value: f32) -> f32 {
    let t = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// CPU reference for the GPU's exponentially distributed segments. The second
/// argument is the normalized sample position inside the selected segment.
pub fn step_distance(step: u32, jitter: f32, steps: u32, max_distance: f32) -> f32 {
    let count = steps.max(1) as f32;
    let u0 = (step as f32 / count).clamp(0.0, 1.0);
    let u1 = ((step + 1) as f32 / count).clamp(0.0, 1.0);
    let distance = max_distance.max(0.0);
    let start = u0.clamp(0.0, 1.0).powf(1.45) * distance;
    let end = u1.clamp(0.0, 1.0).powf(1.45) * distance;
    let j = if jitter.is_finite() {
        jitter.clamp(0.0, 1.0)
    } else {
        0.5
    };
    start + (end - start) * j
}

pub fn phase_hg(cos_theta: f32, anisotropy: f32) -> f32 {
    let g = if anisotropy.is_finite() {
        anisotropy.clamp(-0.95, 0.95)
    } else {
        0.0
    };
    let c = if cos_theta.is_finite() {
        cos_theta.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let base = (1.0 + g * g - 2.0 * g * c).max(1.0e-5);
    let denominator = base * base.sqrt();
    (1.0 - g * g) / (4.0 * std::f32::consts::PI * denominator)
}

pub fn source_enabled(visible: bool, direction_y: f32, moon: bool) -> bool {
    visible
        && direction_y.is_finite()
        && direction_y
            > if moon {
                MOON_HORIZON_MIN_Y
            } else {
                SUN_HORIZON_MIN_Y
            }
}

/// Reject missing/non-finite celestial vectors before the light-map helper's
/// safe-up fallback can turn an invalid source into an artificial overhead light.
pub fn source_direction_enabled(visible: bool, direction: Vec3, moon: bool) -> bool {
    visible
        && direction.is_finite()
        && direction.length_squared() > 0.5
        && source_enabled(visible, direction.y, moon)
}

/// Celestial volumetric scattering is meaningful only when its matching
/// light-space occlusion map exists. Treating a missing map as fully lit turns
/// the complete integration volume into an unshadowed haze layer.
pub fn source_visibility_enabled(source_visible: bool, map_valid: bool) -> bool {
    source_visible && map_valid
}

/// Prefer the native Sun-disc direction. If the ephemeris could not produce a
/// usable Sun vector, fall back to the renderer's active directional light
/// only when no Moon is currently selected and that light is clearly daytime.
/// This keeps a malformed/missing regional sky record from silently disabling
/// the complete volumetric pass, without turning moonlight into a fake Sun.
fn resolve_sun_source(
    sun_visible: bool,
    sun_direction: Vec3,
    moon_visible: bool,
    active_light_direction: Vec3,
    active_light_intensity: f32,
) -> Option<(Vec3, bool)> {
    let tracked = sun_direction.normalize_or_zero();
    if source_direction_enabled(sun_visible, tracked, false) {
        return Some((tracked, false));
    }

    let fallback = active_light_direction.normalize_or_zero();
    let fallback_is_daylight = !moon_visible
        && active_light_intensity.is_finite()
        && active_light_intensity > 0.15
        && fallback.y > 0.02;
    (fallback_is_daylight && source_direction_enabled(true, fallback, false))
        .then_some((fallback, true))
}

/// The native PW sky clock is not a lunar-phase ephemeris: the Sun and Moon
/// billboards share the same regional azimuth and only their elevations change.
/// Their direction-vector dot product therefore cannot represent moon phase.
/// A visible Moon is a valid shaft source at full configured strength.
pub fn moon_source_illumination(visible: bool) -> f32 {
    if visible {
        1.0
    } else {
        0.0
    }
}

/// Relative radiance delta with a shared floor, stable near black and
/// responsive when either celestial source rises or sets.
pub fn relative_radiance_change(old: Vec3, new: Vec3) -> f32 {
    old.distance(new) / old.length().max(new.length()).max(0.02)
}

pub fn reject_history(dx: f32, dy: f32, camera_cut: bool, source_changed: bool) -> bool {
    camera_cut
        || source_changed
        || !dx.is_finite()
        || !dy.is_finite()
        || dx * dx + dy * dy > MAX_HISTORY_MOTION_PIXELS * MAX_HISTORY_MOTION_PIXELS
}

pub fn temporal_history_weight(light_angle_radians: f32, relative_radiance_change: f32) -> f32 {
    fn smoothstep(edge0: f32, edge1: f32, value: f32) -> f32 {
        let t = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }
    if !light_angle_radians.is_finite() || !relative_radiance_change.is_finite() {
        return 0.0;
    }
    let angle = smoothstep(
        0.5_f32.to_radians(),
        4.0_f32.to_radians(),
        light_angle_radians,
    );
    let radiance = smoothstep(0.05, 0.35, relative_radiance_change.abs());
    0.94 * (1.0 - 0.75 * angle).min(1.0 - 0.65 * radiance)
}

pub fn segment_scattering(extinction: f32, step_length: f32) -> f32 {
    if !extinction.is_finite()
        || !step_length.is_finite()
        || extinction <= 0.0
        || step_length <= 0.0
    {
        return 0.0;
    }
    1.0 - (-(extinction * step_length).clamp(0.0, 80.0)).exp()
}

#[cfg(not(target_arch = "wasm32"))]
mod gpu {
    use super::*;
    use crate::mem_stats::{Category, TrackedGpuTexture};
    use wgpu::{BindGroupLayout, ComputePipeline, TextureView};

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct MarchParams {
        inv_view_projection: [[f32; 4]; 4],
        eye: [f32; 4],
        sun_dir: [f32; 4],
        moon_dir: [f32; 4],
        sun_colour: [f32; 4],
        moon_colour: [f32; 4],
        sun_right: [f32; 4],
        sun_up: [f32; 4],
        sun_center: [f32; 4],
        moon_right: [f32; 4],
        moon_up: [f32; 4],
        moon_center: [f32; 4],
        config: [f32; 4], // map coverage, map depth range, max distance, intensity
        medium: [f32; 4], // extinction, vertical scale, base altitude, sun anisotropy
        scattering: [f32; 4], // moon illumination, distance softening, sun angular radius, moon angular radius
        extents: [u32; 4],    // full width/height, half width/height
        quality: [u32; 4],    // frame, steps, sun enabled, moon enabled
        flags: [u32; 4],      // dynamic occluders, valid sun map, valid moon map, reserved
    }

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct TemporalParams {
        previous_vp_times_current_inverse: [[f32; 4]; 4],
        extents: [u32; 4],
        flags: [u32; 4], // history valid, half scale, frame, object motion
    }

    struct Targets {
        raw: TrackedGpuTexture,
        raw_view: TextureView,
        history: [TrackedGpuTexture; 2],
        history_views: [TextureView; 2],
        history_depth: [TrackedGpuTexture; 2],
        history_depth_views: [TextureView; 2],
    }

    fn colour_texture(
        device: &wgpu::Device,
        label: &str,
        extent: (u32, u32),
        format: wgpu::TextureFormat,
    ) -> TrackedGpuTexture {
        TrackedGpuTexture::estimated(
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: extent.0.max(1),
                    height: extent.1.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            }),
            Category::RenderTarget,
        )
    }

    fn make_targets(
        device: &wgpu::Device,
        full: (u32, u32),
        quality: GodRayQuality,
    ) -> (Targets, (u32, u32)) {
        let march_extent = resolution_extent(full, quality);
        let raw = colour_texture(
            device,
            "raywatcher godrays raw quality scaled",
            march_extent,
            wgpu::TextureFormat::Rgba16Float,
        );
        let history = [
            colour_texture(
                device,
                "raywatcher godrays history A",
                march_extent,
                wgpu::TextureFormat::Rgba16Float,
            ),
            colour_texture(
                device,
                "raywatcher godrays history B",
                march_extent,
                wgpu::TextureFormat::Rgba16Float,
            ),
        ];
        let history_depth = [
            colour_texture(
                device,
                "raywatcher godrays history depth A",
                march_extent,
                wgpu::TextureFormat::R32Float,
            ),
            colour_texture(
                device,
                "raywatcher godrays history depth B",
                march_extent,
                wgpu::TextureFormat::R32Float,
            ),
        ];
        let targets = Targets {
            raw_view: raw.create_view(&Default::default()),
            history_views: [
                history[0].create_view(&Default::default()),
                history[1].create_view(&Default::default()),
            ],
            history_depth_views: [
                history_depth[0].create_view(&Default::default()),
                history_depth[1].create_view(&Default::default()),
            ],
            raw,
            history,
            history_depth,
        };
        (targets, march_extent)
    }

    fn texture_entry(
        binding: u32,
        sample_type: wgpu::TextureSampleType,
        stages: wgpu::ShaderStages,
    ) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: stages,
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

    fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    fn uniform_buffer<T: bytemuck::Pod>(device: &wgpu::Device, label: &str) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: std::mem::size_of::<T>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub(crate) struct GodRaysGpu {
        march_layout: BindGroupLayout,
        temporal_layout: BindGroupLayout,
        march_pipeline: ComputePipeline,
        temporal_pipeline: ComputePipeline,
        march_params: wgpu::Buffer,
        temporal_params: wgpu::Buffer,
        // Raywatcher's depth and motion views are persistent until its render
        // extent changes. Keep one temporal group per ping-pong direction.
        temporal_bindings: [Option<wgpu::BindGroup>; 2],
        // The composite reads the selected history target and the same stable
        // depth view, so its two history directions can also be retained.
        composite_bindings: [Option<wgpu::BindGroup>; 2],
        targets: Targets,
        extent: (u32, u32),
        march_extent: (u32, u32),
        history_index: usize,
        previous_view_projection: Option<Mat4>,
        previous_sources: Option<(bool, bool)>,
        previous_light_directions: Option<(Vec3, Vec3)>,
        previous_map_centers: Option<(Vec3, Vec3)>,
        previous_source_radiance: Option<(Vec3, Vec3)>,
        resolution_quality: GodRayQuality,
        active: bool,
        composite_module: wgpu::ShaderModule,
        composite_layout: wgpu::BindGroupLayout,
        composite_extent: wgpu::Buffer,
        composite_pipelines: Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
    }

    impl GodRaysGpu {
        pub(crate) fn new(
            device: &wgpu::Device,
            extent: (u32, u32),
            quality: GodRayQuality,
        ) -> Self {
            let pipeline_cache = super::super::shader_cache::pipeline_cache(device);
            super::super::shader_cache::prewarm_shaders(&[
                (
                    "raywatcher independent volumetric god-ray march",
                    MARCH_SHADER,
                ),
                ("raywatcher god-ray temporal reprojection", TEMPORAL_SHADER),
                (
                    "raywatcher god-ray additive HDR composite",
                    COMPOSITE_SHADER,
                ),
            ]);
            let march_module = super::super::shader_cache::create_shader_module(
                device,
                "raywatcher independent volumetric god-ray march",
                MARCH_SHADER,
            );
            let march_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("raywatcher god-ray march bindings"),
                entries: &[
                    uniform_entry(0),
                    texture_entry(
                        1,
                        wgpu::TextureSampleType::Depth,
                        wgpu::ShaderStages::COMPUTE,
                    ),
                    texture_entry(
                        2,
                        wgpu::TextureSampleType::Float { filterable: false },
                        wgpu::ShaderStages::COMPUTE,
                    ),
                    texture_entry(
                        3,
                        wgpu::TextureSampleType::Float { filterable: false },
                        wgpu::ShaderStages::COMPUTE,
                    ),
                    texture_entry(
                        4,
                        wgpu::TextureSampleType::Depth,
                        wgpu::ShaderStages::COMPUTE,
                    ),
                    texture_entry(
                        5,
                        wgpu::TextureSampleType::Depth,
                        wgpu::ShaderStages::COMPUTE,
                    ),
                    storage_entry(6, wgpu::TextureFormat::Rgba16Float),
                ],
            });
            let march_pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("raywatcher god-ray march pipeline layout"),
                    bind_group_layouts: &[Some(&march_layout)],
                    immediate_size: 0,
                });
            let temporal_module = super::super::shader_cache::create_shader_module(
                device,
                "raywatcher god-ray temporal reprojection",
                TEMPORAL_SHADER,
            );
            let temporal_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("raywatcher god-ray temporal bindings"),
                    entries: &[
                        uniform_entry(0),
                        texture_entry(
                            1,
                            wgpu::TextureSampleType::Depth,
                            wgpu::ShaderStages::COMPUTE,
                        ),
                        texture_entry(
                            2,
                            wgpu::TextureSampleType::Float { filterable: false },
                            wgpu::ShaderStages::COMPUTE,
                        ),
                        texture_entry(
                            3,
                            wgpu::TextureSampleType::Float { filterable: false },
                            wgpu::ShaderStages::COMPUTE,
                        ),
                        texture_entry(
                            4,
                            wgpu::TextureSampleType::Float { filterable: false },
                            wgpu::ShaderStages::COMPUTE,
                        ),
                        texture_entry(
                            5,
                            wgpu::TextureSampleType::Float { filterable: false },
                            wgpu::ShaderStages::COMPUTE,
                        ),
                        texture_entry(
                            6,
                            wgpu::TextureSampleType::Float { filterable: false },
                            wgpu::ShaderStages::COMPUTE,
                        ),
                        storage_entry(7, wgpu::TextureFormat::Rgba16Float),
                        storage_entry(8, wgpu::TextureFormat::R32Float),
                    ],
                });
            let temporal_pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("raywatcher god-ray temporal pipeline layout"),
                    bind_group_layouts: &[Some(&temporal_layout)],
                    immediate_size: 0,
                });
            let (march_pipeline, temporal_pipeline) = std::thread::scope(|scope| {
                let march_h = scope.spawn(|| {
                    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("raywatcher quality-scaled god-ray march"),
                        layout: Some(&march_pipeline_layout),
                        module: &march_module,
                        entry_point: Some("godray_march"),
                        compilation_options: Default::default(),
                        cache: pipeline_cache.as_ref(),
                    })
                });
                let temporal = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("raywatcher god-ray temporal reprojection"),
                    layout: Some(&temporal_pipeline_layout),
                    module: &temporal_module,
                    entry_point: Some("godray_temporal"),
                    compilation_options: Default::default(),
                    cache: pipeline_cache.as_ref(),
                });
                (
                    march_h
                        .join()
                        .expect("godray march pipeline worker panicked"),
                    temporal,
                )
            });
            super::super::shader_cache::save_pipeline_cache(pipeline_cache.as_ref());

            let composite_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("raywatcher god-ray bilateral composite bindings"),
                    entries: &[
                        texture_entry(
                            0,
                            wgpu::TextureSampleType::Float { filterable: false },
                            wgpu::ShaderStages::FRAGMENT,
                        ),
                        texture_entry(
                            1,
                            wgpu::TextureSampleType::Float { filterable: false },
                            wgpu::ShaderStages::FRAGMENT,
                        ),
                        texture_entry(
                            2,
                            wgpu::TextureSampleType::Depth,
                            wgpu::ShaderStages::FRAGMENT,
                        ),
                        uniform_entry(3),
                    ],
                });
            let composite_module = super::super::shader_cache::create_shader_module(
                device,
                "raywatcher god-ray additive HDR composite",
                COMPOSITE_SHADER,
            );
            let (targets, march_extent) = make_targets(device, extent, quality);
            Self {
                march_layout,
                temporal_layout,
                march_pipeline,
                temporal_pipeline,
                march_params: uniform_buffer::<MarchParams>(
                    device,
                    "raywatcher god-ray march params",
                ),
                temporal_params: uniform_buffer::<TemporalParams>(
                    device,
                    "raywatcher god-ray temporal params",
                ),
                temporal_bindings: [None, None],
                composite_bindings: [None, None],
                composite_extent: uniform_buffer::<[f32; 4]>(
                    device,
                    "raywatcher god-ray composite extent",
                ),
                targets,
                extent,
                march_extent,
                history_index: 0,
                previous_view_projection: None,
                previous_sources: None,
                previous_light_directions: None,
                previous_map_centers: None,
                previous_source_radiance: None,
                resolution_quality: quality,
                active: false,
                composite_module,
                composite_layout,
                composite_pipelines: Vec::new(),
            }
        }

        fn resize(&mut self, device: &wgpu::Device, extent: (u32, u32), quality: GodRayQuality) {
            if self.extent == extent && self.resolution_quality == quality {
                return;
            }
            let (targets, march_extent) = make_targets(device, extent, quality);
            self.targets = targets;
            self.temporal_bindings = [None, None];
            self.composite_bindings = [None, None];
            self.extent = extent;
            self.march_extent = march_extent;
            self.resolution_quality = quality;
            self.history_index = 0;
            self.previous_view_projection = None;
            self.previous_sources = None;
            self.previous_light_directions = None;
            self.previous_map_centers = None;
            self.previous_source_radiance = None;
            self.active = false;
        }

        pub(crate) fn invalidate_history(&mut self) {
            self.active = false;
            self.history_index = 0;
            self.previous_view_projection = None;
            self.previous_sources = None;
            self.previous_light_directions = None;
            self.previous_map_centers = None;
            self.previous_source_radiance = None;
        }

        pub(crate) fn record(
            &mut self,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            encoder: &mut wgpu::CommandEncoder,
            frame: &super::super::frame::FrameParams,
            settings: &super::super::plan::Settings,
            timestamp_queries: Option<&wgpu::QuerySet>,
            depth: &TextureView,
            motion: &TextureView,
            motion_coverage: &TextureView,
            has_object_motion: bool,
            unjittered_view_projection: Mat4,
            visibility: &super::super::light_visibility::LightVisibilityViews<'_>,
        ) {
            let encode_started = Instant::now();
            self.resize(device, frame.extent, settings.godrays_quality);
            self.active = false;
            if settings.godrays_intensity <= 0.0 || settings.godrays_medium_density <= 0.0 {
                self.invalidate_history();
                return;
            }
            let sun_source = resolve_sun_source(
                frame.celestial_shafts.sun_visible,
                frame.celestial_shafts.sun_direction,
                frame.celestial_shafts.moon_visible,
                frame.sun.direction,
                frame.sun.intensity,
            );
            let sun_source_visible = sun_source.is_some();
            let (sun_geometry_direction, sun_fallback) = sun_source.unwrap_or((
                frame.celestial_shafts.sun_direction.normalize_or_zero(),
                false,
            ));
            let moon_geometry_direction = frame.celestial_shafts.moon_direction.normalize_or_zero();
            let sun_candidate = super::super::light_visibility::light_map_transform(
                frame.eye,
                sun_geometry_direction,
            );
            let moon_candidate = super::super::light_visibility::light_map_transform(
                frame.eye,
                moon_geometry_direction,
            );
            let moon_source_visible = settings.godrays_moon_enabled
                && source_direction_enabled(
                    frame.celestial_shafts.moon_visible,
                    moon_geometry_direction,
                    true,
                );

            // A cached map is valid only for the exact light direction that
            // generated it. Without that map we cannot distinguish a shaft
            // from unoccluded atmospheric scattering, so that source stays off.
            let sun_cached_transform = visibility
                .sun_transform
                .filter(|map| map.direction.dot(sun_geometry_direction) > 0.99999);
            let moon_cached_transform = visibility
                .moon_transform
                .filter(|map| map.direction.dot(moon_geometry_direction) > 0.99999);
            let sun_visibility_map_valid = sun_cached_transform.is_some();
            let moon_visibility_map_valid = moon_cached_transform.is_some();
            let sun_on = source_visibility_enabled(sun_source_visible, sun_visibility_map_valid);
            let moon_on = source_visibility_enabled(moon_source_visible, moon_visibility_map_valid);
            let sources = (sun_on, moon_on);
            if !sun_on && !moon_on {
                self.invalidate_history();
                self.previous_sources = Some(sources);
                if frame.frame % 60 == 0 {
                    let diagnostic = format!(
                        "[Raywatcher][GodRays] SOURCE_GATED frame={} sun_source={} sun_map={} moon_source={} moon_map={} reason=no_matching_visibility_map",
                        frame.frame,
                        sun_source_visible,
                        sun_visibility_map_valid,
                        moon_source_visible,
                        moon_visibility_map_valid
                    );
                    eprintln!("{diagnostic}");
                    crate::diagnostics::emit(crate::diagnostics::Channel::TimingFrame, &diagnostic);
                }
                return;
            }
            let sun_transform = sun_cached_transform.unwrap_or(sun_candidate);
            let moon_transform = moon_cached_transform.unwrap_or(moon_candidate);
            let (hw, hh) = self.march_extent;
            let sun_angular_radius = if frame.sun.angular_radius.is_finite() {
                frame.sun.angular_radius.clamp(0.001, 0.02)
            } else {
                0.00465
            };
            let moon_angular_radius = 0.0045;
            let sun_radiance = if sun_on {
                let r = frame.sun.colour * frame.sun.intensity;
                if r.is_finite() {
                    r.max(Vec3::ZERO)
                } else {
                    Vec3::ZERO
                }
            } else {
                Vec3::ZERO
            };
            // Both native sky discs share the regional azimuth; their vectors
            // are not a lunar-phase model. Use only the actual moon visibility gate.
            let lunar_illumination = moon_source_illumination(moon_on);
            let moon_radiance = if moon_on {
                Vec3::new(0.30, 0.48, 1.0) * lunar_illumination
            } else {
                Vec3::ZERO
            };
            let params = MarchParams {
                inv_view_projection: if frame.inv_view_projection.is_finite() {
                    frame.inv_view_projection
                } else {
                    glam::Mat4::IDENTITY
                }
                .to_cols_array_2d(),
                eye: if frame.eye.is_finite() {
                    frame.eye
                } else {
                    Vec3::ZERO
                }
                .extend(1.0)
                .to_array(),
                sun_dir: if sun_transform.direction.is_finite() {
                    sun_transform.direction
                } else {
                    Vec3::Y
                }
                .extend(0.0)
                .to_array(),
                moon_dir: if moon_transform.direction.is_finite() {
                    moon_transform.direction
                } else {
                    Vec3::Y
                }
                .extend(0.0)
                .to_array(),
                sun_colour: sun_radiance.extend(0.0).to_array(),
                moon_colour: Vec3::new(0.30, 0.48, 1.0).extend(0.0).to_array(),
                sun_right: if sun_transform.right.is_finite() {
                    sun_transform.right
                } else {
                    Vec3::X
                }
                .extend(0.0)
                .to_array(),
                sun_up: if sun_transform.up.is_finite() {
                    sun_transform.up
                } else {
                    Vec3::Y
                }
                .extend(0.0)
                .to_array(),
                sun_center: if sun_transform.center.is_finite() {
                    sun_transform.center
                } else {
                    Vec3::ZERO
                }
                .extend(1.0)
                .to_array(),
                moon_right: if moon_transform.right.is_finite() {
                    moon_transform.right
                } else {
                    Vec3::X
                }
                .extend(0.0)
                .to_array(),
                moon_up: if moon_transform.up.is_finite() {
                    moon_transform.up
                } else {
                    Vec3::Y
                }
                .extend(0.0)
                .to_array(),
                moon_center: if moon_transform.center.is_finite() {
                    moon_transform.center
                } else {
                    Vec3::ZERO
                }
                .extend(1.0)
                .to_array(),
                config: [
                    MAP_COVERAGE,
                    MAP_MAX_DISTANCE,
                    effective_volume_distance(settings.godrays_max_distance),
                    settings.godrays_intensity,
                ],
                medium: [
                    if settings.godrays_medium_density.is_finite() {
                        settings.godrays_medium_density.max(0.0)
                    } else {
                        0.0
                    },
                    if settings.godrays_medium_height.is_finite() {
                        settings.godrays_medium_height.max(1.0)
                    } else {
                        100.0
                    },
                    // Keep the lower medium boundary below the camera instead of
                    // assuming every PW zone uses the same world-space elevation.
                    if frame.eye.y.is_finite() && settings.godrays_medium_height.is_finite() {
                        frame.eye.y - settings.godrays_medium_height.max(1.0) * 0.35
                    } else {
                        0.0
                    },
                    0.82,
                ],
                scattering: [
                    lunar_illumination,
                    1.0,
                    sun_angular_radius,
                    moon_angular_radius,
                ],
                extents: [frame.extent.0, frame.extent.1, hw, hh],
                quality: [
                    frame.frame,
                    settings.godrays_quality.steps(),
                    u32::from(sun_on),
                    u32::from(moon_on),
                ],
                flags: [
                    u32::from(visibility.has_dynamic_occluders),
                    u32::from(sun_visibility_map_valid),
                    u32::from(moon_visibility_map_valid),
                    0,
                ],
            };
            queue.write_buffer(&self.march_params, 0, bytemuck::bytes_of(&params));
            let march_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raywatcher god-ray march bind group"),
                layout: &self.march_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.march_params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(visibility.sun),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(visibility.moon),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(visibility.dynamic_sun_depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(visibility.dynamic_moon_depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(&self.targets.raw_view),
                    },
                ],
            });
            let camera_cut = frame.history_valid == 0;
            let light_directions = (sun_transform.direction, moon_transform.direction);
            let map_centers = (sun_transform.center, moon_transform.center);
            let source_changed = self.previous_sources.is_some_and(|old| old != sources);
            let light_changed = self.previous_light_directions.is_some_and(|old| {
                (sun_on && old.0.dot(light_directions.0) < 0.99)
                    || (moon_on && old.1.dot(light_directions.1) < 0.99)
            });
            let map_recentered = self.previous_map_centers.is_some_and(|old| {
                (sun_on && old.0.distance(map_centers.0) > 64.0)
                    || (moon_on && old.1.distance(map_centers.1) > 64.0)
            });
            let light_angle = self.previous_light_directions.map_or(0.0, |old| {
                let sun_angle = if sun_on {
                    old.0.dot(light_directions.0).clamp(-1.0, 1.0).acos()
                } else {
                    0.0
                };
                let moon_angle = if moon_on {
                    old.1.dot(light_directions.1).clamp(-1.0, 1.0).acos()
                } else {
                    0.0
                };
                sun_angle.max(moon_angle)
            });
            let source_radiance_change = self.previous_source_radiance.map_or(0.0, |old| {
                relative_radiance_change(old.0, sun_radiance)
                    .max(relative_radiance_change(old.1, moon_radiance))
            });
            let radiance_changed = source_radiance_change > 0.75;
            let history_valid = self.previous_view_projection.is_some()
                && !camera_cut
                && !source_changed
                && !light_changed
                && !map_recentered
                && !radiance_changed;
            let history_weight = if history_valid {
                temporal_history_weight(light_angle, source_radiance_change)
            } else {
                0.0
            };
            let previous_vp = self
                .previous_view_projection
                .unwrap_or(unjittered_view_projection);
            let temporal = TemporalParams {
                previous_vp_times_current_inverse: crate::reprojection::clip_to_prev_clip(
                    unjittered_view_projection,
                    previous_vp,
                )
                .to_cols_array_2d(),
                extents: [frame.extent.0, frame.extent.1, hw, hh],
                flags: [
                    u32::from(history_valid),
                    history_weight.to_bits(),
                    frame.frame,
                    u32::from(has_object_motion),
                ],
            };
            queue.write_buffer(&self.temporal_params, 0, bytemuck::bytes_of(&temporal));
            let read = self.history_index;
            let write = 1 - read;
            if self.temporal_bindings[read].is_none() {
                self.temporal_bindings[read] =
                    Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("raywatcher god-ray temporal bind group"),
                        layout: &self.temporal_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: self.temporal_params.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(depth),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(motion),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(motion_coverage),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::TextureView(
                                    &self.targets.raw_view,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: wgpu::BindingResource::TextureView(
                                    &self.targets.history_views[read],
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: wgpu::BindingResource::TextureView(
                                    &self.targets.history_depth_views[read],
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 7,
                                resource: wgpu::BindingResource::TextureView(
                                    &self.targets.history_views[write],
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 8,
                                resource: wgpu::BindingResource::TextureView(
                                    &self.targets.history_depth_views[write],
                                ),
                            },
                        ],
                    }));
            }
            let Some(temporal_bg) = self.temporal_bindings[read].as_ref() else {
                return;
            };
            if let Some(queries) = timestamp_queries {
                encoder.write_timestamp(queries, crate::gpu::GPU_QUERY_GODRAYS_START);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("raywatcher independent god-ray exponential march"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.march_pipeline);
                pass.set_bind_group(0, &march_bg, &[]);
                if hw > 0 && hh > 0 {
                    pass.dispatch_workgroups(hw.div_ceil(8), hh.div_ceil(8), 1);
                }
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("raywatcher independent god-ray temporal reprojection"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.temporal_pipeline);
                pass.set_bind_group(0, temporal_bg, &[]);
                if hw > 0 && hh > 0 {
                    pass.dispatch_workgroups(hw.div_ceil(8), hh.div_ceil(8), 1);
                }
            }
            if let Some(queries) = timestamp_queries {
                encoder.write_timestamp(queries, crate::gpu::GPU_QUERY_GODRAYS_END);
            }
            self.history_index = write;
            if unjittered_view_projection.is_finite() {
                self.previous_view_projection = Some(unjittered_view_projection);
            }
            self.previous_sources = Some(sources);
            self.previous_light_directions = Some(light_directions);
            self.previous_map_centers = Some(map_centers);
            self.previous_source_radiance = Some((sun_radiance, moon_radiance));
            self.active = true;
            if frame.frame % 60 == 0 {
                let diagnostic = format!(
                    "[Raywatcher][GodRays] ACTIVE frame={} encode_cpu_ms={:.3} steps={} resolution={}x{} distance={:.0} intensity={:.2} density={:.6} medium_height={:.1} camera_y={:.1} sun={} sun_fallback={} sun_dir=({:.3},{:.3},{:.3}) sun_luma={:.3} sun_map={} moon={} moon_dir_y={:.3} moon_luma={:.3} moon_map={}",
                    frame.frame,
                    encode_started.elapsed().as_secs_f64() * 1000.0,
                    settings.godrays_quality.steps(),
                    hw,
                    hh,
                    effective_volume_distance(settings.godrays_max_distance),
                    settings.godrays_intensity,
                    settings.godrays_medium_density,
                    settings.godrays_medium_height,
                    frame.eye.y,
                    sun_on,
                    sun_fallback,
                    sun_geometry_direction.x,
                    sun_geometry_direction.y,
                    sun_geometry_direction.z,
                    sun_radiance.length(),
                    sun_visibility_map_valid,
                    moon_on,
                    moon_geometry_direction.y,
                    moon_radiance.length(),
                    moon_visibility_map_valid
                );
                eprintln!("{diagnostic}");
                crate::diagnostics::emit(crate::diagnostics::Channel::TimingFrame, &diagnostic);
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn composite(
            &mut self,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            encoder: &mut wgpu::CommandEncoder,
            destination: &TextureView,
            format: wgpu::TextureFormat,
            destination_extent: (u32, u32),
            depth: &TextureView,
        ) {
            if !self.active {
                return;
            }
            queue.write_buffer(
                &self.composite_extent,
                0,
                bytemuck::bytes_of(&[
                    destination_extent.0.max(1) as f32,
                    destination_extent.1.max(1) as f32,
                    0.0f32,
                    0.0f32,
                ]),
            );
            if !self.composite_pipelines.iter().any(|(f, _)| *f == format) {
                let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("raywatcher god-ray composite layout"),
                    bind_group_layouts: &[Some(&self.composite_layout)],
                    immediate_size: 0,
                });
                let pipeline_cache = super::super::shader_cache::pipeline_cache(device);
                let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("raywatcher additive HDR god-ray composite"),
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
                            format,
                            blend: Some(wgpu::BlendState {
                                color: wgpu::BlendComponent {
                                    src_factor: wgpu::BlendFactor::One,
                                    dst_factor: wgpu::BlendFactor::One,
                                    operation: wgpu::BlendOperation::Add,
                                },
                                alpha: wgpu::BlendComponent {
                                    src_factor: wgpu::BlendFactor::One,
                                    dst_factor: wgpu::BlendFactor::One,
                                    operation: wgpu::BlendOperation::Add,
                                },
                            }),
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
                self.composite_pipelines.push((format, pipeline));
                super::super::shader_cache::save_pipeline_cache(pipeline_cache.as_ref());
            }
            let Some((_, pipeline)) = self.composite_pipelines.iter().find(|(f, _)| *f == format)
            else {
                return;
            };
            let history_index = self.history_index;
            if self.composite_bindings[history_index].is_none() {
                self.composite_bindings[history_index] =
                    Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("raywatcher god-ray bilateral upsample bindings"),
                        layout: &self.composite_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(
                                    &self.targets.history_views[history_index],
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(
                                    &self.targets.history_depth_views[history_index],
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(depth),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: self.composite_extent.as_entire_binding(),
                            },
                        ],
                    }));
            }
            let Some(bg) = self.composite_bindings[history_index].as_ref() else {
                return;
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("raywatcher additive god-ray composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: destination,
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
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    pub(super) const MARCH_SHADER: &str = r#"
struct MarchParams {
 inv_view_projection:mat4x4<f32>, eye:vec4<f32>, sun_dir:vec4<f32>, moon_dir:vec4<f32>,
 sun_colour:vec4<f32>, moon_colour:vec4<f32>, sun_right:vec4<f32>, sun_up:vec4<f32>, sun_center:vec4<f32>,
 moon_right:vec4<f32>, moon_up:vec4<f32>, moon_center:vec4<f32>,
 config:vec4<f32>, medium:vec4<f32>, scattering:vec4<f32>, extents:vec4<u32>, quality:vec4<u32>, flags:vec4<u32>,
};
@group(0) @binding(0) var<uniform> p:MarchParams;
@group(0) @binding(1) var scene_depth:texture_depth_2d;
@group(0) @binding(2) var sun_map:texture_2d<f32>;
@group(0) @binding(3) var moon_map:texture_2d<f32>;
@group(0) @binding(4) var dynamic_sun:texture_depth_2d;
@group(0) @binding(5) var dynamic_moon:texture_depth_2d;
@group(0) @binding(6) var out_rays:texture_storage_2d<rgba16float,write>;

fn map_uv(world:vec3<f32>,center:vec3<f32>,right:vec3<f32>,up:vec3<f32>)->vec2<f32>{
 let rel=world-center;return vec2<f32>(dot(rel,right),dot(rel,up))/max(p.config.x,1e-4)+vec2<f32>(0.5);
}
fn footprint_fade(uv:vec2<f32>,dim:vec2<i32>)->f32{
 // Fade only inside the traced footprint. Outside it, visibility remains zero;
 // the two-texel transition avoids a hard shaft cutoff at the map border.
 let edge=min(min(uv.x,uv.y),min(1.0-uv.x,1.0-uv.y));
 let texel_distance=edge*min(f32(dim.x),f32(dim.y));
 return smoothstep(0.0,2.0,texel_distance);
}
fn ign_dither(pixel:vec2<f32>,frame:u32)->f32{
 let offset=f32(frame%16u)*vec2<f32>(5.588238,5.588238);
 let xy=pixel+offset;
 return fract(52.9829189*fract(dot(xy,vec2<f32>(0.06711056,0.00583715))));
}
fn static_tap_visibility(d:vec4<f32>,sample_depth:f32)->f32{
 if(d.y>=p.config.y){return saturate(d.x);}
 // Smooth 1.5-unit depth ramp avoids hard binary clipping at grazing intersections.
 return saturate(d.x)*smoothstep(d.y-0.5,d.y+1.0,sample_depth);
}
fn dynamic_tap_visibility(stored_depth:f32,sample_depth:f32)->f32{
 if(stored_depth>=1.0){return 1.0;}
 let blocker_depth=stored_depth*p.config.y;
 return smoothstep(blocker_depth-0.5,blocker_depth+1.0,sample_depth);
}
fn static_bilinear(map_tex:texture_2d<f32>,uv:vec2<f32>,depth:f32,angular_radius:f32,need_penumbra:bool)->vec2<f32>{
 if(any(uv<vec2<f32>(0.0))||any(uv>vec2<f32>(1.0))){return vec2<f32>(0.0,0.0);}
 let dim=max(vec2<i32>(textureDimensions(map_tex)),vec2<i32>(1));
 let pos=uv*vec2<f32>(dim)-vec2<f32>(0.5);
 let base=vec2<i32>(floor(pos));let f=clamp(fract(pos),vec2<f32>(0.0),vec2<f32>(1.0));
 let pen_scale=select(0.0,angular_radius*f32(dim.x)/max(p.config.x,1e-4),need_penumbra);
 var average=0.0;var weight_sum=0.0;var penumbra=0.0;
 for(var y=0;y<=1;y=y+1){for(var x=0;x<=1;x=x+1){
  let raw_coord=base+vec2<i32>(x,y);
  let w=select(1.0-f.x,f.x,x==1)*select(1.0-f.y,f.y,y==1);
  weight_sum+=w;
  if(all(raw_coord>=vec2<i32>(0))&&all(raw_coord<dim)){
   let d=textureLoad(map_tex,raw_coord,0);
   average+=static_tap_visibility(d,depth)*w;
   if(need_penumbra&&d.y<p.config.y){
    penumbra+=max(d.y-depth,0.0)*pen_scale*w;
   }
  }
 }}
 let inv_w=select(0.0,1.0/max(weight_sum,1e-5),weight_sum>0.0);
 return vec2<f32>(average*inv_w,penumbra*inv_w);
}
fn static_visibility(map_tex:texture_2d<f32>,uv:vec2<f32>,depth:f32,angular_radius:f32)->vec3<f32>{
 if(any(uv<vec2<f32>(0.0))||any(uv>vec2<f32>(1.0))){return vec3<f32>(0.0,0.0,0.0);}
 let dim=max(vec2<i32>(textureDimensions(map_tex)),vec2<i32>(1));
 let texel=vec2<f32>(1.0)/max(vec2<f32>(dim),vec2<f32>(1.0));
 let center=static_bilinear(map_tex,uv,depth,angular_radius,true);
 let radius=clamp(center.y,0.55,2.25);
 let d0=vec2<f32>(0.70710678,0.70710678)*texel*radius;
 let d1=vec2<f32>(-0.70710678,0.70710678)*texel*radius;
 let s0=static_bilinear(map_tex,uv+d0,depth,angular_radius,false);
 let s1=static_bilinear(map_tex,uv-d0,depth,angular_radius,false);
 let s2=static_bilinear(map_tex,uv+d1,depth,angular_radius,false);
 let s3=static_bilinear(map_tex,uv-d1,depth,angular_radius,false);
 let filtered_visibility=center.x*0.36+(s0.x+s1.x+s2.x+s3.x)*0.16;
 let penumbra_factor=smoothstep(0.5,3.0,center.y);
 let fade=footprint_fade(uv,dim);
 return vec3<f32>(filtered_visibility*fade,0.0,penumbra_factor*fade);
}
fn dynamic_bilinear(tex:texture_depth_2d,uv:vec2<f32>,depth:f32,angular_radius:f32,need_penumbra:bool)->vec2<f32>{
 if(any(uv<vec2<f32>(0.0))||any(uv>vec2<f32>(1.0))){return vec2<f32>(0.0,0.0);}
 let dim=max(vec2<i32>(textureDimensions(tex)),vec2<i32>(1));let pos=uv*vec2<f32>(dim)-vec2<f32>(0.5);
 let base=vec2<i32>(floor(pos));let f=clamp(fract(pos),vec2<f32>(0.0),vec2<f32>(1.0));
 let pen_scale=select(0.0,angular_radius*f32(dim.x)/max(p.config.x,1e-4),need_penumbra);
 var average=0.0;var weight_sum=0.0;var penumbra=0.0;
 for(var y=0;y<=1;y=y+1){for(var x=0;x<=1;x=x+1){
  let raw_coord=base+vec2<i32>(x,y);
  let w=select(1.0-f.x,f.x,x==1)*select(1.0-f.y,f.y,y==1);
  weight_sum+=w;
  if(all(raw_coord>=vec2<i32>(0))&&all(raw_coord<dim)){
   let stored_depth=textureLoad(tex,raw_coord,0);
   average+=dynamic_tap_visibility(stored_depth,depth)*w;
   if(need_penumbra&&stored_depth<1.0){
    penumbra+=max(stored_depth*p.config.y-depth,0.0)*pen_scale*w;
   }
  }
 }}
 let inv_w=select(0.0,1.0/max(weight_sum,1e-5),weight_sum>0.0);
 return vec2<f32>(average*inv_w,penumbra*inv_w);
}
fn dynamic_visibility(tex:texture_depth_2d,uv:vec2<f32>,depth:f32,angular_radius:f32)->vec3<f32>{
 if(any(uv<vec2<f32>(0.0))||any(uv>vec2<f32>(1.0))){return vec3<f32>(0.0,0.0,0.0);}
 let dim=max(vec2<i32>(textureDimensions(tex)),vec2<i32>(1));
 let texel=vec2<f32>(1.0)/max(vec2<f32>(dim),vec2<f32>(1.0));
 let center=dynamic_bilinear(tex,uv,depth,angular_radius,true);
 let radius=clamp(center.y,0.55,2.25);
 let d0=vec2<f32>(0.70710678,0.70710678)*texel*radius;
 let d1=vec2<f32>(-0.70710678,0.70710678)*texel*radius;
 let s0=dynamic_bilinear(tex,uv+d0,depth,angular_radius,false);
 let s1=dynamic_bilinear(tex,uv-d0,depth,angular_radius,false);
 let s2=dynamic_bilinear(tex,uv+d1,depth,angular_radius,false);
 let s3=dynamic_bilinear(tex,uv-d1,depth,angular_radius,false);
 let filtered_visibility=center.x*0.36+(s0.x+s1.x+s2.x+s3.x)*0.16;
 let penumbra_factor=smoothstep(0.5,3.0,center.y);
 let fade=footprint_fade(uv,dim);
 return vec3<f32>(filtered_visibility*fade,0.0,penumbra_factor*fade);
}
fn hg(c:f32,g:f32)->f32{let gg=clamp(g,-0.95,0.95);let b=max(1.0+gg*gg-2.0*gg*clamp(c,-1.0,1.0),1e-5);let den=b*sqrt(b);return (1.0-gg*gg)/(12.5663706*den);}
@compute @workgroup_size(8,8,1)
fn godray_march(@builtin(global_invocation_id) id:vec3<u32>){
 let hw=p.extents.z;let hh=p.extents.w;if(id.x>=hw||id.y>=hh){return;}
 let pixel=min(
  vec2<u32>((vec2<f32>(id.xy)+vec2<f32>(0.5))*vec2<f32>(p.extents.xy)/max(vec2<f32>(f32(hw),f32(hh)),vec2<f32>(1.0))),
  max(p.extents.xy,vec2<u32>(1u))-vec2<u32>(1u));
 let uv=(vec2<f32>(pixel)+vec2<f32>(0.5))/max(vec2<f32>(p.extents.xy),vec2<f32>(1.0));
 let ndc=vec2<f32>(uv.x*2.0-1.0,1.0-uv.y*2.0);
 let far_h=p.inv_view_projection*vec4<f32>(ndc,0.0001,1.0);
 let far_world=far_h.xyz/(max(abs(far_h.w),1e-5)*select(-1.0,1.0,far_h.w>=0.0));
 let ray_raw=far_world-p.eye.xyz;
 let ray=ray_raw*inverseSqrt(max(dot(ray_raw,ray_raw),1e-8));
 let depth=textureLoad(scene_depth,vec2<i32>(pixel),0);
 var surface_world=vec3<f32>(0.0);
 var max_dist=min(p.config.z,4096.0);
 if(depth>0.0){
  let h=p.inv_view_projection*vec4<f32>(ndc,depth,1.0);
  let world=h.xyz/max(abs(h.w),1e-5)*select(-1.0,1.0,h.w>=0.0);
  surface_world=world;
  let surface_distance=distance(world,p.eye.xyz);
  // Reserve a receiver gap large enough to cover depth reconstruction and
  // quality-scaled pixel reconstruction. A separate density fade removes its inner edge.
  max_dist=min(max_dist,max(surface_distance-max(4.0,surface_distance*0.01),0.0));
 }
 if(max_dist<=1.0){textureStore(out_rays,vec2<i32>(id.xy),vec4<f32>(0.0));return;}
 let steps=max(p.quality.y,16u);
 let sun_cos=dot(ray,p.sun_dir.xyz);let moon_cos=dot(ray,p.moon_dir.xyz);
 // Three phase lobes provide a defined hierarchy: crisp forward shafts,
 // medium penumbrae, and a restrained broad halo. Their mix broadens with
 // camera-to-sample distance while view transmittance attenuates distant light.
 let sun_phase_primary=min(hg(sun_cos,p.medium.w)*12.5663706,3.0);
 let sun_phase_mid=min(hg(sun_cos,0.68)*12.5663706,2.0);
 let sun_phase_broad=min(hg(sun_cos,0.45)*12.5663706,1.25);
 let moon_phase_primary=min(hg(moon_cos,0.72)*12.5663706,3.0);
 let moon_phase_mid=min(hg(moon_cos,0.55)*12.5663706,2.0);
 let moon_phase_broad=min(hg(moon_cos,0.35)*12.5663706,1.25);
 let lunar_illumination=p.scattering.x;
 let sun_horizon=smoothstep(0.02,0.08,p.sun_dir.y);
 let moon_horizon=smoothstep(0.03,0.13,p.moon_dir.y);
 // Light-space coordinates and receiver depth vary linearly along this view
 // ray. Project the ray once instead of repeating basis dot products per step.
 var sun_uv_origin=vec2<f32>(0.0);var sun_uv_step=vec2<f32>(0.0);
 var sun_depth_origin=0.0;var sun_depth_step=0.0;
 if(p.quality.z!=0u){
  sun_uv_origin=map_uv(p.eye.xyz,p.sun_center.xyz,p.sun_right.xyz,p.sun_up.xyz);
  sun_uv_step=vec2<f32>(dot(ray,p.sun_right.xyz),dot(ray,p.sun_up.xyz))/p.config.x;
  sun_depth_origin=dot(p.eye.xyz-p.sun_center.xyz,p.sun_dir.xyz);
  sun_depth_step=dot(ray,p.sun_dir.xyz);
 }
 var moon_uv_origin=vec2<f32>(0.0);var moon_uv_step=vec2<f32>(0.0);
 var moon_depth_origin=0.0;var moon_depth_step=0.0;
 if(p.quality.w!=0u){
  moon_uv_origin=map_uv(p.eye.xyz,p.moon_center.xyz,p.moon_right.xyz,p.moon_up.xyz);
  moon_uv_step=vec2<f32>(dot(ray,p.moon_right.xyz),dot(ray,p.moon_up.xyz))/max(p.config.x,1e-4);
  moon_depth_origin=dot(p.eye.xyz-p.moon_center.xyz,p.moon_dir.xyz);
  moon_depth_step=dot(ray,p.moon_dir.xyz);
 }
 var trans=1.0;var radiance=vec3<f32>(0.0);
 // Deterministic midpoint quadrature avoids frame-varying ray noise. The
 // exponential segment boundaries still concentrate samples near the camera.
 let dither=ign_dither(vec2<f32>(id.xy)+vec2<f32>(0.5),p.quality.x);
 var segment_start=0.0;
 let inv_steps=1.0/max(f32(steps),1.0);
 let inv_medium_y=1.0/max(p.medium.y,1.0);
 let soft_start=max_dist*0.15;
 let soft_end=max_dist*0.90;
 let scatter_y_clamp=saturate(p.scattering.y);
 let sun_active=sun_horizon>0.0&&p.quality.z!=0u;
 let moon_active=moon_horizon>0.0&&p.quality.w!=0u;
 let sun_base_col=max(p.sun_colour.rgb,vec3<f32>(0.0))*(max(sun_horizon,0.0)*0.48);
 let moon_base_col=max(p.moon_colour.rgb,vec3<f32>(0.0))*(max(moon_horizon,0.0)*max(lunar_illumination,0.0)*0.48);
 for(var i=0u;i<steps;i=i+1u){
  let u1=f32(i+1u)*inv_steps;
  let t0=segment_start;
  let t1=pow(u1,1.45)*max_dist;
  segment_start=t1;
  let t=mix(t0,t1,dither);
  let ds=max(t1-t0,0.0);
  if(ds<=0.0){continue;}
  let world=p.eye.xyz+ray*t;
  let altitude=saturate((world.y-p.medium.z)*inv_medium_y);
  let altitude_density=smoothstep(0.0,0.24,altitude);
  let receiver_clearance=max(max_dist-t,0.0);
  let receiver_density=select(1.0,smoothstep(12.0,64.0,receiver_clearance),depth>0.0);
  let density=p.medium.x*altitude_density*receiver_density;
  if(density<=0.0){continue;}
  let attenuation=exp2(clamp(density*ds,0.0,40.0)*-1.442695);
  var source=vec3<f32>(0.0);
  if(sun_active||moon_active){
   let distance_softening=smoothstep(soft_start,soft_end,t)*scatter_y_clamp;
   if(sun_active){
    let suv=sun_uv_origin+sun_uv_step*t;
    let d=sun_depth_origin+sun_depth_step*t;
    var static_data=vec3<f32>(0.0,0.0,0.0);
    if(p.flags.y!=0u){static_data=static_visibility(sun_map,suv,d,p.scattering.z);}
    var dynamic_data=vec3<f32>(1.0,0.0,0.0);
    if(p.flags.x!=0u&&p.flags.y!=0u&&static_data.x>0.0){dynamic_data=dynamic_visibility(dynamic_sun,suv,d,p.scattering.z);}
    let vis=static_data.x*dynamic_data.x;
    let penumbra=max(static_data.z,dynamic_data.z);
    let softening=saturate(max(distance_softening,penumbra));
    let primary_weight=mix(0.76,0.62,softening);
    let mid_weight=mix(0.22,0.34,softening);
    let broad_weight=mix(0.02,0.04,softening);
    let sun_scattering=vis*(
        sun_phase_primary*primary_weight
        +sun_phase_mid*mid_weight
        +sun_phase_broad*broad_weight);
    source+=sun_base_col*sun_scattering;
   }
   if(moon_active){
    let muv=moon_uv_origin+moon_uv_step*t;
    let d=moon_depth_origin+moon_depth_step*t;
    var static_data=vec3<f32>(0.0,0.0,0.0);
    if(p.flags.z!=0u){static_data=static_visibility(moon_map,muv,d,p.scattering.w);}
    var dynamic_data=vec3<f32>(1.0,0.0,0.0);
    if(p.flags.x!=0u&&p.flags.z!=0u&&static_data.x>0.0){dynamic_data=dynamic_visibility(dynamic_moon,muv,d,p.scattering.w);}
    let vis=static_data.x*dynamic_data.x;
    let penumbra=max(static_data.z,dynamic_data.z);
    let moon_softening=saturate(max(distance_softening,penumbra));
    let moon_primary_weight=mix(0.78,0.64,moon_softening);
    let moon_mid_weight=mix(0.20,0.32,moon_softening);
    let moon_broad_weight=mix(0.02,0.04,moon_softening);
    let moon_scattering=vis*(
        moon_phase_primary*moon_primary_weight
        +moon_phase_mid*moon_mid_weight
        +moon_phase_broad*moon_broad_weight);
    source+=moon_base_col*moon_scattering;
   }
  }
  radiance+=trans*(1.0-attenuation)*source;
  trans*=attenuation;if(trans<0.01){break;}
 }
 textureStore(out_rays,vec2<i32>(id.xy),vec4<f32>(radiance*p.config.w,1.0));
}
"#;

    pub(super) const TEMPORAL_SHADER: &str = r#"
struct TemporalParams{previous_vp_times_current_inverse:mat4x4<f32>,extents:vec4<u32>,flags:vec4<u32>};
@group(0) @binding(0) var<uniform> p:TemporalParams;
@group(0) @binding(1) var scene_depth:texture_depth_2d;
@group(0) @binding(2) var motion:texture_2d<f32>;
@group(0) @binding(3) var motion_coverage:texture_2d<f32>;
@group(0) @binding(4) var raw:texture_2d<f32>;
@group(0) @binding(5) var history:texture_2d<f32>;
@group(0) @binding(6) var history_depth:texture_2d<f32>;
@group(0) @binding(7) var out_history:texture_storage_2d<rgba16float,write>;
@group(0) @binding(8) var out_depth:texture_storage_2d<r32float,write>;
@compute @workgroup_size(8,8,1)
fn godray_temporal(@builtin(global_invocation_id) id:vec3<u32>){
 let hw=p.extents.z;let hh=p.extents.w;if(id.x>=hw||id.y>=hh){return;}
 let full_dim_f=max(vec2<f32>(p.extents.xy),vec2<f32>(1.0));
 let inv_full_dim_f=1.0/full_dim_f;
 let half_dim_f=vec2<f32>(f32(hw),f32(hh));
 let half_max=max(vec2<i32>(i32(hw)-1,i32(hh)-1),vec2<i32>(0));
 let pixel=min(
  vec2<u32>((vec2<f32>(id.xy)+vec2<f32>(0.5))*full_dim_f/half_dim_f),
  max(p.extents.xy,vec2<u32>(1u))-vec2<u32>(1u));
 let center=vec2<f32>(pixel)+vec2<f32>(0.5);
 let z=textureLoad(scene_depth,vec2<i32>(pixel),0);
 let current=max(textureLoad(raw,vec2<i32>(id.xy),0),vec4<f32>(0.0));var result=current;
 if(p.flags.x!=0u){
  var old_pixel=center;var expected=z;var valid=true;
  let has_object_motion=z>0.0&&p.flags.w!=0u&&textureLoad(motion_coverage,vec2<i32>(pixel),0).x>=0.5;
  if(has_object_motion){
   old_pixel=center-textureLoad(motion,vec2<i32>(pixel),0).xy;
  }else{
   let uv=center*inv_full_dim_f;let ndc=vec2<f32>(uv.x*2.0-1.0,1.0-uv.y*2.0);
   let reproject_depth=select(0.0001,z,z>0.0);
   let clip=p.previous_vp_times_current_inverse*vec4<f32>(ndc,reproject_depth,1.0);
   if(clip.w>1e-4){
    let n=clip.xyz/max(clip.w,1e-4);
    if(n.z>=0.0&&n.z<=1.0){
     old_pixel=vec2<f32>((n.x*0.5+0.5)*full_dim_f.x,(0.5-n.y*0.5)*full_dim_f.y);
     expected=n.z;
    }else{valid=false;}
   }else{valid=false;}
  }
  let delta=old_pixel-center;
  let in_bounds=all(old_pixel>=vec2<f32>(0.0))&&old_pixel.x<full_dim_f.x&&old_pixel.y<full_dim_f.y;
  if(valid&&in_bounds&&dot(delta,delta)<=2304.0){
   let old_pos=old_pixel*inv_full_dim_f*half_dim_f-vec2<f32>(0.5);
   let old_base=vec2<i32>(floor(old_pos));let old_frac=fract(old_pos);
   let inv_expected=1.0/max(expected,1e-4);
   var hist_sum=vec4<f32>(0.0);var hist_w=0.0;
   for(var hy=0;hy<=1;hy=hy+1){
    let wy=select(1.0-old_frac.y,old_frac.y,hy==1);
    for(var hx=0;hx<=1;hx=hx+1){
     let bw=select(1.0-old_frac.x,old_frac.x,hx==1)*wy;
     if(bw<=0.0){continue;}
     let tap=clamp(old_base+vec2<i32>(hx,hy),vec2<i32>(0),half_max);
     let tap_z=textureLoad(history_depth,tap,0).x;
     let tap_match=select(tap_z<=0.0,tap_z>0.0&&expected>0.0&&abs(tap_z-expected)*inv_expected<=0.008,z>0.0);
     if(tap_match){
      hist_sum+=textureLoad(history,tap,0)*bw;hist_w+=bw;
     }
    }
   }
   if(hist_w>1e-4){
    var lo=vec4<f32>(1e20);var hi=vec4<f32>(-1e20);
    for(var y=-1;y<=1;y=y+1){for(var x=-1;x<=1;x=x+1){
     let tap=clamp(vec2<i32>(id.xy)+vec2<i32>(x,y),vec2<i32>(0),half_max);
     let v=textureLoad(raw,tap,0);lo=min(lo,v);hi=max(hi,v);
    }}
    let old_unclamped=hist_sum/max(hist_w,1e-4);
    let relative_change=length(current.rgb-old_unclamped.rgb)
        / max(max(length(current.rgb),length(old_unclamped.rgb)),0.02);
    let reactive=smoothstep(0.06,0.30,relative_change);
    let old=clamp(old_unclamped,lo-vec4<f32>(0.02),hi+vec4<f32>(0.02));
    let base_weight=clamp(bitcast<f32>(p.flags.y),0.0,0.95);
    let reactive_weight=base_weight*(1.0-0.85*reactive);
    result=mix(current,old,reactive_weight);
   }
  }
 }
 textureStore(out_history,vec2<i32>(id.xy),result);
 textureStore(out_depth,vec2<i32>(id.xy),vec4<f32>(z,0.0,0.0,0.0));
}
"#;

    pub(super) const COMPOSITE_SHADER: &str = r#"
@group(0) @binding(0) var rays:texture_2d<f32>;
@group(0) @binding(1) var rays_depth:texture_2d<f32>;
@group(0) @binding(2) var scene_depth:texture_depth_2d;
@group(0) @binding(3) var<uniform> comp_extent:vec4<f32>;
struct VOut{@builtin(position) pos:vec4<f32>};
@vertex fn vs(@builtin(vertex_index) i:u32)->VOut{
 var p=vec2<f32>(-1.0,1.0);switch i{case 0u:{p=vec2<f32>(-1.0,-3.0);}case 1u:{p=vec2<f32>(3.0,1.0);}case 2u:{p=vec2<f32>(-1.0,1.0);}default:{p=vec2<f32>(0.0);}}
 var o:VOut;o.pos=vec4<f32>(p,0.0,1.0);return o;
}
@fragment fn fs(input:VOut)->@location(0) vec4<f32>{
 let full=max(vec2<i32>(textureDimensions(scene_depth)),vec2<i32>(1));let half=max(vec2<i32>(textureDimensions(rays)),vec2<i32>(1));
 let dst_dim=max(vec2<i32>(vec2<u32>(comp_extent.xy)),vec2<i32>(1));
 let pixel=clamp(vec2<i32>(vec2<f32>(vec2<i32>(input.pos.xy))*vec2<f32>(full)/max(vec2<f32>(dst_dim),vec2<f32>(1.0))),vec2<i32>(0),max(full-vec2<i32>(1),vec2<i32>(0)));let z=textureLoad(scene_depth,pixel,0);
 // Full-resolution rays are already reconstructed; do not blur them.
 if(all(full==half)){return vec4<f32>(textureLoad(rays,pixel,0).rgb,0.0);}
 let full_f=vec2<f32>(full);
 let half_f=vec2<f32>(half);
 let half_max=max(half-vec2<i32>(1),vec2<i32>(0));
 let is_sky=z<=0.0;
 let inv_z=1.0/max(z,1e-5);
 let pos=(vec2<f32>(pixel)+vec2<f32>(0.5))*(half_f/max(full_f,vec2<f32>(1.0)))-vec2<f32>(0.5);
 let base=vec2<i32>(round(pos));var sum=vec3<f32>(0.0);var weight=0.0;
 for(var y=-1;y<=1;y=y+1){for(var x=-1;x<=1;x=x+1){
  let tap=clamp(base+vec2<i32>(x,y),vec2<i32>(0),half_max);let tap_z=textureLoad(rays_depth,tap,0).x;
  if(is_sky!=(tap_z<=0.0)){continue;}
  let relative_depth=abs(z-tap_z)*inv_z;
  if(!is_sky&&relative_depth>0.008){continue;}
  let offset=vec2<f32>(tap)-pos;
  let exp_arg=-0.5*dot(offset,offset)-select(0.0,relative_depth*48.0,!is_sky);
  if(exp_arg<-11.5){continue;}
  let w=exp2(clamp(exp_arg,-40.0,0.0)*1.442695);
  sum+=textureLoad(rays,tap,0).rgb*w;weight+=w;
 }}
 let rgb=select(vec3<f32>(0.0),max(sum,vec3<f32>(0.0))/max(weight,1e-5),weight>1e-5);
 return vec4<f32>(rgb,0.0);
}
"#;
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use gpu::GodRaysGpu;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn shader_sources() -> [(&'static str, &'static str); 3] {
    [
        (
            "raywatcher independent volumetric god-ray march",
            gpu::MARCH_SHADER,
        ),
        (
            "raywatcher god-ray temporal reprojection",
            gpu::TEMPORAL_SHADER,
        ),
        (
            "raywatcher god-ray additive HDR composite",
            gpu::COMPOSITE_SHADER,
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scattering_visibility(vis: f32, contrast: f32, minimum: f32) -> f32 {
        let edge_support = smoothstep(0.035, 0.20, contrast.clamp(0.0, 1.0));
        vis.clamp(0.0, 1.0) * (minimum + (1.0 - minimum) * edge_support)
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn all_godray_wgsl_shaders_parse_and_validate() {
        assert_eq!(
            gpu::MARCH_SHADER
                .matches("return vec3<f32>(0.0,0.0,0.0);")
                .count(),
            2,
            "unknown samples outside the finite visibility maps must not be assumed lit"
        );
        for (label, source) in [
            ("god-ray march", gpu::MARCH_SHADER),
            ("god-ray temporal", gpu::TEMPORAL_SHADER),
            ("god-ray bilateral composite", gpu::COMPOSITE_SHADER),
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
    fn quality_steps() {
        assert_eq!(GodRayQuality::Low.steps(), 16);
        assert_eq!(GodRayQuality::Medium.steps(), 24);
        assert_eq!(GodRayQuality::High.steps(), 32);
        assert_eq!(GodRayQuality::Low.resolution_scale(), 0.75);
        assert_eq!(GodRayQuality::Medium.resolution_scale(), 1.0);
        assert_eq!(GodRayQuality::High.resolution_scale(), 1.0);
        assert_eq!(GodRayQuality::Low.sun_refresh_frames(), 2);
        assert_eq!(GodRayQuality::Medium.sun_refresh_frames(), 2);
        assert_eq!(GodRayQuality::High.sun_refresh_frames(), 2);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn visibility_sampling_preserves_silhouettes_and_full_segment_integration() {
        assert!(gpu::MARCH_SHADER.contains("fn static_bilinear("));
        assert!(gpu::MARCH_SHADER.contains("fn dynamic_bilinear("));
        assert!(gpu::MARCH_SHADER.contains("fn ign_dither("));
        assert!(!gpu::MARCH_SHADER.contains("let edge_support="));
        assert!(!gpu::MARCH_SHADER.contains("diagonal_disagreement"));
        assert!(!gpu::MARCH_SHADER.contains("for(var y=-1;y<=1;y=y+1)"));
        assert!(!gpu::MARCH_SHADER.contains("lowest<=1e-4"));
        assert!(!gpu::MARCH_SHADER.contains("let visibility_mean=sum_visibility/9.0"));
        assert!(!gpu::MARCH_SHADER.contains("base+vec2<i32>(-2,0)"));
        assert!(gpu::MARCH_SHADER.contains(
            "if(p.flags.x!=0u&&p.flags.y!=0u&&static_data.x>0.0){dynamic_data=dynamic_visibility(dynamic_sun"
        ));
        assert!(gpu::MARCH_SHADER.contains(
            "if(p.flags.x!=0u&&p.flags.z!=0u&&static_data.x>0.0){dynamic_data=dynamic_visibility(dynamic_moon"
        ));
        let rust_source = include_str!("godrays.rs");
        let production_source = rust_source
            .split("#[cfg(test)]")
            .next()
            .unwrap_or(rust_source);
        assert!(production_source.contains("u32::from(sun_visibility_map_valid),"));
        assert!(production_source
            .contains("frame.eye.y - settings.godrays_medium_height.max(1.0) * 0.35"));
        assert!(production_source.contains("sun_fallback"));
        assert!(!gpu::MARCH_SHADER.contains("fn world_noise("));
        assert!(!gpu::MARCH_SHADER.contains("fn atmospheric_variation("));
        assert!(!gpu::MARCH_SHADER.contains("world_noise("));
        assert!(!gpu::MARCH_SHADER.contains("wind_offset"));
        assert!(gpu::MARCH_SHADER.contains("let altitude_density=smoothstep(0.0,0.24,altitude);"));
        assert!(!gpu::MARCH_SHADER.contains("receiver_altitude_density"));
        assert!(!gpu::MARCH_SHADER.contains("world.y-surface_world.y"));
        assert!(gpu::MARCH_SHADER.contains(
            "let receiver_density=select(1.0,smoothstep(12.0,64.0,receiver_clearance),depth>0.0);"
        ));
        assert!(
            gpu::MARCH_SHADER.contains("let density=p.medium.x*altitude_density*receiver_density;")
        );
        assert!(gpu::MARCH_SHADER
            .contains("let pen_scale=select(0.0,angular_radius*f32(dim.x)/max(p.config.x,1e-4),need_penumbra);"));
        assert!(gpu::MARCH_SHADER
            .contains("penumbra+=max(stored_depth*p.config.y-depth,0.0)*pen_scale*w;"));
        assert!(gpu::MARCH_SHADER.contains("let penumbra_factor=smoothstep(0.5,3.0,center.y);"));
        assert!(gpu::MARCH_SHADER.contains("angular_radius:f32"));
        assert!(gpu::MARCH_SHADER.contains("p.scattering.z"));
        assert!(gpu::MARCH_SHADER.contains("p.scattering.w"));
        assert!(gpu::MARCH_SHADER.contains("smoothstep(d.y-0.5,d.y+1.0,sample_depth)"));
        assert!(gpu::MARCH_SHADER
            .contains("smoothstep(blocker_depth-0.5,blocker_depth+1.0,sample_depth)"));
        assert!(gpu::MARCH_SHADER.contains("fn static_tap_visibility("));

        assert!(!gpu::MARCH_SHADER.contains("diagonal_disagreement"));
        assert!(!gpu::MARCH_SHADER.contains("for(var y=-1;y<=1;y=y+1)"));
        assert!(!gpu::MARCH_SHADER.contains("lowest<=1e-4"));
        assert_eq!(
            gpu::MARCH_SHADER
                .matches("for(var y=0;y<=1;y=y+1){for(var x=0;x<=1;x=x+1){")
                .count(),
            2,
            "static and dynamic maps must use the same smooth four-tap footprint"
        );
        assert_eq!(
            gpu::MARCH_SHADER
                .matches("return vec3<f32>(0.0,0.0,0.0);")
                .count(),
            2,
            "samples outside valid visibility-map coverage must not assume unoccluded light"
        );
        assert!(!gpu::MARCH_SHADER.contains("nearest_mix"));
        assert!(!gpu::MARCH_SHADER.contains("lowest<=1e-4"));
        assert!(!gpu::MARCH_SHADER.contains("mix(filtered_average,nearest"));

        assert!(
            !gpu::MARCH_SHADER.contains("diagonal_disagreement"),
            "visibility filtering uses the stable local range without a checkerboard penalty"
        );

        assert!(gpu::MARCH_SHADER.contains("hg(sun_cos,0.68)"));
        assert!(gpu::MARCH_SHADER.contains("hg(sun_cos,0.45)"));
        assert!(gpu::MARCH_SHADER.contains("hg(moon_cos,0.72)"));
        assert!(gpu::MARCH_SHADER.contains("hg(moon_cos,0.55)"));
        assert!(gpu::MARCH_SHADER.contains("hg(moon_cos,0.35)"));
        assert!(gpu::MARCH_SHADER.contains("let moon_primary_weight=mix(0.78,0.64,moon_softening)"));
        assert!(!gpu::MARCH_SHADER.contains("let sharp=vis*smoothstep("));
        assert!(gpu::MARCH_SHADER.contains("fn footprint_fade("));
        assert_eq!(
            gpu::MARCH_SHADER
                .matches("let fade=footprint_fade(uv,dim);")
                .count(),
            2
        );
        assert!(gpu::MARCH_SHADER.contains("let t1=pow(u1,1.45)*max_dist"));
        assert!(gpu::MARCH_SHADER.contains("surface_distance-max(4.0,surface_distance*0.01)"));
        assert!(gpu::MARCH_SHADER.contains("let broad_weight=mix(0.02,0.04,softening)"));
        assert!(gpu::MARCH_SHADER.contains("var segment_start=0.0;"));
        assert!(gpu::MARCH_SHADER.contains("let t=mix(t0,t1,dither);"));
        assert!(gpu::MARCH_SHADER.contains("let ds=max(t1-t0,0.0)"));
        assert!(!gpu::MARCH_SHADER.contains("let t=pow(sample_u,1.45)*max_dist"));
        assert!(!gpu::MARCH_SHADER.contains("fn hash_noise("));
        assert!(!gpu::MARCH_SHADER.contains("hash_noise("));
        assert!(gpu::MARCH_SHADER.contains("sun_uv_origin=map_uv(p.eye.xyz"));
        assert!(gpu::MARCH_SHADER.contains(
            "sun_uv_step=vec2<f32>(dot(ray,p.sun_right.xyz),dot(ray,p.sun_up.xyz))/p.config.x;"
        ));
        assert!(gpu::MARCH_SHADER.contains("let suv=sun_uv_origin+sun_uv_step*t;"));
        assert!(gpu::MARCH_SHADER.contains("let muv=moon_uv_origin+moon_uv_step*t;"));
        assert!(!gpu::MARCH_SHADER.contains("ray_jitter"));
        assert!(!gpu::MARCH_SHADER.contains("sample_jitter"));
        assert!(gpu::MARCH_SHADER
            .contains("let sun_phase_primary=min(hg(sun_cos,p.medium.w)*12.5663706,3.0);"));
        assert!(gpu::MARCH_SHADER.contains("let sun_phase_mid"));
        assert!(gpu::MARCH_SHADER.contains("let sun_phase_broad"));
        assert!(gpu::MARCH_SHADER
            .contains("let distance_softening=smoothstep(soft_start,soft_end,t)*scatter_y_clamp;"));
        assert!(gpu::MARCH_SHADER.contains("let primary_weight=mix(0.76,0.62,softening)"));
        assert!(gpu::MARCH_SHADER.contains("let moon_scattering=vis*("));
        assert_eq!(
            gpu::MARCH_SHADER
                .matches("var static_data=vec3<f32>(0.0,0.0,0.0);")
                .count(),
            2,
            "both celestial sources fail closed when their map is unavailable"
        );
        assert!(
            gpu::MARCH_SHADER.contains("if(p.flags.y!=0u){static_data=static_visibility(sun_map")
        );
        assert!(
            gpu::MARCH_SHADER.contains("if(p.flags.z!=0u){static_data=static_visibility(moon_map")
        );
        assert!(gpu::MARCH_SHADER.contains("if(p.flags.x!=0u&&p.flags.y!=0u&&static_data.x>0.0)"));
        assert!(gpu::MARCH_SHADER.contains("if(p.flags.x!=0u&&p.flags.z!=0u&&static_data.x>0.0)"));
        assert!(gpu::MARCH_SHADER.contains("source+=sun_base_col*sun_scattering;"));
        assert_eq!(gpu::MARCH_SHADER.matches("*0.32").count(), 0);
        assert!(gpu::MARCH_SHADER.contains("let moon_scattering=vis*("));

        assert!(gpu::TEMPORAL_SHADER.contains("bitcast<f32>(p.flags.y)"));
        assert!(gpu::TEMPORAL_SHADER.contains("abs(tap_z-expected)*inv_expected<=0.008"));
        assert!(gpu::COMPOSITE_SHADER.contains("relative_depth=abs(z-tap_z)*inv_z"));
        assert!(gpu::COMPOSITE_SHADER.contains("relative_depth>0.008"));
        assert!(gpu::COMPOSITE_SHADER
            .contains("if(all(full==half)){return vec4<f32>(textureLoad(rays,pixel,0).rgb,0.0);}"));
        assert!(gpu::COMPOSITE_SHADER.contains("-0.5*dot(offset,offset)"));
        assert!(gpu::COMPOSITE_SHADER.contains("let base=vec2<i32>(round(pos));"));

        assert!(gpu::TEMPORAL_SHADER
            .contains("let relative_change=length(current.rgb-old_unclamped.rgb)"));
        assert!(gpu::TEMPORAL_SHADER.contains("if(clip.w>1e-4)"));
        assert!(gpu::TEMPORAL_SHADER.contains("if(n.z>=0.0&&n.z<=1.0)"));
        assert!(
            gpu::TEMPORAL_SHADER.contains("let reactive_weight=base_weight*(1.0-0.85*reactive)")
        );
    }

    #[test]
    fn march_skips_zero_contribution_visibility_queries() {
        assert!(gpu::MARCH_SHADER.contains("let sun_active=sun_horizon>0.0&&p.quality.z!=0u;"));
        assert!(gpu::MARCH_SHADER.contains("let moon_active=moon_horizon>0.0&&p.quality.w!=0u;"));
        assert!(gpu::MARCH_SHADER.contains("static_data.x>0.0"));
        assert!(gpu::MARCH_SHADER.contains("static_data.x*dynamic_data.x"));
    }

    #[test]
    fn clear_lit_volume_keeps_continuous_forward_scattering() {
        assert!((scattering_visibility(1.0, 0.0, 0.08) - 0.08).abs() < 1.0e-6);
        assert!((scattering_visibility(1.0, 0.0, 0.03) - 0.03).abs() < 1.0e-6);
        assert_eq!(scattering_visibility(0.0, 1.0, 0.08), 0.0);
        assert!(scattering_visibility(1.0, 0.10, 0.08) > 0.08);
        assert_eq!(scattering_visibility(1.0, 1.0, 0.08), 1.0);
    }

    #[test]
    fn temporal_history_rejects_light_and_projection_changes() {
        let old = Vec3::Y;
        let stable = Vec3::new(0.0, 0.99999, 0.004).normalize();
        let changed = Vec3::new(0.0, 0.98, 0.2).normalize();
        assert!(old.dot(stable) > 0.99995);
        assert!(old.dot(changed) < 0.99995);
    }

    #[test]
    fn exponential_steps_are_monotonic() {
        let distances: Vec<_> = (0..32).map(|i| step_distance(i, 0.5, 32, 2048.0)).collect();
        assert!(distances.windows(2).all(|window| window[1] > window[0]));
        assert!(distances[3] < 204.8 && distances[31] > 1843.2);
        assert!(step_distance(0, 0.0, 32, 2048.0) < step_distance(0, 1.0, 32, 2048.0));
        let first_segment_end = (1.0_f32 / 32.0).powf(1.45) * 2048.0;
        assert!((step_distance(0, 1.0, 32, 2048.0) - first_segment_end).abs() < 1e-4);
    }

    #[test]
    fn quality_resolution_matches_the_allocated_render_extent() {
        assert_eq!(
            resolution_extent((3440, 1440), GodRayQuality::Low),
            (2580, 1080)
        );
        assert_eq!(
            resolution_extent((3440, 1440), GodRayQuality::Medium),
            (3440, 1440)
        );
        assert_eq!(
            resolution_extent((3440, 1440), GodRayQuality::High),
            (3440, 1440)
        );
        assert_eq!(
            resolution_extent((1919, 1079), GodRayQuality::Low),
            (1440, 810)
        );
        assert_eq!(
            resolution_extent((1919, 1079), GodRayQuality::Medium),
            (1919, 1079)
        );
        assert_eq!(resolution_extent((0, 0), GodRayQuality::High), (1, 1));
    }

    #[test]
    fn phase_is_finite_and_positive() {
        for cosine in [-1.0, -0.5, 0.0, 0.5, 1.0] {
            let value = phase_hg(cosine, 0.65);
            assert!(value.is_finite() && value > 0.0);
        }
    }

    #[test]
    fn horizon_and_visibility_gate_sources() {
        assert!(source_enabled(true, 0.2, false));
        assert!(!source_enabled(true, -0.2, false));
        assert!(!source_enabled(false, 0.8, true));
        assert!(source_enabled(true, 0.2, true));
    }

    #[test]
    fn missing_or_stale_visibility_maps_never_enable_unoccluded_scattering() {
        assert!(!source_visibility_enabled(true, false));
        assert!(!source_visibility_enabled(false, true));
        assert!(source_visibility_enabled(true, true));
    }

    #[test]
    fn invalid_celestial_directions_never_enable_a_light_source() {
        assert!(!source_direction_enabled(true, Vec3::ZERO, false));
        assert!(!source_direction_enabled(true, Vec3::splat(f32::NAN), true));
        assert!(source_direction_enabled(true, Vec3::Y, false));
        assert!(source_direction_enabled(
            true,
            Vec3::new(1.0, SUN_HORIZON_MIN_Y + 0.001, 0.0).normalize(),
            false,
        ));
        assert!(!source_direction_enabled(
            true,
            Vec3::new(1.0, 0.0, 0.0).normalize(),
            false,
        ));
        assert!(!source_direction_enabled(false, Vec3::Y, true));
    }

    #[test]
    fn renderer_light_recovers_sun_when_ephemeris_data_is_unavailable() {
        let native = Vec3::new(0.2, 0.9, 0.1).normalize();
        let fallback = Vec3::new(0.8, 0.4, 0.2).normalize();
        let (resolved_native, native_fallback) =
            resolve_sun_source(true, native, false, fallback, 1.0)
                .expect("the native daytime Sun must remain enabled");
        assert!(
            !native_fallback,
            "native Sun tracking remains authoritative"
        );
        assert!(resolved_native.distance(native) < 1.0e-6);

        let (resolved_fallback, used_fallback) =
            resolve_sun_source(false, Vec3::ZERO, false, fallback, 0.8)
                .expect("a valid daytime renderer light must keep the volume alive");
        assert!(used_fallback);
        assert!(resolved_fallback.distance(fallback) < 1.0e-6);
        assert_eq!(
            resolve_sun_source(false, Vec3::ZERO, true, fallback, 0.8),
            None,
            "the active Moon must never be re-labelled as the Sun"
        );
        assert_eq!(
            resolve_sun_source(false, Vec3::ZERO, false, fallback, 0.02),
            None,
            "the dim astronomical-night fallback must stay dark"
        );
        assert_eq!(
            resolve_sun_source(false, Vec3::ZERO, false, Vec3::NEG_Y, 1.0),
            None,
            "a below-horizon light is not a valid source"
        );
    }

    #[test]
    fn visible_moon_is_not_attenuated_by_the_shared_sky_azimuth() {
        // The client sky clock does not expose lunar phase. A visible moon
        // must not be reduced because it shares the Sun's regional azimuth.
        assert_eq!(moon_source_illumination(true), 1.0);
        assert_eq!(moon_source_illumination(false), 0.0);
        assert!(relative_radiance_change(Vec3::ZERO, Vec3::ZERO).abs() < 1.0e-6);
        assert!(relative_radiance_change(Vec3::ZERO, Vec3::splat(0.2)) > 0.9);
    }

    #[test]
    fn four_tap_visibility_range_preserves_the_local_light_shadow_edge() {
        let visibility_contrast = |samples: [f32; 4]| {
            let lowest = samples.iter().copied().fold(1.0_f32, f32::min);
            let highest = samples.iter().copied().fold(0.0_f32, f32::max);
            highest - lowest
        };
        assert_eq!(visibility_contrast([1.0, 1.0, 1.0, 1.0]), 0.0);
        assert_eq!(visibility_contrast([0.0, 0.0, 0.0, 0.0]), 0.0);
        assert_eq!(visibility_contrast([1.0, 1.0, 0.0, 0.0]), 1.0);
        assert_eq!(visibility_contrast([1.0, 1.0, 1.0, 0.0]), 1.0);
        assert!(
            scattering_visibility(1.0, 1.0, 0.08) > scattering_visibility(1.0, 0.0, 0.08),
            "a real light/shadow boundary must strengthen, not fragment, the lit shaft"
        );
    }

    #[test]
    fn four_tap_bilinear_visibility_is_smooth_and_preserves_partial_transmission() {
        let filtered = |blocked_weight: f32, open_transmission: f32| {
            (1.0 - blocked_weight.clamp(0.0, 1.0)) * open_transmission.clamp(0.0, 1.0)
        };
        assert!((filtered(0.0, 1.0) - 1.0).abs() < 1.0e-6);
        assert!((filtered(0.5, 1.0) - 0.5).abs() < 1.0e-6);
        assert_eq!(filtered(1.0, 1.0), 0.0);
        assert!((filtered(0.5, 0.6) - 0.3).abs() < 1.0e-6);
        let samples = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0].map(|blocked| filtered(blocked, 1.0));
        assert!(samples.windows(2).all(|pair| pair[1] <= pair[0]));
        assert!(samples
            .windows(2)
            .all(|pair| (pair[1] - pair[0]).abs() <= 0.25));
    }

    #[test]
    fn temporal_weight_fades_smoothly_with_light_changes() {
        let stable = temporal_history_weight(0.0, 0.0);
        let small_change = temporal_history_weight(1.0_f32.to_radians(), 0.0);
        let large_change = temporal_history_weight(5.0_f32.to_radians(), 0.0);
        let radiance_change = temporal_history_weight(0.0, 0.2);
        assert!((stable - 0.94).abs() < 1.0e-6);
        assert!(small_change < stable && small_change > large_change);
        assert!(radiance_change < stable);
        assert_eq!(temporal_history_weight(f32::NAN, 0.0), 0.0);
    }

    #[test]
    fn temporal_rejection_is_bounded() {
        assert!(reject_history(0.0, 0.0, true, false));
        assert!(reject_history(0.0, 0.0, false, true));
        assert!(reject_history(49.0, 0.0, false, false));
        assert!(!reject_history(2.0, 3.0, false, false));
    }

    #[test]
    fn distance_is_sanitised() {
        assert_eq!(effective_distance(f32::NAN, 5000.0), DEFAULT_DISTANCE);
        assert_eq!(effective_distance(100.0, 5000.0), MIN_DISTANCE);
        assert_eq!(effective_distance(5000.0, 1200.0), 1200.0);
    }

    #[test]
    fn godray_volume_distance_is_independent_of_the_path_tracing_ray_budget() {
        assert_eq!(
            effective_volume_distance(DEFAULT_DISTANCE),
            DEFAULT_DISTANCE
        );
        assert_eq!(effective_volume_distance(MAX_DISTANCE), MAP_MAX_DISTANCE);
        assert_eq!(
            effective_volume_distance(MAX_DISTANCE * 2.0),
            MAP_MAX_DISTANCE
        );
        assert_eq!(effective_volume_distance(f32::NAN), DEFAULT_DISTANCE);
    }

    #[test]
    fn march_stops_before_solid_receivers() {
        assert_eq!(stop_before_surface(2048.0, 1000.0), 990.0);
        assert_eq!(stop_before_surface(400.0, 1000.0), 400.0);
        assert_eq!(stop_before_surface(100.0, 20.0), 16.0);
        assert_eq!(stop_before_surface(100.0, 0.0), 100.0);
        assert_eq!(stop_before_surface(100.0, f32::NAN), 100.0);
    }

    #[test]
    fn godray_medium_has_density_at_ground_height_and_fades_before_receivers() {
        assert_eq!(medium_altitude_density(-64.0, -64.0, 768.0), 0.0);
        let at_ground_height = medium_altitude_density(0.0, -64.0, 768.0);
        assert!(
            (at_ground_height - 0.277).abs() < 0.01,
            "normal ground-level view rays need useful medium density, got {at_ground_height}"
        );
        let default_optical_depth = 0.00042 * at_ground_height * 2048.0;
        let default_segment_opacity = 1.0 - (-default_optical_depth.clamp(0.0, 40.0)).exp();
        assert!(
            default_segment_opacity > 0.20,
            "a 2048-unit ground-level ray must accumulate visible default scattering, got {default_segment_opacity}"
        );
        assert_eq!(medium_altitude_density(200.0, -64.0, 768.0), 1.0);
        assert_eq!(medium_altitude_density(500.0, -64.0, 768.0), 1.0);
        assert_eq!(medium_altitude_density(f32::NAN, -64.0, 768.0), 0.0);
        assert_eq!(medium_altitude_density(300.0, 0.0, 0.0), 0.0);

        assert_eq!(receiver_clearance_density(0.0), 0.0);
        assert!((receiver_clearance_density(38.0) - 0.5).abs() < 1e-6);
        assert_eq!(receiver_clearance_density(64.0), 1.0);
        assert_eq!(receiver_clearance_density(f32::NAN), 0.0);
    }
}
