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
    /// Low is a performance tier; Medium and High retain full pixel coverage
    /// so shafts do not form visible blocks. High spends more work on the
    /// integration itself (32 rather than 24 steps).
    pub const fn resolution_scale(self) -> f32 {
        match self {
            Self::Low => 0.5,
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
    let altitude = ((world_y - floor_y) / medium_height).clamp(0.0, 1.0);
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
    let start = u0.powf(1.45) * distance;
    let end = u1.powf(1.45) * distance;
    start + (end - start) * jitter.clamp(0.0, 1.0)
}

pub fn phase_hg(cos_theta: f32, anisotropy: f32) -> f32 {
    let g = anisotropy.clamp(-0.95, 0.95);
    let c = cos_theta.clamp(-1.0, 1.0);
    let denominator = (1.0 + g * g - 2.0 * g * c).max(1.0e-5).powf(1.5);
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
    if visible { 1.0 } else { 0.0 }
}

/// CPU reference for the conservative edge filter used by both visibility maps.
pub fn conservative_edge_visibility(
    filtered_average: f32,
    lowest: f32,
    second_lowest: f32,
    contrast: f32,
) -> f32 {
    let average = filtered_average.clamp(0.0, 1.0);
    // A fully opaque hit in even one tap is authoritative. Do not average
    // it back into visibility at a thin wall/terrain silhouette.
    if lowest <= 1.0e-4 {
        return 0.0;
    }
    let t = ((contrast - 0.08) / (0.30 - 0.08)).clamp(0.0, 1.0);
    let edge = t * t * (3.0 - 2.0 * t);
    let conservative = average.min(second_lowest.clamp(0.0, 1.0));
    average + (conservative - average) * edge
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
            visibility: wgpu::ShaderStages::COMPUTE,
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
        composite_pipelines: Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
    }

    impl GodRaysGpu {
        pub(crate) fn new(
            device: &wgpu::Device,
            extent: (u32, u32),
            quality: GodRayQuality,
        ) -> Self {
            let march_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("raywatcher independent volumetric god-ray march"),
                source: wgpu::ShaderSource::Wgsl(MARCH_SHADER.into()),
            });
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
                    bind_group_layouts: &[&march_layout],
                    push_constant_ranges: &[],
                });
            let march_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("raywatcher quality-scaled god-ray march"),
                layout: Some(&march_pipeline_layout),
                module: &march_module,
                entry_point: "godray_march",
            });

            let temporal_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("raywatcher god-ray temporal reprojection"),
                source: wgpu::ShaderSource::Wgsl(TEMPORAL_SHADER.into()),
            });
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
                    bind_group_layouts: &[&temporal_layout],
                    push_constant_ranges: &[],
                });
            let temporal_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("raywatcher god-ray temporal reprojection"),
                    layout: Some(&temporal_pipeline_layout),
                    module: &temporal_module,
                    entry_point: "godray_temporal",
                });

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
                    ],
                });
            let composite_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("raywatcher god-ray additive HDR composite"),
                source: wgpu::ShaderSource::Wgsl(COMPOSITE_SHADER.into()),
            });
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
            let sun_on = sun_source.is_some();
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
            let moon_on = settings.godrays_moon_enabled
                && source_direction_enabled(
                    frame.celestial_shafts.moon_visible,
                    moon_geometry_direction,
                    true,
                );
            let sources = (sun_on, moon_on);
            if !sun_on && !moon_on {
                self.previous_view_projection = None;
                self.previous_sources = Some(sources);
                if frame.frame % 60 == 0 {
                    let diagnostic = format!(
                        "[Raywatcher][GodRays] SOURCE_GATED frame={} native_sun_visible={} tracked_sun=({:.3},{:.3},{:.3}) active_light=({:.3},{:.3},{:.3}) active_light_intensity={:.3} moon_visible={} moon_dir=({:.3},{:.3},{:.3}) moon_enabled={}",
                        frame.frame,
                        frame.celestial_shafts.sun_visible,
                        frame.celestial_shafts.sun_direction.x,
                        frame.celestial_shafts.sun_direction.y,
                        frame.celestial_shafts.sun_direction.z,
                        frame.sun.direction.x,
                        frame.sun.direction.y,
                        frame.sun.direction.z,
                        frame.sun.intensity,
                        frame.celestial_shafts.moon_visible,
                        moon_geometry_direction.x,
                        moon_geometry_direction.y,
                        moon_geometry_direction.z,
                        settings.godrays_moon_enabled
                    );
                    eprintln!("{diagnostic}");
                    crate::diagnostics::emit(
                        crate::diagnostics::Channel::TimingFrame,
                        &diagnostic,
                    );
                }
                return;
            }
            // A shared map is used only when CanopyFogGpu actually generated
            // it for this light. A missing CPU BVH must not suppress god rays:
            // in that case the volume still scatters, but assumes unoccluded
            // celestial light instead of sampling an uninitialised texture.
            // A cached transform is valid only for the direction that generated
            // its map. A stale map from the previous celestial source must not
            // suppress the unoccluded fallback for a newly selected source.
            let sun_cached_transform = visibility
                .sun_transform
                .filter(|map| map.direction.dot(sun_geometry_direction) > 0.99999);
            let moon_cached_transform = visibility
                .moon_transform
                .filter(|map| map.direction.dot(moon_geometry_direction) > 0.99999);
            let sun_visibility_map_valid = sun_cached_transform.is_some();
            let moon_visibility_map_valid = moon_cached_transform.is_some();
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
                frame.sun.colour * frame.sun.intensity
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
                inv_view_projection: frame.inv_view_projection.to_cols_array_2d(),
                eye: frame.eye.extend(1.0).to_array(),
                sun_dir: sun_transform.direction.extend(0.0).to_array(),
                moon_dir: moon_transform.direction.extend(0.0).to_array(),
                sun_colour: sun_radiance.extend(0.0).to_array(),
                moon_colour: Vec3::new(0.30, 0.48, 1.0).extend(0.0).to_array(),
                sun_right: sun_transform.right.extend(0.0).to_array(),
                sun_up: sun_transform.up.extend(0.0).to_array(),
                sun_center: sun_transform.center.extend(1.0).to_array(),
                moon_right: moon_transform.right.extend(0.0).to_array(),
                moon_up: moon_transform.up.extend(0.0).to_array(),
                moon_center: moon_transform.center.extend(1.0).to_array(),
                config: [
                    MAP_COVERAGE,
                    MAP_MAX_DISTANCE,
                    effective_volume_distance(settings.godrays_max_distance),
                    settings.godrays_intensity,
                ],
                medium: [
                    settings.godrays_medium_density,
                    settings.godrays_medium_height,
                    // Keep the lower medium boundary below the camera instead of
                    // assuming every PW zone uses the same world-space elevation.
                    frame.eye.y - settings.godrays_medium_height * 0.35,
                    0.60,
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
                previous_vp_times_current_inverse: (previous_vp * frame.inv_view_projection)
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
            let temporal_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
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
                        resource: wgpu::BindingResource::TextureView(&self.targets.raw_view),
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
            });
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
                pass.dispatch_workgroups(hw.div_ceil(8), hh.div_ceil(8), 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("raywatcher independent god-ray temporal reprojection"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.temporal_pipeline);
                pass.set_bind_group(0, &temporal_bg, &[]);
                pass.dispatch_workgroups(hw.div_ceil(8), hh.div_ceil(8), 1);
            }
            if let Some(queries) = timestamp_queries {
                encoder.write_timestamp(queries, crate::gpu::GPU_QUERY_GODRAYS_END);
            }
            self.history_index = write;
            self.previous_view_projection = Some(unjittered_view_projection);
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
                crate::diagnostics::emit(
                    crate::diagnostics::Channel::TimingFrame,
                    &diagnostic,
                );
            }
        }

        pub(crate) fn composite(
            &mut self,
            device: &wgpu::Device,
            encoder: &mut wgpu::CommandEncoder,
            destination: &wgpu::Texture,
            depth: &TextureView,
        ) {
            if !self.active {
                return;
            }
            let format = destination.format();
            if !self.composite_pipelines.iter().any(|(f, _)| *f == format) {
                let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("raywatcher god-ray composite layout"),
                    bind_group_layouts: &[&self.composite_layout],
                    push_constant_ranges: &[],
                });
                let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("raywatcher additive HDR god-ray composite"),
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
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview: None,
                });
                self.composite_pipelines.push((format, pipeline));
            }
            let Some((_, pipeline)) = self.composite_pipelines.iter().find(|(f, _)| *f == format)
            else {
                return;
            };
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raywatcher god-ray bilateral upsample bindings"),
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
                ],
            });
            let view = destination.create_view(&Default::default());
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("raywatcher additive god-ray composite"),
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
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bg, &[]);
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
 let rel=world-center;return vec2<f32>(dot(rel,right),dot(rel,up))/p.config.x+vec2<f32>(0.5);
}
fn footprint_fade(uv:vec2<f32>,dim:vec2<i32>)->f32{
 // Fade only inside the traced footprint. Outside it, visibility remains zero;
 // the two-texel transition avoids a hard shaft cutoff at the map border.
 let edge=min(min(uv.x,uv.y),min(1.0-uv.x,1.0-uv.y));
 let texel_distance=edge*min(f32(dim.x),f32(dim.y));
 return smoothstep(0.0,2.0,texel_distance);
}
fn static_tap_visibility(d:vec4<f32>,sample_depth:f32)->f32{
 // Bias toward the blocker when sample and first-hit depths nearly coincide.
 return select(clamp(d.x,0.0,1.0),0.0,sample_depth<d.y+0.5&&d.y<p.config.y);
}
fn dynamic_tap_visibility(stored_depth:f32,sample_depth:f32)->f32{
 return select(0.0,1.0,stored_depth>=1.0||sample_depth>=stored_depth*p.config.y+0.5);
}
fn static_visibility(map_tex:texture_2d<f32>,uv:vec2<f32>,depth:f32,angular_radius:f32)->vec3<f32>{
  // The light-space texture is finite. Outside its footprint there is no
  // evidence of an open light path, so suppress these samples rather than
  // letting unknown occlusion appear as light through unrepresented geometry.
  if(any(uv<vec2<f32>(0.0))||any(uv>vec2<f32>(1.0))){return vec3<f32>(0.0,0.0,0.0);}
  let dim=vec2<i32>(textureDimensions(map_tex));
  let pos=uv*vec2<f32>(dim)-vec2<f32>(0.5);
  let base=vec2<i32>(floor(pos));let f=fract(pos);let last=dim-vec2<i32>(1);
  var average=0.0;var weight_sum=0.0;var penumbra=0.0;
  // The second-lowest tap distinguishes a coherent blocker from one isolated
  // outlier while keeping narrow foliage/leaf transmission antialiased.
  var lowest=1.0;var second_lowest=1.0;
  var highest=0.0;var second_highest=0.0;
  for(var y=-1;y<=1;y=y+1){for(var x=-1;x<=1;x=x+1){
   let raw_coord=base+vec2<i32>(x,y);
   let coord=clamp(raw_coord,vec2<i32>(0),last);
   let d=textureLoad(map_tex,coord,0);
   let vis=static_tap_visibility(d,depth);
   if(vis<lowest){second_lowest=lowest;lowest=vis;}
   else if(vis<second_lowest){second_lowest=vis;}
   if(vis>highest){second_highest=highest;highest=vis;}
   else if(vis>second_highest){second_highest=vis;}
   if(x>=0&&x<=1&&y>=0&&y<=1&&all(raw_coord>=vec2<i32>(0))&&all(raw_coord<dim)){
    let w=select(1.0-f.x,f.x,x==1)*select(1.0-f.y,f.y,y==1);
    average+=vis*w;weight_sum+=w;
    let blocker_gap=select(max(d.y-depth,0.0),0.0,d.y>=p.config.y);
    let penumbra_texels=blocker_gap*angular_radius*f32(dim.x)/p.config.x;
    penumbra+=smoothstep(0.5,3.0,penumbra_texels)*w;
   }
  }}
  // At a coherent silhouette, never pull the filtered result back toward a
  // bright tap: that was the source of faint rays visible through solid objects.
  let contrast=max(second_highest-second_lowest,(highest-lowest)*0.10);
  let edge=smoothstep(0.08,0.30,contrast);
  let filtered_average=select(1.0,average/max(weight_sum,1e-5),weight_sum>0.0);
  let conservative_visibility=min(filtered_average,second_lowest);
  let edge_filtered_visibility=mix(filtered_average,conservative_visibility,edge);
  // Preserve fractional leaf transmission, but an opaque hit must never be
  // brightened back into a visible ray by filtering neighbouring texels.
  let filtered_visibility=select(edge_filtered_visibility,0.0,lowest<=1e-4);
  let penumbra_factor=select(0.0,penumbra/max(weight_sum,1e-5),weight_sum>0.0);
  let fade=footprint_fade(uv,dim);
  return vec3<f32>(filtered_visibility*fade,contrast*fade,penumbra_factor*fade);
}
fn dynamic_visibility(tex:texture_depth_2d,uv:vec2<f32>,depth:f32,angular_radius:f32)->vec3<f32>{
  // Dynamic depth is valid only inside the finite light-space footprint.
  // Unknown samples outside it are conservatively suppressed to avoid light
  // leaks through geometry that was not represented in this map.
  if(any(uv<vec2<f32>(0.0))||any(uv>vec2<f32>(1.0))){return vec3<f32>(0.0,0.0,0.0);}
  let dim=vec2<i32>(textureDimensions(tex));let pos=uv*vec2<f32>(dim)-vec2<f32>(0.5);
  let base=vec2<i32>(floor(pos));let f=fract(pos);let last=dim-vec2<i32>(1);
  var average=0.0;var weight_sum=0.0;var penumbra=0.0;
  var lowest=1.0;var second_lowest=1.0;
  var highest=0.0;var second_highest=0.0;
  for(var y=-1;y<=1;y=y+1){for(var x=-1;x<=1;x=x+1){
   let raw_coord=base+vec2<i32>(x,y);
   let coord=clamp(raw_coord,vec2<i32>(0),last);
   let stored_depth=textureLoad(tex,coord,0);
   let vis=dynamic_tap_visibility(stored_depth,depth);
   if(vis<lowest){second_lowest=lowest;lowest=vis;}
   else if(vis<second_lowest){second_lowest=vis;}
   if(vis>highest){second_highest=highest;highest=vis;}
   else if(vis>second_highest){second_highest=vis;}
   if(x>=0&&x<=1&&y>=0&&y<=1&&all(raw_coord>=vec2<i32>(0))&&all(raw_coord<dim)){
    let w=select(1.0-f.x,f.x,x==1)*select(1.0-f.y,f.y,y==1);
    average+=vis*w;weight_sum+=w;
    let blocker_gap=select(max(stored_depth*p.config.y-depth,0.0),0.0,stored_depth>=1.0);
    let penumbra_texels=blocker_gap*angular_radius*f32(dim.x)/p.config.x;
    penumbra+=smoothstep(0.5,3.0,penumbra_texels)*w;
   }
  }}
  // Match the static map's conservative silhouette rule for moving blockers.
  let contrast=max(second_highest-second_lowest,(highest-lowest)*0.10);
  let edge=smoothstep(0.08,0.30,contrast);
  let penumbra_factor=select(0.0,penumbra/max(weight_sum,1e-5),weight_sum>0.0);
  let fade=footprint_fade(uv,dim);
  let filtered_average=select(1.0,average/max(weight_sum,1e-5),weight_sum>0.0);
  let conservative_visibility=min(filtered_average,second_lowest);
  let edge_filtered_visibility=mix(filtered_average,conservative_visibility,edge);
  // Preserve fractional leaf transmission, but an opaque hit must never be
  // brightened back into a visible ray by filtering neighbouring texels.
  let filtered_visibility=select(edge_filtered_visibility,0.0,lowest<=1e-4);
  return vec3<f32>(filtered_visibility*fade,contrast*fade,penumbra_factor*fade);
}
fn hg(c:f32,g:f32)->f32{let gg=clamp(g,-0.95,0.95);let den=pow(max(1.0+gg*gg-2.0*gg*clamp(c,-1.0,1.0),1e-5),1.5);return (1.0-gg*gg)/(12.5663706*den);}
@compute @workgroup_size(8,8,1)
fn godray_march(@builtin(global_invocation_id) id:vec3<u32>){
 let hw=p.extents.z;let hh=p.extents.w;if(id.x>=hw||id.y>=hh){return;}
 let pixel=min(
  vec2<u32>((vec2<f32>(id.xy)+vec2<f32>(0.5))*vec2<f32>(p.extents.xy)/vec2<f32>(f32(hw),f32(hh))),
  p.extents.xy-vec2<u32>(1u));
 let uv=(vec2<f32>(pixel)+vec2<f32>(0.5))/vec2<f32>(p.extents.xy);
 let ndc=vec2<f32>(uv.x*2.0-1.0,1.0-uv.y*2.0);
 let far_h=p.inv_view_projection*vec4<f32>(ndc,0.0001,1.0);
 let far_world=far_h.xyz/max(abs(far_h.w),1e-5)*sign(far_h.w);
 let ray=normalize(far_world-p.eye.xyz);
 let depth=textureLoad(scene_depth,vec2<i32>(pixel),0);
 var surface_world=vec3<f32>(0.0);
 var max_dist=min(p.config.z,4096.0);
 if(depth>0.0){
  let h=p.inv_view_projection*vec4<f32>(ndc,depth,1.0);
  let world=h.xyz/max(abs(h.w),1e-5)*sign(h.w);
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
 let sun_phase_mid=min(hg(sun_cos,0.48)*12.5663706,2.0);
 let sun_phase_broad=min(hg(sun_cos,0.18)*12.5663706,1.25);
 let moon_phase_primary=min(hg(moon_cos,0.48)*12.5663706,3.0);
 let moon_phase_mid=min(hg(moon_cos,0.30)*12.5663706,2.0);
 let moon_phase_broad=min(hg(moon_cos,0.12)*12.5663706,1.25);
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
  moon_uv_step=vec2<f32>(dot(ray,p.moon_right.xyz),dot(ray,p.moon_up.xyz))/p.config.x;
  moon_depth_origin=dot(p.eye.xyz-p.moon_center.xyz,p.moon_dir.xyz);
  moon_depth_step=dot(ray,p.moon_dir.xyz);
 }
 var trans=1.0;var radiance=vec3<f32>(0.0);
 // Deterministic midpoint quadrature avoids frame-varying ray noise. The
 // exponential segment boundaries still concentrate samples near the camera.
 var segment_start=0.0;
 for(var i=0u;i<steps;i=i+1u){
  let u1=f32(i+1u)/f32(steps);
  let t0=segment_start;
  let t1=pow(u1,1.45)*max_dist;
  segment_start=t1;
  // Use the midpoint of each exact exponential interval. This removes
  // stochastic pixel/frame grain while preserving the complete ray integral.
  let t=0.5*(t0+t1);
  let ds=max(t1-t0,0.0);
  if(ds<=0.0){continue;}
  let distance_softening=smoothstep(max_dist*0.15,max_dist*0.90,t)*clamp(p.scattering.y,0.0,1.0);
  let world=p.eye.xyz+ray*t;
  let altitude=clamp((world.y-p.medium.z)/max(p.medium.y,1.0),0.0,1.0);
  // Keep the datum below the visible world, but bring the medium up to
  // useful density near normal camera height. Receiver clearance is handled
  // separately below; a second height-above-surface gate would erase nearly
  // every sample on terrain-facing rays from a ground-level camera.
  let altitude_density=smoothstep(0.0,0.24,altitude);
  // Fade the final volume samples before opaque ground/building receivers.
  // This prevents quality-scaled pixel reconstruction from depositing noisy radiance on
  // the surface even when the reconstructed depth is slightly imperfect.
  let receiver_clearance=max(max_dist-t,0.0);
  let receiver_density=select(1.0,smoothstep(12.0,64.0,receiver_clearance),depth>0.0);
  let density=p.medium.x*altitude_density*receiver_density;
  let attenuation=exp(-density*ds);
  var source=vec3<f32>(0.0);
  if(p.quality.z!=0u){
   let suv=sun_uv_origin+sun_uv_step*t;
   let d=sun_depth_origin+sun_depth_step*t;
   var static_data=vec3<f32>(1.0,0.0,0.0);
   if(p.flags.y!=0u){static_data=static_visibility(sun_map,suv,d,p.scattering.z);}
   var dynamic_data=vec3<f32>(1.0,0.0,0.0);
   if(p.flags.x!=0u&&p.flags.y!=0u){dynamic_data=dynamic_visibility(dynamic_sun,suv,d,p.scattering.z);}
   let vis=static_data.x*dynamic_data.x;
   let contrast=max(static_data.y,dynamic_data.y);
   let penumbra=max(static_data.z,dynamic_data.z);
   // The broad lobe stays restrained so filtered map fluctuations do not
   // become haze. Contrast strengthens coherent blocker edges without gating
   // away scattering in uniformly lit openings; fully shadowed samples remain dark.
   let edge_support=smoothstep(0.035,0.20,contrast);
   let sharp=vis*mix(0.55,1.0,edge_support);
   let mid=vis*mix(0.70,1.0,edge_support);
   let broad=vis*mix(0.85,1.0,edge_support);
   let softening=clamp(max(distance_softening,penumbra),0.0,1.0);
   let primary_weight=mix(0.74,0.56,softening);
   let mid_weight=mix(0.24,0.38,softening);
   let broad_weight=mix(0.02,0.08,softening);
   let sun_scattering=sun_phase_primary*sharp*primary_weight
       +sun_phase_mid*mid*mid_weight
       +sun_phase_broad*broad*broad_weight;
   source+=p.sun_colour.rgb*sun_horizon*sun_scattering*1.10;
  }
  if(p.quality.w!=0u){
   let muv=moon_uv_origin+moon_uv_step*t;
   let d=moon_depth_origin+moon_depth_step*t;
   var static_data=vec3<f32>(1.0,0.0,0.0);
   if(p.flags.z!=0u){static_data=static_visibility(moon_map,muv,d,p.scattering.w);}
   var dynamic_data=vec3<f32>(1.0,0.0,0.0);
   if(p.flags.x!=0u&&p.flags.z!=0u){dynamic_data=dynamic_visibility(dynamic_moon,muv,d,p.scattering.w);}
   let vis=static_data.x*dynamic_data.x;
   let contrast=max(static_data.y,dynamic_data.y);
   let penumbra=max(static_data.z,dynamic_data.z);
   // The broad lobe stays restrained so filtered map fluctuations do not
   // become haze. Contrast strengthens coherent blocker edges without gating
   // away scattering in uniformly lit openings; fully shadowed samples remain dark.
   let edge_support=smoothstep(0.035,0.20,contrast);
   let sharp=vis*mix(0.55,1.0,edge_support);
   let mid=vis*mix(0.70,1.0,edge_support);
   let broad=vis*mix(0.85,1.0,edge_support);
   let moon_softening=clamp(max(distance_softening,penumbra),0.0,1.0);
   let moon_primary_weight=mix(0.76,0.58,moon_softening);
   let moon_mid_weight=mix(0.23,0.36,moon_softening);
   let moon_broad_weight=mix(0.02,0.07,moon_softening);
   // Moon visibility is already gated by the native sky clock; no extra
   // arbitrary 0.32 attenuation is applied to its scattering lobes.
   let moon_scattering=lunar_illumination*(
       moon_phase_primary*sharp*moon_primary_weight
       +moon_phase_mid*mid*moon_mid_weight
       +moon_phase_broad*broad*moon_broad_weight);
   source+=p.moon_colour.rgb*moon_horizon*moon_scattering;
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
 let pixel=min(
  vec2<u32>((vec2<f32>(id.xy)+vec2<f32>(0.5))*vec2<f32>(p.extents.xy)/vec2<f32>(f32(hw),f32(hh))),
  p.extents.xy-vec2<u32>(1u));
 let center=vec2<f32>(pixel)+vec2<f32>(0.5);
 let z=textureLoad(scene_depth,vec2<i32>(pixel),0);
 let current=textureLoad(raw,vec2<i32>(id.xy),0);var result=current;
 if(p.flags.x!=0u){
  var old_pixel=center;var expected=z;var valid=true;
  let has_object_motion=z>0.0&&p.flags.w!=0u&&textureLoad(motion_coverage,vec2<i32>(pixel),0).x>=0.5;
  if(has_object_motion){
   old_pixel=center-textureLoad(motion,vec2<i32>(pixel),0).xy;
  }else{
   let uv=center/vec2<f32>(p.extents.xy);let ndc=vec2<f32>(uv.x*2.0-1.0,1.0-uv.y*2.0);
   // Reproject sky directions with a finite far depth; sky history is then
   // accepted only when the previous march-resolution depth is also sky.
   let reproject_depth=select(0.0001,z,z>0.0);
   let clip=p.previous_vp_times_current_inverse*vec4<f32>(ndc,reproject_depth,1.0);
   // A negative previous clip-W is behind the previous camera. Reject it,
   // and reject points outside the previous reversed-Z clip-depth interval.
   if(clip.w>1e-5){
    let n=clip.xyz/clip.w;
    if(n.z>=0.0&&n.z<=1.0){
     old_pixel=vec2<f32>((n.x*0.5+0.5)*f32(p.extents.x),(0.5-n.y*0.5)*f32(p.extents.y));
     expected=n.z;
    }else{valid=false;}
   }else{valid=false;}
  }
  let delta=old_pixel-center;
  let in_bounds=all(old_pixel>=vec2<f32>(0.0))&&old_pixel.x<f32(p.extents.x)&&old_pixel.y<f32(p.extents.y);
  if(valid&&in_bounds&&dot(delta,delta)<=2304.0){
   let old_coord=clamp(vec2<i32>(old_pixel/vec2<f32>(p.extents.xy)*vec2<f32>(p.extents.zw)),vec2<i32>(0),vec2<i32>(i32(hw)-1,i32(hh)-1));
   let old_z=textureLoad(history_depth,old_coord,0).x;
   let depth_match=select(old_z<=0.0,old_z>0.0&&expected>0.0&&abs(old_z-expected)/max(expected,1e-5)<=0.008,z>0.0);
   if(depth_match){
    var lo=vec4<f32>(1e20);var hi=vec4<f32>(-1e20);
    for(var y=-1;y<=1;y=y+1){for(var x=-1;x<=1;x=x+1){
     let tap=clamp(vec2<i32>(id.xy)+vec2<i32>(x,y),vec2<i32>(0),vec2<i32>(i32(hw)-1,i32(hh)-1));
     let v=textureLoad(raw,tap,0);lo=min(lo,v);hi=max(hi,v);
    }}
    let old_unclamped=textureLoad(history,old_coord,0);
    // Dynamic character/Populator blockers can move independently of camera
    // motion vectors. Detect a changed volumetric result at the reprojected
    // pixel and shorten history immediately, rather than leaving a shadow
    // trail that survives the ordinary 3x3 neighbourhood clamp.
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
struct VOut{@builtin(position) pos:vec4<f32>};
@vertex fn vs(@builtin(vertex_index) i:u32)->VOut{
 var p=vec2<f32>(-1.0,1.0);switch i{case 0u:{p=vec2<f32>(-1.0,-3.0);}case 1u:{p=vec2<f32>(3.0,1.0);}case 2u:{p=vec2<f32>(-1.0,1.0);}default:{p=vec2<f32>(0.0);}}
 var o:VOut;o.pos=vec4<f32>(p,0.0,1.0);return o;
}
@fragment fn fs(input:VOut)->@location(0) vec4<f32>{
 let full=vec2<i32>(textureDimensions(scene_depth));let half=vec2<i32>(textureDimensions(rays));
 let pixel=clamp(vec2<i32>(input.pos.xy),vec2<i32>(0),full-vec2<i32>(1));let z=textureLoad(scene_depth,pixel,0);
 // Full-resolution rays are already reconstructed; do not blur them.
 if(all(full==half)){return vec4<f32>(textureLoad(rays,pixel,0).rgb,0.0);}
 let pos=(vec2<f32>(pixel)+vec2<f32>(0.5))/vec2<f32>(full)*vec2<f32>(half)-vec2<f32>(0.5);
 let base=vec2<i32>(floor(pos));var sum=vec3<f32>(0.0);var weight=0.0;
 for(var y=-1;y<=1;y=y+1){for(var x=-1;x<=1;x=x+1){
  let tap=clamp(base+vec2<i32>(x,y),vec2<i32>(0),half-vec2<i32>(1));let tap_z=textureLoad(rays_depth,tap,0).x;
  if((z<=0.0)!=(tap_z<=0.0)){continue;}
  let relative_depth=abs(z-tap_z)/max(z,1e-5);
  if(z>0.0&&relative_depth>0.008){continue;}
  // The 3x3 integer footprint has only three exact Gaussian weights.
  // Use their constants instead of evaluating exp nine times per output pixel.
  let radius_sq=f32(x*x+y*y);
  let spatial=select(select(1.0,0.60653066,radius_sq>0.0),0.36787945,radius_sq>1.0);
  let depth_w=select(1.0,exp(-relative_depth*48.0),z>0.0);
  let w=spatial*depth_w;sum+=textureLoad(rays,tap,0).rgb*w;weight+=w;
 }}
 let rgb=select(vec3<f32>(0.0),sum/max(weight,1e-5),weight>1e-5);
 return vec4<f32>(rgb,0.0);
}
"#;
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use gpu::GodRaysGpu;

#[cfg(test)]
mod tests {
    use super::*;

    fn scattering_visibility(vis: f32, contrast: f32, minimum: f32) -> f32 {
        let edge_support = smoothstep(0.035, 0.20, contrast.clamp(0.0, 1.0));
        vis.clamp(0.0, 1.0) * (minimum + (1.0 - minimum) * edge_support)
    }

    fn supported_neighborhood_contrast(samples: [f32; 9]) -> f32 {
        let mut lowest = 1.0_f32;
        let mut second_lowest = 1.0_f32;
        let mut highest = 0.0_f32;
        let mut second_highest = 0.0_f32;
        for sample in samples {
            let value = sample.clamp(0.0, 1.0);
            if value < lowest {
                second_lowest = lowest;
                lowest = value;
            } else if value < second_lowest {
                second_lowest = value;
            }
            if value > highest {
                second_highest = highest;
                highest = value;
            } else if value > second_highest {
                second_highest = value;
            }
        }
        (second_highest - second_lowest)
            .max((highest - lowest) * 0.10)
            .max(0.0)
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn all_godray_wgsl_shaders_parse_and_validate() {
        assert_eq!(
            gpu::MARCH_SHADER
                .matches("return vec3<f32>(1.0,0.0,0.0);")
                .count(),
            2,
            "static and dynamic visibility must retain unoccluded scattering outside map coverage"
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
        assert_eq!(GodRayQuality::Low.resolution_scale(), 0.5);
        assert_eq!(GodRayQuality::Medium.resolution_scale(), 1.0);
        assert_eq!(GodRayQuality::High.resolution_scale(), 1.0);
        assert_eq!(GodRayQuality::Low.sun_refresh_frames(), 2);
        assert_eq!(GodRayQuality::Medium.sun_refresh_frames(), 2);
        assert_eq!(GodRayQuality::High.sun_refresh_frames(), 2);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn visibility_sampling_preserves_silhouettes_and_full_segment_integration() {
        assert!(gpu::MARCH_SHADER
            .contains("let contrast=max(second_highest-second_lowest,(highest-lowest)*0.10)"));
        assert!(!gpu::MARCH_SHADER.contains("let visibility_mean=sum_visibility/9.0"));
        assert!(!gpu::MARCH_SHADER.contains("base+vec2<i32>(-2,0)"));
        assert!(gpu::MARCH_SHADER.contains(
            "if(p.flags.x!=0u&&p.flags.y!=0u){dynamic_data=dynamic_visibility(dynamic_sun"
        ));
        assert!(gpu::MARCH_SHADER.contains(
            "if(p.flags.x!=0u&&p.flags.z!=0u){dynamic_data=dynamic_visibility(dynamic_moon"
        ));
        let rust_source = include_str!("godrays.rs");
        let production_source = rust_source
            .split("#[cfg(test)]")
            .next()
            .unwrap_or(rust_source);
        assert!(production_source.contains("u32::from(sun_visibility_map_valid),"));
        assert!(production_source.contains("frame.eye.y - settings.godrays_medium_height * 0.35"));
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
            .contains("let penumbra_texels=blocker_gap*angular_radius*f32(dim.x)/p.config.x"));
        assert!(gpu::MARCH_SHADER.contains(
            "let blocker_gap=select(max(stored_depth*p.config.y-depth,0.0),0.0,stored_depth>=1.0)"
        ));
        assert!(gpu::MARCH_SHADER.contains("penumbra+=smoothstep(0.5,3.0,penumbra_texels)*w"));
        assert!(gpu::MARCH_SHADER.contains("angular_radius:f32"));
        assert!(gpu::MARCH_SHADER.contains("p.scattering.z"));
        assert!(gpu::MARCH_SHADER.contains("p.scattering.w"));
        assert!(gpu::MARCH_SHADER.contains("let conservative_visibility=min(filtered_average,second_lowest);"));
        assert!(gpu::MARCH_SHADER.contains("sample_depth<d.y+0.5&&d.y<p.config.y"));
        assert!(gpu::MARCH_SHADER.contains("sample_depth>=stored_depth*p.config.y+0.5"));
        assert!(gpu::MARCH_SHADER.contains("fn static_tap_visibility("));
        assert!(gpu::MARCH_SHADER
            .contains("let contrast=max(second_highest-second_lowest,(highest-lowest)*0.10)"));
        assert_eq!(
            gpu::MARCH_SHADER.matches("let conservative_visibility=min(filtered_average,second_lowest);").count(),
            2,
            "static and dynamic silhouettes must both use conservative edge filtering"
        );
        assert_eq!(
            gpu::MARCH_SHADER.matches("let filtered_visibility=select(edge_filtered_visibility,0.0,lowest<=1e-4);").count(),
            2,
            "an opaque hit in either visibility map must close a single-texel leak"
        );
        assert_eq!(
            gpu::MARCH_SHADER.matches("return vec3<f32>(0.0,0.0,0.0);").count(),
            2,
            "samples outside valid visibility-map coverage must not assume unoccluded light"
        );
        assert!(!gpu::MARCH_SHADER.contains("nearest_mix"));
        assert!(!gpu::MARCH_SHADER.contains("mix(filtered_average,nearest"));
        assert_eq!(
            gpu::MARCH_SHADER
                .matches("let edge_support=smoothstep(0.035,0.20,contrast);")
                .count(),
            2,
            "solar and lunar scattering must retain a base visibility contribution"
        );
        assert_eq!(
            gpu::MARCH_SHADER
                .matches("let sharp=vis*mix(0.55,1.0,edge_support);")
                .count(),
            2
        );
        assert_eq!(
            gpu::MARCH_SHADER
                .matches("let mid=vis*mix(0.70,1.0,edge_support);")
                .count(),
            2
        );
        assert_eq!(
            gpu::MARCH_SHADER
                .matches("let broad=vis*mix(0.85,1.0,edge_support);")
                .count(),
            2
        );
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
        assert!(gpu::MARCH_SHADER.contains("let broad_weight=mix(0.02,0.08,softening)"));
        assert!(gpu::MARCH_SHADER.contains("var segment_start=0.0;"));
        assert!(gpu::MARCH_SHADER.contains("let t=0.5*(t0+t1);"));
        assert!(gpu::MARCH_SHADER.contains("let ds=max(t1-t0,0.0)"));
        assert!(!gpu::MARCH_SHADER.contains("let t=pow(sample_u,1.45)*max_dist"));
        assert!(!gpu::MARCH_SHADER.contains("fn hash_noise("));
        assert!(!gpu::MARCH_SHADER.contains("hash_noise("));
        assert!(gpu::MARCH_SHADER.contains("let t=0.5*(t0+t1);"));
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
            .contains("let distance_softening=smoothstep(max_dist*0.15,max_dist*0.90,t)"));
        assert!(gpu::MARCH_SHADER.contains("let primary_weight=mix(0.74,0.56,softening)"));
        assert!(gpu::MARCH_SHADER.contains("lunar_illumination*("));
        assert!(gpu::MARCH_SHADER.contains(
            "if(p.flags.y!=0u){static_data=static_visibility(sun_map"
        ));
        assert!(gpu::MARCH_SHADER.contains(
            "if(p.flags.z!=0u){static_data=static_visibility(moon_map"
        ));
        assert!(gpu::MARCH_SHADER.contains("if(p.flags.x!=0u&&p.flags.y!=0u)"));
        assert!(gpu::MARCH_SHADER.contains("if(p.flags.x!=0u&&p.flags.z!=0u)"));
        assert!(gpu::MARCH_SHADER.contains("sun_scattering*1.10"));
        assert_eq!(gpu::MARCH_SHADER.matches("*0.32").count(), 0);
        assert!(gpu::MARCH_SHADER.contains("let moon_scattering=lunar_illumination*("));

        assert!(gpu::TEMPORAL_SHADER.contains("bitcast<f32>(p.flags.y)"));
        assert!(gpu::TEMPORAL_SHADER.contains("abs(old_z-expected)/max(expected,1e-5)<=0.008"));
        assert!(gpu::COMPOSITE_SHADER.contains("relative_depth=abs(z-tap_z)/max(z,1e-5)"));
        assert!(gpu::COMPOSITE_SHADER.contains("relative_depth>0.008"));
        assert!(gpu::COMPOSITE_SHADER
            .contains("if(all(full==half)){return vec4<f32>(textureLoad(rays,pixel,0).rgb,0.0);}"));
        assert!(gpu::COMPOSITE_SHADER.contains("0.60653066"));
        assert!(gpu::COMPOSITE_SHADER.contains("0.36787945"));
        assert!(!gpu::COMPOSITE_SHADER.contains("exp(-0.5*f32(x*x+y*y))"));
        assert!(gpu::TEMPORAL_SHADER
            .contains("let relative_change=length(current.rgb-old_unclamped.rgb)"));
        assert!(gpu::TEMPORAL_SHADER.contains("if(clip.w>1e-5)"));
        assert!(gpu::TEMPORAL_SHADER.contains("if(n.z>=0.0&&n.z<=1.0)"));
        assert!(
            gpu::TEMPORAL_SHADER.contains("let reactive_weight=base_weight*(1.0-0.85*reactive)")
        );
    }

    #[test]
    fn uniformly_lit_volume_still_scatters_and_shadowed_volume_stays_dark() {
        assert!((scattering_visibility(1.0, 0.0, 0.55) - 0.55).abs() < 1.0e-6);
        assert_eq!(scattering_visibility(0.0, 1.0, 0.55), 0.0);
        assert!(scattering_visibility(1.0, 0.10, 0.55) > 0.55);
        assert_eq!(scattering_visibility(1.0, 1.0, 0.55), 1.0);
    }

    #[test]
    fn neighborhood_contrast_caps_single_outliers_but_keeps_soft_edges() {
        let isolated = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        let coherent_edge = [0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0];
        let soft_edge = [0.0, 0.15, 0.15, 0.0, 0.15, 0.15, 0.0, 0.15, 0.15];
        assert!((supported_neighborhood_contrast(isolated) - 0.10).abs() < 1e-6);
        assert_eq!(supported_neighborhood_contrast(coherent_edge), 1.0);
        assert!((supported_neighborhood_contrast(soft_edge) - 0.15).abs() < 1e-6);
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
            (1720, 720)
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
            (960, 540)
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
        assert!(!native_fallback, "native Sun tracking remains authoritative");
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
    fn conservative_visibility_blocks_opaque_taps_and_preserves_partial_transmission() {
        let average = 0.35;
        assert_eq!(conservative_edge_visibility(average, 0.0, 1.0, 0.10), 0.0);
        assert_eq!(conservative_edge_visibility(average, 0.0, 0.0, 1.0), 0.0);
        assert!(
            (conservative_edge_visibility(average, 0.38, 0.38, 1.0) - 0.38).abs() < 1.0e-6,
            "coherent partial transmission should keep its sampled opacity"
        );
        assert!(
            (conservative_edge_visibility(average, 0.38, 1.0, 0.10) - average).abs() < 1.0e-6,
            "a single partially transmitting leaf tap should not spread its shadow"
        );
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
        let default_segment_opacity = 1.0 - (-default_optical_depth).exp();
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
