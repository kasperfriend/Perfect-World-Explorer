//! Independent half-resolution volumetric celestial light scattering.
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
    /// Shared light maps refresh at the cadence required by the active volume
    /// consumer; lower quality may reuse them for one additional frame.
    pub const fn sun_refresh_frames(self) -> u32 {
        match self {
            Self::Low => 2,
            Self::Medium | Self::High => 1,
        }
    }
}

pub const MIN_DISTANCE: f32 = 256.0;
pub const MAX_DISTANCE: f32 = 4096.0;
pub const DEFAULT_DISTANCE: f32 = 2048.0;
pub const MAP_COVERAGE: f32 = 2048.0;
pub const MAP_MAX_DISTANCE: f32 = 4096.0;
pub const MAX_HISTORY_MOTION_PIXELS: f32 = 48.0;
pub const SUN_HORIZON_MIN_Y: f32 = super::frame::SUN_SHAFT_MIN_DIRECTION_Y;
pub const MOON_HORIZON_MIN_Y: f32 = super::frame::CELESTIAL_SHAFT_MIN_DIRECTION_Y;

pub fn effective_distance(requested: f32, camera_far: f32) -> f32 {
    let requested = if requested.is_finite() {
        requested.clamp(MIN_DISTANCE, MAX_DISTANCE)
    } else {
        DEFAULT_DISTANCE
    };
    let camera_far = if camera_far.is_finite() {
        camera_far.max(0.0)
    } else {
        MAX_DISTANCE
    };
    requested.min(camera_far).min(MAX_DISTANCE)
}

/// Stop the volume march just in front of the first raster surface. This avoids
/// integrating the final sample through a terrain/building receiver and leaving
/// a bright contact halo on the surface itself.
pub fn stop_before_surface(max_distance: f32, surface_distance: f32) -> f32 {
    if !surface_distance.is_finite() || surface_distance <= 0.0 {
        return max_distance.max(0.0);
    }
    let clearance = (surface_distance * 0.002).max(0.5);
    max_distance
        .max(0.0)
        .min((surface_distance - clearance).max(0.0))
}

pub fn step_distance(step: u32, jitter: f32, steps: u32, max_distance: f32) -> f32 {
    let count = steps.max(1) as f32;
    let u = ((step as f32 + jitter.clamp(0.0, 0.999_999)) / count).clamp(0.0, 1.0);
    u.powf(1.45) * max_distance.max(0.0)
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

/// Approximate the illuminated lunar fraction from the apparent directions
/// to the sun and moon. Opposite directions produce a full moon; aligned
/// directions produce a new moon, with a quarter phase at one-half illumination.
pub fn moon_illumination(sun_direction: Vec3, moon_direction: Vec3) -> f32 {
    let sun = sun_direction.normalize_or_zero();
    let moon = moon_direction.normalize_or_zero();
    if sun == Vec3::ZERO || moon == Vec3::ZERO {
        return 0.0;
    }
    ((1.0 - sun.dot(moon).clamp(-1.0, 1.0)) * 0.5).clamp(0.0, 1.0)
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
    0.86 * (1.0 - 0.75 * angle).min(1.0 - 0.65 * radiance)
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

    fn make_targets(device: &wgpu::Device, full: (u32, u32)) -> (Targets, (u32, u32)) {
        let half = (full.0.div_ceil(2).max(1), full.1.div_ceil(2).max(1));
        let raw = colour_texture(
            device,
            "raywatcher godrays raw half resolution",
            half,
            wgpu::TextureFormat::Rgba16Float,
        );
        let history = [
            colour_texture(
                device,
                "raywatcher godrays history A",
                half,
                wgpu::TextureFormat::Rgba16Float,
            ),
            colour_texture(
                device,
                "raywatcher godrays history B",
                half,
                wgpu::TextureFormat::Rgba16Float,
            ),
        ];
        let history_depth = [
            colour_texture(
                device,
                "raywatcher godrays history depth A",
                half,
                wgpu::TextureFormat::R32Float,
            ),
            colour_texture(
                device,
                "raywatcher godrays history depth B",
                half,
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
        (targets, half)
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
        half_extent: (u32, u32),
        history_index: usize,
        previous_view_projection: Option<Mat4>,
        previous_sources: Option<(bool, bool)>,
        previous_light_directions: Option<(Vec3, Vec3)>,
        previous_map_centers: Option<(Vec3, Vec3)>,
        previous_source_radiance: Option<(Vec3, Vec3)>,
        active: bool,
        composite_module: wgpu::ShaderModule,
        composite_layout: wgpu::BindGroupLayout,
        composite_pipelines: Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
    }

    impl GodRaysGpu {
        pub(crate) fn new(device: &wgpu::Device, extent: (u32, u32)) -> Self {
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
                label: Some("raywatcher half-resolution god-ray march"),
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
            let (targets, half_extent) = make_targets(device, extent);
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
                half_extent,
                history_index: 0,
                previous_view_projection: None,
                previous_sources: None,
                previous_light_directions: None,
                previous_map_centers: None,
                previous_source_radiance: None,
                active: false,
                composite_module,
                composite_layout,
                composite_pipelines: Vec::new(),
            }
        }

        fn resize(&mut self, device: &wgpu::Device, extent: (u32, u32)) {
            if self.extent == extent {
                return;
            }
            let (targets, half) = make_targets(device, extent);
            self.targets = targets;
            self.extent = extent;
            self.half_extent = half;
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
            self.resize(device, frame.extent);
            self.active = false;
            if settings.godrays_intensity <= 0.0 || settings.godrays_medium_density <= 0.0 {
                self.invalidate_history();
                return;
            }
            let sun_geometry_direction = frame.celestial_shafts.sun_direction.normalize_or_zero();
            let moon_geometry_direction = frame.celestial_shafts.moon_direction.normalize_or_zero();
            let sun_candidate = super::super::light_visibility::light_map_transform(
                frame.eye,
                sun_geometry_direction,
            );
            let moon_candidate = super::super::light_visibility::light_map_transform(
                frame.eye,
                moon_geometry_direction,
            );
            let sun_on = source_direction_enabled(
                frame.celestial_shafts.sun_visible,
                sun_geometry_direction,
                false,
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
                return;
            }
            // The shared maps are only valid after CanopyFogGpu has traced
            // this scene's BVH. Never sample newly allocated or stale textures
            // when the scene has no RT geometry / map generation was skipped.
            if (sun_on && visibility.sun_transform.is_none())
                || (moon_on && visibility.moon_transform.is_none())
            {
                self.invalidate_history();
                return;
            }
            let sun_transform = visibility.sun_transform.unwrap_or(sun_candidate);
            let moon_transform = visibility.moon_transform.unwrap_or(moon_candidate);
            let (hw, hh) = self.half_extent;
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
            let lunar_illumination =
                moon_illumination(sun_geometry_direction, moon_geometry_direction);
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
                    effective_distance(settings.godrays_max_distance, frame.far),
                    settings.godrays_intensity,
                ],
                medium: [
                    settings.godrays_medium_density,
                    settings.godrays_medium_height,
                    -256.0,
                    0.72,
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
                crate::diag!(
                    TimingFrame,
                    "[Raywatcher][GodRays] frame={} encode_cpu_ms={:.3} march=exponential steps={} half_extent={}x{} distance={:.0} intensity={:.2}",
                    frame.frame,
                    encode_started.elapsed().as_secs_f64() * 1000.0,
                    settings.godrays_quality.steps(),
                    hw,
                    hh,
                    effective_distance(settings.godrays_max_distance, frame.far),
                    settings.godrays_intensity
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
}
