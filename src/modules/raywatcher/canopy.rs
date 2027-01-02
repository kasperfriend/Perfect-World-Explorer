//! Optional canopy-transmittance volumetric shafts for Raywatcher.
//!
//! The only scene rays in this effect are the two 1024x1024 light-space maps.
//! The quarter-resolution fog march samples those maps; it never traces a
//! shadow ray. The CPU helpers below are the reference for the shader's
//! transmittance, phase, step-distribution and temporal-rejection rules.

#[cfg(not(target_arch = "wasm32"))]
use glam::{Mat4, Vec3};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

pub const SHAFT_MAP_SIZE: u32 = 1024;
const SHAFT_MAP_COVERAGE: f32 = 2048.0;
const SHAFT_MAX_DISTANCE: f32 = 4096.0;
const MAX_FOG_START_DISTANCE: f32 = 1024.0;
const MAX_HISTORY_MOTION_PIXELS: f32 = 64.0;
/// Continue through dense alpha-cutout foliage before failing closed, so a wall
/// behind many transparent cards is still reached by the light-space ray.
pub const MAX_SHAFT_TRACE_LAYERS: u32 = 64;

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

/// Increase occlusion contrast without multiplying the fully visible light path.
/// Values above one darken only partially attenuated map samples; open paths stay
/// at 1.0 and opaque blockers stay at 0.0.
pub fn shaft_visibility_with_strength(visibility: f32, strength: f32) -> f32 {
    if !visibility.is_finite() || !strength.is_finite() || strength <= 0.0 {
        return 0.0;
    }
    visibility.clamp(0.0, 1.0).powf(strength.clamp(0.0, 8.0))
}
const HISTORY_DEPTH_RELATIVE_LIMIT: f32 = 0.02;
const FOG_DENSITY_UNIT: f32 = 0.0015;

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

    /// Fog integration steps. High is the requested 16-step reference path.
    pub const fn fog_steps(self) -> u32 {
        match self {
            Self::Low => 8,
            Self::Medium => 12,
            Self::High => 16,
        }
    }

    /// Shared visibility maps have a two-frame maximum age at every quality;
    /// larger celestial drift or camera recentering refreshes them immediately.
    pub const fn sun_refresh_frames(self) -> u32 {
        2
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

/// Resolve the opacity of one shaft hit. A packed alpha mask is the cutout
/// decision itself; the material opacity stored beside a masked triangle is an
/// aggregate mask-fill estimate and must not attenuate its opaque texels again.
pub fn shaft_hit_opacity(material_opacity: f32, mask_coverage: f32, has_alpha_mask: bool) -> f32 {
    let opacity = if has_alpha_mask {
        mask_coverage
    } else {
        material_opacity
    };
    if opacity.is_finite() {
        opacity.clamp(0.0, 1.0)
    } else {
        0.0
    }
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

/// Convert the Fog density slider (0..=3) into world-space extinction.
/// A slider value of 1.0 is the visible medium coefficient of 0.0015.
pub fn fog_extinction_coefficient(slider_value: f32) -> f32 {
    if slider_value.is_finite() {
        slider_value.clamp(0.0, 3.0) * FOG_DENSITY_UNIT
    } else {
        0.0
    }
}

/// Height envelope for the fog medium. Density ramps in below the configured
/// world-space ceiling, then remains full-strength throughout lower terrain.
pub fn fog_height_density(height_below_ceiling: f32) -> f32 {
    if !height_below_ceiling.is_finite() {
        return 0.0;
    }
    let t = (height_below_ceiling / 180.0).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Dense-near / sparse-far normalized raymarch position.
/// CPU reference for the GPU's near-dense segment distribution. Jitter is
/// applied uniformly inside the computed world-distance interval.
pub fn step_distribution(step: u32, jitter: f32, steps: u32) -> f32 {
    let count = steps.max(1) as f32;
    let u0 = (step as f32 / count).clamp(0.0, 1.0);
    let u1 = ((step + 1) as f32 / count).clamp(0.0, 1.0);
    let start = u0.clamp(0.0, 1.0).powf(1.65);
    let end = u1.clamp(0.0, 1.0).powf(1.65);
    let j = if jitter.is_finite() {
        jitter.clamp(0.0, 1.0)
    } else {
        0.5
    };
    start + (end - start) * j
}

/// Normalized Henyey-Greenstein phase function (integrates to one over 4π).
pub fn phase_hg(cos_theta: f32, g: f32) -> f32 {
    let g = g.clamp(-0.95, 0.95);
    let c = if cos_theta.is_finite() {
        cos_theta.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let base = (1.0 + g * g - 2.0 * g * c).max(1e-5);
    let denom = (base * base.sqrt()).max(1e-6);
    (1.0 - g * g) / (4.0 * std::f32::consts::PI * denom)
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

/// Whether the shared moon visibility map is needed by either volumetric
/// consumer. This is deliberately distinct from the canopy's own moon toggle:
/// enabling moon god rays must not silently enable blue canopy fog shafts.
pub const fn moon_visibility_needed(
    moon_visible: bool,
    canopy_directional_active: bool,
    canopy_moon_shafts: bool,
    godrays_active: bool,
    godrays_moon_enabled: bool,
) -> bool {
    moon_visible
        && ((canopy_directional_active && canopy_moon_shafts)
            || (godrays_active && godrays_moon_enabled))
}

pub use super::light_visibility::should_refresh_map;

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

    /// Params for the quarter-resolution fog integration.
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
        map_data: [f32; 4], // coverage, max shaft distance, minimum camera fog distance, unused
        fog: [f32; 4],      // density, top height, visibility contrast, max view distance
        profiles: [f32; 4], // lowland mist, distant haze, localized pockets, reserved
        extents: [u32; 4],  // render width/height, fog width/height
        quality: [u32; 4],  // frame, steps, moon enabled, scale
        celestial: [u32; 4], // sun source, moon source, has dynamic occluders, reserved
    }

    /// Params for motion-vector reprojection, depth rejection and colour clamping.
    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct TemporalParams {
        previous_vp_times_current_inverse: [[f32; 4]; 4],
        extents: [u32; 4], // render width/height, fog width/height
        flags: [u32; 4],   // valid, scale, frame, has_object_motion
    }

    use super::super::light_visibility::{light_map_transform, LightMapTransform};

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
        history: [crate::mem_stats::TrackedGpuTexture; 2],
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
            "raywatcher canopy sun transmittance 1024",
            SHAFT_MAP_SIZE,
            SHAFT_MAP_SIZE,
            wgpu::TextureFormat::Rgba16Float,
        );
        let moon = tracked_texture(
            device,
            "raywatcher canopy moon transmittance 1024",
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
            history,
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
            visibility: wgpu::ShaderStages::COMPUTE | wgpu::ShaderStages::FRAGMENT,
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
        dynamic_sun_bind_group: wgpu::BindGroup,
        dynamic_moon_bind_group: wgpu::BindGroup,
        fog_pipeline: wgpu::ComputePipeline,
        temporal_pipeline: wgpu::ComputePipeline,
        composite_layout: wgpu::BindGroupLayout,
        composite_extent: wgpu::Buffer,
        composite_module: wgpu::ShaderModule,
        composite_pipelines: Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
        shaft_sun_params: wgpu::Buffer,
        shaft_moon_params: wgpu::Buffer,
        fog_params: wgpu::Buffer,
        temporal_params: wgpu::Buffer,
        /// These inputs are owned by the same RaywatcherGpu and remain stable
        /// until its render extent changes. Keep their bind groups between frames.
        fog_binding: Option<wgpu::BindGroup>,
        temporal_bindings: [Option<wgpu::BindGroup>; 2],
        composite_bindings: [Option<wgpu::BindGroup>; 2],
        targets: Targets,
        render_extent: (u32, u32),
        fog_extent: (u32, u32),
        scale: u32,
        history_index: usize,
        previous_view_projection: Option<Mat4>,
        visibility: super::super::light_visibility::LightVisibilityState,
        previous_celestial_sources: Option<(bool, bool)>,
        pipeline_compile_ms: f64,
        active: bool,
        /// Current-frame dynamic character/Populator triangles; stale depth maps
        /// are ignored whenever this is false.
        has_dynamic_occluders: bool,
    }

    impl CanopyFogGpu {
        /// Pipelines are created only when the user enables canopy fog for the
        /// first time. This is intentionally not part of Raywatcher's boot bundle.
        pub(crate) fn new(device: &wgpu::Device, render_extent: (u32, u32), scale: u32) -> Self {
            let compile_started = Instant::now();
            let pipeline_cache = super::super::shader_cache::pipeline_cache(device);
            super::super::shader_cache::prewarm_shaders(&[
                ("raywatcher canopy transmittance shafts", CANOPY_SHADER),
                (
                    "raywatcher canopy bilateral composite shader",
                    CANOPY_COMPOSITE_SHADER,
                ),
            ]);
            let shader = super::super::shader_cache::create_shader_module(
                device,
                "raywatcher canopy transmittance shafts",
                CANOPY_SHADER,
            );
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
                label: Some("raywatcher canopy fog-march bindings"),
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
                    ],
                });

            let shaft_sun_pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("raywatcher canopy sun shaft pipeline layout"),
                    bind_group_layouts: &[Some(&shaft_sun_layout)],
                    immediate_size: 0,
                });
            let shaft_moon_pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("raywatcher canopy moon shaft pipeline layout"),
                    bind_group_layouts: &[Some(&shaft_moon_layout)],
                    immediate_size: 0,
                });
            let fog_pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("raywatcher canopy fog pipeline layout"),
                    bind_group_layouts: &[Some(&fog_layout)],
                    immediate_size: 0,
                });
            let temporal_pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("raywatcher canopy temporal pipeline layout"),
                    bind_group_layouts: &[Some(&temporal_layout)],
                    immediate_size: 0,
                });

            let (shaft_sun_pipeline, shaft_moon_pipeline) = std::thread::scope(|scope| {
                let sun_h = scope.spawn(|| {
                    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("raywatcher canopy sun shaft map"),
                        layout: Some(&shaft_sun_pipeline_layout),
                        module: &shader,
                        entry_point: Some("shaft_map_sun"),
                        compilation_options: Default::default(),
                        cache: pipeline_cache.as_ref(),
                    })
                });
                let moon = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("raywatcher canopy moon shaft map"),
                    layout: Some(&shaft_moon_pipeline_layout),
                    module: &shader,
                    entry_point: Some("shaft_map_moon"),
                    compilation_options: Default::default(),
                    cache: pipeline_cache.as_ref(),
                });
                (
                    sun_h
                        .join()
                        .expect("canopy sun shaft pipeline worker panicked"),
                    moon,
                )
            });
            let dynamic_pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("raywatcher canopy dynamic occluder pipeline layout"),
                    bind_group_layouts: &[Some(&dynamic_layout)],
                    immediate_size: 0,
                });
            let dynamic_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("raywatcher canopy dynamic occluder depth pass"),
                layout: Some(&dynamic_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("dynamic_occluder_vs"),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<[f32; 3]>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![0 => Float32x3],
                    })],
                    compilation_options: Default::default(),
                },
                fragment: None,
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: pipeline_cache.as_ref(),
            });
            let dynamic_vertex_capacity = std::mem::size_of::<[f32; 3]>() as u64;
            let dynamic_vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("raywatcher canopy dynamic occluder vertices"),
                size: dynamic_vertex_capacity,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let (fog_pipeline, temporal_pipeline) = std::thread::scope(|scope| {
                let fog_h = scope.spawn(|| {
                    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("raywatcher canopy quarter-resolution fog march"),
                        layout: Some(&fog_pipeline_layout),
                        module: &shader,
                        entry_point: Some("fog_march"),
                        compilation_options: Default::default(),
                        cache: pipeline_cache.as_ref(),
                    })
                });
                let temporal = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("raywatcher canopy temporal reprojection"),
                    layout: Some(&temporal_pipeline_layout),
                    module: &shader,
                    entry_point: Some("temporal_fog"),
                    compilation_options: Default::default(),
                    cache: pipeline_cache.as_ref(),
                });
                (
                    fog_h.join().expect("canopy fog pipeline worker panicked"),
                    temporal,
                )
            });
            super::super::shader_cache::save_pipeline_cache(pipeline_cache.as_ref());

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
                        uniform_entry(3),
                    ],
                });
            let composite_module = super::super::shader_cache::create_shader_module(
                device,
                "raywatcher canopy bilateral composite shader",
                CANOPY_COMPOSITE_SHADER,
            );
            let pipeline_compile_ms = compile_started.elapsed().as_secs_f64() * 1000.0;

            let allocation_scale = if matches!(scale, 1 | 2 | 4 | 8) {
                scale
            } else {
                2
            };
            let (targets, fog_extent) = make_targets(device, render_extent, allocation_scale);
            let shaft_sun_params = uniform_buffer::<ShaftParams>(device, "canopy sun shaft params");
            let shaft_moon_params =
                uniform_buffer::<ShaftParams>(device, "canopy moon shaft params");
            let fog_params = uniform_buffer::<FogParams>(device, "canopy fog params");
            let temporal_params =
                uniform_buffer::<TemporalParams>(device, "canopy temporal params");
            let dynamic_sun_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raywatcher canopy dynamic sun occluder params"),
                layout: &dynamic_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: shaft_sun_params.as_entire_binding(),
                }],
            });
            let dynamic_moon_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raywatcher canopy dynamic moon occluder params"),
                layout: &dynamic_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: shaft_moon_params.as_entire_binding(),
                }],
            });
            let composite_extent = uniform_buffer::<[f32; 4]>(device, "canopy composite extent");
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
                dynamic_sun_bind_group,
                dynamic_moon_bind_group,
                fog_pipeline,
                temporal_pipeline,
                composite_layout,
                composite_extent,
                composite_module,
                composite_pipelines: Vec::new(),
                shaft_sun_params,
                shaft_moon_params,
                fog_params,
                temporal_params,
                fog_binding: None,
                temporal_bindings: [None, None],
                composite_bindings: [None, None],
                targets,
                render_extent,
                fog_extent,
                scale: if matches!(scale, 1 | 2 | 4 | 8) {
                    scale
                } else {
                    2
                },
                history_index: 0,
                previous_view_projection: None,
                visibility: super::super::light_visibility::LightVisibilityState::default(),
                previous_celestial_sources: None,
                pipeline_compile_ms,
                active: false,
                has_dynamic_occluders: false,
            }
        }

        fn resize(&mut self, device: &wgpu::Device, render_extent: (u32, u32), scale: u32) {
            let scale = match scale {
                1 | 2 | 4 | 8 => scale,
                _ => 2,
            };
            if self.render_extent == render_extent && self.scale == scale {
                return;
            }
            let (targets, fog_extent) = make_targets(device, render_extent, scale);
            self.targets = targets;
            // The target views and the parent Raywatcher depth/motion views are
            // recreated together on an extent change; discard every group that
            // retains one of the old views before recording against new targets.
            self.fog_binding = None;
            self.temporal_bindings = [None, None];
            self.composite_bindings = [None, None];
            self.render_extent = render_extent;
            self.fog_extent = fog_extent;
            self.scale = scale;
            self.history_index = 0;
            self.previous_view_projection = None;
            self.visibility.reset();
            self.previous_celestial_sources = None;
            self.active = false;
            self.has_dynamic_occluders = false;
        }

        /// Read-only view of the shared static and dynamic celestial visibility
        /// maps. Independent volumetric consumers bind these same maps rather
        /// than generating duplicate scene visibility passes.
        pub(crate) fn visibility_views(
            &self,
        ) -> super::super::light_visibility::LightVisibilityViews<'_> {
            super::super::light_visibility::LightVisibilityViews {
                sun: &self.targets.sun_view,
                moon: &self.targets.moon_view,
                dynamic_sun_depth: &self.targets.dynamic_sun_depth_view,
                dynamic_moon_depth: &self.targets.dynamic_moon_depth_view,
                has_dynamic_occluders: self.has_dynamic_occluders,
                sun_transform: self.visibility.sun_transform,
                moon_transform: self.visibility.moon_transform,
            }
        }

        pub(crate) fn invalidate_history(&mut self) {
            // This is also called when the feature is switched OFF. Clear the
            // active flag so the retained CanopyFogGpu cannot composite its
            // previous frame over the scene after the checkbox is disabled.
            self.active = false;
            self.previous_view_projection = None;
            self.history_index = 0;
            self.visibility.reset();
            self.previous_celestial_sources = None;
            self.has_dynamic_occluders = false;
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
                ],
            })
        }

        fn draw_dynamic_occluder_map(
            &self,
            encoder: &mut wgpu::CommandEncoder,
            bind_group: &wgpu::BindGroup,
            depth_view: &wgpu::TextureView,
            vertex_count: u32,
            label: &'static str,
        ) {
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
                multiview_mask: None,
            });
            if vertex_count > 0 {
                pass.set_pipeline(&self.dynamic_pipeline);
                pass.set_bind_group(0, bind_group, &[]);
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
                label: Some("raywatcher canopy temporal accumulation bindings"),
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
            run_fog: bool,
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
            // Ambient fog is a view-ray integration and does not need the
            // scene BVH. Only the optional Sun/Moon visibility terms require it.
            let has_static_bvh = scene.counts.nodes > 0 && scene.counts.triangles > 0;
            if !has_static_bvh {
                self.visibility.reset();
            }
            let eye = if frame.eye.is_finite() {
                frame.eye
            } else {
                Vec3::ZERO
            };
            let dynamic_vertex_count = (dynamic_vertices.len() / 3 * 3) as u32;
            self.has_dynamic_occluders = has_static_bvh && dynamic_vertex_count > 0;
            let sun_dir = frame.celestial_shafts.sun_direction.normalize_or_zero();
            let moon_dir = if frame.celestial_shafts.moon_direction.is_finite() {
                frame.celestial_shafts.moon_direction.normalize_or_zero()
            } else {
                Vec3::Y
            };
            let sun_candidate = light_map_transform(eye, sun_dir);
            let moon_candidate = light_map_transform(eye, moon_dir);
            let fog_directional_active = has_static_bvh
                && run_fog
                && settings.canopy_fog_density > 0.0
                && settings.canopy_shaft_strength > 0.0;
            let godrays_active = has_static_bvh && settings.godrays_active();
            let sun_source_visible = has_static_bvh
                && sun_term_enabled(frame.celestial_shafts.sun_visible)
                && sun_dir.y > super::super::frame::SUN_SHAFT_MIN_DIRECTION_Y;
            // Shared map generation follows actual directional consumers, not
            // merely their checkboxes. Ambient-only fog needs no celestial map.
            let fog_sun_active = fog_directional_active && sun_source_visible;
            let sun_active = (fog_directional_active || godrays_active) && sun_source_visible;
            // The shared moon map is required if either effective consumer needs
            // it, while the fog shader obeys only its own source toggle.
            let fog_moon_active = fog_directional_active
                && moon_term_enabled(
                    frame.celestial_shafts.moon_visible,
                    settings.canopy_moon_shafts,
                )
                && moon_dir.y > super::super::frame::CELESTIAL_SHAFT_MIN_DIRECTION_Y;
            let moon_active = moon_visibility_needed(
                frame.celestial_shafts.moon_visible,
                fog_directional_active,
                settings.canopy_moon_shafts,
                godrays_active,
                settings.godrays_moon_enabled,
            ) && moon_dir.y
                > super::super::frame::CELESTIAL_SHAFT_MIN_DIRECTION_Y;
            let force_map_refresh =
                self.visibility
                    .camera_requires_refresh(eye, sun_active, moon_active);
            // A map recenter changes the projection used by every volume sample;
            // discard temporal history on that same frame. With no celestial
            // source there is no visibility-map anchor to refresh, and ambient
            // fog must still be allowed to accumulate history.
            let moved_far = force_map_refresh;
            // Canopy fog/shafts and volumetric god rays are independent layers.
            // Keep the canopy's own directional contribution when both are on;
            // the two layers are composited separately in the HDR destination.
            let celestial_sources = (fog_sun_active, fog_moon_active);
            let celestial_changed =
                celestial_sources_changed(self.previous_celestial_sources, celestial_sources);

            let quality = settings.canopy_sun_quality;
            // Reuse the shared static maps for at most two frames when the
            // light direction remains within half a map texel. Camera recentering
            // and larger celestial changes still force an immediate rebuild.
            let sun_refresh = self.visibility.sun_requires_refresh(
                frame.frame,
                force_map_refresh,
                sun_candidate.direction,
            );
            let moon_refresh = self.visibility.moon_requires_refresh(
                frame.frame,
                force_map_refresh,
                moon_candidate.direction,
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
                    self.visibility.sun_transform = Some(sun_candidate);
                    queue.write_buffer(
                        &self.shaft_sun_params,
                        0,
                        bytemuck::bytes_of(&make_shaft_params(sun_candidate)),
                    );
                }
            } else {
                self.visibility.last_sun_refresh = None;
            }
            if moon_active {
                if moon_refresh {
                    self.visibility.moon_transform = Some(moon_candidate);
                    queue.write_buffer(
                        &self.shaft_moon_params,
                        0,
                        bytemuck::bytes_of(&make_shaft_params(moon_candidate)),
                    );
                }
            } else {
                self.visibility.last_moon_refresh = None;
            }

            // Keep each cached texture paired with the exact projection that generated it.
            let sun_map = self.visibility.sun_transform.unwrap_or(sun_candidate);
            let moon_map = self.visibility.moon_transform.unwrap_or(moon_candidate);
            let scale = self.scale;
            let (fw, fh) = self.fog_extent;
            let fog_params = FogParams {
                inv_view_projection: if frame.inv_view_projection.is_finite() {
                    frame.inv_view_projection
                } else {
                    glam::Mat4::IDENTITY
                }
                .to_cols_array_2d(),
                eye: eye.extend(1.0).to_array(),
                sun_dir: if sun_map.direction.is_finite() {
                    sun_map.direction
                } else {
                    Vec3::Y
                }
                .extend(0.0)
                .to_array(),
                moon_dir: if moon_map.direction.is_finite() {
                    moon_map.direction
                } else {
                    Vec3::Y
                }
                .extend(0.0)
                .to_array(),
                // FrameParams::sun tracks the active directional light, which
                // becomes the Moon at night. Never let moon radiance leak into
                // the independent solar term, even if a future shader edit
                // accidentally weakens the source flag.
                sun_colour: (if fog_sun_active {
                    let c = frame.sun.colour * frame.sun.intensity;
                    if c.is_finite() {
                        c.max(Vec3::ZERO)
                    } else {
                        Vec3::ZERO
                    }
                } else {
                    Vec3::ZERO
                })
                .extend(0.0)
                .to_array(),
                // A non-directional environment term keeps ordinary volumetric
                // fog visible across the full camera view. Sun/Moon sources below
                // add directional shafts on top; they do not create the base fog.
                ambient_colour: frame.fog_ambient.extend(0.0).to_array(),
                right: if sun_map.right.is_finite() {
                    sun_map.right
                } else {
                    Vec3::X
                }
                .extend(0.0)
                .to_array(),
                up: if sun_map.up.is_finite() {
                    sun_map.up
                } else {
                    Vec3::Y
                }
                .extend(0.0)
                .to_array(),
                sun_map_center: if sun_map.center.is_finite() {
                    sun_map.center
                } else {
                    Vec3::ZERO
                }
                .extend(1.0)
                .to_array(),
                moon_right: if moon_map.right.is_finite() {
                    moon_map.right
                } else {
                    Vec3::X
                }
                .extend(0.0)
                .to_array(),
                moon_up: if moon_map.up.is_finite() {
                    moon_map.up
                } else {
                    Vec3::Y
                }
                .extend(0.0)
                .to_array(),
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
                    fog_extinction_coefficient(settings.canopy_fog_density),
                    settings.canopy_fog_top_height,
                    settings.canopy_shaft_strength,
                    effective_fog_distance(settings.canopy_fog_distance, frame.far),
                ],
                profiles: [
                    settings.canopy_fog_lowland,
                    settings.canopy_fog_haze,
                    settings.canopy_fog_pockets,
                    0.0,
                ],
                extents: [frame.extent.0, frame.extent.1, fw, fh],
                quality: [
                    frame.frame,
                    quality.fog_steps(),
                    u32::from(settings.canopy_moon_shafts),
                    scale,
                ],
                celestial: [
                    u32::from(fog_sun_active),
                    u32::from(fog_moon_active),
                    u32::from(self.has_dynamic_occluders),
                    0,
                ],
            };
            queue.write_buffer(&self.fog_params, 0, bytemuck::bytes_of(&fog_params));

            let history_read = self.history_index;
            let history_write = 1 - history_read;
            let camera_reset = frame.history_valid == 0 || moved_far;
            let history_valid =
                self.previous_view_projection.is_some() && !camera_reset && !celestial_changed;
            let previous_vp = self
                .previous_view_projection
                .unwrap_or(unjittered_view_projection);
            let previous_vp_times_current_inverse =
                crate::reprojection::clip_to_prev_clip(unjittered_view_projection, previous_vp);
            let temporal_params = TemporalParams {
                previous_vp_times_current_inverse: previous_vp_times_current_inverse
                    .to_cols_array_2d(),
                extents: [frame.extent.0, frame.extent.1, fw, fh],
                flags: [
                    u32::from(history_valid),
                    scale,
                    frame.frame,
                    u32::from(has_object_motion),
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
            if run_fog {
                if self.fog_binding.is_none() {
                    self.fog_binding = Some(self.fog_bind_group(device, depth));
                }
                if self.temporal_bindings[history_read].is_none() {
                    self.temporal_bindings[history_read] = Some(self.temporal_bind_group(
                        device,
                        depth,
                        motion,
                        motion_coverage,
                        history_read,
                        history_write,
                    ));
                }
            }
            let bind_fog = self.fog_binding.as_ref();
            let bind_temporal = self.temporal_bindings[history_read].as_ref();

            let mut shaft_cpu_ms = 0.0;
            if let Some(queries) = timestamp_queries {
                encoder.write_timestamp(queries, crate::gpu::GPU_QUERY_CANOPY_SHAFT_START);
            }
            if !sun_active {
                self.visibility.last_sun_refresh = None;
            }
            if !moon_active {
                self.visibility.last_moon_refresh = None;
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
                    label: Some("raywatcher canopy sun shaft map 1024x1024"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.shaft_sun_pipeline);
                pass.set_bind_group(0, &bind_sun_shaft, &[]);
                pass.dispatch_workgroups(SHAFT_MAP_SIZE.div_ceil(8), SHAFT_MAP_SIZE.div_ceil(8), 1);
                drop(pass);
                shaft_cpu_ms += started.elapsed().as_secs_f64() * 1000.0;
                self.visibility.last_sun_refresh = Some(frame.frame);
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
                    label: Some("raywatcher canopy moon shaft map 1024x1024"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.shaft_moon_pipeline);
                pass.set_bind_group(0, &bind_moon_shaft, &[]);
                pass.dispatch_workgroups(SHAFT_MAP_SIZE.div_ceil(8), SHAFT_MAP_SIZE.div_ceil(8), 1);
                drop(pass);
                shaft_cpu_ms += started.elapsed().as_secs_f64() * 1000.0;
                self.visibility.last_moon_refresh = Some(frame.frame);
            }
            let dynamic_started = Instant::now();
            // When no moving geometry exists, leave the previous depth maps
            // untouched and make consumers skip them entirely. The next frame
            // with actors clears before drawing, so stale blockers never leak.
            if self.has_dynamic_occluders {
                if sun_active {
                    self.draw_dynamic_occluder_map(
                        encoder,
                        &self.dynamic_sun_bind_group,
                        &self.targets.dynamic_sun_depth_view,
                        dynamic_vertex_count,
                        "raywatcher canopy dynamic sun occluder depth map",
                    );
                }
                if moon_active {
                    self.draw_dynamic_occluder_map(
                        encoder,
                        &self.dynamic_moon_bind_group,
                        &self.targets.dynamic_moon_depth_view,
                        dynamic_vertex_count,
                        "raywatcher canopy dynamic moon occluder depth map",
                    );
                }
            }
            shaft_cpu_ms += dynamic_started.elapsed().as_secs_f64() * 1000.0;
            if let Some(queries) = timestamp_queries {
                encoder.write_timestamp(queries, crate::gpu::GPU_QUERY_CANOPY_SHAFT_END);
                if run_fog {
                    encoder.write_timestamp(queries, crate::gpu::GPU_QUERY_CANOPY_FOG_START);
                }
            }

            let fog_started = Instant::now();
            if run_fog && fw > 0 && fh > 0 {
                let (Some(fog_bg), Some(temp_bg)) = (bind_fog, bind_temporal) else {
                    return;
                };
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("raywatcher canopy volumetric fog quarter-resolution"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.fog_pipeline);
                pass.set_bind_group(0, fog_bg, &[]);
                pass.dispatch_workgroups(fw.div_ceil(8), fh.div_ceil(8), 1);
                drop(pass);
                if let Some(queries) = timestamp_queries {
                    encoder.write_timestamp(queries, crate::gpu::GPU_QUERY_CANOPY_FOG_END);
                }
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("raywatcher canopy motion-reprojected temporal accumulation"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.temporal_pipeline);
                pass.set_bind_group(0, temp_bg, &[]);
                pass.dispatch_workgroups(fw.div_ceil(8), fh.div_ceil(8), 1);
                drop(pass);
                self.history_index = history_write;
                if unjittered_view_projection.is_finite() {
                    self.previous_view_projection = Some(unjittered_view_projection);
                }
                self.previous_celestial_sources = Some(celestial_sources);
                self.active = true;
            } else {
                self.previous_view_projection = None;
                self.previous_celestial_sources = None;
                self.active = false;
            }
            let fog_cpu_ms = fog_started.elapsed().as_secs_f64() * 1000.0;
            if frame.frame % 60 == 0 {
                eprintln!(
                    "[Raywatcher][Canopy] frame={} fog_encode_cpu_ms={:.3} shaft_map_encode_cpu_ms={:.3} pipeline_compile_ms={:.3} (GPU pass durations are in TimingFrame telemetry when timestamp queries are available)",
                    frame.frame, fog_cpu_ms, shaft_cpu_ms, self.pipeline_compile_ms
                );
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn composite(
            &mut self,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            encoder: &mut wgpu::CommandEncoder,
            destination: &wgpu::TextureView,
            format: wgpu::TextureFormat,
            destination_extent: (u32, u32),
            depth: &wgpu::TextureView,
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
            if !self
                .composite_pipelines
                .iter()
                .any(|(known, _)| *known == format)
            {
                let pipeline_started = Instant::now();
                let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("raywatcher canopy composite layout"),
                    bind_group_layouts: &[Some(&self.composite_layout)],
                    immediate_size: 0,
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
                let pipeline_cache = super::super::shader_cache::pipeline_cache(device);
                let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("raywatcher canopy depth-aware fog composite"),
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
                            blend: Some(blend),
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
                self.pipeline_compile_ms += pipeline_started.elapsed().as_secs_f64() * 1000.0;
                eprintln!(
                    "[Raywatcher][Canopy] output_pipeline_created total_pipeline_compile_ms={:.3}",
                    self.pipeline_compile_ms
                );
            }
            let Some((_, pipeline)) = self
                .composite_pipelines
                .iter()
                .find(|(known, _)| *known == format)
            else {
                return;
            };
            let history_index = self.history_index;
            if self.composite_bindings[history_index].is_none() {
                self.composite_bindings[history_index] =
                    Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("raywatcher canopy bilateral upsample bindings"),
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
            let Some(bind_group) = self.composite_bindings[history_index].as_ref() else {
                return;
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("raywatcher canopy depth-aware fog composite"),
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
            pass.set_bind_group(0, bind_group, &[]);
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
    profiles: vec4<f32>,
    extents: vec4<u32>,
    quality: vec4<u32>,
    celestial: vec4<u32>,
};
struct TemporalParams {
    previous_vp_times_current_inverse: mat4x4<f32>,
    extents: vec4<u32>,
    flags: vec4<u32>, // valid, scale, frame, has_object_motion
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
@group(0) @binding(18) var out_history_fog: texture_storage_2d<rgba16float, write>;
@group(0) @binding(19) var out_history_depth: texture_storage_2d<r32float, write>;
@group(0) @binding(20) var dynamic_sun_map: texture_depth_2d;
@group(0) @binding(21) var dynamic_moon_map: texture_depth_2d;

@vertex
fn dynamic_occluder_vs(@location(0) world_position: vec3<f32>) -> @builtin(position) vec4<f32> {
    let relative = world_position - shaft.eye.xyz;
    let ndc_x = dot(relative, shaft.right.xyz) * (2.0 / max(shaft.map.x, 1e-4));
    // Render-target rows increase downward, while the light-map compute grid
    // increases with +up, so invert NDC Y to keep the two projections identical.
    let ndc_y = -dot(relative, shaft.up.xyz) * (2.0 / max(shaft.map.x, 1e-4));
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
    let inv = 1.0 / select(min(det, -1e-12), max(det, 1e-12), det >= 0.0);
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

fn closest_hit(
    origin: vec3<f32>,
    direction: vec3<f32>,
    inv_dir: vec3<f32>,
    t_min: f32,
    t_max: f32,
) -> Hit {
    var result: Hit;
    result.t = t_max;
    result.index = 0xffffffffu;
    result.bary = vec2<f32>(0.0);
    if shaft.map.w < 1.0 { return result; }
    if box_hit(nodes[0].bounds_min.xyz, nodes[0].bounds_max.xyz, origin, inv_dir, t_min, t_max) < 0.0 {
        return result;
    }
    var stack: array<u32, 42>;
    var sp = 1u;
    stack[0] = 0u;
    loop {
        if sp == 0u { break; }
        sp = sp - 1u;
        let node_index = stack[sp];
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
                let near_node = select(right, left, lh <= rh);
                let far_node = select(left, right, lh <= rh);
                stack[sp] = far_node; sp = sp + 1u;
                stack[sp] = near_node; sp = sp + 1u;
            } else if lh >= 0.0 {
                stack[sp] = left; sp = sp + 1u;
            } else if rh >= 0.0 {
                stack[sp] = right; sp = sp + 1u;
            }
        }
    }
    return result;
}

fn alpha_mask_bit(lo25: u32, hi24: u32, x: u32, y: u32) -> f32 {
    let bit = y * 7u + x;
    var value = 0u;
    if bit < 25u {
        value = (lo25 >> bit) & 1u;
    } else {
        value = (hi24 >> (bit - 25u)) & 1u;
    }
    return f32(value);
}

fn alpha_mask_coverage(low: u32, high: u32, bary: vec2<f32>) -> f32 {
    if (low | high) == 0u { return 1.0; }
    let lo25 = (low & 0x00ffffffu) | ((low >> 7u) & 0x01000000u);
    let hi24 = (high & 0x00ffffffu) | ((high >> 7u) & 0x01000000u);
    let s = saturate(bary.x);
    let t = saturate(bary.y / max(1.0 - s, 1e-4));
    // The packed source mask contains a 7x7 binary grid. Reconstruct its
    // fractional coverage bilinearly so a ray near a leaf-mask boundary does
    // not flicker between fully open and fully attenuated as map texels move.
    // The seven mask values are cell-centred coverage samples, not values
    // on triangle corners. Offset by half a cell so solid cell centres stay
    // fully covered and interpolation is confined to their shared edges.
    let grid = clamp(vec2<f32>(s, t) * 7.0 - vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(6.0));
    let base = min(vec2<u32>(grid), vec2<u32>(6u));
    let next = min(base + vec2<u32>(1u), vec2<u32>(6u));
    let f = fract(grid);
    let a = alpha_mask_bit(lo25, hi24, base.x, base.y);
    let b = alpha_mask_bit(lo25, hi24, next.x, base.y);
    let c = alpha_mask_bit(lo25, hi24, base.x, next.y);
    let d = alpha_mask_bit(lo25, hi24, next.x, next.y);
    return clamp(mix(mix(a, b, f.x), mix(c, d, f.x), f.y), 0.0, 1.0);
}

fn trace_shaft(origin: vec3<f32>) -> vec4<f32> {
    let dir_l2 = dot(shaft.light_dir.xyz, shaft.light_dir.xyz);
    let direction = select(vec3<f32>(0.0, 1.0, 0.0), shaft.light_dir.xyz * inverseSqrt(max(dir_l2, 1e-8)), dir_l2 > 1e-8);
    // Every alpha layer is searched along the same light ray. Compute its safe
    // inverse once instead of repeating the reciprocal setup per BVH traversal.
    let inv_dir = safe_inv_dir(direction);
    var transmission = 1.0;
    var first_solid = shaft.map.y;
    var t_min = 0.04;
    // Reaching the cap without finding a solid hit is not evidence of an open
    // path. Fail closed rather than leaking sunlight through dense foliage
    // before a building that lies farther along the same ray.
    var layer_budget_exhausted = true;
    for (var layer = 0u; layer < 64u; layer = layer + 1u) {
        let hit = closest_hit(origin, direction, inv_dir, t_min, shaft.map.y);
        if hit.index == 0xffffffffu {
            layer_budget_exhausted = false;
            break;
        }
        let mask_low = bitcast<u32>(tris[hit.index].c.w);
        let mask_high = bitcast<u32>(tris[hit.index].n.w);
        let has_alpha_mask = (mask_low | mask_high) != 0u;
        var mask_coverage = 1.0;
        if has_alpha_mask {
            mask_coverage = alpha_mask_coverage(mask_low, mask_high, hit.bary);
        }
        if mask_coverage <= 0.001 {
            t_min = hit.t + 0.06;
            continue;
        }
        let mat_index = min(u32(round(tris[hit.index].b.w)), max(u32(shaft.map.z), 1u) - 1u);
        let material_opacity = saturate(materials[mat_index].surface.w);
        if has_alpha_mask || material_opacity < 0.99 {
            // A packed mask is already the raster alpha-cutout decision.
            // Material opacity on these triangles is an aggregate mask-fill
            // estimate, not a second transmission factor. Multiplying the two
            // made a 48/49-filled opaque wall pass about 8% of the light.
            // Unmasked, genuinely blended materials still use scalar opacity.
            let opacity = select(material_opacity, mask_coverage, has_alpha_mask);
            transmission = transmission * (1.0 - opacity);
            t_min = hit.t + 0.08;
            if transmission <= 0.01 {
                transmission = 0.0;
                layer_budget_exhausted = false;
                break;
            }
        } else {
            first_solid = hit.t;
            layer_budget_exhausted = false;
            break;
        }
    }
    if layer_budget_exhausted { transmission = 0.0; }
    return vec4<f32>(saturate(transmission), first_solid, 0.0, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn shaft_map_sun(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= 1024u || id.y >= 1024u { return; }
    let uv = (vec2<f32>(id.xy) + vec2<f32>(0.5)) / 1024.0;
    let origin = shaft.eye.xyz
        + shaft.right.xyz * ((uv.x - 0.5) * shaft.map.x)
        + shaft.up.xyz * ((uv.y - 0.5) * shaft.map.x);
    textureStore(out_sun, vec2<i32>(id.xy), trace_shaft(origin));
}

@compute @workgroup_size(8, 8, 1)
fn shaft_map_moon(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= 1024u || id.y >= 1024u { return; }
    let uv = (vec2<f32>(id.xy) + vec2<f32>(0.5)) / 1024.0;
    let origin = shaft.eye.xyz
        + shaft.right.xyz * ((uv.x - 0.5) * shaft.map.x)
        + shaft.up.xyz * ((uv.y - 0.5) * shaft.map.x);
    textureStore(out_moon, vec2<i32>(id.xy), trace_shaft(origin));
}

fn phase_hg(cos_theta: f32, g: f32) -> f32 {
    let gg = clamp(g, -0.95, 0.95);
    let c = clamp(cos_theta, -1.0, 1.0);
    let b = max(1.0 + gg * gg - 2.0 * gg * c, 1e-5);
    let d = max(b * sqrt(max(b, 1e-6)), 1e-6);
    return (1.0 - gg * gg) / (4.0 * 3.14159265 * d);
}

fn map_uv(world: vec3<f32>, center: vec3<f32>, right: vec3<f32>, up: vec3<f32>) -> vec2<f32> {
    let rel = world - center;
    return vec2<f32>(
        dot(rel, right) / max(fog.map_data.x, 1e-4) + 0.5,
        dot(rel, up) / max(fog.map_data.x, 1e-4) + 0.5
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
    // Evaluate the blocker test per tap before filtering. This keeps opaque
    // building/terrain silhouettes correct while softening the edge itself.
    if sample_depth < shaft_data.y && shaft_data.y < fog.map_data.y {
        return 0.0;
    }
    return saturate(shaft_data.x);
}

fn map_visibility(map_tex: texture_2d<f32>, uv: vec2<f32>, sample_depth: f32) -> f32 {
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) {
        return 1.0;
    }
    let dim = vec2<i32>(textureDimensions(map_tex));
    // The old integer lookup produced razor-sharp one-map-texel transitions.
    // Bilinear filtering makes leaf gaps and object silhouettes blend smoothly
    // across adjacent 1024x1024 shaft texels rather than snapping between them.
    let sample_pos = uv * vec2<f32>(dim) - vec2<f32>(0.5);
    let base = vec2<i32>(floor(sample_pos));
    let frac = fract(sample_pos);
    let top_left = map_texel_visibility(map_tex, base, dim, sample_depth);
    let top_right = map_texel_visibility(map_tex, base + vec2<i32>(1, 0), dim, sample_depth);
    let bottom_left = map_texel_visibility(map_tex, base + vec2<i32>(0, 1), dim, sample_depth);
    let bottom_right = map_texel_visibility(map_tex, base + vec2<i32>(1, 1), dim, sample_depth);
    let top = mix(top_left, top_right, frac.x);
    let bottom = mix(bottom_left, bottom_right, frac.x);
    return saturate(mix(top, bottom, frac.y));
}

fn dynamic_depth_visibility(map_tex: texture_depth_2d, uv: vec2<f32>, sample_depth: f32) -> f32 {
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) {
        return 1.0;
    }
    let dim = max(vec2<i32>(textureDimensions(map_tex)), vec2<i32>(1));
    let sample_pos = uv * vec2<f32>(dim) - vec2<f32>(0.5);
    let base = vec2<i32>(floor(sample_pos));
    let frac = clamp(fract(sample_pos), vec2<f32>(0.0), vec2<f32>(1.0));
    let last = max(dim - vec2<i32>(1), vec2<i32>(0));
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
    return saturate(mix(top, bottom, frac.y));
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
    let inv_rw_rh = 1.0 / max(vec2<f32>(f32(rw), f32(rh)), vec2<f32>(1.0));
    let uv = (vec2<f32>(full_pixel) + vec2<f32>(0.5)) * inv_rw_rh;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    // Reversed-Z has its far plane at zero. A tiny positive depth avoids the
    // w=0 direction-at-infinity singularity on infinite-far projections.
    let far_h = fog.inv_view_projection * vec4<f32>(ndc, 0.0001, 1.0);
    let far_world = far_h.xyz / (max(abs(far_h.w), 1e-5) * select(-1.0, 1.0, far_h.w >= 0.0));
    let rd_raw = far_world - fog.eye.xyz;
    let ray_dir = rd_raw * inverseSqrt(max(dot(rd_raw, rd_raw), 1e-8));
    var max_distance = min(fog.fog.w, 4096.0);
    if depth > 0.0 {
        let world_h = fog.inv_view_projection * vec4<f32>(ndc, depth, 1.0);
        let world = world_h.xyz / (max(abs(world_h.w), 1e-5) * select(-1.0, 1.0, world_h.w >= 0.0));
        max_distance = min(max_distance, distance(world, fog.eye.xyz));
    }
    max_distance = max(max_distance, 0.0);
    // Fog starts at a user-controlled distance from the camera, not at the
    // camera plane. This keeps nearby/foreground objects crisp and unobscured.
    let start_distance = clamp(fog.map_data.z, 0.0, max_distance);
    if max_distance <= start_distance {
        textureStore(out_raw_fog, vec2<i32>(id.xy), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    let steps = max(fog.quality.y, 1u);
    // Deterministic midpoint quadrature keeps fog coverage stable across pixels
    // and frames. Temporal reprojection handles camera motion, not fresh sample noise.
    var transmittance = 1.0;
    var scatter = vec3<f32>(0.0);
    // Strength zero produces no shaft radiance, so avoid all map work in that case.
    let shaft_enabled = fog.fog.z > 0.0;
    let sun_on = fog.celestial.x != 0u && shaft_enabled;
    let moon_on = fog.quality.z != 0u && fog.celestial.y != 0u && shaft_enabled;
    // Each map projection is affine along the view ray. Compute its origin and
    // per-unit-distance slope once, rather than repeating several dot products
    // and reconstructing the light-plane origin at every fog step.
    let inv_map_data_x = 1.0 / max(fog.map_data.x, 1e-4);
    var sun_uv_origin = vec2<f32>(0.0);
    var sun_uv_step = vec2<f32>(0.0);
    var sun_depth_origin = 0.0;
    var sun_depth_step = 0.0;
    var sun_phase = 0.0;
    if sun_on {
        sun_uv_origin = map_uv(fog.eye.xyz, fog.sun_map_center.xyz, fog.right.xyz, fog.up.xyz);
        sun_uv_step = vec2<f32>(dot(ray_dir, fog.right.xyz), dot(ray_dir, fog.up.xyz)) * inv_map_data_x;
        sun_depth_origin = dot(fog.eye.xyz - fog.sun_map_center.xyz, fog.sun_dir.xyz);
        let sun_dot = dot(ray_dir, fog.sun_dir.xyz);
        sun_depth_step = sun_dot;
        sun_phase = phase_hg(sun_dot, 0.6) * 12.5663706;
    }
    var moon_uv_origin = vec2<f32>(0.0);
    var moon_uv_step = vec2<f32>(0.0);
    var moon_depth_origin = 0.0;
    var moon_depth_step = 0.0;
    var moon_phase = 0.0;
    if moon_on {
        moon_uv_origin = map_uv(
            fog.eye.xyz,
            fog.moon_map_center.xyz,
            fog.moon_right.xyz,
            fog.moon_up.xyz,
        );
        moon_uv_step = vec2<f32>(dot(ray_dir, fog.moon_right.xyz), dot(ray_dir, fog.moon_up.xyz)) * inv_map_data_x;
        moon_depth_origin = dot(fog.eye.xyz - fog.moon_map_center.xyz, fog.moon_dir.xyz);
        let moon_dot = dot(ray_dir, fog.moon_dir.xyz);
        moon_depth_step = moon_dot;
        moon_phase = phase_hg(moon_dot, 0.3) * 12.5663706;
    }
    let range = max_distance - start_distance;
    let shaft_exp = max(fog.fog.z, 0.001);
    let inv_steps = 1.0 / max(f32(steps), 1.0);
    let fade_start = start_distance + range * 0.005;
    let fade_end = start_distance + range * 0.12;
    let base_source = max(
        fog.ambient_colour.rgb * 0.72,
        vec3<f32>(0.18, 0.21, 0.26),
    );
    let sun_phase_col = fog.sun_colour.rgb * sun_phase;
    let moon_phase_col = vec3<f32>(0.30, 0.48, 1.0) * (0.12 * moon_phase);
    var segment_start = start_distance;
    for (var step = 0u; step < steps; step = step + 1u) {
        // Stratify the sample inside the actual world-distance interval. The
        // full near-to-far integral is preserved while only one nonlinear
        // boundary evaluation is needed per step.
        let u1 = f32(step + 1u) * inv_steps;
        let t0 = segment_start;
        let t1 = start_distance + range * pow(u1, 1.65);
        segment_start = t1;
        let t = 0.5 * (t0 + t1);
        let segment = max(t1 - t0, 0.0);
        let world = fog.eye.xyz + ray_dir * t;
        let distance_fade = smoothstep(fade_start, fade_end, t);
        let haze_density = distance_fade * fog.profiles.y;
        let height_below_ceiling = max(fog.fog.y - world.y, 0.0);
        var height_density = 0.0;
        var pocket_density = 0.0;
        if height_below_ceiling > 0.0 {
            let general_height = smoothstep(0.0, 180.0, height_below_ceiling);
            var lowland_band = 0.0;
            if fog.profiles.x > 0.0001 {
                lowland_band = smoothstep(96.0, 260.0, height_below_ceiling)
                    * (1.0 - smoothstep(560.0, 960.0, height_below_ceiling));
            }
            height_density = general_height + lowland_band * fog.profiles.x;
            if fog.profiles.z > 0.0001 {
                let pocket_wave = sin(world.x * 0.0031 + world.y * 0.0013)
                    * sin(world.z * 0.0027 - world.x * 0.0011)
                    * sin(world.y * 0.0022 + world.z * 0.0009);
                let pocket_mask = smoothstep(0.08, 0.72, 0.5 + 0.5 * pocket_wave);
                pocket_density = pocket_mask * fog.profiles.z * general_height;
            }
        }
        let base_density = (height_density + pocket_density) * distance_fade;
        let density = fog.fog.x * (base_density + haze_density);
        if density <= 1e-6 { continue; }
        var source = base_source;
        if sun_on {
            let sun_uv = sun_uv_origin + sun_uv_step * t;
            let sun_sample_depth = sun_depth_origin + sun_depth_step * t;
            var visibility = map_visibility(sun_map, sun_uv, sun_sample_depth);
            if fog.celestial.z != 0u && visibility > 0.0 {
                visibility *=
                    dynamic_depth_visibility(dynamic_sun_map, sun_uv, sun_sample_depth);
            }
            if visibility > 0.0 && visibility < 1.0 {
                visibility = pow(clamp(visibility, 1e-6, 1.0), max(shaft_exp, 0.1));
            }
            source += sun_phase_col * visibility;
        }
        if moon_on {
            let moon_uv = moon_uv_origin + moon_uv_step * t;
            let moon_sample_depth = moon_depth_origin + moon_depth_step * t;
            var visibility = map_visibility(moon_map, moon_uv, moon_sample_depth);
            if fog.celestial.z != 0u && visibility > 0.0 {
                visibility *=
                    dynamic_depth_visibility(dynamic_moon_map, moon_uv, moon_sample_depth);
            }
            if visibility > 0.0 && visibility < 1.0 {
                visibility = pow(clamp(visibility, 1e-6, 1.0), max(shaft_exp, 0.1));
            }
            source += moon_phase_col * visibility;
        }
        let attenuation = exp2(clamp(density * segment, 0.0, 40.0) * -1.442695);
        scatter += transmittance * (1.0 - attenuation) * source;
        transmittance *= attenuation;
        if transmittance < 0.01 { break; }
    }
    textureStore(out_raw_fog, vec2<i32>(id.xy), vec4<f32>(max(scatter, vec3<f32>(0.0)), saturate(transmittance)));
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
    let current = vec4<f32>(max(textureLoad(raw_fog, fog_pixel, 0).rgb, vec3<f32>(0.0)), saturate(textureLoad(raw_fog, fog_pixel, 0).a));
    var result = current;

    if temporal.flags.x != 0u {
        let center = vec2<f32>(full_pixel) + vec2<f32>(0.5);
        var source_pixel = center;
        var expected_depth = current_depth;
        var used_object_motion = false;
        if current_depth > 0.0 && temporal.flags.w != 0u {
            let coverage = textureLoad(src_motion_coverage, vec2<i32>(full_pixel), 0).x;
            if coverage >= 0.5 {
                // The shared object-motion target stores a render-pixel displacement.
                let motion = textureLoad(src_motion, vec2<i32>(full_pixel), 0);
                source_pixel = center - motion.xy;
                used_object_motion = true;
            }
        }
        if !used_object_motion {
            let uv = center / max(vec2<f32>(f32(rw), f32(rh)), vec2<f32>(1.0));
            let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
            let previous_clip = temporal.previous_vp_times_current_inverse
                * vec4<f32>(ndc, select(0.0001, current_depth, current_depth > 0.0), 1.0);
            // Reject points behind the previous camera and points outside
            // its reversed-Z clip-depth interval before accepting history.
            if previous_clip.w > 1e-4 {
                let previous_ndc = previous_clip.xyz / max(previous_clip.w, 1e-4);
                if previous_ndc.z >= 0.0 && previous_ndc.z <= 1.0 {
                    source_pixel = vec2<f32>(
                        (previous_ndc.x * 0.5 + 0.5) * f32(rw),
                        (0.5 - previous_ndc.y * 0.5) * f32(rh)
                    );
                    expected_depth = select(0.0, previous_ndc.z, current_depth > 0.0);
                } else {
                    source_pixel = vec2<f32>(-1.0);
                }
            } else {
                source_pixel = vec2<f32>(-1.0);
            }
        }
        let displacement = source_pixel - center;
        let in_bounds = all(source_pixel >= vec2<f32>(0.0))
            && source_pixel.x < f32(rw) && source_pixel.y < f32(rh);
        if in_bounds && !motion_reprojection_rejected(displacement.x, displacement.y) {
            let old_pos = source_pixel / vec2<f32>(f32(rw), f32(rh)) * vec2<f32>(f32(fw), f32(fh)) - vec2<f32>(0.5);
            let old_base = vec2<i32>(floor(old_pos));
            let old_frac = fract(old_pos);
            var hist_sum = vec4<f32>(0.0);
            var hist_w = 0.0;
            for (var hy = 0; hy <= 1; hy = hy + 1) {
                for (var hx = 0; hx <= 1; hx = hx + 1) {
                    let tap = clamp(old_base + vec2<i32>(hx, hy), vec2<i32>(0), vec2<i32>(i32(fw) - 1, i32(fh) - 1));
                    let tap_depth = textureLoad(history_depth, tap, 0).x;
                    let rel_err = abs(tap_depth - expected_depth) / max(expected_depth, 1e-5);
                    let tap_matches = select(
                        tap_depth <= 0.0,
                        tap_depth > 0.0 && expected_depth > 0.0 && rel_err <= 0.008,
                        current_depth > 0.0,
                    );
                    if tap_matches {
                        let bw = select(1.0 - old_frac.x, old_frac.x, hx == 1)
                            * select(1.0 - old_frac.y, old_frac.y, hy == 1);
                        hist_sum += textureLoad(history_fog, tap, 0) * bw;
                        hist_w += bw;
                    }
                }
            }
            if hist_w > 1e-4 {
                var lo = vec4<f32>(1e20);
                var hi = vec4<f32>(-1e20);
                for (var dy = -1; dy <= 1; dy = dy + 1) {
                    for (var dx = -1; dx <= 1; dx = dx + 1) {
                        let tap = clamp(fog_pixel + vec2<i32>(dx, dy), vec2<i32>(0), vec2<i32>(i32(fw) - 1, i32(fh) - 1));
                        let sample_value = textureLoad(raw_fog, tap, 0);
                        lo = min(lo, sample_value);
                        hi = max(hi, sample_value);
                    }
                }
                let old_value = hist_sum / max(hist_w, 1e-4);
                // React to changing volumetric lighting/occluders independently
                // of camera motion. Moving Populator characters can alter the
                // light-space shadow while the receiver remains stationary.
                let radiance_delta = length(current.rgb - old_value.rgb)
                    / max(max(length(current.rgb), length(old_value.rgb)), 0.02);
                let transmittance_delta = abs(current.a - old_value.a);
                let reactive = max(
                    smoothstep(0.06, 0.30, radiance_delta),
                    smoothstep(0.025, 0.12, transmittance_delta)
                );
                let clamped_old = clamp(old_value, lo - vec4<f32>(0.025), hi + vec4<f32>(0.025));
                let history_weight = 0.90 * (1.0 - 0.88 * reactive);
                result = mix(current, clamped_old, history_weight);
            }
        }
    }
    textureStore(out_history_fog, fog_pixel, result);
    textureStore(out_history_depth, fog_pixel, vec4<f32>(current_depth, 0.0, 0.0, 0.0));
}
"#;

    pub(super) const CANOPY_COMPOSITE_SHADER: &str = r#"
@group(0) @binding(0) var fog_layer: texture_2d<f32>;
@group(0) @binding(1) var fog_depth: texture_2d<f32>;
@group(0) @binding(2) var src_depth: texture_depth_2d;
@group(0) @binding(3) var<uniform> comp_extent: vec4<f32>;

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
    let full_dim = max(vec2<i32>(textureDimensions(src_depth)), vec2<i32>(1));
    let fog_dim = max(vec2<i32>(textureDimensions(fog_layer)), vec2<i32>(1));
    // Destination may be display resolution when DLSS RR presents directly.
    let dst_dim = max(vec2<i32>(vec2<u32>(comp_extent.xy)), vec2<i32>(1));
    let pixel = clamp(
        vec2<i32>(vec2<f32>(vec2<i32>(input.pos.xy)) * vec2<f32>(full_dim) / max(vec2<f32>(dst_dim), vec2<f32>(1.0))),
        vec2<i32>(0),
        max(full_dim - vec2<i32>(1), vec2<i32>(0)),
    );
    let center_depth = textureLoad(src_depth, pixel, 0);
    // Full resolution has a one-to-one fog/depth mapping; sample the exact
    // pixel instead of filtering across neighboring foliage silhouettes.
    if all(full_dim == fog_dim) {
        let value = textureLoad(fog_layer, pixel, 0);
        return vec4<f32>(value.rgb, saturate(1.0 - value.a));
    }
    let fog_pos = (vec2<f32>(pixel) + vec2<f32>(0.5)) / max(vec2<f32>(full_dim), vec2<f32>(1.0)) * vec2<f32>(fog_dim) - vec2<f32>(0.5);
    let base = vec2<i32>(round(fog_pos));
    // The bilateral footprint is separable: exp(-0.5*(dx²+dy²)) equals
    // exp(-0.5*dx²) * exp(-0.5*dy²). Precompute three weights per axis so
    // the nine taps need six exponentials rather than nine.
    let x0 = f32(clamp(base.x - 1, 0, fog_dim.x - 1)) - fog_pos.x;
    let x1 = f32(clamp(base.x, 0, fog_dim.x - 1)) - fog_pos.x;
    let x2 = f32(clamp(base.x + 1, 0, fog_dim.x - 1)) - fog_pos.x;
    let y0 = f32(clamp(base.y - 1, 0, fog_dim.y - 1)) - fog_pos.y;
    let y1 = f32(clamp(base.y, 0, fog_dim.y - 1)) - fog_pos.y;
    let y2 = f32(clamp(base.y + 1, 0, fog_dim.y - 1)) - fog_pos.y;
    // Select the three axis taps without dynamically indexing a local
    // WGSL array. This remains valid on the Naga version used by wgpu 0.19.
    let spatial_x0 = exp(-0.5 * x0 * x0);
    let spatial_x1 = exp(-0.5 * x1 * x1);
    let spatial_x2 = exp(-0.5 * x2 * x2);
    let spatial_y0 = exp(-0.5 * y0 * y0);
    let spatial_y1 = exp(-0.5 * y1 * y1);
    let spatial_y2 = exp(-0.5 * y2 * y2);
    var scatter = vec3<f32>(0.0);
    var transmittance = 0.0;
    var weight_sum = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let tap = clamp(base + vec2<i32>(dx, dy), vec2<i32>(0), max(fog_dim - vec2<i32>(1), vec2<i32>(0)));
            let tap_depth = textureLoad(fog_depth, tap, 0).x;
            if ((center_depth > 0.0) != (tap_depth > 0.0)) {
                continue;
            }
            var depth_weight = 1.0;
            if (center_depth > 0.0) {
                let relative_depth = abs(center_depth - tap_depth) / max(center_depth, 1e-5);
                if (relative_depth > 0.008) { continue; }
                depth_weight = exp2(-clamp(relative_depth * 69.24936, 0.0, 57.707802));
            }
            let spatial_x = select(
                select(spatial_x0, spatial_x1, dx == 0),
                spatial_x2,
                dx == 1,
            );
            let spatial_y = select(
                select(spatial_y0, spatial_y1, dy == 0),
                spatial_y2,
                dy == 1,
            );
            let spatial = spatial_x * spatial_y;
            let weight = spatial * depth_weight;
            let value = textureLoad(fog_layer, tap, 0);
            scatter += value.rgb * weight;
            transmittance += value.a * weight;
            weight_sum += weight;
        }
    }
    if weight_sum <= 1e-5 { return vec4<f32>(0.0); }
    scatter /= weight_sum;
    transmittance /= weight_sum;
    let opacity = saturate(1.0 - transmittance);
    // Premultiplied output: ONE / ONE_MINUS_SRC_ALPHA blending composes
    // scene*T + in-scatter without converting the accumulated radiance.
    return vec4<f32>(scatter, opacity);
}
"#;
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use gpu::CanopyFogGpu;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn shader_sources() -> [(&'static str, &'static str); 2] {
    [
        ("raywatcher canopy transmittance shafts", gpu::CANOPY_SHADER),
        (
            "raywatcher canopy bilateral composite shader",
            gpu::CANOPY_COMPOSITE_SHADER,
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert!(step_distribution(0, 0.0, steps) < step_distribution(0, 1.0, steps));
        let first_segment_end = (1.0_f32 / steps as f32).powf(1.65);
        assert!((step_distribution(0, 1.0, steps) - first_segment_end).abs() < 1e-6);
    }

    #[test]
    fn target_allocation_preserves_full_resolution_scale() {
        assert!(include_str!("canopy.rs").contains(
            "let allocation_scale = if matches!(scale, 1 | 2 | 4 | 8) { scale } else { 2 };"
        ));
    }

    #[test]
    fn fog_march_integrates_deterministic_segments_and_builds_distance() {
        assert!(gpu::CANOPY_SHADER.contains("let t1 = start_distance + range * pow(u1, 1.65)"));
        assert!(gpu::CANOPY_SHADER.contains("var segment_start = start_distance;"));
        assert!(gpu::CANOPY_SHADER.contains("let t = 0.5 * (t0 + t1);"));
        assert!(!gpu::CANOPY_SHADER.contains("sample_jitter"));
        assert!(!gpu::CANOPY_SHADER.contains("let jitter = fract("));
        assert!(gpu::CANOPY_SHADER.contains("let segment = max(t1 - t0, 0.0)"));
        assert!(!gpu::CANOPY_SHADER.contains("jitter + f32(step)"));
        assert!(!gpu::CANOPY_SHADER.contains("pow(sample_u, 1.65)"));
        assert!(gpu::CANOPY_SHADER.contains("let fade_start = start_distance + range * 0.005;"));
        assert!(gpu::CANOPY_SHADER.contains("let fade_end = start_distance + range * 0.12;"));
        assert!(
            gpu::CANOPY_SHADER.contains("let distance_fade = smoothstep(fade_start, fade_end, t);")
        );
        assert!(gpu::CANOPY_SHADER
            .contains("let base_density = (height_density + pocket_density) * distance_fade;"));
        assert!(gpu::CANOPY_SHADER
            .contains("let general_height = smoothstep(0.0, 180.0, height_below_ceiling);"));
        assert!(
            !gpu::CANOPY_SHADER.contains("exp(-max(height_below_ceiling - 180.0, 0.0) / 1800.0)")
        );
        assert!(gpu::CANOPY_SHADER.contains("lowland_band = smoothstep("));
        assert!(gpu::CANOPY_SHADER.contains("let haze_density = distance_fade * fog.profiles.y;"));
        assert!(!gpu::CANOPY_SHADER
            .contains("let haze_density = distance_fade * general_height * fog.profiles.y;"));
        assert!(gpu::CANOPY_SHADER.contains("let pocket_mask = smoothstep("));
        assert!(!gpu::CANOPY_SHADER.contains("fn hash_noise("));
        assert!(!gpu::CANOPY_SHADER.contains("hash_noise(world)"));
        assert!(
            gpu::CANOPY_SHADER.contains("let density = fog.fog.x * (base_density + haze_density);")
        );
        assert!(!gpu::CANOPY_SHADER.contains("frame_index & 255u"));
        assert!(gpu::CANOPY_SHADER.contains("fog.ambient_colour.rgb * 0.72"));
        assert!(gpu::CANOPY_SHADER.contains("vec3<f32>(0.18, 0.21, 0.26)"));
    }

    #[test]
    fn fog_height_density_remains_full_below_the_configured_ceiling() {
        assert_eq!(fog_height_density(-1.0), 0.0);
        assert!((fog_height_density(90.0) - 0.5).abs() < 1e-6);
        assert_eq!(fog_height_density(180.0), 1.0);
        assert_eq!(fog_height_density(420.0), 1.0);
        assert_eq!(fog_height_density(2400.0), 1.0);
        assert_eq!(fog_height_density(f32::NAN), 0.0);

        let optical_depth = fog_extinction_coefficient(1.0) * fog_height_density(2400.0) * 1200.0;
        let transmittance = (-optical_depth).exp();
        assert!((optical_depth - 1.8).abs() < 1e-6);
        assert!((transmittance - (-1.8_f32).exp()).abs() < 1e-6);
        assert!(
            transmittance < 0.17,
            "1200 world units below the ceiling must produce visible extinction: T={transmittance}"
        );
    }

    #[test]
    fn fog_density_slider_maps_one_to_the_visible_point_zero_zero_one_five() {
        assert_eq!(fog_extinction_coefficient(0.0), 0.0);
        assert!((fog_extinction_coefficient(1.0) - 0.0015).abs() < 1e-7);
        assert!((fog_extinction_coefficient(3.0) - 0.0045).abs() < 1e-7);
        assert_eq!(fog_extinction_coefficient(-1.0), 0.0);
        assert!((fog_extinction_coefficient(9.0) - 0.0045).abs() < 1e-7);
    }

    #[test]
    fn shared_celestial_visibility_maps_use_the_higher_1024_square_resolution() {
        assert_eq!(super::SHAFT_MAP_SIZE, 1024);
        assert_eq!(super::MAX_SHAFT_TRACE_LAYERS, 64);
        assert!(gpu::CANOPY_SHADER.contains("id.x >= 1024u || id.y >= 1024u"));
        assert!(
            gpu::CANOPY_SHADER.contains("for (var layer = 0u; layer < 64u; layer = layer + 1u)")
        );
        assert!(gpu::CANOPY_SHADER.contains("if layer_budget_exhausted { transmission = 0.0; }"));
        assert!(gpu::CANOPY_SHADER.contains("let history_weight = 0.90 * (1.0 - 0.88 * reactive)"));
        assert!(
            gpu::CANOPY_SHADER.contains("let transmittance_delta = abs(current.a - old_value.a)")
        );
        assert!(gpu::CANOPY_SHADER.contains("select(0.0001, current_depth, current_depth > 0.0)"));
        assert!(gpu::CANOPY_SHADER.contains("tap_depth <= 0.0"));
        assert!(gpu::CANOPY_SHADER.contains("/ 1024.0"));
    }

    #[test]
    fn quality_selects_a_small_bounded_step_and_refresh_budget() {
        assert_eq!(ShaftQuality::Low.fog_steps(), 8);
        assert_eq!(ShaftQuality::Medium.fog_steps(), 12);
        assert_eq!(ShaftQuality::High.fog_steps(), 16);
        assert_eq!(ShaftQuality::Low.sun_refresh_frames(), 2);
        assert_eq!(ShaftQuality::Medium.sun_refresh_frames(), 2);
        assert_eq!(ShaftQuality::High.sun_refresh_frames(), 2);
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
    fn phase_function_matches_isotropic_and_forward_scattering_values() {
        let isotropic = phase_hg(0.0, 0.0);
        assert!((isotropic - 1.0 / (4.0 * std::f32::consts::PI)).abs() < 1e-6);
        assert!(phase_hg(1.0, 0.6) > phase_hg(-1.0, 0.6));
        assert!(phase_hg(1.0, 0.3) > phase_hg(-1.0, 0.3));
    }

    #[test]
    fn celestial_source_switches_invalidate_fog_history() {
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

    #[test]
    fn moon_map_is_shared_without_leaking_godrays_toggle_into_canopy() {
        assert!(!moon_visibility_needed(true, false, false, false, true));
        assert!(!moon_visibility_needed(true, false, true, true, false));
        assert!(!moon_visibility_needed(true, false, false, true, false));
        assert!(moon_visibility_needed(true, false, false, true, true));
        assert!(!moon_visibility_needed(true, true, false, false, true));
        assert!(moon_visibility_needed(true, true, true, false, false));
        assert!(!moon_visibility_needed(false, true, true, true, true));
        assert!(!moon_term_enabled(true, false));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn temporal_shader_uses_object_motion_and_camera_reprojection_safely() {
        assert!(gpu::CANOPY_SHADER.contains("temporal.flags.w != 0u"));
        assert!(gpu::CANOPY_SHADER.contains("source_pixel = center - motion.xy"));
        assert!(gpu::CANOPY_SHADER.contains("previous_vp_times_current_inverse"));
        assert!(gpu::CANOPY_SHADER.contains("rel_err <= 0.008"));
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
    fn temporal_reprojection_rejects_points_behind_the_previous_camera() {
        assert!(gpu::CANOPY_SHADER.contains("if previous_clip.w > 1e-4"));
        assert!(gpu::CANOPY_SHADER.contains("previous_ndc.z >= 0.0 && previous_ndc.z <= 1.0"));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn canopy_scattering_remains_independent_when_godrays_are_enabled() {
        let source = include_str!("canopy.rs");
        // Inspect production code only: this test contains the legacy patterns
        // in its own negative assertions, which must not self-match.
        let production_source = source.split("#[cfg(test)]").next().unwrap_or(source);
        assert!(production_source.contains(
            "let has_static_bvh = scene.counts.nodes > 0 && scene.counts.triangles > 0;"
        ));
        assert!(production_source.contains("let fog_directional_active = has_static_bvh"));
        assert!(!production_source.contains("skipped: compute BVH is unavailable for this scene"));
        assert!(production_source
            .contains("let fog_sun_active = fog_directional_active && sun_source_visible;"));
        assert!(production_source.contains("let fog_moon_active = fog_directional_active"));
        assert!(production_source.contains("let moon_active = moon_visibility_needed("));
        assert!(!production_source.contains("let fog_moon_active = moon_active;"));
        assert!(production_source.contains("u32::from(settings.canopy_moon_shafts),"));
        assert!(!production_source.contains("sun_active && !settings.godrays_enabled"));
        assert!(!production_source.contains("moon_active && !settings.godrays_enabled"));
        assert!(
            !production_source.contains("settings.canopy_moon_shafts && !settings.godrays_enabled")
        );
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
        assert!(gpu::CANOPY_COMPOSITE_SHADER.contains("if (relative_depth > 0.008) { continue; }"));
        assert!(gpu::CANOPY_COMPOSITE_SHADER.contains("max(center_depth, 1e-5)"));
        assert!(gpu::CANOPY_COMPOSITE_SHADER.contains("let spatial_x0 = exp(-0.5 * x0 * x0);"));
        assert!(gpu::CANOPY_COMPOSITE_SHADER.contains("let spatial_y2 = exp(-0.5 * y2 * y2);"));
        assert!(gpu::CANOPY_COMPOSITE_SHADER.contains("clamp(base.x - 1, 0, fog_dim.x - 1)"));
        assert!(gpu::CANOPY_COMPOSITE_SHADER.contains("clamp(base.y + 1, 0, fog_dim.y - 1)"));
        assert!(gpu::CANOPY_COMPOSITE_SHADER.contains("let spatial = spatial_x * spatial_y;"));
        assert!(!gpu::CANOPY_COMPOSITE_SHADER.contains("spatial_x[u32(dx + 1)]"));
        assert!(!gpu::CANOPY_COMPOSITE_SHADER.contains("exp(-0.5 * dot(delta, delta))"));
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
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn dynamic_occlusion_uses_current_posed_character_and_populator_triangles() {
        let integration = include_str!("gpu.rs");
        let canopy = include_str!("canopy.rs");
        let host = include_str!("../../gpu.rs");
        assert!(integration.contains("walker_rt_verts,"));
        assert!(canopy.contains("fn draw_dynamic_occluder_map("));
        assert!(canopy.contains("if dynamic_vertex_count > 0 {"));
        assert!(canopy.contains("has_dynamic_occluders: self.has_dynamic_occluders"));
        assert!(canopy.contains("dynamic_sun_depth_view"));
        assert!(canopy.contains("dynamic_moon_depth_view"));
        assert!(host.contains("walker_rt_triangles"));
        assert!(host.contains("populator_rt_triangles"));
        assert!(host.contains("raywatcher_dyn_rt_verts"));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn alpha_cutout_mask_uses_fractional_coverage_without_double_attenuation() {
        assert!(gpu::CANOPY_SHADER.contains("fn alpha_mask_bit("));
        assert!(gpu::CANOPY_SHADER.contains("let inv_dir = safe_inv_dir(direction);"));
        assert!(gpu::CANOPY_SHADER
            .contains("closest_hit(origin, direction, inv_dir, t_min, shaft.map.y)"));
        assert!(gpu::CANOPY_SHADER.contains("fn alpha_mask_coverage("));
        assert!(gpu::CANOPY_SHADER.contains("vec2<f32>(s, t) * 7.0 - vec2<f32>(0.5)"));
        assert!(gpu::CANOPY_SHADER
            .contains("return clamp(mix(mix(a, b, f.x), mix(c, d, f.x), f.y), 0.0, 1.0);"));
        assert!(gpu::CANOPY_SHADER
            .contains("let opacity = select(material_opacity, mask_coverage, has_alpha_mask);"));
        assert!(!gpu::CANOPY_SHADER.contains("* mask_coverage;"));
        assert!(!gpu::CANOPY_SHADER.contains("fn alpha_mask_filled("));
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
    fn ray_strength_increases_occlusion_contrast_not_open_path_brightness() {
        assert_eq!(shaft_visibility_with_strength(1.0, 8.0), 1.0);
        assert_eq!(shaft_visibility_with_strength(0.0, 8.0), 0.0);
        assert!((shaft_visibility_with_strength(0.5, 1.0) - 0.5).abs() < 1e-6);
        assert!((shaft_visibility_with_strength(0.5, 2.0) - 0.25).abs() < 1e-6);
        assert!((shaft_visibility_with_strength(0.5, 4.0) - 0.0625).abs() < 1e-6);
        assert_eq!(shaft_visibility_with_strength(0.5, 0.0), 0.0);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn fog_shader_hoists_constant_phase_and_skips_inactive_map_projection() {
        let shader = gpu::CANOPY_SHADER;
        let rust_source = include_str!("canopy.rs");
        let loop_start = shader
            .find("for (var step = 0u; step < steps")
            .expect("fog march loop");
        let before_loop = &shader[..loop_start];
        let loop_body = &shader[loop_start..];
        assert!(before_loop.contains("sun_phase = phase_hg("));
        assert!(before_loop.contains("sun_uv_origin = map_uv(fog.eye.xyz"));
        assert!(before_loop.contains("sun_uv_step = vec2<f32>(dot(ray_dir, fog.right.xyz)"));
        assert!(loop_body.contains("let sun_uv = sun_uv_origin + sun_uv_step * t;"));
        assert!(loop_body.contains("let moon_uv = moon_uv_origin + moon_uv_step * t;"));
        assert!(before_loop.contains("moon_phase = phase_hg("));
        assert!(
            !loop_body.contains("phase_hg("),
            "HG phase is constant per pixel ray"
        );
        let sun_branch = loop_body.find("if sun_on {").expect("sun branch");
        assert!(loop_body[sun_branch..].contains("let sun_uv = sun_uv_origin + sun_uv_step * t;"));
        assert!(!loop_body[sun_branch..].contains("map_uv("));
        let moon_branch = loop_body.find("if moon_on {").expect("moon branch");
        assert!(
            loop_body[moon_branch..].contains("let moon_uv = moon_uv_origin + moon_uv_step * t;")
        );
        assert!(!loop_body[moon_branch..].contains("map_uv("));
        assert!(
            before_loop.contains("let start_distance = clamp(fog.map_data.z, 0.0, max_distance)")
        );
        assert!(before_loop.contains("if max_distance <= start_distance"));
        assert!(loop_body.contains("let t = 0.5 * (t0 + t1);"));
        assert!(loop_body.contains("pow("));
        assert!(
            shader.contains("var visibility = map_visibility(sun_map, sun_uv, sun_sample_depth);")
        );
        assert!(shader
            .contains("var visibility = map_visibility(moon_map, moon_uv, moon_sample_depth);"));
        assert!(
            shader.contains("visibility = pow(clamp(visibility, 1e-6, 1.0), max(shaft_exp, 0.1));")
        );
        assert!(!shader.contains("* fog.fog.z"));
        assert!(shader.contains("let shaft_enabled = fog.fog.z > 0.0;"));
        assert!(shader.contains("fog.ambient_colour.rgb * 0.72"));
        assert!(rust_source.contains("ambient_colour: frame.fog_ambient"));
        let ambient_source = shader.find("fog.ambient_colour.rgb * 0.72").unwrap();
        let sun_scatter = shader
            .find("source += sun_phase_col * visibility;")
            .unwrap();
        let moon_scatter = shader
            .find("source += moon_phase_col * visibility;")
            .unwrap();
        assert!(
            ambient_source < sun_scatter && ambient_source < moon_scatter,
            "isotropic fog radiance must be initialized before either optional celestial contribution"
        );
        assert!(shader.contains("let sun_on = fog.celestial.x != 0u && shaft_enabled;"));
        assert!(shader.contains(
            "let moon_on = fog.quality.z != 0u && fog.celestial.y != 0u && shaft_enabled;"
        ));
        assert!(shader.contains("if fog.celestial.z != 0u && visibility > 0.0 {"));
        assert!(shader.contains("dynamic_depth_visibility(dynamic_sun_map"));
        assert!(shader.contains("dynamic_depth_visibility(dynamic_moon_map"));
        assert!(shader.contains("dynamic_depth_visibility(dynamic_moon_map"));
        assert!(shader.contains("fn dynamic_occluder_vs("));
        assert!(shader.contains("let ndc_y = -dot(relative, shaft.up.xyz)"));
        assert!(shader.contains("Leave off-map coordinates intact"));
        assert!(shader.contains("let c00 = clamp(base, vec2<i32>(0), last)"));
        assert!(before_loop.contains("if max_distance <= start_distance"));
    }

    #[test]
    fn first_solid_hit_blocks_only_the_receiver_side_of_the_hit() {
        assert!(solid_hit_blocks_sample(2.0, 8.0, 100.0));
        assert!(solid_hit_blocks_sample(-2.0, 8.0, 100.0));
        assert!(!solid_hit_blocks_sample(12.0, 8.0, 100.0));
        assert!(!solid_hit_blocks_sample(2.0, 100.0, 100.0));
    }

    #[test]
    fn masked_opaque_texels_do_not_inherit_the_aggregate_mask_fill_ratio() {
        assert_eq!(shaft_hit_opacity(0.92, 1.0, true), 1.0);
        assert_eq!(shaft_hit_opacity(0.92, 0.0, true), 0.0);
        assert!((shaft_hit_opacity(0.92, 0.35, true) - 0.35).abs() < 1e-6);
        assert!((shaft_hit_opacity(0.62, 1.0, false) - 0.62).abs() < 1e-6);
        assert_eq!(shaft_hit_opacity(f32::NAN, 1.0, false), 0.0);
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
