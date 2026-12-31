//! Volumetric interactable physical water for Raywatcher.
//!
//! Replaces the flat native water surface when enabled so `scene_depth` holds
//! the true submerged terrain/riverbed depth and `raster_copy` holds the
//! undistorted underwater colour:
//! - Interactive `256x256` damped 2D wave-equation ping-pong heightfield
//!   (`Rgba16Float`: height, velocity, foam) covering a texel-snapped `96x96`
//!   world-unit window (`0.375 u/texel`) following the Walker or camera.
//! - Clean concentric ripple rings and directional V-shaped Kelvin wakes
//!   driven by Walker movement across active [`WaterSurface`] planes (no solid
//!   white splash blobs — foam is clamped to physical diffuse albedo and broken
//!   up with animated bubble FBM).
//! - Continuous world-space 6-wave directional Gerstner swells + animated
//!   capillary micro-ripples so adjacent water tiles share zero seams.
//! - True Beer-Lambert depth absorption (`R` absorbs fastest -> turquoise
//!   shallows to deep sapphire-indigo), screen-space refraction, dual-layer
//!   projected solar caustics, wave-crest subsurface scattering, Schlick
//!   Fresnel (`F0 = 0.02`), crisp dual-lobe GGX sun glitter, lacy shoreline
//!   foam, and volumetric underwater absorption when submerged.

use glam::Vec3;

/// Resolution and shading cost tier for volumetric physical water.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum WaterQuality {
    /// Half-res optical pass, simpler refraction & caustics.
    Low,
    /// Full-res optical pass with 6 Gerstner waves and 256x256 ripple sim.
    #[default]
    Medium,
    /// Full-res optical pass with richer caustics and sharper capillary detail.
    High,
}

impl WaterQuality {
    pub const ALL: [WaterQuality; 3] = [Self::Low, Self::Medium, Self::High];

    pub fn label(self) -> &'static str {
        match self {
            Self::Low => "Low (1/2 res)",
            Self::Medium => "Medium (full res)",
            Self::High => "High (full res, rich detail)",
        }
    }

    pub fn token(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "low" | "0" | "fast" => Some(Self::Low),
            "medium" | "med" | "1" | "balanced" => Some(Self::Medium),
            "high" | "2" | "ultra" => Some(Self::High),
            _ => None,
        }
    }

    pub fn resolution_divisor(self) -> u32 {
        match self {
            Self::Low => 2,
            Self::Medium | Self::High => 1,
        }
    }

    pub fn detail_level(self) -> u32 {
        match self {
            Self::Low => 0,
            Self::Medium => 1,
            Self::High => 2,
        }
    }
}

/// Valid parameter ranges for volumetric water settings.
pub const WAVE_HEIGHT_RANGE: (f32, f32) = (0.0, 3.0);
pub const CLARITY_RANGE: (f32, f32) = (0.1, 3.0);
pub const CAUSTICS_RANGE: (f32, f32) = (0.0, 2.0);
pub const FOAM_RANGE: (f32, f32) = (0.0, 2.0);
pub const INTERACTION_RANGE: (f32, f32) = (0.0, 2.0);
pub const SSS_RANGE: (f32, f32) = (0.0, 2.0);
pub const BRIGHTNESS_RANGE: (f32, f32) = (0.1, 2.0);
pub const BLUE_TINT_RANGE: (f32, f32) = (0.0, 2.0);

/// Simulation grid size (`256x256` covers `96x96` world units at `0.375u/texel`).
pub const SIM_SIZE: u32 = 256;
pub const SIM_WORLD_SIZE: f32 = 96.0;
pub const SIM_TEXEL_WORLD: f32 = SIM_WORLD_SIZE / SIM_SIZE as f32;
pub const MAX_IMPULSES: usize = 8;

/// One interactive splash or wake impulse injected into the GPU wave simulation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterImpulse {
    pub x: f32,
    pub z: f32,
    pub radius: f32,
    pub strength: f32,
}

/// Compute the offscreen optical water target extent for `full` render extent.
pub fn resolution_extent(full: (u32, u32), quality: WaterQuality) -> (u32, u32) {
    let div = quality.resolution_divisor().max(1);
    (full.0.max(1).div_ceil(div), full.1.max(1).div_ceil(div))
}

/// Snap a world XZ centre to the simulation texel grid so scrolling the
/// heightfield never introduces sub-texel swimming or blur.
pub fn snap_sim_center(x: f32, z: f32) -> (f32, f32) {
    (
        (x / SIM_TEXEL_WORLD).floor() * SIM_TEXEL_WORLD,
        (z / SIM_TEXEL_WORLD).floor() * SIM_TEXEL_WORLD,
    )
}

/// Beer-Lambert water absorption transmittance for a ray travelling
/// `column_depth` world units through water with `clarity` (`1.0` = clear lake).
pub fn beer_absorption(column_depth: f32, clarity: f32) -> Vec3 {
    let d = column_depth.max(0.0);
    let inv_c = 1.0 / clarity.max(0.1);
    let sigma = Vec3::new(0.42, 0.13, 0.06) * inv_c;
    Vec3::new(
        (-d * sigma.x).exp(),
        (-d * sigma.y).exp(),
        (-d * sigma.z).exp(),
    )
}

/// Schlick Fresnel approximation for water (`F0 = 0.02`, IOR `1.333`).
pub fn fresnel_water(cos_theta: f32) -> f32 {
    let f0 = 0.02;
    let c = cos_theta.clamp(0.0, 1.0);
    f0 + (1.0 - f0) * (1.0 - c).powi(5)
}

/// Distance along ray `(eye, dir)` to horizontal plane `y = plane_y`, if ahead.
pub fn intersect_water_plane(eye_y: f32, dir_y: f32, plane_y: f32) -> Option<f32> {
    if dir_y.abs() < 1e-5 {
        return None;
    }
    let t = (plane_y - eye_y)
        / if dir_y >= 0.0 {
            dir_y.max(1e-6)
        } else {
            dir_y.min(-1e-6)
        };
    if t > 0.0 && t.is_finite() {
        Some(t)
    } else {
        None
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod gpu {
    use super::*;
    use crate::modules::raywatcher::{frame::FrameParams, harvest::WaterSurface, plan::Settings};
    use bytemuck::{Pod, Zeroable};

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct SimUniforms {
        /// `x` scroll_dx (texels), `y` scroll_dz (texels), `z` damping, `w` dt
        sim: [f32; 4],
        /// `x` center_x, `y` center_z, `z` world_size, `w` time
        region: [f32; 4],
        /// `x` impulse_count, `y` frame, `z` clear_flag, `w` ambient_ripples
        counts: [u32; 4],
        /// Up to 8 impulses: `[world_x, world_z, radius, strength]`
        impulses: [[f32; 4]; MAX_IMPULSES],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct WaterUniforms {
        inv_view_projection: [[f32; 4]; 4],
        view_projection: [[f32; 4]; 4],
        eye: [f32; 4],
        sun_dir: [f32; 4],
        sun_color: [f32; 4],
        ambient_color: [f32; 4],
        fog_color: [f32; 4],
        /// `x` wave_height, `y` clarity, `z` caustics, `w` foam
        optics: [f32; 4],
        /// `x` sss, `y` time, `z` sim_center_x, `w` sim_center_z
        params: [f32; 4],
        /// `x` brightness, `y` blue_tint, `z` has_live_clouds, `w` has_cloud_weather
        color: [f32; 4],
        /// `x` cloud_bottom_y, `y` drift_x, `z` drift_z, `w` global_coverage
        cloud_shadow: [f32; 4],
        /// `x` full_w, `y` full_h, `z` target_w, `w` target_h
        extents: [u32; 4],
        /// `x` water_count, `y` detail_level, `z` has_raster_copy, `w` frame
        flags: [u32; 4],
        /// Up to 16 water planes: `[min_x, max_x, min_z, max_z]`
        water_planes: [[f32; 4]; 16],
        /// Packed heights for the 16 planes (4 per vec4)
        water_heights: [[f32; 4]; 4],
    }

    struct OpticalTarget {
        extent: (u32, u32),
        _tex: wgpu::Texture,
        view: wgpu::TextureView,
    }

    impl OpticalTarget {
        fn new(device: &wgpu::Device, extent: (u32, u32)) -> Self {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("raywatcher volumetric water optical"),
                size: wgpu::Extent3d {
                    width: extent.0.max(1),
                    height: extent.1.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = tex.create_view(&Default::default());
            Self {
                extent,
                _tex: tex,
                view,
            }
        }
    }

    pub(crate) struct VolumetricWaterGpu {
        _sim_textures: [wgpu::Texture; 2],
        sim_views: [wgpu::TextureView; 2],
        sim_index: usize,
        sim_center: (f32, f32),
        sim_initialized: bool,
        prev_walker_pos: Option<Vec3>,
        pending_impulses: Vec<WaterImpulse>,

        sim_uniforms: wgpu::Buffer,
        sim_layout: wgpu::BindGroupLayout,
        sim_pipeline: wgpu::ComputePipeline,

        shade_uniforms: wgpu::Buffer,
        shade_layout: wgpu::BindGroupLayout,
        shade_pipeline: wgpu::ComputePipeline,

        composite_layout: wgpu::BindGroupLayout,
        composite_module: wgpu::ShaderModule,
        composite_pipelines: Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>,

        sampler: wgpu::Sampler,
        target: OpticalTarget,
        quality: WaterQuality,
        time_seconds: f32,
        active: bool,
    }

    impl VolumetricWaterGpu {
        pub(crate) fn new(
            device: &wgpu::Device,
            render_extent: (u32, u32),
            quality: WaterQuality,
        ) -> Self {
            let make_sim = |label: &str| {
                let tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: SIM_SIZE,
                        height: SIM_SIZE,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                });
                let view = tex.create_view(&Default::default());
                (tex, view)
            };
            let (s0, v0) = make_sim("raywatcher water sim 0");
            let (s1, v1) = make_sim("raywatcher water sim 1");

            let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("raywatcher water linear clamp sampler"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Nearest,
                ..Default::default()
            });

            let pipeline_cache = super::super::shader_cache::pipeline_cache(device);

            let sim_uniforms = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("raywatcher water sim uniforms"),
                size: std::mem::size_of::<SimUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let sim_module = super::super::shader_cache::create_shader_module(
                device,
                "raywatcher water wave simulation",
                SIM_SHADER,
            );
            let sim_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("raywatcher water sim layout"),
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
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            });
            let sim_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("raywatcher water sim pl"),
                bind_group_layouts: &[Some(&sim_layout)],
                immediate_size: 0,
            });
            let sim_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("raywatcher water sim pipeline"),
                layout: Some(&sim_pl),
                module: &sim_module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: pipeline_cache.as_ref(),
            });

            let shade_uniforms = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("raywatcher water shade uniforms"),
                size: std::mem::size_of::<WaterUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let shade_module = super::super::shader_cache::create_shader_module(
                device,
                "raywatcher volumetric water shade",
                SHADE_SHADER,
            );
            let shade_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("raywatcher water shade layout"),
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
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 5,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 6,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 8,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });
            let shade_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("raywatcher water shade pl"),
                bind_group_layouts: &[Some(&shade_layout)],
                immediate_size: 0,
            });
            let shade_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("raywatcher water shade pipeline"),
                layout: Some(&shade_pl),
                module: &shade_module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: pipeline_cache.as_ref(),
            });

            let composite_module = super::super::shader_cache::create_shader_module(
                device,
                "raywatcher volumetric water composite",
                COMPOSITE_SHADER,
            );
            let composite_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("raywatcher water composite layout"),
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
                });

            super::super::shader_cache::save_pipeline_cache(pipeline_cache.as_ref());

            let target_extent = resolution_extent(render_extent, quality);
            Self {
                _sim_textures: [s0, s1],
                sim_views: [v0, v1],
                sim_index: 0,
                sim_center: (0.0, 0.0),
                sim_initialized: false,
                prev_walker_pos: None,
                pending_impulses: Vec::new(),
                sim_uniforms,
                sim_layout,
                sim_pipeline,
                shade_uniforms,
                shade_layout,
                shade_pipeline,
                composite_layout,
                composite_module,
                composite_pipelines: Vec::new(),
                sampler,
                target: OpticalTarget::new(device, target_extent),
                quality,
                time_seconds: 0.0,
                active: false,
            }
        }

        #[allow(dead_code)]
        pub(crate) fn push_impulse(&mut self, impulse: WaterImpulse) {
            if self.pending_impulses.len() < MAX_IMPULSES {
                self.pending_impulses.push(impulse);
            }
        }

        pub(crate) fn invalidate_history(&mut self) {
            self.active = false;
            self.prev_walker_pos = None;
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn record(
            &mut self,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            encoder: &mut wgpu::CommandEncoder,
            render_extent: (u32, u32),
            frame: &FrameParams,
            settings: &Settings,
            depth_view: &wgpu::TextureView,
            raster_copy_view: Option<&wgpu::TextureView>,
            sky_env_view: &wgpu::TextureView,
            cloud_view: Option<&wgpu::TextureView>,
            cloud_weather_view: Option<&wgpu::TextureView>,
            cloud_shadow_params: [f32; 4],
            water: &[WaterSurface],
            walker_pos: Option<(Vec3, bool)>,
            unjittered_vp: glam::Mat4,
        ) {
            if !settings.volumetric_water_active() || water.is_empty() {
                self.invalidate_history();
                return;
            }

            let quality = settings.volumetric_water_quality;
            let target_extent = resolution_extent(render_extent, quality);
            if target_extent.0 == 0 || target_extent.1 == 0 {
                self.invalidate_history();
                return;
            }
            if target_extent != self.target.extent || quality != self.quality {
                self.target = OpticalTarget::new(device, target_extent);
                self.quality = quality;
            }

            if !self.time_seconds.is_finite() || self.time_seconds > 86400.0 {
                self.time_seconds = 0.0;
            }
            self.time_seconds += 1.0 / 60.0;

            let raw_anchor = walker_pos
                .map(|(p, _)| p)
                .filter(|p| p.is_finite())
                .unwrap_or(frame.eye);
            let anchor = if raw_anchor.is_finite() {
                raw_anchor
            } else {
                Vec3::ZERO
            };
            let snapped = snap_sim_center(anchor.x, anchor.z);
            let (scroll_dx, scroll_dz, clear_flag) = if self.sim_initialized
                && self.sim_center.0.is_finite()
                && self.sim_center.1.is_finite()
            {
                let dx = (snapped.0 - self.sim_center.0) / SIM_TEXEL_WORLD.max(1e-4);
                let dz = (snapped.1 - self.sim_center.1) / SIM_TEXEL_WORLD.max(1e-4);
                if !dx.is_finite()
                    || !dz.is_finite()
                    || dx.abs() > SIM_SIZE as f32 * 0.5
                    || dz.abs() > SIM_SIZE as f32 * 0.5
                {
                    (0.0, 0.0, 1u32)
                } else {
                    (dx.round(), dz.round(), 0u32)
                }
            } else {
                (0.0, 0.0, 1u32)
            };
            self.sim_center = snapped;
            self.sim_initialized = true;

            // Gather interactive impulses: leading bow dipole + trailing foam wake.
            let mut impulses = [[0.0f32; 4]; MAX_IMPULSES];
            let mut impulse_count = 0usize;
            let interaction = settings.volumetric_water_interaction;
            if interaction > 0.01 {
                if let Some((wp, _)) = walker_pos {
                    let in_water = water.iter().take(16).any(|w| {
                        wp.x >= w.bounds[0] - 0.5
                            && wp.x <= w.bounds[1] + 0.5
                            && wp.z >= w.bounds[2] - 0.5
                            && wp.z <= w.bounds[3] + 0.5
                            && wp.y >= w.height - 3.6
                            && wp.y <= w.height + 2.4
                    });
                    if in_water {
                        let delta = self
                            .prev_walker_pos
                            .map(|prev| Vec3::new(wp.x - prev.x, 0.0, wp.z - prev.z))
                            .unwrap_or(Vec3::ZERO);
                        let speed = if delta.is_finite() {
                            (delta.length() * 60.0).min(16.0)
                        } else {
                            0.0
                        };
                        if speed > 0.15 && delta.length_squared() < 400.0 {
                            let fwd = delta.normalize_or_zero();
                            // Resolve bow crest & stern trough across 3-4 sim texels (0.375 u/texel) for physical displacement.
                            let bow = wp + fwd * 0.85;
                            let stern = wp - fwd * 0.75;
                            impulses[impulse_count] = [
                                bow.x,
                                bow.z,
                                1.05 + speed * 0.045,
                                (0.26 + speed * 0.038) * interaction,
                            ];
                            impulse_count += 1;
                            impulses[impulse_count] = [
                                stern.x,
                                stern.z,
                                0.95 + speed * 0.035,
                                -(0.18 + speed * 0.026) * interaction,
                            ];
                            impulse_count += 1;
                        } else if frame.frame % 20 == 0 {
                            // Subtle physical wading/breathing ring around stationary Walker.
                            impulses[impulse_count] = [wp.x, wp.z, 0.92, 0.14 * interaction];
                            impulse_count += 1;
                        }
                    }
                    self.prev_walker_pos = Some(wp);
                } else {
                    self.prev_walker_pos = None;
                }
            }
            for imp in self.pending_impulses.drain(..) {
                if impulse_count >= MAX_IMPULSES {
                    break;
                }
                impulses[impulse_count] = [imp.x, imp.z, imp.radius, imp.strength * interaction];
                impulse_count += 1;
            }

            let sim_u = SimUniforms {
                sim: [scroll_dx, scroll_dz, 0.976, 1.0 / 60.0],
                region: [snapped.0, snapped.1, SIM_WORLD_SIZE, self.time_seconds],
                counts: [impulse_count as u32, frame.frame, clear_flag, 1],
                impulses,
            };
            queue.write_buffer(&self.sim_uniforms, 0, bytemuck::bytes_of(&sim_u));

            let read_idx = self.sim_index;
            let write_idx = 1 - read_idx;

            let sim_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raywatcher water sim bg"),
                layout: &self.sim_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.sim_uniforms.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&self.sim_views[read_idx]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&self.sim_views[write_idx]),
                    },
                ],
            });

            let mut water_planes = [[0.0f32; 4]; 16];
            let mut water_heights = [[0.0f32; 4]; 4];
            let count = water.len().min(water_planes.len());
            for (i, w) in water.iter().take(count).enumerate() {
                if w.bounds.iter().all(|v| v.is_finite()) && w.height.is_finite() {
                    water_planes[i] = w.bounds;
                    water_heights[i / 4][i % 4] = w.height;
                }
            }

            let Some(bg_view) = raster_copy_view else {
                self.active = false;
                return;
            };
            let sun_dir = if frame.sun.direction.is_finite() {
                frame.sun.direction.normalize_or_zero()
            } else {
                Vec3::Y
            };
            // Use unjittered VP / inverse VP so physical water planes & reflections stay rock-solid world-locked.
            if !unjittered_vp.is_finite() || unjittered_vp.determinant().abs() <= 1e-12 {
                self.active = false;
                return;
            }
            let unjittered_inv_vp = glam::Mat4::from_cols_array_2d(
                &glam::DMat4::from_cols_array_2d(
                    &unjittered_vp.to_cols_array_2d().map(|c| c.map(f64::from)),
                )
                .inverse()
                .to_cols_array_2d()
                .map(|c| c.map(|v| v as f32)),
            );
            if !unjittered_inv_vp.is_finite() {
                self.active = false;
                return;
            }
            let shade_u = WaterUniforms {
                inv_view_projection: unjittered_inv_vp.to_cols_array_2d(),
                view_projection: unjittered_vp.to_cols_array_2d(),
                eye: if frame.eye.is_finite() {
                    [frame.eye.x, frame.eye.y, frame.eye.z, 1.0]
                } else {
                    [0.0, 0.0, 0.0, 1.0]
                },
                sun_dir: [
                    sun_dir.x,
                    sun_dir.y,
                    sun_dir.z,
                    if frame.lighting.daylight.is_finite() {
                        frame.lighting.daylight.clamp(0.0, 1.0)
                    } else {
                        1.0
                    },
                ],
                sun_color: [
                    if frame.sun.colour.x.is_finite() {
                        frame.sun.colour.x.max(0.0)
                    } else {
                        0.0
                    },
                    if frame.sun.colour.y.is_finite() {
                        frame.sun.colour.y.max(0.0)
                    } else {
                        0.0
                    },
                    if frame.sun.colour.z.is_finite() {
                        frame.sun.colour.z.max(0.0)
                    } else {
                        0.0
                    },
                    if frame.sun.intensity.is_finite() {
                        frame.sun.intensity.max(0.0)
                    } else {
                        0.0
                    },
                ],
                ambient_color: [
                    if frame.fog_ambient.x.is_finite() {
                        frame.fog_ambient.x.max(0.0)
                    } else {
                        0.0
                    },
                    if frame.fog_ambient.y.is_finite() {
                        frame.fog_ambient.y.max(0.0)
                    } else {
                        0.0
                    },
                    if frame.fog_ambient.z.is_finite() {
                        frame.fog_ambient.z.max(0.0)
                    } else {
                        0.0
                    },
                    1.0,
                ],
                fog_color: [
                    if frame.lighting.fog_colour.x.is_finite() {
                        frame.lighting.fog_colour.x.max(0.0)
                    } else {
                        0.0
                    },
                    if frame.lighting.fog_colour.y.is_finite() {
                        frame.lighting.fog_colour.y.max(0.0)
                    } else {
                        0.0
                    },
                    if frame.lighting.fog_colour.z.is_finite() {
                        frame.lighting.fog_colour.z.max(0.0)
                    } else {
                        0.0
                    },
                    1.0,
                ],
                optics: [
                    if settings.volumetric_water_wave_height.is_finite() {
                        settings.volumetric_water_wave_height.max(0.0)
                    } else {
                        1.0
                    },
                    if settings.volumetric_water_clarity.is_finite() {
                        settings.volumetric_water_clarity.max(0.05)
                    } else {
                        1.0
                    },
                    if settings.volumetric_water_caustics.is_finite() {
                        settings.volumetric_water_caustics.max(0.0)
                    } else {
                        1.0
                    },
                    if settings.volumetric_water_foam.is_finite() {
                        settings.volumetric_water_foam.max(0.0)
                    } else {
                        1.0
                    },
                ],
                params: [
                    if settings.volumetric_water_sss.is_finite() {
                        settings.volumetric_water_sss.max(0.0)
                    } else {
                        1.0
                    },
                    self.time_seconds,
                    if snapped.0.is_finite() {
                        snapped.0
                    } else {
                        0.0
                    },
                    if snapped.1.is_finite() {
                        snapped.1
                    } else {
                        0.0
                    },
                ],
                color: [
                    if settings.volumetric_water_brightness.is_finite() {
                        settings.volumetric_water_brightness.max(0.0)
                    } else {
                        1.0
                    },
                    if settings.volumetric_water_blue_tint.is_finite() {
                        settings.volumetric_water_blue_tint.clamp(0.0, 2.0)
                    } else {
                        1.0
                    },
                    if cloud_view.is_some() { 1.0 } else { 0.0 },
                    if cloud_weather_view.is_some() && cloud_shadow_params[3] > 0.02 {
                        1.0
                    } else {
                        0.0
                    },
                ],
                cloud_shadow: [
                    if cloud_shadow_params[0].is_finite() {
                        cloud_shadow_params[0]
                    } else {
                        0.0
                    },
                    if cloud_shadow_params[1].is_finite() {
                        cloud_shadow_params[1]
                    } else {
                        0.0
                    },
                    if cloud_shadow_params[2].is_finite() {
                        cloud_shadow_params[2]
                    } else {
                        0.0
                    },
                    if cloud_shadow_params[3].is_finite() {
                        cloud_shadow_params[3].clamp(0.0, 1.0)
                    } else {
                        0.0
                    },
                ],
                extents: [
                    render_extent.0.max(1),
                    render_extent.1.max(1),
                    target_extent.0,
                    target_extent.1,
                ],
                flags: [
                    count as u32,
                    quality.detail_level(),
                    u32::from(raster_copy_view.is_some()),
                    u32::from(settings.effects.reflections)
                        | (u32::from(settings.volumetric_water_curl_waves) << 1),
                ],
                water_planes,
                water_heights,
            };
            queue.write_buffer(&self.shade_uniforms, 0, bytemuck::bytes_of(&shade_u));

            let shade_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raywatcher water shade bg"),
                layout: &self.shade_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.shade_uniforms.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&self.sim_views[write_idx]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(bg_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&self.target.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(sky_env_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(
                            cloud_view.unwrap_or(&self.sim_views[write_idx]),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(
                            cloud_weather_view.unwrap_or(&self.sim_views[write_idx]),
                        ),
                    },
                ],
            });

            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("raywatcher volumetric water pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.sim_pipeline);
                pass.set_bind_group(0, &sim_bg, &[]);
                if SIM_SIZE >= 8 {
                    pass.dispatch_workgroups(SIM_SIZE / 8, SIM_SIZE / 8, 1);
                }

                pass.set_pipeline(&self.shade_pipeline);
                pass.set_bind_group(0, &shade_bg, &[]);
                if target_extent.0 > 0 && target_extent.1 > 0 {
                    pass.dispatch_workgroups(
                        target_extent.0.div_ceil(8),
                        target_extent.1.div_ceil(8),
                        1,
                    );
                }
            }

            self.sim_index = write_idx;
            self.sim_initialized = true;
            self.active = true;
        }

        pub(crate) fn composite(
            &mut self,
            device: &wgpu::Device,
            encoder: &mut wgpu::CommandEncoder,
            destination: &wgpu::Texture,
        ) {
            if !self.active {
                return;
            }
            let view = destination.create_view(&Default::default());
            self.composite_to_view(device, encoder, &view, destination.format());
        }

        pub(crate) fn composite_to_view(
            &mut self,
            device: &wgpu::Device,
            encoder: &mut wgpu::CommandEncoder,
            destination_view: &wgpu::TextureView,
            format: wgpu::TextureFormat,
        ) {
            if !self.active || self.target.extent.0 == 0 || self.target.extent.1 == 0 {
                return;
            }
            if !self.composite_pipelines.iter().any(|(f, _)| *f == format) {
                let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("raywatcher water composite layout"),
                    bind_group_layouts: &[Some(&self.composite_layout)],
                    immediate_size: 0,
                });
                let pipeline_cache = super::super::shader_cache::pipeline_cache(device);
                let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("raywatcher volumetric water composite"),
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
                                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                    operation: wgpu::BlendOperation::Add,
                                },
                                alpha: wgpu::BlendComponent {
                                    src_factor: wgpu::BlendFactor::Zero,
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
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raywatcher water composite bg"),
                layout: &self.composite_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&self.target.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("raywatcher volumetric water composite pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: destination_view,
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
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    pub(crate) const SIM_SHADER: &str = r#"
struct SimUniforms {
    sim: vec4<f32>,
    region: vec4<f32>,
    counts: vec4<u32>,
    impulses: array<vec4<f32>, 8>,
};

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var prev_sim: texture_2d<f32>;
@group(0) @binding(2) var next_sim: texture_storage_2d<rgba16float, write>;

fn load_prev(p: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
    if (any(p < vec2<i32>(0)) || any(p >= dims)) {
        return vec4<f32>(0.0);
    }
    return textureLoad(prev_sim, p, 0);
}

fn sample_prev_bilinear(coord: vec2<f32>, dims: vec2<i32>) -> vec4<f32> {
    let base = vec2<i32>(floor(coord));
    let f = fract(coord);
    let c00 = load_prev(base, dims);
    let c10 = load_prev(base + vec2<i32>(1, 0), dims);
    let c01 = load_prev(base + vec2<i32>(0, 1), dims);
    let c11 = load_prev(base + vec2<i32>(1, 1), dims);
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(123.34, 456.21));
    q += dot(q, q + 45.32);
    return fract(q.x * q.y);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = max(vec2<i32>(textureDimensions(prev_sim)), vec2<i32>(1));
    let px = vec2<i32>(gid.xy);
    if (any(px >= dims)) { return; }

    if (u.counts.z != 0u) {
        textureStore(next_sim, px, vec4<f32>(0.0));
        return;
    }

    let shift = vec2<i32>(i32(round(u.sim.x)), i32(round(u.sim.y)));
    let sp = px + shift;

    let c = load_prev(sp, dims);
    let l = load_prev(sp + vec2<i32>(-1, 0), dims).r;
    let r = load_prev(sp + vec2<i32>(1, 0), dims).r;
    let d = load_prev(sp + vec2<i32>(0, -1), dims).r;
    let up = load_prev(sp + vec2<i32>(0, 1), dims).r;
    let tl = load_prev(sp + vec2<i32>(-1, -1), dims).r;
    let tr = load_prev(sp + vec2<i32>(1, -1), dims).r;
    let bl = load_prev(sp + vec2<i32>(-1, 1), dims).r;
    let br = load_prev(sp + vec2<i32>(1, 1), dims).r;

    var height = c.r;
    var vel = c.g;

    // Velocity-advected persistent foam & age with cross-gradient vorticity curl eddies.
    let grad_vel = clamp(vec2<f32>(l - r, d - up) * 1.85, vec2<f32>(-2.2), vec2<f32>(2.2));
    let curl_vel = vec2<f32>(-grad_vel.y, grad_vel.x) * 0.42;
    let wind_adv = vec2<f32>(0.09, 0.04);
    let adv_pos = vec2<f32>(sp) - (grad_vel + curl_vel + wind_adv);
    let adv = sample_prev_bilinear(adv_pos, dims);
    var foam_age = saturate(adv.a + 0.012);
    let foam_decay = mix(0.986, 0.952, foam_age);
    var foam = saturate(adv.b) * foam_decay;

    // 9-point isotropic Laplacian propagates circular rings without square/diamond grid bias.
    let avg = ((l + r) + (d + up)) * 0.20 + ((tl + tr) + (bl + br)) * 0.05;
    vel += (avg - height) * 0.44;
    vel *= u.sim.z;
    height = clamp((height + vel) * 0.995, -1.6, 1.6);

    let inv_dims = 1.0 / max(vec2<f32>(dims), vec2<f32>(1.0));
    let uv = (vec2<f32>(px) + 0.5) * inv_dims;
    let world_xz = u.region.xy + (uv - vec2<f32>(0.5)) * u.region.z;

    // Inject dipole bow/stern impulses for crisp rings & V-wake (no giant white blobs).
    let n_imp = min(u.counts.x, 8u);
    for (var i = 0u; i < n_imp; i = i + 1u) {
        let imp = u.impulses[i];
        let d_vec = world_xz - imp.xy;
        let d2 = dot(d_vec, d_vec);
        if (abs(imp.w) < 1e-4) { continue; }
        let rad = max(imp.z, 0.35);
        if (d2 < rad * rad) {
            let inv_rad = 1.0 / max(rad, 1e-4);
            let t = sqrt(max(d2, 0.0)) * inv_rad;
            let falloff = max(1.0 - t * t, 0.0);
            let ring = falloff * falloff;
            vel += clamp(imp.w, -1.0, 1.0) * ring * 0.36;
            // Foam forms only around the thin crest edge, never a solid filled disk.
            let edge_ring = saturate(smoothstep(0.35, 0.78, t) * (1.0 - smoothstep(0.78, 1.0, t)));
            let spawn = abs(imp.w) * edge_ring * 0.62;
            if (spawn > 0.04) {
                foam = saturate(foam + spawn);
                foam_age = max(foam_age - spawn * 0.9, 0.0);
            }
        }
    }

    // Rare delicate micro-droplet shimmer ripples.
    if (u.counts.w != 0u) {
        let f = f32(u.counts.y & 65535u);
        let rnd = hash21(vec2<f32>(px) * 0.17 + vec2<f32>(f * 0.43, f * 0.79));
        if (rnd > 0.99992) {
            vel -= 0.028;
        }
    }

    // Natural curvature foam from steep wave intersections refreshes foam age (use pre-update c.r).
    let lap = abs(avg - c.r);
    let curv_spawn = max(lap - 0.09, 0.0) * 0.95;
    if (curv_spawn > 0.01) {
        foam = saturate(foam + curv_spawn);
        foam_age = max(foam_age - curv_spawn * 0.7, 0.0);
    }

    // Smooth border fade prevents seam reflections along the moving sim window.
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    let border = saturate(select(smoothstep(0.0, 0.09, max(edge, 0.0)), 1.0, edge >= 0.09));
    let safe_out = vec4<f32>(clamp(height, -1.6, 1.6), clamp(vel, -1.5, 1.5), saturate(foam), saturate(foam_age));
    textureStore(next_sim, px, safe_out * border);
}
"#;

    pub(crate) const SHADE_SHADER: &str = r#"
struct WaterUniforms {
    inv_view_projection: mat4x4<f32>,
    view_projection: mat4x4<f32>,
    eye: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    ambient_color: vec4<f32>,
    fog_color: vec4<f32>,
    optics: vec4<f32>,
    params: vec4<f32>,
    color: vec4<f32>,
    cloud_shadow: vec4<f32>,
    extents: vec4<u32>,
    flags: vec4<u32>,
    water_planes: array<vec4<f32>, 16>,
    water_heights: array<vec4<f32>, 4>,
};

@group(0) @binding(0) var<uniform> u: WaterUniforms;
@group(0) @binding(1) var sim_tex: texture_2d<f32>;
@group(0) @binding(2) var scene_depth: texture_depth_2d;
@group(0) @binding(3) var raster_bg: texture_2d<f32>;
@group(0) @binding(4) var linear_samp: sampler;
@group(0) @binding(5) var out_water: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var src_sky_env: texture_2d<f32>;
@group(0) @binding(7) var cloud_tex: texture_2d<f32>;
@group(0) @binding(8) var cloud_weather_tex: texture_2d<f32>;

// Drifting cloud shadow projected from world XZ along sun direction onto cloud weather map.
fn sample_cloud_shadow(world_pos: vec3<f32>, sun_dir: vec3<f32>) -> f32 {
    if (u.color.w < 0.5 || sun_dir.y <= 0.04) { return 1.0; }
    let alt = max(u.cloud_shadow.x - world_pos.y, 120.0);
    let proj_xz = world_pos.xz + sun_dir.xz * (alt / max(sun_dir.y, 0.28));
    let w_uv = (proj_xz + u.cloud_shadow.yz) * 0.00014;
    let cov = saturate(u.cloud_shadow.w);
    let w_cov = smoothstep(0.22, 0.78, textureSampleLevel(cloud_weather_tex, linear_samp, w_uv, 0.0).r);
    let local_cov = saturate(mix(w_cov, 1.0, max(cov - 0.52, 0.0) * 1.6) * (0.45 + cov * 1.15));
    return mix(1.0, 0.42, local_cov * 0.85);
}

// Sample procedural world-space wispy cloud reflection matched to the drifting weather map
// instead of projecting a frustum-bound camera rectangle (eliminates the moving square sky tile).
fn blend_live_clouds(base_col: vec3<f32>, origin: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    if (u.color.z < 0.5 || dir.y <= 0.02) { return base_col; }
    let alt = max(u.cloud_shadow.x - origin.y, 180.0);
    let t_cloud = min(alt / max(dir.y, 0.08), 8000.0);
    let cloud_xz = origin.xz + dir.xz * t_cloud;
    let w_uv = (cloud_xz + u.cloud_shadow.yz) * 0.00014;
    let cov = saturate(u.cloud_shadow.w);
    let w_cov = smoothstep(0.32, 0.86, textureSampleLevel(cloud_weather_tex, linear_samp, w_uv, 0.0).r);
    let density = saturate(w_cov * smoothstep(0.0, 0.92, cov) * 1.35 * smoothstep(0.0, 0.08, cov)) * smoothstep(0.02, 0.18, dir.y);
    let sun_lit = max(u.sun_color.rgb * u.sun_color.w, vec3<f32>(0.25)) * max(u.sun_dir.w, 0.16);
    let cloud_col = mix(u.ambient_color.rgb * 0.85, min(sun_lit * 1.1, vec3<f32>(1.4)), 0.62);
    return mix(base_col, cloud_col, density * 0.42);
}

const PI: f32 = 3.14159265;
const SIM_WORLD: f32 = 96.0;

// Precision-safe hash without sin() — avoids float banding/square artifacts at large world coords.
fn hash22(p: vec2<f32>) -> vec2<f32> {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return -1.0 + 2.0 * fract((p3.xx + p3.yz) * p3.zy);
}

fn grad_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

    let a = dot(hash22(i + vec2<f32>(0.0, 0.0)), f - vec2<f32>(0.0, 0.0));
    let b = dot(hash22(i + vec2<f32>(1.0, 0.0)), f - vec2<f32>(1.0, 0.0));
    let c = dot(hash22(i + vec2<f32>(0.0, 1.0)), f - vec2<f32>(0.0, 1.0));
    let d = dot(hash22(i + vec2<f32>(1.0, 1.0)), f - vec2<f32>(1.0, 1.0));
    return 0.5 + 0.5 * mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}

fn fbm2(p: vec2<f32>) -> f32 {
    let rot = mat2x2<f32>(vec2<f32>(0.80, -0.60), vec2<f32>(0.60, 0.80));
    var q = p;
    var sum = grad_noise(q) * 0.54;
    q = rot * q * 2.07 + vec2<f32>(5.2, 1.3);
    sum += grad_noise(q) * (0.54 * 0.48);
    q = rot * q * 2.07 + vec2<f32>(5.2, 1.3);
    sum += grad_noise(q) * (0.54 * 0.48 * 0.48);
    return sum;
}

// Smooth organic Voronoi edge network for realistic cellular caustics and lacy seafoam (zero square grids!).
fn voronoi_edge(p: vec2<f32>) -> f32 {
    let n = floor(p);
    let f = fract(p);
    var md1 = 8.0;
    var md2 = 8.0;
    for (var y: i32 = -1; y <= 1; y = y + 1) {
        for (var x: i32 = -1; x <= 1; x = x + 1) {
            let g = vec2<f32>(f32(x), f32(y));
            let rnd = 0.5 + 0.42 * hash22(n + g);
            let r = g + rnd - f;
            let d = dot(r, r);
            if (d < md1) {
                md2 = md1;
                md1 = d;
            } else if (d < md2) {
                md2 = d;
            }
        }
    }
    return max(sqrt(max(md2, 0.0)) - sqrt(max(md1, 0.0)), 0.0);
}

// Physical Gerstner-inspired trochoidal wave with analytic slope.
fn trochoid_wave(
    xz: vec2<f32>,
    dir: vec2<f32>,
    freq: f32,
    speed: f32,
    amp: f32,
    sharp: f32,
    time: f32,
    slope: ptr<function, vec2<f32>>,
) -> f32 {
    let phase = dot(xz, dir) * freq + time * speed;
    let s = sin(phase);
    let c = cos(phase);
    let shape = 0.5 + 0.5 * s;
    let safe_shape = max(shape, 0.0001);
    let p_m1 = pow(max(safe_shape, 1e-6), max(sharp - 1.0, 0.01));
    let p = p_m1 * safe_shape;
    let h = amp * (p * 2.0 - 1.0);
    let dh_dp = amp * sharp * p_m1 * c;
    (*slope) += dir * (dh_dp * freq);
    return h;
}

fn swell_height(xz: vec2<f32>, w_amp: f32, time: f32) -> f32 {
    var h = 0.0;
    h += (pow(max(0.5 + 0.5 * sin(dot(xz, vec2<f32>(0.916, 0.401)) * 0.137 + time * 0.95), 0.0001), 1.85) * 2.0 - 1.0) * 0.46 * w_amp;
    h += (pow(max(0.5 + 0.5 * sin(dot(xz, vec2<f32>(-0.623, 0.782)) * 0.188 + time * 1.18), 0.0001), 1.65) * 2.0 - 1.0) * 0.26 * w_amp;
    h += (pow(max(0.5 + 0.5 * sin(dot(xz, vec2<f32>(0.114, -0.993)) * 0.262 + time * 1.48), 0.0001), 1.45) * 2.0 - 1.0) * 0.15 * w_amp;
    return h;
}

// 3D Gerstner wave packet: adds horizontal crest pinching & analytical 2x2 Jacobian derivatives for real breaking folds.
fn gerstner_wave(
    xz: vec2<f32>,
    dir: vec2<f32>,
    freq: f32,
    speed: f32,
    amp: f32,
    steep: f32,
    time: f32,
    slope: ptr<function, vec2<f32>>,
    jxx: ptr<function, f32>,
    jxz: ptr<function, f32>,
    jzz: ptr<function, f32>,
) -> f32 {
    let phase = dot(xz, dir) * freq + time * speed;
    let s = sin(phase);
    let c = cos(phase);
    let wa = freq * amp;
    let q = clamp(steep / max(wa * 3.0, 0.001), 0.0, 0.65);
    let q_wa_s = q * wa * s;
    // Horizontal Jacobian compression triggers real curling/peaking crests.
    (*jxx) -= dir.x * dir.x * q_wa_s;
    (*jxz) -= dir.x * dir.y * q_wa_s;
    (*jzz) -= dir.y * dir.y * q_wa_s;
    // Steepened vertical ridge profile.
    (*slope) += dir * (wa * c / max(1.0 - q_wa_s, 0.45));
    return amp * s;
}

// Non-repeating organic multi-octave warped Gerstner spectrum + rotated FBM micro-ripples.
// Eliminates parallel line-after-line wave bands, pinstriped faces, and high-frequency aliasing.
// 4-octave rotated FBM for dense billowing froth clouds on breaking wave crests.
fn fbm4(p: vec2<f32>) -> f32 {
    let rot = mat2x2<f32>(vec2<f32>(0.80, -0.60), vec2<f32>(0.60, 0.80));
    var q = p;
    var s = 0.0;
    var amp = 0.5;
    for (var i: i32 = 0; i < 4; i = i + 1) {
        s += amp * grad_noise(q);
        q = rot * q * 2.07 + vec2<f32>(13.7, 29.3);
        amp *= 0.5;
    }
    return s * (1.0 / 0.9375);
}

// Fine circular hash-scattered airborne spray droplets spawned strictly around breaking crest fringes.
fn bubble_particles(p: vec2<f32>, time: f32, coverage: f32) -> f32 {
    let cov = saturate(coverage);
    if (cov <= 0.005) { return 0.0; }
    let ip = floor(p);
    let fp = fract(p);
    var acc = 0.0;
    for (var y: i32 = -1; y <= 1; y = y + 1) {
        for (var x: i32 = -1; x <= 1; x = x + 1) {
            let cell = ip + vec2<f32>(f32(x), f32(y));
            let rnd = hash22(cell) * 0.5 + vec2<f32>(0.5);
            let rnd2 = hash22(cell + vec2<f32>(37.2, 91.7)) * 0.5 + vec2<f32>(0.5);
            let alive = smoothstep(1.0 - cov, 1.0 - cov * 0.30, rnd2.x);
            if (alive > 0.01) {
                let jitter = 0.14 + 0.72 * fract(rnd + vec2<f32>(sin(time * 0.85 + rnd2.y * 6.28) * 0.06, cos(time * 0.65 + rnd2.x * 6.28) * 0.06));
                let diff = fp - (vec2<f32>(f32(x), f32(y)) + jitter);
                let radius = mix(0.06, 0.22, rnd2.y) * (0.60 + 0.50 * cov);
                let d2 = dot(diff, diff);
                let r2 = max(radius * radius, 1e-4);
                if (d2 < r2) {
                    let t = 1.0 - d2 / r2;
                    acc = max(acc, t * t * alive);
                }
            }
        }
    }
    return saturate(acc);
}

// High-detail plunging 3D curling wave barrel SDF along breaking shore fronts.
// Sweeps a thick steep back face into a rounded, tapered overhanging tongue with carved flow ribs
// and multi-scale billowing crest lobes (no linear pipes or planar cuts).
fn ridged3(p: vec2<f32>) -> f32 {
    var q = p;
    var s = 0.0;
    var amp = 0.5;
    var norm = 0.0;
    let rot = mat2x2<f32>(0.80, -0.60, 0.60, 0.80);
    for (var i: i32 = 0; i < 3; i = i + 1) {
        let n = grad_noise(q);
        let r = 1.0 - abs(n * 2.0 - 1.0);
        s += amp * (r * r);
        norm += amp;
        q = (rot * q) * 2.13 + vec2<f32>(11.3 + f32(i) * 4.1, 23.9 + f32(i) * 2.9);
        amp *= 0.5;
    }
    return s / max(norm, 1e-6);
}

fn curl_barrel_sdf(
    p: vec3<f32>,
    water_y: f32,
    shore_dir: vec2<f32>,
    barrel_h: f32,
    time: f32,
) -> f32 {
    let s_perp = vec2<f32>(-shore_dir.y, shore_dir.x);
    let across = dot(p.xz, s_perp);
    let section = fbm2(vec2<f32>(across * 0.078, time * 0.042));
    let section_mask = smoothstep(0.24, 0.70, section);
    if (section_mask <= 0.01) { return 4.0; }

    // Natural wave-set peaking envelope (distinct curling peaks rising and tapering smoothly to calm flanks).
    let peak_wave = 0.5 + 0.5 * sin(across * 0.22 + time * 0.14 + section * 2.1);
    let h = max(barrel_h * section_mask * (0.42 + 0.72 * peak_wave * peak_wave), 0.08);

    // Multi-frequency domain-warped XZ curvature breaks all straight-line uniformity.
    let w_n = (grad_noise(vec2<f32>(across * 0.17, time * 0.11)) - 0.5) * 2.8;
    let curve = 1.65 * sin(across * 0.26 + 0.3) + 0.72 * cos(across * 0.61 - 0.7) + w_n;
    let along = dot(p.xz, shore_dir) + time * 5.0 - curve;
    let period = 20.0;
    let s = fract(along / period) * period - period * 0.5;
    let y_rel = p.y - water_y;

    // Asymmetric plunging barrel cross-section: rounded hollow cavity + forward-thrown curling tongue.
    let y_norm = saturate(y_rel / max(h, 0.08));
    let r = h * 0.56;
    let throw_fwd = h * (0.42 * y_norm * y_norm);
    let cx = throw_fwd * 0.55;
    let cy = r * 0.92;
    let ds = s - cx;
    let dy = y_rel - cy;
    let ang = atan2(dy, ds); // -pi..pi; +pi/2 = top crest, 0 = back, +-pi = front lip side
    let rad = length(vec2<f32>(ds * 0.92, dy));

    // Smooth angular wall mask: thick solid rising emerald back/base, rounded lip thick enough to avoid holes/islands.
    let is_lip = smoothstep(0.60, 2.30, ang);
    let wall_t = mix(0.31, 0.14, is_lip) * h;
    // Softly terminate the open mouth around the lower-front quadrant with a rounded cap.
    let mouth_ang = smoothstep(-2.55, -1.75, ang) * smoothstep(-0.35, -1.15, ang);
    let mouth_open = mouth_ang * h * 0.34;

    // Sculpted curved glossy water ribs + Lipschitz-safe crest lobes (no detached floating islands).
    let ribs = (ridged3(vec2<f32>(across * 0.85, ang * 3.4 + y_rel * 0.30)) - 0.5) * 0.038 * h;
    let lobe_w = smoothstep(0.46, 0.94, y_norm) * smoothstep(0.0, 0.8, is_lip + 0.35);
    let lip_lobe = (fbm4(vec2<f32>(across * 0.72 + 1.4, along * 0.48 + y_rel * 0.65)) - 0.50) * 0.048 * h * lobe_w;

    let shell = abs(rad - r) - (wall_t + ribs + lip_lobe) + mouth_open;
    let floor_d = y_rel + 0.04;
    let k = 0.26 * max(h, 0.25);
    let sh = saturate(0.5 + 0.5 * (floor_d - shell) / k);
    let blended = mix(floor_d, shell, sh) - k * sh * (1.0 - sh);
    return blended;
}

fn eval_waves_gerstner(
    xz: vec2<f32>,
    w_amp: f32,
    time: f32,
    dist: f32,
    shore_dir: vec2<f32>,
    shore_blend: f32,
    slope: ptr<function, vec2<f32>>,
    jacobian: ptr<function, f32>,
) -> f32 {
    // Strong 2-octave domain warp eliminates orthogonal grid/checkerboard wave patterns completely.
    let w1x = grad_noise(xz * 0.022 + vec2<f32>(time * 0.028, -time * 0.021)) - 0.5;
    let w1y = grad_noise(xz * 0.025 + vec2<f32>(-time * 0.024, time * 0.030) + vec2<f32>(17.3, 9.1)) - 0.5;
    let w2x = grad_noise(xz * 0.068 + vec2<f32>(-time * 0.048, time * 0.036) + vec2<f32>(5.7, 23.4)) - 0.5;
    let w2y = grad_noise(xz * 0.063 + vec2<f32>(time * 0.041, -time * 0.033) + vec2<f32>(31.2, 4.8)) - 0.5;
    let p_warp = xz + vec2<f32>(w1x, w1y) * 22.0 + vec2<f32>(w2x, w2y) * 7.5;

    // Gentle non-repeating amplitude modulation so wave energy gathers into natural sets.
    let env_n = grad_noise(xz * 0.013 + vec2<f32>(time * 0.014, time * 0.009) + vec2<f32>(11.4, -7.2));
    let w_eff = w_amp * mix(0.68, 1.24, env_n);

    var jxx = 1.0;
    var jxz = 0.0;
    var jzz = 1.0;
    var h = 0.0;

    // Calm open water: organic liquid FBM swells (zero diagonal checkerboard, natural shimmer).
    let open_swell = w_eff * (1.0 - shore_blend) * 0.22;
    if (open_swell > 0.001) {
        let eps_o = 0.38;
        let uv_o = p_warp * 0.11 + vec2<f32>(time * 0.09, -time * 0.06);
        let oc = fbm2(uv_o);
        let ox = fbm2(uv_o + vec2<f32>(eps_o, 0.0));
        let oz = fbm2(uv_o + vec2<f32>(0.0, eps_o));
        h += (oc - 0.5) * open_swell * 1.6;
        (*slope) += vec2<f32>(ox - oc, oz - oc) * (open_swell * 0.42 / max(eps_o, 1e-4));
    }

    // Breaking shore surf: sharp asymmetric curling crests + anisotropic flow-stretched glossy ribs.
    if (shore_blend > 0.005) {
        let s_raw = mix(vec2<f32>(0.916, 0.401), shore_dir, min(shore_blend * 1.15, 0.96));
        let s_dir = s_raw * inverseSqrt(max(dot(s_raw, s_raw), 1e-8));
        let s_perp = vec2<f32>(-s_dir.y, s_dir.x);
        let s_warped = p_warp + s_perp * (w2x * 7.5);
        let s_amp = w_eff * shore_blend;
        // Steep peaked crest profile (pow 3.1): razor-sharp curling ridge, deep emerald trough.
        h += trochoid_wave(s_warped, s_dir, 0.24, 1.35, 0.78 * s_amp, 3.10, time, slope);
        h += trochoid_wave(s_warped, s_dir, 0.47, 1.82, 0.36 * s_amp, 2.50, time, slope);
        h += gerstner_wave(s_warped, s_dir, 0.26, 1.35, 0.44 * s_amp, 1.05 * shore_blend, time, slope, &jxx, &jxz, &jzz);
        // Subtle oblique secondary chop prevents robotic uniform shore stripes.
        let s_diag_raw = s_dir * 0.84 + s_perp * 0.54;
        let s_diag = s_diag_raw * inverseSqrt(max(dot(s_diag_raw, s_diag_raw), 1e-8));
        h += trochoid_wave(s_warped, s_diag, 0.37, 1.65, 0.20 * s_amp, 2.0, time, slope);
        // Anisotropic flow-stretched glossy ribs curving up the breaking wave face.
        let along_s = dot(xz, s_dir) * 0.28 + time * 0.25;
        let across_s = dot(xz, s_perp) * 1.65;
        let rib_c = fbm2(vec2<f32>(along_s, across_s));
        let rib_g = (fbm2(vec2<f32>(along_s, across_s + 0.14)) - rib_c) * (1.0 / 0.14);
        (*slope) += s_perp * (rib_g * 0.18 * shore_blend);
    }
    (*jacobian) = jxx * jzz - jxz * jxz;

    // Multi-octave rotated capillary micro-ripples (natural liquid texture on calm bays & surf).
    let cap_fade = (1.0 - smoothstep(28.0, 220.0, dist)) * (0.48 + 0.42 * shore_blend);
    if (cap_fade > 0.01) {
        let eps = 0.18;
        let rot1 = mat2x2<f32>(vec2<f32>(0.80, -0.60), vec2<f32>(0.60, 0.80));
        let rot2 = mat2x2<f32>(vec2<f32>(0.54, 0.84), vec2<f32>(-0.84, 0.54));
        let uv1 = p_warp * 0.42 + vec2<f32>(time * 0.19, -time * 0.14);
        let uv2 = rot1 * (p_warp * 1.05) + vec2<f32>(-time * 0.26, time * 0.21) + vec2<f32>(13.7, 29.1);
        let uv3 = rot2 * (p_warp * 2.25) + vec2<f32>(time * 0.32, time * 0.18) + vec2<f32>(4.2, -19.8);
        let n1c = grad_noise(uv1);
        let n1x = grad_noise(uv1 + vec2<f32>(eps, 0.0));
        let n1z = grad_noise(uv1 + vec2<f32>(0.0, eps));
        let n2c = grad_noise(uv2);
        let n2x = grad_noise(uv2 + vec2<f32>(eps, 0.0));
        let n2z = grad_noise(uv2 + vec2<f32>(0.0, eps));
        let n3c = grad_noise(uv3);
        let n3x = grad_noise(uv3 + vec2<f32>(eps, 0.0));
        let n3z = grad_noise(uv3 + vec2<f32>(0.0, eps));
        let g1 = vec2<f32>(n1x - n1c, n1z - n1c) * (1.0 / max(eps, 1e-5));
        let g2 = vec2<f32>(n2x - n2c, n2z - n2c) * (1.0 / max(eps, 1e-5));
        let g3 = vec2<f32>(n3x - n3c, n3z - n3c) * (1.0 / max(eps, 1e-5));
        let fine_fade = 1.0 - smoothstep(16.0, 105.0, dist);
        let ripple_scale = mix(0.75, 1.35, shore_blend);
        (*slope) += (g1 * 0.068 + g2 * (0.044 * fine_fade) + g3 * (0.022 * fine_fade)) * cap_fade * ripple_scale;
    }
    return h;
}

fn eval_waves(
    xz: vec2<f32>,
    w_amp: f32,
    time: f32,
    dist: f32,
    slope: ptr<function, vec2<f32>>,
) -> f32 {
    var unused_j = 1.0;
    return eval_waves_gerstner(xz, w_amp, time, dist, vec2<f32>(0.916, 0.401), 0.0, slope, &unused_j);
}

// Organic dual-layer Voronoi cellular caustics (curved refracted filaments, zero square grid!).
fn caustic_pattern(xz: vec2<f32>, time: f32) -> f32 {
    let warp = vec2<f32>(
        grad_noise(xz * 0.19 + vec2<f32>(time * 0.09, -time * 0.07)) - 0.5,
        grad_noise(xz * 0.17 + vec2<f32>(-time * 0.08, time * 0.10) + vec2<f32>(11.2, 4.7)) - 0.5,
    ) * 1.15;
    let p1 = (xz + warp) * 0.42 + vec2<f32>(time * 0.14, -time * 0.09);
    let rot = mat2x2<f32>(vec2<f32>(0.78, -0.62), vec2<f32>(0.62, 0.78));
    let p2 = rot * (xz - warp * 0.7) * 0.57 + vec2<f32>(-time * 0.11, time * 0.16);
    let e1 = 1.0 - smoothstep(0.0, 0.24, voronoi_edge(p1));
    let e2 = 1.0 - smoothstep(0.0, 0.24, voronoi_edge(p2));
    let ca = saturate((e1 + e2) * 0.65);
    return ca * ca;
}

fn fresnel_water(cos_t: f32) -> f32 {
    let c = saturate(cos_t);
    let m = 1.0 - c;
    let m2 = m * m;
    return 0.02 + 0.98 * (m2 * m2 * m);
}

fn ggx_spec(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, rough: f32) -> f32 {
    let h_raw = v + l;
    let h_l2 = dot(h_raw, h_raw);
    let h = select(vec3<f32>(0.0, 1.0, 0.0), h_raw * inverseSqrt(max(h_l2, 1e-8)), h_l2 > 1e-8);
    let ndh = max(dot(n, h), 0.0);
    let a = max(rough * rough, 0.0005);
    let a2 = a * a;
    let d = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-5);
}

fn sample_sky_env(dir: vec3<f32>) -> vec3<f32> {
    let dl2 = dot(dir, dir);
    let d = select(vec3<f32>(0.0, 1.0, 0.0), dir * inverseSqrt(max(dl2, 1e-8)), dl2 > 1e-8);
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
    let fuv = clamp(0.5 * (vec2<f32>(uc, vc) / max(ma, 1e-5) + vec2<f32>(1.0)), vec2<f32>(0.001), vec2<f32>(0.999));
    let dim = max(vec2<f32>(textureDimensions(src_sky_env)), vec2<f32>(1.0));
    let fw = max(dim.x * 0.33333334, 1.0);
    let fh = max(dim.y * 0.5, 1.0);
    let col = face % 3u;
    let row = face / 3u;
    let fx = f32(col) * fw + fuv.x * max(fw - 1.0, 0.0);
    let fy = f32(row) * fh + fuv.y * max(fh - 1.0, 0.0);
    let x_max = max(min(i32(f32(col + 1u) * fw) - 1, i32(dim.x) - 1), 0);
    let y_max = max(min(i32(f32(row + 1u) * fh) - 1, i32(dim.y) - 1), 0);
    let x0 = clamp(i32(floor(fx)), 0, x_max);
    let y0 = clamp(i32(floor(fy)), 0, y_max);
    let x1 = clamp(x0 + 1, 0, x_max);
    let y1 = clamp(y0 + 1, 0, y_max);
    let frac_xy = clamp(vec2<f32>(fx - f32(x0), fy - f32(y0)), vec2<f32>(0.0), vec2<f32>(1.0));
    let c00 = textureLoad(src_sky_env, vec2<i32>(x0, y0), 0).rgb;
    let c10 = textureLoad(src_sky_env, vec2<i32>(x1, y0), 0).rgb;
    let c01 = textureLoad(src_sky_env, vec2<i32>(x0, y1), 0).rgb;
    let c11 = textureLoad(src_sky_env, vec2<i32>(x1, y1), 0).rgb;
    return clamp(mix(mix(c00, c10, frac_xy.x), mix(c01, c11, frac_xy.x), frac_xy.y), vec3<f32>(0.0), vec3<f32>(64.0));
}

fn sky_fallback(dir: vec3<f32>, sun_dir: vec3<f32>, sun_col: vec3<f32>, amb: vec3<f32>, fog: vec3<f32>) -> vec3<f32> {
    let up_t = pow(max(saturate(dir.y), 1e-6), 0.48);
    let zenith = max(amb * 0.95, vec3<f32>(fog.r * 0.50, fog.g * 0.72, fog.b * 1.10));
    var col = mix(fog, zenith, up_t);
    let dir_l2 = dot(dir, dir);
    let sd = select(0.0, max(dot(dir, sun_dir) * inverseSqrt(max(dir_l2, 1e-8)), 0.0), dir_l2 > 1e-8);
    let sd2 = sd * sd;
    let sd4 = sd2 * sd2;
    let sd8 = sd4 * sd4;
    let sd16 = sd8 * sd8;
    let sd32 = sd16 * sd16;
    let sd64 = sd32 * sd32;
    let sd128 = sd64 * sd64;
    col += sun_col * (sd128 * sd32 * sd16 * sd4) * 0.90;
    return col;
}

// Fast 14-step SSR march with 1-step binary refinement to eliminate pixelated reflection seams.
fn trace_ssr(
    origin: vec3<f32>,
    refl_dir: vec3<f32>,
    full_dim: vec2<i32>,
    eye: vec3<f32>,
) -> vec4<f32> {
    let max_dist = 240.0;
    let full_dim_f = vec2<f32>(full_dim);
    let inv_full_dim_f = 1.0 / max(full_dim_f, vec2<f32>(1.0));
    let full_dim_max = max(full_dim - vec2<i32>(1), vec2<i32>(0));
    var t = 1.6;
    var prev_t = 0.0;
    var step_len = 1.8;
    for (var i = 0; i < 14; i = i + 1) {
        if (t > max_dist) { break; }
        let p = origin + refl_dir * t;
        let clip = u.view_projection * vec4<f32>(p, 1.0);
        if (clip.w <= 0.05) { break; }
        let ndc = clip.xy / max(clip.w, 1e-5);
        let suv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (any(suv < vec2<f32>(0.006)) || any(suv > vec2<f32>(0.994))) { break; }

        let px = clamp(vec2<i32>(suv * full_dim_f), vec2<i32>(0), full_dim_max);
        let d = textureLoad(scene_depth, px, 0);
        if (d > 0.00001) {
            let sh = u.inv_view_projection * vec4<f32>(ndc, d, 1.0);
            if (sh.w <= 1e-4) { prev_t = t; t += step_len; step_len *= 1.32; continue; }
            let scene_p = sh.xyz / max(sh.w, 1e-4);
            if (scene_p.y >= origin.y - 0.5) {
                let p_eye = p - eye;
                let s_eye = scene_p - eye;
                let p_d2 = dot(p_eye, p_eye);
                let s_d2 = dot(s_eye, s_eye);
                if (p_d2 > s_d2) {
                    let diff = sqrt(max(p_d2, 0.0)) - sqrt(max(s_d2, 0.0));
                    let thick = step_len * 2.2 + 1.6;
                    if (diff < thick) {
                        let mid_t = (prev_t + t) * 0.5;
                        let mp = origin + refl_dir * mid_t;
                        let mclip = u.view_projection * vec4<f32>(mp, 1.0);
                        var hit_uv = suv;
                        if (mclip.w > 0.05) {
                            let mndc = mclip.xy / max(mclip.w, 1e-5);
                            let muv = vec2<f32>(mndc.x * 0.5 + 0.5, 0.5 - mndc.y * 0.5);
                            if (all(muv > vec2<f32>(0.006)) && all(muv < vec2<f32>(0.994))) {
                                let mpx = clamp(vec2<i32>(muv * full_dim_f), vec2<i32>(0), full_dim_max);
                        let md = textureLoad(scene_depth, mpx, 0);
                        if (md > 0.00001) {
                            let msh = u.inv_view_projection * vec4<f32>(mndc, md, 1.0);
                            if (msh.w > 1e-4) {
                            let mscene = msh.xyz / max(msh.w, 1e-4);
                            let m_rd = mp - eye;
                            let m_gd = mscene - eye;
                            if (dot(m_rd, m_rd) > dot(m_gd, m_gd) && mscene.y >= origin.y - 0.5) {
                                hit_uv = muv;
                            }
                            }
                        }
                    }
                }
                let edge = min(min(hit_uv.x, 1.0 - hit_uv.x), min(hit_uv.y, 1.0 - hit_uv.y));
                let screen_fade = smoothstep(0.01, 0.14, edge);
                let dist_fade = 1.0 - smoothstep(max_dist * 0.55, max_dist, t);
                let thick_fade = 1.0 - smoothstep(thick * 0.55, thick, diff);
                // Distance-scaled vertical wave blur so near reflections stay crisp while far ones stretch naturally.
                let blur_r = clamp(t * (0.0055 / 240.0), 0.0004, 0.0055);
                let c0 = textureSampleLevel(raster_bg, linear_samp, hit_uv, 0.0).rgb;
                let c1 = textureSampleLevel(raster_bg, linear_samp, clamp(hit_uv + vec2<f32>(0.0, blur_r), vec2<f32>(0.002), vec2<f32>(0.998)), 0.0).rgb;
                let c2 = textureSampleLevel(raster_bg, linear_samp, clamp(hit_uv - vec2<f32>(0.0, blur_r), vec2<f32>(0.002), vec2<f32>(0.998)), 0.0).rgb;
                let c3 = textureSampleLevel(raster_bg, linear_samp, clamp(hit_uv + vec2<f32>(blur_r * 0.45, 0.0), vec2<f32>(0.002), vec2<f32>(0.998)), 0.0).rgb;
                let c4 = textureSampleLevel(raster_bg, linear_samp, clamp(hit_uv - vec2<f32>(blur_r * 0.45, 0.0), vec2<f32>(0.002), vec2<f32>(0.998)), 0.0).rgb;
                let col = c0 * 0.40 + (c1 + c2) * 0.20 + (c3 + c4) * 0.10;
                return vec4<f32>(max(col, vec3<f32>(0.0)), saturate(screen_fade * dist_fade * thick_fade));
                    }
                }
            }
        }
        prev_t = t;
        t += step_len;
        step_len *= 1.32;
        if (t > max_dist) { break; }
    }
    return vec4<f32>(0.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = u.extents.z;
    let th = u.extents.w;
    if (gid.x >= tw || gid.y >= th) { return; }

    let inv_t = 1.0 / max(vec2<f32>(f32(tw), f32(th)), vec2<f32>(1.0));
    let uv = (vec2<f32>(gid.xy) + 0.5) * inv_t;
    let full_dim = max(vec2<i32>(textureDimensions(scene_depth)), vec2<i32>(1));
    let full_px = clamp(vec2<i32>(uv * vec2<f32>(full_dim)), vec2<i32>(0), max(full_dim - vec2<i32>(1), vec2<i32>(0)));
    let depth = textureLoad(scene_depth, full_px, 0);

    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let eye = u.eye.xyz;
    let near_h = u.inv_view_projection * vec4<f32>(ndc, 1.0, 1.0);
    let far_h = u.inv_view_projection * vec4<f32>(ndc, 0.001, 1.0);
    let near_w = max(abs(near_h.w), 1e-6) * select(-1.0, 1.0, near_h.w >= 0.0);
    let far_w = max(abs(far_h.w), 1e-6) * select(-1.0, 1.0, far_h.w >= 0.0);
    let rd_raw = (far_h.xyz / far_w) - (near_h.xyz / near_w);
    let rd_l2 = dot(rd_raw, rd_raw);
    let ray_dir = select(vec3<f32>(0.0, -1.0, 0.0), rd_raw * inverseSqrt(max(rd_l2, 1e-8)), rd_l2 > 1e-8);

    var scene_dist = 12000.0;
    var scene_world = eye + ray_dir * scene_dist;
    if (depth > 0.00001) {
        let sh = u.inv_view_projection * vec4<f32>(ndc, depth, 1.0);
        if (sh.w > 1e-4) {
            scene_world = sh.xyz / max(sh.w, 1e-4);
            let sw_d = scene_world - eye;
            let sw_l2 = dot(sw_d, sw_d);
            scene_dist = sw_l2 * inverseSqrt(max(sw_l2, 1e-12));
        }
    }

    let water_count = min(u.flags.x, 16u);
    let reflections_enabled = (u.flags.w & 1u) != 0u;
    let curl_waves_enabled = (u.flags.w & 2u) != 0u;
    let time = u.params.y;
    let clarity = max(u.optics.y, 0.1);
    let brightness = clamp(u.color.x, 0.1, 2.0);
    let blue_tint = clamp(u.color.y, 0.0, 2.0);
    let blue_mix = saturate(blue_tint * 0.55);

    // Rich emerald / teal-turquoise ocean palette calibrated to high-clarity coastal surf.
    let river_sigma = vec3<f32>(0.46, 0.16, 0.15);
    let blue_sigma = vec3<f32>(0.54, 0.13, 0.10);
    let sigma = mix(river_sigma, blue_sigma, blue_mix) / max(clarity, 0.05);

    let daylight = max(u.sun_dir.w, 0.16);
    let sd_l2 = dot(u.sun_dir.xyz, u.sun_dir.xyz);
    let sun_dir = select(vec3<f32>(0.0, 1.0, 0.0), u.sun_dir.xyz * inverseSqrt(max(sd_l2, 1e-8)), sd_l2 > 1e-8);
    let sun_col = min(u.sun_color.rgb * u.sun_color.w, vec3<f32>(1.45)) * daylight * brightness;

    // Deep trough teal (#064c4f) -> vivid mid emerald-teal (#0e7573) -> translucent crest (#1ca093).
    let river_deep = vec3<f32>(0.008, 0.068, 0.072);
    let blue_deep = vec3<f32>(0.005, 0.078, 0.095);
    let deep_scatter = mix(river_deep, blue_deep, blue_mix) * daylight * brightness;

    let river_shallow = vec3<f32>(0.018, 0.175, 0.162);
    let blue_shallow = vec3<f32>(0.015, 0.215, 0.205);
    let shallow_tint = mix(river_shallow, blue_shallow, blue_mix) * daylight * brightness;

    // Submerged camera volumetric underwater mode WITH visible rippling water surface overhead (Snell's window + TIR).
    for (var wi = 0u; wi < water_count; wi = wi + 1u) {
        let b = u.water_planes[wi];
        let h = u.water_heights[wi / 4u][wi % 4u];
        if (eye.y < h && eye.x >= b.x && eye.x <= b.y && eye.z >= b.z && eye.z <= b.w) {
            var surface_hit = false;
            var surf_t = 1e20;
            if (ray_dir.y > 0.001) {
                let ts = (h - eye.y) / max(ray_dir.y, 1e-4);
                if (ts > 0.05 && ts < scene_dist) {
                    let sp = eye + ray_dir * ts;
                    if (sp.x >= b.x - 1.5 && sp.x <= b.y + 1.5 && sp.z >= b.z - 1.5 && sp.z <= b.w + 1.5) {
                        surface_hit = true;
                        surf_t = ts;
                    }
                }
            }
            if (surface_hit) {
                let sp = eye + ray_dir * surf_t;
                let w_amp_u = max(u.optics.x, 0.0) * 0.85;
                var uslope = vec2<f32>(0.0);
                let _udisp = eval_waves(sp.xz, w_amp_u, time, surf_t, &uslope);
                let nd_raw = vec3<f32>(uslope.x, -1.0, uslope.y);
                let n_down = nd_raw * inverseSqrt(max(dot(nd_raw, nd_raw), 1e-8));
                let cos_i = max(dot(-ray_dir, n_down), 0.001);
                // Air-water critical angle ~48.6 deg (cos ~= 0.661): Snell's window shows bright sky/sun above; outside reflects deep water (TIR).
                let snell_window = smoothstep(0.56, 0.72, cos_i);
                let rr_raw = vec3<f32>(ray_dir.x * 1.15 - uslope.x * 0.45, max(ray_dir.y, 0.08), ray_dir.z * 1.15 - uslope.y * 0.45);
                let refr_dir = rr_raw * inverseSqrt(max(dot(rr_raw, rr_raw), 1e-8));
                let sky_raw = sample_sky_env(refr_dir);
                let sky_valid = sky_raw.r + sky_raw.g + sky_raw.b > 0.001;
                var above_col = select(
                    sky_fallback(refr_dir, sun_dir, sun_col, u.ambient_color.rgb, u.fog_color.rgb),
                    sky_raw,
                    sky_valid,
                );
                above_col = blend_live_clouds(above_col, sp, refr_dir);
                if (u.flags.z != 0u) {
                    let bg_up = textureSampleLevel(raster_bg, linear_samp, clamp(uv + uslope * 0.025, vec2<f32>(0.002), vec2<f32>(0.998)), 0.0).rgb;
                    above_col = mix(above_col, bg_up, 0.35);
                }
                let tir_col = mix(deep_scatter * 0.85, shallow_tint * 1.15, saturate(0.35 + length(uslope) * 1.4));
                let rim_band = 1.0 - abs(snell_window * 2.0 - 1.0);
                let rim_disp = mix(vec3<f32>(0.08, 0.42, 0.46), sun_col * 0.85, 0.45);
                let rim_shimmer = rim_band * rim_disp * 0.34;
                let surf_col = mix(tir_col, above_col * (0.95 + 0.15 * brightness), snell_window) + rim_shimmer;
                let under_trans = exp2(-clamp(sigma * clamp(surf_t, 0.0, 120.0), vec3<f32>(0.0), vec3<f32>(111.11111)) * 0.5193702);
                let out_col = surf_col * under_trans + deep_scatter * (1.0 - under_trans) * 1.15;
                textureStore(out_water, vec2<i32>(gid.xy), vec4<f32>(max(out_col, vec3<f32>(0.0)), 1.0));
                return;
            }
            let under_dist = min(scene_dist, 150.0);
            let trans = exp2(-clamp(sigma * max(under_dist, 0.0), vec3<f32>(0.0), vec3<f32>(95.23809)) * 0.60593194);
            let bg = select(deep_scatter, textureSampleLevel(raster_bg, linear_samp, uv, 0.0).rgb, u.flags.z != 0u);
            var under_col = bg * trans + deep_scatter * (1.0 - trans) * 1.25;
            let inv_clarity = 1.0 / max(clarity, 0.05);
            if (depth > 0.00001 && u.optics.z > 0.01) {
                let c = caustic_pattern(scene_world.xz, time) * exp2(-clamp((h - scene_world.y) * (0.0865617 * inv_clarity), 0.0, 57.707802));
                under_col += sun_col * c * u.optics.z * 0.22 * trans;
            }
            // Submerged volumetric caustic light shafts (12 dithered steps descending from surface).
            if (u.optics.z > 0.01 && sun_dir.y > 0.06) {
                let max_ray = min(under_dist, 64.0);
                let step_len = max_ray * (1.0 / 12.0);
                let inv_sun_y_u = 1.0 / max(sun_dir.y, 0.14);
                let jitter_u = fract(52.9829189 * fract(0.06711056 * f32(gid.x) + 0.00583715 * f32(gid.y)));
                let rs = max(dot(ray_dir, sun_dir), 0.0);
                let rs2 = rs * rs;
                let phase_u = 0.28 + 0.72 * (rs2 * rs2);
                var shaft_acc = 0.0;
                for (var si = 0; si < 12; si = si + 1) {
                    let st = (f32(si) + jitter_u) * step_len;
                    let sp = eye + ray_dir * st;
                    let d_surf = max(h - sp.y, 0.0);
                    if (d_surf < 28.0) {
                        let surf_xz = sp.xz + sun_dir.xz * (d_surf * inv_sun_y_u);
                        let beam = caustic_pattern(surf_xz * 0.55, time * 0.75);
                        let atten = exp2(-clamp((d_surf * 0.12262908 + st * 0.064921275) * inv_clarity, 0.0, 57.707802));
                        shaft_acc += beam * atten;
                    }
                }
                let shaft_tint = mix(vec3<f32>(0.08, 0.34, 0.30), vec3<f32>(0.06, 0.42, 0.48), blue_mix);
                under_col += shaft_tint * sun_col * (shaft_acc * (1.0 / 12.0)) * phase_u * u.optics.z * 0.52;
            }
            textureStore(out_water, vec2<i32>(gid.xy), vec4<f32>(max(under_col, vec3<f32>(0.0)), 1.0));
            return;
        }
    }

    // Union active water planes cleanly.
    var best_t = 1e20;
    var best_y = 0.0;
    var hit = false;
    if (abs(ray_dir.y) >= 1e-4) {
        let inv_ray_y = 1.0 / (max(abs(ray_dir.y), 1e-4) * select(-1.0, 1.0, ray_dir.y >= 0.0));
        for (var wi = 0u; wi < water_count; wi = wi + 1u) {
            let b = u.water_planes[wi];
            let h = u.water_heights[wi / 4u][wi % 4u];
            let t = (h - eye.y) * inv_ray_y;
        if (t <= 0.05 || t >= best_t || t > scene_dist) { continue; }
        let p = eye + ray_dir * t;
        if (p.x >= b.x - 1.5 && p.x <= b.y + 1.5 && p.z >= b.z - 1.5 && p.z <= b.w + 1.5) {
            best_t = t;
            best_y = h;
            hit = true;
        }
        }
    }

    if (!hit) {
        textureStore(out_water, vec2<i32>(gid.xy), vec4<f32>(0.0));
        return;
    }

    // True vertical water depth prevents stretched/vanishing shoreline foam at grazing angles.
    let signed_depth = select(80.0, best_y - scene_world.y, depth > 0.00001);
    // Wave-synced rising/falling wet shoreline tide band driven by incoming swell phase.
    let tide_hit_xz = eye.xz + ray_dir.xz * best_t;
    let tide_wave = 0.08 * sin(dot(tide_hit_xz, vec2<f32>(0.916, 0.401)) * 0.137 + time * 0.95);
    let wet_min = -0.28 + tide_wave * 0.65;
    if (signed_depth < wet_min) {
        textureStore(out_water, vec2<i32>(gid.xy), vec4<f32>(0.0));
        return;
    }
    // Wet-bank darkening & glossy sheen slightly above waterline eliminates hard shore seam.
    let wet_top = 0.01 + max(tide_wave, 0.0) * 0.35;
    if (signed_depth <= wet_top && u.flags.z != 0u) {
        let wet = smoothstep(wet_min, wet_top, signed_depth);
        let dry_col = textureSampleLevel(raster_bg, linear_samp, uv, 0.0).rgb;
        let wet_col = dry_col * mix(1.0, 0.56, wet) + u.ambient_color.rgb * 0.03 * wet;
        let wet_a = wet * 0.72;
        textureStore(out_water, vec2<i32>(gid.xy), vec4<f32>(wet_col * wet_a, wet_a));
        return;
    }
    let water_depth = max(signed_depth, 0.0);
    let edge_alpha = smoothstep(0.0, 0.24, water_depth);
    if (edge_alpha <= 0.002) {
        textureStore(out_water, vec2<i32>(gid.xy), vec4<f32>(0.0));
        return;
    }

    let wave_h = max(u.optics.x, 0.0);
    let depth_atten = smoothstep(0.0, 1.8, water_depth);
    // Calm glassy open water far from shore; waves build and shoal sharply approaching shorelines.
    let shore_prox = 1.0 - smoothstep(1.6, 16.0, water_depth);
    let shoal = 1.0 + 0.72 * smoothstep(0.28, 1.35, water_depth) * (1.0 - smoothstep(2.2, 7.5, water_depth));
    let w_amp = wave_h * mix(0.16, 1.15, shore_prox) * mix(0.22, 1.0, depth_atten) * shoal;

    var hit_pos = eye + ray_dir * best_t;
    if (abs(ray_dir.y) > 0.04 && best_t < 240.0 && w_amp > 0.01 && water_depth > 0.35) {
        let iters = select(2, 6, best_t < 65.0);
        for (var it = 0; it < iters; it = it + 1) {
            let wh = swell_height(hit_pos.xz, w_amp, time);
            let t_ref = (best_y + wh - eye.y) / (max(abs(ray_dir.y), 1e-4) * select(-1.0, 1.0, ray_dir.y >= 0.0));
            if (t_ref > 0.05 && t_ref <= scene_dist) {
                best_t = mix(best_t, t_ref, select(1.0, 0.72, iters > 2));
                hit_pos = eye + ray_dir * best_t;
            }
        }
    }

    // Cheap 2-tap depth-gradient coastal wave refraction: bend rolling swells parallel to shorelines.
    // Initialize shore_blend from shore_prox so gentle flat beaches always receive breaking surf waves.
    var shore_dir = vec2<f32>(0.916, 0.401);
    var shore_blend = shore_prox * 0.45;
    if (depth > 0.00001 && water_depth > 0.15 && water_depth < 12.0 && best_t < 260.0) {
        let px_r = clamp(full_px + vec2<i32>(3, 0), vec2<i32>(0), max(full_dim - vec2<i32>(1), vec2<i32>(0)));
        let px_d = clamp(full_px + vec2<i32>(0, 3), vec2<i32>(0), max(full_dim - vec2<i32>(1), vec2<i32>(0)));
        let zr = textureLoad(scene_depth, px_r, 0);
        let zd = textureLoad(scene_depth, px_d, 0);
        if (zr > 0.00001 && zd > 0.00001) {
            let uv_r = (vec2<f32>(px_r) + vec2<f32>(0.5)) / max(vec2<f32>(full_dim), vec2<f32>(1.0));
            let uv_d = (vec2<f32>(px_d) + vec2<f32>(0.5)) / max(vec2<f32>(full_dim), vec2<f32>(1.0));
            let wr = u.inv_view_projection * vec4<f32>(uv_r.x * 2.0 - 1.0, 1.0 - uv_r.y * 2.0, zr, 1.0);
            let wd = u.inv_view_projection * vec4<f32>(uv_d.x * 2.0 - 1.0, 1.0 - uv_d.y * 2.0, zd, 1.0);
            if (wr.w > 1e-4 && wd.w > 1e-4) {
            let dr = best_y - (wr.y / max(wr.w, 1e-4));
            let dd = best_y - (wd.y / max(wd.w, 1e-4));
            // Gradient pointing toward shallower water (towards shore).
            let grad = vec2<f32>(water_depth - dr, water_depth - dd);
            let glen2 = dot(grad, grad);
            if (glen2 > 0.0016) {
                let inv_g = inverseSqrt(max(glen2, 1e-6));
                let glen = glen2 * inv_g;
                shore_dir = grad * inv_g;
                shore_blend = max(shore_prox * 0.45, (1.0 - smoothstep(1.4, 15.0, water_depth)) * smoothstep(0.03, 0.38, glen));
            }
            }
        }
    }

    var slope = vec2<f32>(0.0);
    var jacobian = 1.0;
    let disp_y = eval_waves_gerstner(hit_pos.xz, w_amp, time, best_t, shore_dir, shore_blend, &slope, &jacobian);
    let fold = clamp(1.0 - jacobian, 0.0, 1.4);
    let wave_steepness = length(slope);

    // Subtle 3x3 Sobel ripple normal + 5-tap tent-filtered foam from interactive sim.
    let sim_uv = (hit_pos.xz - u.params.zw) / max(SIM_WORLD, 1e-3) + vec2<f32>(0.5);
    var wake_foam = 0.0;
    if (all(sim_uv > vec2<f32>(0.03)) && all(sim_uv < vec2<f32>(0.97))) {
        let tx = 1.0 / 256.0;
        // Reuse the 4 axial sim_tex fetches for both Sobel height normals and tent-filtered foam (13 -> 9 fetches).
        let sim_c = textureSampleLevel(sim_tex, linear_samp, sim_uv, 0.0);
        let s_tc = textureSampleLevel(sim_tex, linear_samp, sim_uv + vec2<f32>(0.0, -tx), 0.0);
        let s_ml = textureSampleLevel(sim_tex, linear_samp, sim_uv + vec2<f32>(-tx,  0.0), 0.0);
        let s_mr = textureSampleLevel(sim_tex, linear_samp, sim_uv + vec2<f32>( tx,  0.0), 0.0);
        let s_bc = textureSampleLevel(sim_tex, linear_samp, sim_uv + vec2<f32>(0.0,  tx), 0.0);
        let h_tl = textureSampleLevel(sim_tex, linear_samp, sim_uv + vec2<f32>(-tx, -tx), 0.0).r;
        let h_tr = textureSampleLevel(sim_tex, linear_samp, sim_uv + vec2<f32>( tx, -tx), 0.0).r;
        let h_bl = textureSampleLevel(sim_tex, linear_samp, sim_uv + vec2<f32>(-tx,  tx), 0.0).r;
        let h_br = textureSampleLevel(sim_tex, linear_samp, sim_uv + vec2<f32>( tx,  tx), 0.0).r;

        let gx = (h_tr + 2.0 * s_mr.r + h_br) - (h_tl + 2.0 * s_ml.r + h_bl);
        let gz = (h_bl + 2.0 * s_bc.r + h_br) - (h_tl + 2.0 * s_tc.r + h_tr);
        let sim_edge = min(min(sim_uv.x, 1.0 - sim_uv.x), min(sim_uv.y, 1.0 - sim_uv.y));
        let sim_fade = smoothstep(0.03, 0.14, sim_edge);
        // Reflect/dampen wake slopes softly along shallow solid boundaries (rocks, piers, banks).
        let bank_damp = smoothstep(0.08, 0.85, water_depth);
        let bank_rebound = 1.0 + (1.0 - smoothstep(0.18, 0.95, water_depth)) * 0.28 * shore_blend;
        slope += vec2<f32>(gx, gz) * 0.24 * sim_fade * bank_damp * bank_rebound;
        wake_foam = (sim_c.b * 0.40 + (s_ml.b + s_mr.b + s_tc.b + s_bc.b) * 0.15) * sim_fade * smoothstep(0.04, 0.32, water_depth);
    }

    let n_raw = vec3<f32>(-slope.x, 1.0, -slope.y);
    let normal = n_raw * inverseSqrt(max(dot(n_raw, n_raw), 1e-8));
    let v = -ray_dir;
    let ndotv = max(dot(normal, v), 0.001);
    let fresnel = fresnel_water(ndotv);

    // Depth-guarded screen-space refraction + chromatic prism split in shallow water (skipped when raster_bg disabled).
    var bed_col = shallow_tint;
    let full_dim_f = vec2<f32>(full_dim);
    let inv_full_dim_f = vec2<f32>(1.0) / max(full_dim_f, vec2<f32>(1.0));
    let full_dim_max = max(full_dim - vec2<i32>(1), vec2<i32>(0));
    if (u.flags.z != 0u) {
        let refract_scale = clamp(water_depth * 0.0055, 0.0, 0.015);
        var refract_uv = clamp(uv + normal.xz * refract_scale, vec2<f32>(0.001), vec2<f32>(0.999));
        let ref_px = clamp(vec2<i32>(refract_uv * full_dim_f), vec2<i32>(0), full_dim_max);
        let ref_d = textureLoad(scene_depth, ref_px, 0);
        if (ref_d > 0.00001) {
            let ref_ndc = vec2<f32>(refract_uv.x * 2.0 - 1.0, 1.0 - refract_uv.y * 2.0);
            let ref_h = u.inv_view_projection * vec4<f32>(ref_ndc, ref_d, 1.0);
            if (ref_h.w <= 1e-4 || (ref_h.y / ref_h.w) > best_y + 0.05) {
                refract_uv = uv;
            }
        }
        let prism_off = normal.xz * clamp(water_depth * 0.00055, 0.0, 0.0022);
        if (water_depth < 4.5 && max(abs(prism_off.x), abs(prism_off.y)) > 0.0002) {
            let bed_r = textureSampleLevel(raster_bg, linear_samp, clamp(refract_uv + prism_off, vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).r;
            let bed_g = textureSampleLevel(raster_bg, linear_samp, refract_uv, 0.0).g;
            let bed_b = textureSampleLevel(raster_bg, linear_samp, clamp(refract_uv - prism_off, vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).b;
            bed_col = vec3<f32>(bed_r, bed_g, bed_b);
        } else {
            bed_col = textureSampleLevel(raster_bg, linear_samp, refract_uv, 0.0).rgb;
        }
    }

    // Beer-Lambert depth absorption with crisp emerald-turquoise shallow-to-deep exponential shift.
    let optical_len = max(water_depth, 0.0) / max(ndotv, 0.35);
    let trans = exp2(max(sigma, vec3<f32>(0.0)) * (clamp(optical_len, 0.0, 45.0) * -1.442695));
    let shallow_band = 1.0 - exp2(-clamp(water_depth * 0.89447093, 0.0, 57.707802));
    let shallow_glow = mix(vec3<f32>(0.025, 0.345, 0.355), vec3<f32>(0.018, 0.415, 0.445), blue_mix) * daylight * brightness;
    let trough_ao = mix(0.48, 1.24, smoothstep(-0.42, 0.38, disp_y / max(w_amp, 0.24)));
    let scatter_col = mix(mix(shallow_tint, shallow_glow, 0.62), deep_scatter, saturate(shallow_band * 0.88)) * trough_ao;
    var water_col = max(bed_col, vec3<f32>(0.0)) * trans + max(scatter_col, vec3<f32>(0.0)) * (1.0 - trans);

    // Drifting cloud shadow + analytic wave-crest self-shadowing on steep rolling backs.
    let c_shadow = sample_cloud_shadow(hit_pos, sun_dir);
    var wave_self_shadow = 1.0;
    if (w_amp > 0.02 && wave_steepness > 0.18 && c_shadow > 0.05 && sun_dir.y > 0.03) {
        let sun_probe_h = swell_height(hit_pos.xz + sun_dir.xz * 4.2, w_amp, time);
        wave_self_shadow = 1.0 - smoothstep(0.08, 0.65, (sun_probe_h - disp_y) * 0.95) * smoothstep(0.18, 0.62, wave_steepness) * 0.36;
    }
    let lit_sun = sun_col * c_shadow * wave_self_shadow;

    // Normal-aware tri-planar chromatic Voronoi caustics wrapping around submerged rocks, walls & Walker legs.
    if (depth > 0.00001 && u.optics.z > 0.01 && water_depth < 28.0) {
        let c_fade = exp2(-clamp(water_depth * (0.2308312 / max(clarity, 0.05)), 0.0, 57.707802)) * smoothstep(0.0, 0.45, water_depth);
        let disp = 0.055 * (1.0 - smoothstep(1.5, 12.0, water_depth));
        var c_uv = scene_world.xz;
        if (c_fade > 0.005) {
        let cp_r = clamp(full_px + vec2<i32>(1, 0), vec2<i32>(0), full_dim_max);
        let cp_d = clamp(full_px + vec2<i32>(0, 1), vec2<i32>(0), full_dim_max);
        let cd_r = textureLoad(scene_depth, cp_r, 0);
        let cd_d = textureLoad(scene_depth, cp_d, 0);
        if (cd_r > 0.00001 && cd_d > 0.00001) {
            let pr_h = u.inv_view_projection * vec4<f32>((f32(cp_r.x) + 0.5) * inv_full_dim_f.x * 2.0 - 1.0, 1.0 - (f32(cp_r.y) + 0.5) * inv_full_dim_f.y * 2.0, cd_r, 1.0);
            let pd_h = u.inv_view_projection * vec4<f32>((f32(cp_d.x) + 0.5) * inv_full_dim_f.x * 2.0 - 1.0, 1.0 - (f32(cp_d.y) + 0.5) * inv_full_dim_f.y * 2.0, cd_d, 1.0);
            if (pr_h.w > 1e-4 && pd_h.w > 1e-4) {
            let cn = cross(pr_h.xyz / pr_h.w - scene_world, pd_h.xyz / pd_h.w - scene_world);
            let cn2 = dot(cn, cn);
            if (cn2 > 1e-8) {
                let bed_n = cn * inverseSqrt(max(cn2, 1e-8));
                let w_tri = abs(bed_n);
                c_uv = select(
                    select(scene_world.xy, scene_world.zy, w_tri.x > w_tri.z),
                    scene_world.xz,
                    w_tri.y >= max(w_tri.x, w_tri.z),
                );
            }
            }
        }
        }
        if (c_fade > 0.002) {
            let c_g = caustic_pattern(c_uv, time);
            var c_rgb = vec3<f32>(c_g);
            if (disp > 0.002 && c_fade > 0.005) {
                c_rgb = vec3<f32>(
                    caustic_pattern(c_uv + vec2<f32>(disp, 0.0), time),
                    c_g,
                    caustic_pattern(c_uv - vec2<f32>(disp, disp * 0.5), time),
                );
            }
            water_col += lit_sun * c_rgb * c_fade * u.optics.z * 0.28 * trans;
        }
    }

    // Translucent emerald-cyan subsurface glow through thin rolling wave faces (backlit + soft overcast wrap).
    let crest = saturate(disp_y * 1.45 + 0.18);
    if (u.params.x > 0.001 && crest > 0.001) {
        let steep_face = smoothstep(0.10, 0.52, wave_steepness);
        let sss_raw = -sun_dir + normal * 0.40;
        let sss_l2 = dot(sss_raw, sss_raw);
        let sss_dir = select(normal, sss_raw * inverseSqrt(max(sss_l2, 1e-8)), sss_l2 > 1e-8);
        let sss_d = max(dot(v, sss_dir), 0.0);
        let sss_back = sss_d * sss_d * sss_d;
        let sss_wrap = 0.28 + 0.72 * sss_back;
        let sss = sss_wrap * crest * mix(0.65, 1.55, max(steep_face, saturate(fold * 1.15))) * (1.0 - exp(-clamp(water_depth * 0.42, 0.0, 40.0))) * u.params.x;
        let sss_tint = mix(vec3<f32>(0.035, 0.39, 0.33), vec3<f32>(0.028, 0.44, 0.40), blue_mix);
        water_col += sss_tint * mix(u.ambient_color.rgb * daylight, lit_sun, 0.62) * sss * 0.72;
    }

    // Gentle sunlight wrap inside the shallowest surf band (water_depth < 0.65 m).
    let surf_wrap = (1.0 - smoothstep(0.08, 0.68, water_depth)) * smoothstep(0.0, 0.06, water_depth);
    water_col += shallow_glow * lit_sun * surf_wrap * 0.36;

    // Ultra-shallow specular & reflection damping keeps thin shoreline edges grounded.
    // Grounded contact occlusion right at rock, pier & Walker leg menisci.
    let contact_ao = mix(0.70, 1.0, smoothstep(0.0, 0.34, water_depth));
    water_col *= contact_ao;
    let shallow_spec_damp = mix(0.32, 1.0, smoothstep(0.0, 0.22, water_depth));

    // Triple-lobe GGX sun glitter track: broad swell glow, crisp mid-glint, and tight capillary shimmer pinpoints.
    var final_col = water_col;
    if (shallow_spec_damp > 0.0 && dot(normal, sun_dir) > 0.0) {
        let shimmer_fade = 1.0 - smoothstep(90.0, 320.0, best_t);
        var spec_glint = 0.0;
        if (shimmer_fade > 0.001) {
            let shimmer_p = hit_pos.xz * 1.9 + normal.xz * 1.6 + vec2<f32>(time * 0.65, -time * 0.48);
            let shimmer_n = grad_noise(shimmer_p) * 0.6 + grad_noise(shimmer_p * 1.73 + vec2<f32>(7.1, -3.9)) * 0.4;
            let shimmer_mask = 0.55 + 0.95 * smoothstep(0.56, 0.82, shimmer_n);
            spec_glint = ggx_spec(normal, v, sun_dir, 0.011) * 0.34 * shimmer_mask * shimmer_fade;
        }
        let spec_sharp = ggx_spec(normal, v, sun_dir, 0.028) * 0.24;
        let spec_broad = ggx_spec(normal, v, sun_dir, 0.16) * 0.06;
        final_col += lit_sun * (spec_glint + spec_sharp + spec_broad) * shallow_spec_damp;
    }

    // Respect Raywatcher's Reflections toggle: SSR + SkyGpu/CloudGpu cubemap atlas.
    if (reflections_enabled) {
        let refl_dir = reflect(ray_dir, normal);
        let env_raw = sample_sky_env(refl_dir);
        let env_valid = env_raw.r + env_raw.g + env_raw.b > 0.001;
        var refl_col = env_raw;
        if (!env_valid) {
            refl_col = sky_fallback(refl_dir, sun_dir, lit_sun, u.ambient_color.rgb, u.fog_color.rgb);
        }
        refl_col = blend_live_clouds(refl_col, hit_pos + vec3<f32>(0.0, 0.08, 0.0), refl_dir);
        let refl_w = clamp(fresnel * 1.02 * shallow_spec_damp, 0.0, 0.94);
        if (u.flags.z != 0u && refl_w > 0.03) {
            let ssr = trace_ssr(hit_pos + vec3<f32>(0.0, 0.08, 0.0), refl_dir, full_dim, eye);
            refl_col = mix(refl_col, ssr.rgb, ssr.a);
        }
        final_col = mix(final_col, refl_col, refl_w);
    }

    // Lifelike breaking-wave froth & crest spray particles (matches reference breaking surf photo):
    //   1. Dense billowing 4-octave frothy white crest core with 3D pillow shading
    //   2. Glowing turquoise bubble boil beneath curling lips
    //   3. Organic warped-FBM lacy whitewash trailing behind breaking waves (zero triangles)
    //   4. Fine airborne spray droplets fanning out strictly from breaking crest fringes
    let foam_fade = 1.0 - smoothstep(140.0, 480.0, best_t);
    var lip_foam = 0.0;
    var total_foam_out = 0.0;
    var shore_surf_out = 0.0;
    if (u.optics.w > 0.001) {
        let f_drift = vec2<f32>(time * 0.15, -time * 0.11);
        // Divergence-free curl swirl gives retreating surf foam organic circular eddy motion.
        let sw_p = hit_pos.xz * 0.38 + vec2<f32>(time * 0.08, -time * 0.06);
        let sw_eps = 0.22;
        let sw_n0 = grad_noise(sw_p);
        let sw_nx = (grad_noise(sw_p + vec2<f32>(sw_eps, 0.0)) - sw_n0) * (1.0 / sw_eps);
        let sw_nz = (grad_noise(sw_p + vec2<f32>(0.0, sw_eps)) - sw_n0) * (1.0 / sw_eps);
        let eddy_swirl = vec2<f32>(sw_nz, -sw_nx) * (0.45 + 1.15 * shore_prox);
        let fw_x = fbm2(hit_pos.xz * 0.65 + eddy_swirl * 0.65 + f_drift) - 0.5;
        let fw_y = fbm2(hit_pos.xz * 0.62 - eddy_swirl * 0.65 - f_drift + vec2<f32>(7.4, 13.1)) - 0.5;
        let f_warp = vec2<f32>(fw_x, fw_y) + eddy_swirl * 0.32;
        let froth_macro = fbm4(hit_pos.xz * 1.45 + f_warp * 2.1 + f_drift);
        let froth_fine = fbm4(hit_pos.xz * 4.20 - f_warp * 1.2 - f_drift * 1.2 + vec2<f32>(11.7, 4.3));
        let froth_cloud = saturate(froth_macro * 0.58 + froth_fine * 0.42);

        // Organic curved lacy ribbons trailing behind breaking waves (smooth warped FBM ridge).
        let lace_src = abs(fbm2(hit_pos.xz * 2.2 + f_warp * 2.8 + f_drift * 0.5) - 0.5);
        let lace_ribbons = 1.0 - smoothstep(0.012, 0.11, lace_src);

        let wash = 0.12 * sin(time * 2.0 + froth_macro * 4.5);
        let meniscus_base = (1.0 - smoothstep(0.0, 0.34, water_depth + wash * 0.55))
            * smoothstep(0.01, 0.08, water_depth);
        let shore_surf_base = (1.0 - smoothstep(0.10, 1.75, water_depth + wash))
            * smoothstep(0.04, 0.24, water_depth);

        let crest_norm = saturate(disp_y / max(w_amp, 0.20) * 0.55 + 0.45);
        let swell_ph = dot(hit_pos.xz, shore_dir) * 0.24 + time * 1.35 + (froth_macro - 0.5) * 2.6;
        let lp = max(0.5 + 0.5 * sin(swell_ph), 0.0);
        let lp2 = lp * lp;
        let lp4 = lp2 * lp2;
        // Focused exponent (9.0) sculptures froth tightly onto the curling lip so the jewel-teal wave face shines through.
        let lip_band = lp4 * lp4 * lp;
        let break_energy = saturate((wave_steepness * 1.35 + crest_norm * 0.65 + fold * 1.35 + lip_band * 0.92 - 0.86) * shore_prox);

        // Luminous submerged turquoise bubble boil beneath curling lips.
        let under_boil = smoothstep(0.03, 0.42, break_energy)
            * (1.0 - smoothstep(0.52, 0.94, break_energy))
            * smoothstep(0.28, 0.72, froth_cloud)
            * depth_atten * shore_prox * 0.72;
        let seafoam_mint = vec3<f32>(0.14, 0.82, 0.76) * max(daylight, 0.18) * mix(0.85, 1.15, brightness * 0.5);
        final_col = mix(final_col, seafoam_mint, clamp(under_boil * u.optics.w, 0.0, 0.72));

        // Tight sculpted white crest billows + crisp lacy whitewash shore surf.
        lip_foam = smoothstep(0.18, 0.58, break_energy)
            * smoothstep(0.32, 0.68, froth_cloud)
            * depth_atten;
        let meniscus = meniscus_base * smoothstep(0.22, 0.66, froth_cloud * 0.70 + lace_ribbons * 0.40);
        let shore_surf = shore_surf_base * smoothstep(0.30, 0.76, froth_cloud * 0.58 + lace_ribbons * 0.52);
        shore_surf_out = shore_surf;

        let trail_phase = sin(swell_ph - 1.15 + (froth_macro - 0.5) * 1.8);
        let trail_band = smoothstep(0.02, 0.74, trail_phase) * (1.0 - smoothstep(0.76, 1.0, trail_phase)) * shore_prox;
        let trail_foam = trail_band * smoothstep(0.34, 0.78, froth_cloud * 0.48 + lace_ribbons * 0.62) * smoothstep(0.22, 1.6, water_depth) * foam_fade * 0.72;
        let wake_lacy = smoothstep(0.05, 0.55, wake_foam) * smoothstep(0.26, 0.70, froth_cloud * 0.62 + lace_ribbons * 0.48);

        let total_foam = clamp((meniscus * 0.94 + shore_surf * 0.86 + lip_foam * 1.18 + trail_foam + wake_lacy * 0.74) * u.optics.w, 0.0, 0.98);
        total_foam_out = total_foam;
        if (total_foam > 0.01) {
            let foam_white = clamp(vec3<f32>(0.93, 0.96, 0.99) * (0.55 + 0.45 * max(daylight, 0.22)) + sun_col * 0.14, vec3<f32>(0.24), vec3<f32>(1.0));
            let foam_shadow_blue = vec3<f32>(0.28, 0.47, 0.64) * max(daylight, 0.20);
            let foam_aqua = mix(seafoam_mint * 1.15, foam_white, 0.40);

            // Stronger 3D billowing pillow micro-normal gives foam rich cool-blue crevices & crisp sunlit white crowns.
            let foam_gx = fbm2(hit_pos.xz * 1.45 + f_warp * 2.1 + f_drift + vec2<f32>(0.13, 0.0)) - froth_macro;
            let foam_gz = fbm2(hit_pos.xz * 1.45 + f_warp * 2.1 + f_drift + vec2<f32>(0.0, 0.13)) - froth_macro;
            let fn_raw = normal + vec3<f32>(-foam_gx * 5.6, 0.0, -foam_gz * 5.6) * total_foam;
            let foam_n = fn_raw * inverseSqrt(max(dot(fn_raw, fn_raw), 1e-8));

            let foam_ndotl = max(dot(foam_n, sun_dir), 0.0);
            let lit_w = saturate(foam_ndotl * 0.78 + smoothstep(0.36, 0.80, froth_cloud) * 0.36);
            let foam_core = mix(foam_shadow_blue, foam_white, smoothstep(0.16, 0.78, lit_w));
            let foam_albedo = mix(foam_aqua, foam_core, smoothstep(0.14, 0.52, total_foam));
            final_col = mix(final_col, foam_albedo, total_foam);
        }
    }
    // Delicate sparkling airborne spray droplets bursting off the breaking crest lip.
    let edge_fringe = smoothstep(0.04, 0.48, lip_foam * 1.25 + shore_surf_out * 0.35 + wake_foam * 0.35)
        * (1.0 - smoothstep(0.68, 0.98, total_foam_out));
    if (edge_fringe > 0.02 && foam_fade > 0.01) {
        let mist_n = fbm2(hit_pos.xz * 1.3 + ray_dir.xz * 0.90 - vec2<f32>(time * 0.48, time * 0.24));
        let drops_a = bubble_particles(hit_pos.xz * 7.5 + ray_dir.xz * 2.6 - vec2<f32>(time * 0.95, -time * 0.45), time * 1.4, saturate(edge_fringe * 0.82));
        let drops_b = bubble_particles(hit_pos.xz * 14.0 - ray_dir.xz * 1.8 + vec2<f32>(15.2, -9.4), time * 1.7, saturate(edge_fringe * 0.72));
        let spray_a = saturate(edge_fringe * (smoothstep(0.28, 0.76, mist_n) * 0.36 + drops_a * 0.68 + drops_b * 0.48) * u.optics.w * foam_fade);
        let sp = max(dot(ray_dir, sun_dir), 0.0);
        let spray_fwd = 0.74 + 0.58 * (sp * sp * sp);
        let spray_col = mix(vec3<f32>(0.82, 0.94, 0.96) * max(daylight, 0.18), lit_sun * 1.05 + u.ambient_color.rgb * 0.36, 0.60) * spray_fwd;
        final_col += spray_col * spray_a * 0.92;
    }

    // Optional 3D raymarched plunging curling wave barrels (24 adaptive steps + 3-step bisection refinement).
    if (curl_waves_enabled && shore_prox > 0.10 && best_t < 115.0 && water_depth > 0.30 && water_depth < 14.5 && wave_h > 0.06) {
        let barrel_h = clamp(wave_h * (1.35 + 1.35 * shore_prox), 0.35, 3.15) * smoothstep(0.10, 0.42, shore_prox);
        let t_start = max(best_t - barrel_h * 4.4, 0.15);
        let t_end = best_t + barrel_h * 0.40;
        let min_step = max((t_end - t_start) / 28.0, 0.04);
        var hit_b = false;
        var prev_t = t_start;
        var tm = t_start;
        var min_bd = 99.0;
        var min_by = best_y;
        for (var bi: i32 = 0; bi < 24; bi = bi + 1) {
            let pm = eye + ray_dir * tm;
            let bd = curl_barrel_sdf(pm, best_y, shore_dir, barrel_h, time);
            if (bd < min_bd && pm.y > best_y + barrel_h * 0.34) {
                min_bd = bd;
                min_by = pm.y;
            }
            if (bd < 0.04) {
                hit_b = true;
                break;
            }
            prev_t = tm;
            tm += max(bd * 0.45, min_step);
            if (tm > t_end) { break; }
        }
        if (hit_b) {
            // 3-iteration binary bisection snaps thin overhanging wave lips cleanly without wobble.
            var lo = prev_t;
            var hi = tm;
            for (var ri: i32 = 0; ri < 3; ri = ri + 1) {
                let mid = (lo + hi) * 0.5;
                let md = curl_barrel_sdf(eye + ray_dir * mid, best_y, shore_dir, barrel_h, time);
                lo = select(mid, lo, md < 0.04);
                hi = select(hi, mid, md < 0.04);
            }
            let b_pos = eye + ray_dir * ((lo + hi) * 0.5);
            let eps_b = 0.055;
            let d_c = curl_barrel_sdf(b_pos, best_y, shore_dir, barrel_h, time);
            let bn_raw = vec3<f32>(
                curl_barrel_sdf(b_pos + vec3<f32>(eps_b, 0.0, 0.0), best_y, shore_dir, barrel_h, time) - d_c,
                curl_barrel_sdf(b_pos + vec3<f32>(0.0, eps_b, 0.0), best_y, shore_dir, barrel_h, time) - d_c,
                curl_barrel_sdf(b_pos + vec3<f32>(0.0, 0.0, eps_b), best_y, shore_dir, barrel_h, time) - d_c,
            );
            let bn = bn_raw * inverseSqrt(max(dot(bn_raw, bn_raw), 1e-8));
            let b_h = saturate((b_pos.y - best_y) / max(barrel_h, 0.1));
            let b_ndotl = max(dot(bn, sun_dir), 0.0);
            let b_fresnel = fresnel_water(max(dot(bn, v), 0.001));

            // Analytic 1-tap cavity AO darkens deep hollow tunnel interior vs bright upper crest.
            let ao_dist = max(curl_barrel_sdf(b_pos + bn * (barrel_h * 0.24), best_y, shore_dir, barrel_h, time), 0.0);
            let cavity_ao = saturate(ao_dist / max(barrel_h * 0.24, 0.08));

            // Glossy curved ridged flow ribs along the barrel wall + micro normal perturbation.
            let b_s_perp = vec2<f32>(-shore_dir.y, shore_dir.x);
            let b_across = dot(b_pos.xz, b_s_perp);
            let b_rib_a = ridged3(vec2<f32>(b_across * 1.45, b_h * 4.8 + dot(b_pos.xz, shore_dir) * 0.65));
            let b_rib_b = fbm4(vec2<f32>(b_across * 3.1 - b_h * 1.2, b_pos.y * 4.2 + dot(b_pos.xz, shore_dir) * 1.1));
            let b_rib = saturate(b_rib_a * 0.58 + b_rib_b * 0.42);
            let bn_p = normalize(bn + vec3<f32>((b_rib_a - 0.5) * 0.24, (b_rib_b - 0.5) * 0.26, (b_rib_a - 0.5) * 0.24));
            let b_ndotl_p = max(dot(bn_p, sun_dir), 0.0);
            let b_fresnel_p = fresnel_water(max(dot(bn_p, v), 0.001));

            // Deep jewel-toned Beer-Lambert body + backlit subsurface cyan-turquoise translucency through thin arch.
            let b_inner = vec3<f32>(0.004, 0.042, 0.088) * max(daylight, 0.16);
            let b_deep = vec3<f32>(0.008, 0.22, 0.30) * max(daylight, 0.18);
            let b_emerald = vec3<f32>(0.012, 0.42, 0.48) * max(daylight, 0.18);
            let b_cyan_sss = vec3<f32>(0.075, 0.74, 0.75) * max(daylight, 0.20);
            let lit_depth = saturate(b_h * 0.62 + cavity_ao * 0.32 + b_ndotl_p * 0.25);
            var b_col = mix(b_inner, b_deep, smoothstep(0.05, 0.42, lit_depth));
            b_col = mix(b_col, b_emerald, smoothstep(0.35, 0.80, lit_depth));

            let back_sun = pow(max(dot(-ray_dir, sun_dir) * 0.5 + 0.5, 0.0), 2.1);
            let sss_w = smoothstep(0.24, 0.86, b_h) * (0.38 + 0.95 * back_sun) * smoothstep(0.18, 0.82, b_rib);
            b_col += b_cyan_sss * sss_w * 0.82;
            b_col *= mix(0.42, 1.56, smoothstep(0.18, 0.82, b_rib)) * mix(0.48, 1.14, cavity_ao);

            // Live sky reflection + sharp GGX sun sparkle on glossy curling wall.
            let b_sky = sky_fallback(reflect(ray_dir, bn_p), sun_dir, lit_sun, u.ambient_color.rgb, u.fog_color.rgb);
            b_col = mix(b_col, b_sky, b_fresnel_p * 0.44);
            b_col += lit_sun * ggx_spec(bn_p, v, sun_dir, 0.052) * 1.45;

            // Warped billowing 3D froth crest cap + vertical waterfall ribbons + lacy wall tendrils (zero horizontal seam).
            let b_warp = fbm4(vec2<f32>(b_across * 1.15, b_pos.y * 1.35 + time * 0.12));
            let b_froth_m = fbm4(b_pos.xz * 1.85 + vec2<f32>(b_warp * 1.6, -time * 0.14) + b_pos.y * 1.45);
            let b_froth_f = ridged3(vec2<f32>(b_across * 4.8 - b_warp * 1.1, b_pos.y * 5.2 + dot(b_pos.xz, shore_dir) * 2.4));
            let b_froth = saturate(b_froth_m * 0.54 + b_froth_f * 0.46);
            let front_lip = smoothstep(0.15, -0.55, dot(bn.xz, shore_dir));
            let crest_drive = b_h * 1.10 + (b_froth - 0.44) * 0.54 + front_lip * 0.18;
            let lip_mask = smoothstep(0.54, 0.78, crest_drive) * u.optics.w;
            let fall_rib = ridged3(vec2<f32>(b_across * 3.8 + b_warp * 0.8, b_pos.y * 0.95 - b_froth_m * 0.5));
            let cascade_mask = smoothstep(0.46, 0.78, front_lip * smoothstep(0.08, 0.88, b_h) * 0.85 + (fall_rib * 0.58 + b_froth * 0.42 - 0.42) * 0.85) * u.optics.w;
            let lace_w = ridged3(vec2<f32>(b_across * 2.6 + b_warp * 1.3, b_h * 5.2 + b_froth_m * 1.1));
            let lace_mask = smoothstep(0.06, 0.78, b_h) * smoothstep(0.68, 0.92, lace_w) * 0.76 * u.optics.w;
            let base_lace = ridged3(b_pos.xz * 1.9 + vec2<f32>(b_warp * 1.4, -b_froth_m * 1.1));
            let base_splash = smoothstep(0.56, 0.84, (1.0 - smoothstep(0.02, 0.16, b_h)) * (0.42 + 0.72 * base_lace)) * u.optics.w;
            let total_b_foam = saturate(max(max(lip_mask, cascade_mask), max(lace_mask, base_splash)));

            // Directional cool blue-slate 3D foam shadow relief -> sunlit pure white crowns.
            let f_ao = mix(0.64, 1.04, cavity_ao);
            let b_foam_shadow = vec3<f32>(0.34, 0.50, 0.63) * max(daylight, 0.22) * f_ao;
            let b_foam_mid = vec3<f32>(0.74, 0.84, 0.89) * max(daylight, 0.22);
            let b_foam_white = vec3<f32>(0.97, 0.98, 1.00) * max(daylight, 0.24);
            let b_f_lit = saturate(0.54 + b_ndotl_p * 0.34 + (b_froth - 0.45) * 0.48);
            let b_foam_col = mix(
                mix(b_foam_shadow, b_foam_mid, smoothstep(0.12, 0.52, b_f_lit)),
                b_foam_white,
                smoothstep(0.46, 0.86, b_f_lit),
            );
            b_col = mix(b_col, b_foam_col, total_b_foam);

            // Smooth blend into underlying heightfield water so there is zero hard base seam.
            let b_blend = smoothstep(0.10, 0.42, shore_prox) * smoothstep(0.02, 0.16, b_h) * (1.0 - smoothstep(80.0, 115.0, best_t));
            final_col = mix(final_col, b_col, b_blend * 0.96);
        }

        // True airborne crest mist & sparkling droplets radiating off the breaking lip into the sky.
        let spray_halo = exp(-max(min_bd, 0.0) * 2.4) * smoothstep(barrel_h * 0.36, barrel_h * 0.88, min_by - best_y) * smoothstep(0.10, 0.42, shore_prox) * (1.0 - smoothstep(75.0, 110.0, best_t));
        if (spray_halo > 0.015) {
            let s_uv = ray_dir.xy * 18.0 + vec2<f32>(time * 0.22, -time * 0.14);
            let s_mist = fbm4(s_uv * 0.85);
            let s_d1 = bubble_particles(s_uv * 2.2, time * 1.2, saturate(spray_halo * 1.20));
            let s_d2 = bubble_particles(s_uv * 4.4 - vec2<f32>(3.1, 1.7), time * 1.6, saturate(spray_halo * 1.05));
            let s_alpha = saturate(spray_halo * (smoothstep(0.32, 0.82, s_mist) * 0.44 + s_d1 * 0.72 + s_d2 * 0.64)) * u.optics.w;
            let s_col = mix(vec3<f32>(0.84, 0.95, 0.99), vec3<f32>(0.97, 0.99, 1.00), smoothstep(0.2, 0.8, s_alpha)) * max(daylight, 0.20);
            final_col = mix(final_col, s_col, s_alpha * 0.86);
        }
    }

    // Smooth distance-aware grazing Fresnel & horizon fog blend (eliminates bright horizon shimmer lines).
    let horizon_damp = 1.0 - smoothstep(320.0, 1800.0, best_t) * 0.55;
    let fog_f = smoothstep(380.0, 2600.0, best_t);
    let horizon_col = mix(u.fog_color.rgb, u.ambient_color.rgb * max(daylight, 0.14), 0.12);
    final_col = mix(final_col * mix(horizon_damp, 1.0, 1.0 - fog_f), horizon_col, fog_f * 0.86);

    let safe_a = saturate(edge_alpha);
    textureStore(out_water, vec2<i32>(gid.xy), vec4<f32>(max(final_col, vec3<f32>(0.0)) * safe_a, safe_a));
}
"#;

    pub(crate) const COMPOSITE_SHADER: &str = r#"
struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VOut {
    var p = vec2<f32>(-1.0, 1.0);
    switch i {
        case 0u: { p = vec2<f32>(-1.0, -3.0); }
        case 1u: { p = vec2<f32>(3.0, 1.0); }
        default: { p = vec2<f32>(-1.0, 1.0); }
    }
    var o: VOut;
    o.pos = vec4<f32>(p, 0.0, 1.0);
    o.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return o;
}

@group(0) @binding(0) var water_tex: texture_2d<f32>;
@group(0) @binding(1) var linear_samp: sampler;

@fragment
fn fs(input: VOut) -> @location(0) vec4<f32> {
    return textureSampleLevel(water_tex, linear_samp, input.uv, 0.0);
}
"#;
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use gpu::VolumetricWaterGpu;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn shader_sources() -> [(&'static str, &'static str); 3] {
    [
        ("raywatcher water wave simulation", gpu::SIM_SHADER),
        ("raywatcher volumetric water shade", gpu::SHADE_SHADER),
        (
            "raywatcher volumetric water composite",
            gpu::COMPOSITE_SHADER,
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_quality_round_trips_and_scales() {
        for q in WaterQuality::ALL {
            assert_eq!(WaterQuality::parse(q.token()), Some(q));
        }
        assert_eq!(
            resolution_extent((1920, 1080), WaterQuality::Low),
            (960, 540)
        );
        assert_eq!(
            resolution_extent((1920, 1080), WaterQuality::Medium),
            (1920, 1080)
        );
    }

    #[test]
    fn beer_absorption_absorbs_red_fastest() {
        let t = beer_absorption(5.0, 1.0);
        assert!(t.x < t.y && t.y < t.z);
        let clear = beer_absorption(5.0, 2.5);
        assert!(clear.x > t.x && clear.y > t.y && clear.z > t.z);
    }

    #[test]
    fn fresnel_water_matches_physical_bounds() {
        assert!((fresnel_water(1.0) - 0.02).abs() < 1e-4);
        assert!((fresnel_water(0.0) - 1.0).abs() < 1e-4);
    }

    #[test]
    fn sim_center_snaps_to_texel_grid() {
        let (sx, sz) = snap_sim_center(12.34, -7.89);
        assert!((sx / SIM_TEXEL_WORLD - (sx / SIM_TEXEL_WORLD).round()).abs() < 1e-5);
        assert!((sz / SIM_TEXEL_WORLD - (sz / SIM_TEXEL_WORLD).round()).abs() < 1e-5);
    }

    #[test]
    fn water_plane_intersection_works() {
        assert_eq!(intersect_water_plane(10.0, -0.5, 0.0), Some(20.0));
        assert_eq!(intersect_water_plane(10.0, 0.5, 0.0), None);
        assert_eq!(intersect_water_plane(10.0, 0.0, 0.0), None);
    }
}
