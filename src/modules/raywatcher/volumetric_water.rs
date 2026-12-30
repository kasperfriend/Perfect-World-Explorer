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
    Vec3::new((-d * sigma.x).exp(), (-d * sigma.y).exp(), (-d * sigma.z).exp())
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
    let t = (plane_y - eye_y) / dir_y;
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
            let sim_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("raywatcher water wave simulation"),
                source: wgpu::ShaderSource::Wgsl(SIM_SHADER.into()),
            });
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
            let shade_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("raywatcher volumetric water shade"),
                source: wgpu::ShaderSource::Wgsl(SHADE_SHADER.into()),
            });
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

            let composite_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("raywatcher volumetric water composite"),
                source: wgpu::ShaderSource::Wgsl(COMPOSITE_SHADER.into()),
            });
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
            water: &[WaterSurface],
            walker_pos: Option<(Vec3, bool)>,
        ) {
            if !settings.volumetric_water_active() || water.is_empty() {
                self.invalidate_history();
                return;
            }

            let quality = settings.volumetric_water_quality;
            let target_extent = resolution_extent(render_extent, quality);
            if target_extent != self.target.extent || quality != self.quality {
                self.target = OpticalTarget::new(device, target_extent);
                self.quality = quality;
            }

            self.time_seconds += 1.0 / 60.0;

            let anchor = walker_pos.map(|(p, _)| p).unwrap_or(frame.eye);
            let snapped = snap_sim_center(anchor.x, anchor.z);
            let (scroll_dx, scroll_dz, clear_flag) = if self.sim_initialized {
                let dx = (snapped.0 - self.sim_center.0) / SIM_TEXEL_WORLD;
                let dz = (snapped.1 - self.sim_center.1) / SIM_TEXEL_WORLD;
                if dx.abs() > SIM_SIZE as f32 * 0.5 || dz.abs() > SIM_SIZE as f32 * 0.5 {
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
                        wp.x >= w.bounds[0]
                            && wp.x <= w.bounds[1]
                            && wp.z >= w.bounds[2]
                            && wp.z <= w.bounds[3]
                            && (wp.y - w.height).abs() < 2.6
                    });
                    if in_water {
                        let delta = self
                            .prev_walker_pos
                            .map(|prev| Vec3::new(wp.x - prev.x, 0.0, wp.z - prev.z))
                            .unwrap_or(Vec3::ZERO);
                        let speed = (delta.length() * 60.0).min(16.0);
                        if speed > 0.25 {
                            let fwd = delta.normalize_or_zero();
                            // Bow crest ahead of walker + trough behind produces natural Kelvin V-wake.
                            let bow = wp + fwd * 0.9;
                            let stern = wp - fwd * 0.9;
                            impulses[impulse_count] = [
                                bow.x,
                                bow.z,
                                0.62 + speed * 0.025,
                                (0.19 + speed * 0.030) * interaction,
                            ];
                            impulse_count += 1;
                            impulses[impulse_count] = [
                                stern.x,
                                stern.z,
                                0.50,
                                -(0.12 + speed * 0.020) * interaction,
                            ];
                            impulse_count += 1;
                        } else if frame.frame % 24 == 0 {
                            // Delicate concentric idle breathing ripple.
                            impulses[impulse_count] = [wp.x, wp.z, 0.52, 0.085 * interaction];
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
                sim: [scroll_dx, scroll_dz, 0.972, 1.0 / 60.0],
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
            let count = water.len().min(16);
            for (i, w) in water.iter().take(count).enumerate() {
                water_planes[i] = w.bounds;
                water_heights[i / 4][i % 4] = w.height;
            }

            let bg_view = raster_copy_view.unwrap_or(&self.sim_views[write_idx]);
            let sun_dir = frame.sun.direction.normalize_or_zero();
            let shade_u = WaterUniforms {
                inv_view_projection: frame.inv_view_projection.to_cols_array_2d(),
                view_projection: frame.view_projection.to_cols_array_2d(),
                eye: [frame.eye.x, frame.eye.y, frame.eye.z, 1.0],
                sun_dir: [sun_dir.x, sun_dir.y, sun_dir.z, frame.lighting.daylight],
                sun_color: [
                    frame.sun.colour.x,
                    frame.sun.colour.y,
                    frame.sun.colour.z,
                    frame.sun.intensity,
                ],
                ambient_color: [
                    frame.fog_ambient.x,
                    frame.fog_ambient.y,
                    frame.fog_ambient.z,
                    1.0,
                ],
                fog_color: [
                    frame.lighting.fog_colour.x,
                    frame.lighting.fog_colour.y,
                    frame.lighting.fog_colour.z,
                    1.0,
                ],
                optics: [
                    settings.volumetric_water_wave_height,
                    settings.volumetric_water_clarity,
                    settings.volumetric_water_caustics,
                    settings.volumetric_water_foam,
                ],
                params: [
                    settings.volumetric_water_sss,
                    self.time_seconds,
                    snapped.0,
                    snapped.1,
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
                    u32::from(settings.effects.reflections),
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
                ],
            });

            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("raywatcher volumetric water pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.sim_pipeline);
                pass.set_bind_group(0, &sim_bg, &[]);
                pass.dispatch_workgroups(SIM_SIZE / 8, SIM_SIZE / 8, 1);

                pass.set_pipeline(&self.shade_pipeline);
                pass.set_bind_group(0, &shade_bg, &[]);
                pass.dispatch_workgroups(
                    target_extent.0.div_ceil(8),
                    target_extent.1.div_ceil(8),
                    1,
                );
            }

            self.sim_index = write_idx;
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
            let format = destination.format();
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
            let view = destination.create_view(&Default::default());
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("raywatcher volumetric water composite pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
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

fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(123.34, 456.21));
    q += dot(q, q + 45.32);
    return fract(q.x * q.y);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec2<i32>(textureDimensions(prev_sim));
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

    var height = c.r;
    var vel = c.g;
    var foam = c.b * 0.945;

    // 2D damped wave equation (stable Laplacian with crisp ring propagation).
    let avg = (l + r + d + up) * 0.25;
    vel += (avg - height) * 0.46;
    vel *= u.sim.z;
    height = clamp((height + vel) * 0.994, -1.6, 1.6);

    let uv = (vec2<f32>(px) + vec2<f32>(0.5)) / vec2<f32>(dims);
    let world_xz = u.region.xy + (uv - vec2<f32>(0.5)) * u.region.z;

    // Inject dipole bow/stern impulses for crisp rings & V-wake (no giant white blobs).
    let n_imp = min(u.counts.x, 8u);
    for (var i = 0u; i < n_imp; i = i + 1u) {
        let imp = u.impulses[i];
        let dist = length(world_xz - imp.xy);
        let rad = max(imp.z, 0.35);
        if (dist < rad) {
            let t = dist / rad;
            let falloff = cos(t * 1.5707963);
            let ring = falloff * falloff;
            vel += clamp(imp.w, -1.0, 1.0) * ring * 0.24;
            // Foam forms only around the thin crest edge, never a solid filled disk.
            let edge_ring = smoothstep(0.35, 0.78, t) * (1.0 - smoothstep(0.78, 1.0, t));
            foam = clamp(foam + abs(imp.w) * edge_ring * 0.55, 0.0, 1.0);
        }
    }

    // Delicate rare ambient droplet ripples (never oversized square splashes).
    if (u.counts.w != 0u) {
        let f = f32(u.counts.y);
        let rnd = hash21(vec2<f32>(px) * 0.17 + vec2<f32>(f * 0.43, f * 0.79));
        if (rnd > 0.99990) {
            vel -= 0.045;
        }
    }

    // Natural curvature foam from steep wave intersections.
    let lap = abs(avg - height);
    foam = clamp(foam + max(lap - 0.10, 0.0) * 0.85, 0.0, 1.0);

    // Smooth border fade prevents seam reflections along the moving sim window.
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    let border = smoothstep(0.0, 0.09, edge);
    textureStore(next_sim, px, vec4<f32>(height * border, vel * border, foam * border, 0.0));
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

const PI: f32 = 3.14159265;
const SIM_WORLD: f32 = 96.0;

// Smooth C2 quintic 2D gradient noise (Perlin) — zero square-grid derivative seams.
fn hash22(p: vec2<f32>) -> vec2<f32> {
    var q = vec2<f32>(
        dot(p, vec2<f32>(127.1, 311.7)),
        dot(p, vec2<f32>(269.5, 183.3)),
    );
    return -1.0 + 2.0 * fract(sin(q) * 43758.5453123);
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
    var sum = 0.0;
    var amp = 0.54;
    for (var i = 0; i < 3; i = i + 1) {
        sum += grad_noise(q) * amp;
        q = rot * q * 2.07 + vec2<f32>(5.2, 1.3);
        amp *= 0.48;
    }
    return sum;
}

// Trochoidal-sharpened directional wave with analytic slope (irrational ratios break tiling).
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
    let h = amp * (pow(max(shape, 0.0001), sharp) * 2.0 - 1.0);
    let dh_dp = amp * sharp * pow(max(shape, 0.0001), sharp - 1.0) * c;
    (*slope) += dir * (dh_dp * freq);
    return h;
}

// Cheap height-only swell evaluation for subtle ray-wave parallax relief.
fn swell_height(xz: vec2<f32>, w_amp: f32, time: f32) -> f32 {
    var h = 0.0;
    h += (pow(max(0.5 + 0.5 * sin(dot(xz, vec2<f32>(0.916, 0.401)) * 0.137 + time * 0.95), 0.0001), 1.45) * 2.0 - 1.0) * 0.42 * w_amp;
    h += (pow(max(0.5 + 0.5 * sin(dot(xz, vec2<f32>(-0.623, 0.782)) * 0.188 + time * 1.18), 0.0001), 1.40) * 2.0 - 1.0) * 0.27 * w_amp;
    h += (pow(max(0.5 + 0.5 * sin(dot(xz, vec2<f32>(0.114, -0.993)) * 0.262 + time * 1.48), 0.0001), 1.35) * 2.0 - 1.0) * 0.16 * w_amp;
    return h;
}

// Non-repeating golden-angle wave spectrum with organic low-frequency domain warp.
fn eval_waves(
    xz: vec2<f32>,
    w_amp: f32,
    time: f32,
    dist: f32,
    slope: ptr<function, vec2<f32>>,
) -> f32 {
    // Low-frequency Perlin domain warp prevents straight parallel wave bands.
    let wx = grad_noise(xz * 0.031 + vec2<f32>(time * 0.04, -time * 0.025)) - 0.5;
    let wy = grad_noise(xz * 0.029 + vec2<f32>(-time * 0.03, time * 0.035) + vec2<f32>(17.3, 9.1)) - 0.5;
    let p_warp = xz + vec2<f32>(wx, wy) * 5.8;

    var h = 0.0;
    // Band 1: Long non-harmonic rolling swells (dominant shape & silhouette).
    h += trochoid_wave(p_warp, vec2<f32>(0.916, 0.401), 0.137, 0.95, 0.42 * w_amp, 1.45, time, slope);
    h += trochoid_wave(p_warp, vec2<f32>(-0.623, 0.782), 0.188, 1.18, 0.27 * w_amp, 1.40, time, slope);
    h += trochoid_wave(p_warp, vec2<f32>(0.114, -0.993), 0.262, 1.48, 0.16 * w_amp, 1.35, time, slope);

    // Band 2: Organic mid chop (gentle irrational ratios, distance-faded to avoid shimmer).
    let mid_fade = 1.0 - smoothstep(220.0, 820.0, dist);
    let m_amp = w_amp * mid_fade;
    h += trochoid_wave(p_warp, vec2<f32>(-0.961, -0.276), 0.461, 1.92, 0.062 * m_amp, 1.30, time, slope);
    h += trochoid_wave(p_warp, vec2<f32>(0.448, -0.894), 0.739, 2.38, 0.034 * m_amp, 1.25, time, slope);
    h += trochoid_wave(p_warp, vec2<f32>(-0.292, 0.956), 1.193, 2.86, 0.018 * m_amp, 1.20, time, slope);

    // Band 3: Fine analytic wind wavelets (silky glint breakup, never oversized or grid-aligned).
    let cap_fade = (1.0 - smoothstep(35.0, 190.0, dist)) * (0.25 + 0.45 * min(w_amp, 1.4));
    if (cap_fade > 0.01) {
        let c1 = vec2<f32>(0.857, 0.515);
        let c2 = vec2<f32>(-0.484, 0.875);
        let c3 = vec2<f32>(0.731, -0.682);
        let ph1 = dot(p_warp, c1) * 2.91 + time * 3.1;
        let ph2 = dot(p_warp, c2) * 4.63 - time * 3.8;
        let ph3 = dot(p_warp, c3) * 6.97 + time * 4.4;
        (*slope) += (c1 * cos(ph1) * 0.010 + c2 * cos(ph2) * 0.007 + c3 * cos(ph3) * 0.005) * cap_fade;
    }
    return h;
}

fn caustic_pattern(xz: vec2<f32>, time: f32) -> f32 {
    let p1 = xz * 0.28 + vec2<f32>(time * 0.20, -time * 0.13);
    let p2 = xz * 0.41 + vec2<f32>(-time * 0.17, time * 0.22);
    let w1 = grad_noise(p1 * 0.85) * 3.1;
    let w2 = grad_noise(p2 * 0.85) * 2.9;
    let n1 = abs(sin(p1.x + w1) * cos(p1.y - w1 * 0.78));
    let n2 = abs(sin(p2.x - w2) * cos(p2.y + w2 * 0.82));
    return pow(max(1.0 - min(n1, n2), 0.0), 4.2);
}

fn fresnel_water(cos_t: f32) -> f32 {
    let c = clamp(cos_t, 0.0, 1.0);
    return 0.02 + 0.98 * pow(1.0 - c, 5.0);
}

fn ggx_spec(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, rough: f32) -> f32 {
    let h = normalize(v + l);
    let ndh = max(dot(n, h), 0.0);
    let a = max(rough * rough, 0.0005);
    let a2 = a * a;
    let d = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-5);
}

// Sample the real rendered SkyGpu + CloudGpu 3x2 cubemap atlas from Raywatcher.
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

fn sky_fallback(dir: vec3<f32>, sun_dir: vec3<f32>, sun_col: vec3<f32>, amb: vec3<f32>, fog: vec3<f32>) -> vec3<f32> {
    let up_t = pow(clamp(dir.y, 0.0, 1.0), 0.48);
    let zenith = max(amb * 1.05, vec3<f32>(fog.r * 0.52, fog.g * 0.76, fog.b * 1.22));
    var col = mix(fog, zenith, up_t);
    let sd = max(dot(normalize(dir), sun_dir), 0.0);
    col += sun_col * pow(sd, 160.0) * 1.15;
    return col;
}

// Fast 14-step world-space Screen-Space Reflection march over raster_bg + scene_depth.
fn trace_ssr(
    origin: vec3<f32>,
    refl_dir: vec3<f32>,
    full_dim: vec2<i32>,
    eye: vec3<f32>,
) -> vec4<f32> {
    let max_dist = 240.0;
    var t = 1.6;
    var step_len = 2.0;
    for (var i = 0; i < 14; i = i + 1) {
        let p = origin + refl_dir * t;
        let clip = u.view_projection * vec4<f32>(p, 1.0);
        if (clip.w <= 0.05) { break; }
        let ndc = clip.xy / clip.w;
        let suv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (any(suv < vec2<f32>(0.005)) || any(suv > vec2<f32>(0.995))) { break; }

        let px = clamp(vec2<i32>(suv * vec2<f32>(full_dim)), vec2<i32>(0), full_dim - vec2<i32>(1));
        let d = textureLoad(scene_depth, px, 0);
        if (d > 0.00001) {
            let sh = u.inv_view_projection * vec4<f32>(ndc, d, 1.0);
            let scene_p = sh.xyz / max(sh.w, 1e-6);
            let ray_d = length(p - eye);
            let geo_d = length(scene_p - eye);
            let diff = ray_d - geo_d;
            if (diff > 0.0 && diff < step_len * 2.2 + 1.8 && scene_p.y >= origin.y - 0.5) {
                let edge_x = min(suv.x, 1.0 - suv.x);
                let edge_y = min(suv.y, 1.0 - suv.y);
                let screen_fade = smoothstep(0.01, 0.14, min(edge_x, edge_y));
                let dist_fade = 1.0 - smoothstep(max_dist * 0.55, max_dist, t);
                let col = textureSampleLevel(raster_bg, linear_samp, suv, 0.0).rgb;
                return vec4<f32>(col, screen_fade * dist_fade);
            }
        }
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

    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(f32(tw), f32(th));
    let full_dim = vec2<i32>(textureDimensions(scene_depth));
    let full_px = clamp(vec2<i32>(uv * vec2<f32>(full_dim)), vec2<i32>(0), full_dim - vec2<i32>(1));
    let depth = textureLoad(scene_depth, full_px, 0);

    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let eye = u.eye.xyz;
    let far_h = u.inv_view_projection * vec4<f32>(ndc, 0.0001, 1.0);
    let ray_dir = normalize(far_h.xyz / max(far_h.w, 1e-6) - eye);

    var scene_dist = 12000.0;
    var scene_world = eye + ray_dir * scene_dist;
    if (depth > 0.00001) {
        let sh = u.inv_view_projection * vec4<f32>(ndc, depth, 1.0);
        scene_world = sh.xyz / max(sh.w, 1e-6);
        scene_dist = length(scene_world - eye);
    }

    let water_count = min(u.flags.x, 16u);
    let reflections_enabled = u.flags.w != 0u;
    let time = u.params.y;
    let clarity = max(u.optics.y, 0.1);
    let sigma = vec3<f32>(0.44, 0.135, 0.058) / clarity;
    let daylight = max(u.sun_dir.w, 0.18);
    let sun_dir = normalize(u.sun_dir.xyz);
    let sun_col = min(u.sun_color.rgb * u.sun_color.w, vec3<f32>(1.8)) * daylight;
    let deep_scatter = vec3<f32>(0.015, 0.095, 0.165) * daylight;
    let shallow_tint = vec3<f32>(0.035, 0.23, 0.255) * daylight;

    // Submerged camera volumetric underwater mode.
    for (var wi = 0u; wi < water_count; wi = wi + 1u) {
        let b = u.water_planes[wi];
        let h = u.water_heights[wi / 4u][wi % 4u];
        if (eye.y < h && eye.x >= b.x && eye.x <= b.y && eye.z >= b.z && eye.z <= b.w) {
            let under_dist = min(scene_dist, 150.0);
            let trans = exp(-sigma * under_dist * 0.42);
            let bg = select(deep_scatter, textureSampleLevel(raster_bg, linear_samp, uv, 0.0).rgb, u.flags.z != 0u);
            var under_col = bg * trans + deep_scatter * (1.0 - trans) * 1.4;
            if (depth > 0.00001 && u.optics.z > 0.01) {
                let c = caustic_pattern(scene_world.xz, time) * exp(-max(h - scene_world.y, 0.0) * 0.055 / clarity);
                under_col += sun_col * c * u.optics.z * 0.28 * trans;
            }
            textureStore(out_water, vec2<i32>(gid.xy), vec4<f32>(under_col, 1.0));
            return;
        }
    }

    // Union active water planes cleanly.
    var best_t = 1e20;
    var best_y = 0.0;
    var hit = false;
    for (var wi = 0u; wi < water_count; wi = wi + 1u) {
        if (abs(ray_dir.y) < 1e-4) { continue; }
        let b = u.water_planes[wi];
        let h = u.water_heights[wi / 4u][wi % 4u];
        let t = (h - eye.y) / ray_dir.y;
        if (t <= 0.05 || t >= best_t || t > scene_dist) { continue; }
        let p = eye + ray_dir * t;
        if (p.x >= b.x - 1.5 && p.x <= b.y + 1.5 && p.z >= b.z - 1.5 && p.z <= b.w + 1.5) {
            best_t = t;
            best_y = h;
            hit = true;
        }
    }

    if (!hit) {
        textureStore(out_water, vec2<i32>(gid.xy), vec4<f32>(0.0));
        return;
    }

    // True vertical water depth prevents stretched/vanishing shoreline foam at grazing angles.
    let water_depth = select(80.0, max(best_y - scene_world.y, 0.0), depth > 0.00001);
    let edge_alpha = smoothstep(0.0, 0.28, water_depth);
    if (edge_alpha <= 0.002) {
        textureStore(out_water, vec2<i32>(gid.xy), vec4<f32>(0.0));
        return;
    }

    let wave_h = max(u.optics.x, 0.0);
    let depth_atten = smoothstep(0.0, 3.8, water_depth);
    let w_amp = wave_h * mix(0.20, 1.0, depth_atten);

    // Subtle 2-iteration ray-wave parallax refinement for real 3D rolling wave crests.
    var hit_pos = eye + ray_dir * best_t;
    if (abs(ray_dir.y) > 0.04 && best_t < 240.0 && w_amp > 0.01 && water_depth > 0.35) {
        for (var it = 0; it < 2; it = it + 1) {
            let wh = swell_height(hit_pos.xz, w_amp, time);
            let t_ref = (best_y + wh - eye.y) / ray_dir.y;
            if (t_ref > 0.05 && t_ref <= scene_dist) {
                best_t = t_ref;
                hit_pos = eye + ray_dir * best_t;
            }
        }
    }

    // Evaluate non-repeating golden-angle wave spectrum in continuous world space.
    var slope = vec2<f32>(0.0);
    let disp_y = eval_waves(hit_pos.xz, w_amp, time, best_t, &slope);

    // Smooth 3x3 Sobel normal + 5-tap tent-filtered foam from interactive ripple simulation.
    let sim_uv = (hit_pos.xz - u.params.zw) / SIM_WORLD + vec2<f32>(0.5);
    var wake_foam = 0.0;
    if (all(sim_uv > vec2<f32>(0.03)) && all(sim_uv < vec2<f32>(0.97))) {
        let tx = 1.0 / 256.0;
        let sim_c = textureSampleLevel(sim_tex, linear_samp, sim_uv, 0.0);
        let h_tl = textureSampleLevel(sim_tex, linear_samp, sim_uv + vec2<f32>(-tx, -tx), 0.0).r;
        let h_tc = textureSampleLevel(sim_tex, linear_samp, sim_uv + vec2<f32>(0.0, -tx), 0.0).r;
        let h_tr = textureSampleLevel(sim_tex, linear_samp, sim_uv + vec2<f32>( tx, -tx), 0.0).r;
        let h_ml = textureSampleLevel(sim_tex, linear_samp, sim_uv + vec2<f32>(-tx,  0.0), 0.0).r;
        let h_mr = textureSampleLevel(sim_tex, linear_samp, sim_uv + vec2<f32>( tx,  0.0), 0.0).r;
        let h_bl = textureSampleLevel(sim_tex, linear_samp, sim_uv + vec2<f32>(-tx,  tx), 0.0).r;
        let h_bc = textureSampleLevel(sim_tex, linear_samp, sim_uv + vec2<f32>(0.0,  tx), 0.0).r;
        let h_br = textureSampleLevel(sim_tex, linear_samp, sim_uv + vec2<f32>( tx,  tx), 0.0).r;

        let gx = (h_tr + 2.0 * h_mr + h_br) - (h_tl + 2.0 * h_ml + h_bl);
        let gz = (h_bl + 2.0 * h_bc + h_br) - (h_tl + 2.0 * h_tc + h_tr);
        let sim_edge = min(min(sim_uv.x, 1.0 - sim_uv.x), min(sim_uv.y, 1.0 - sim_uv.y));
        let sim_fade = smoothstep(0.03, 0.14, sim_edge);
        slope += vec2<f32>(gx, gz) * 0.18 * sim_fade;

        // 5-tap smooth foam filter eliminates blocky 0.375m texel squares.
        let f_l = textureSampleLevel(sim_tex, linear_samp, sim_uv + vec2<f32>(-tx, 0.0), 0.0).b;
        let f_r = textureSampleLevel(sim_tex, linear_samp, sim_uv + vec2<f32>( tx, 0.0), 0.0).b;
        let f_d = textureSampleLevel(sim_tex, linear_samp, sim_uv + vec2<f32>(0.0, -tx), 0.0).b;
        let f_u = textureSampleLevel(sim_tex, linear_samp, sim_uv + vec2<f32>(0.0,  tx), 0.0).b;
        wake_foam = (sim_c.b * 0.40 + (f_l + f_r + f_d + f_u) * 0.15) * sim_fade;
    }

    let normal = normalize(vec3<f32>(-slope.x, 1.0, -slope.y));
    let v = -ray_dir;
    let ndotv = max(dot(normal, v), 0.001);
    let fresnel = fresnel_water(ndotv);

    // Depth-guarded screen-space refraction (never bleeds dry grass/rocks above waterline).
    let refract_scale = clamp(water_depth * 0.0055, 0.0, 0.016);
    var refract_uv = clamp(uv + normal.xz * refract_scale, vec2<f32>(0.001), vec2<f32>(0.999));
    let ref_px = clamp(vec2<i32>(refract_uv * vec2<f32>(full_dim)), vec2<i32>(0), full_dim - vec2<i32>(1));
    let ref_d = textureLoad(scene_depth, ref_px, 0);
    if (ref_d > 0.00001) {
        let ref_ndc = vec2<f32>(refract_uv.x * 2.0 - 1.0, 1.0 - refract_uv.y * 2.0);
        let ref_h = u.inv_view_projection * vec4<f32>(ref_ndc, ref_d, 1.0);
        let ref_w = ref_h.xyz / max(ref_h.w, 1e-6);
        if (ref_w.y > best_y + 0.05) {
            refract_uv = uv;
        }
    }
    let bed_col = select(shallow_tint, textureSampleLevel(raster_bg, linear_samp, refract_uv, 0.0).rgb, u.flags.z != 0u);

    // Beer-Lambert depth absorption using vertical optical column depth.
    let optical_len = water_depth / max(ndotv, 0.35);
    let trans = exp(-sigma * min(optical_len, 45.0));
    let scatter_col = mix(shallow_tint, deep_scatter, smoothstep(0.6, 12.0, water_depth));
    var water_col = bed_col * trans + scatter_col * (1.0 - trans);

    // Dual-layer projected solar caustics on submerged riverbed.
    if (depth > 0.00001 && u.optics.z > 0.01 && water_depth < 32.0) {
        let c1 = caustic_pattern(scene_world.xz, time);
        let c_val = select(
            c1,
            max(c1, caustic_pattern(scene_world.xz * 1.41 + vec2<f32>(3.1, 1.7), time * 0.82)),
            u.flags.y >= 1u,
        );
        let c_fade = exp(-water_depth * 0.14 / clarity) * smoothstep(0.0, 0.45, water_depth);
        water_col += sun_col * c_val * c_fade * u.optics.z * 0.36 * trans;
    }

    // Subsurface scattering emerald glow through rolling wave crests.
    let crest = clamp(disp_y * 1.35 + 0.18, 0.0, 1.0);
    let sss_dir = normalize(-sun_dir + normal * 0.40);
    let sss = pow(max(dot(v, sss_dir), 0.0), 3.6) * crest * (1.0 - exp(-water_depth * 0.40)) * u.params.x;
    water_col += vec3<f32>(0.05, 0.46, 0.44) * sun_col * sss * 0.50;

    // Dual-lobe GGX sun glitter track across wave faces.
    let spec_sharp = ggx_spec(normal, v, sun_dir, 0.032) * 0.28;
    let spec_broad = ggx_spec(normal, v, sun_dir, 0.17) * 0.08;
    var final_col = water_col + sun_col * (spec_sharp + spec_broad);

    // Respect Raywatcher's Reflections toggle: real SSR + SkyGpu/CloudGpu cubemap atlas!
    if (reflections_enabled) {
        let refl_dir = reflect(ray_dir, normal);
        let env_raw = sample_sky_env(refl_dir);
        let env_valid = env_raw.r + env_raw.g + env_raw.b > 0.001;
        var refl_col = select(
            sky_fallback(refl_dir, sun_dir, sun_col, u.ambient_color.rgb, u.fog_color.rgb),
            env_raw,
            env_valid,
        );
        if (u.flags.z != 0u) {
            let ssr = trace_ssr(hit_pos + vec3<f32>(0.0, 0.08, 0.0), refl_dir, full_dim, eye);
            refl_col = mix(refl_col, ssr.rgb, ssr.a);
        }
        final_col = mix(final_col, refl_col, clamp(fresnel * 1.08, 0.0, 0.96));
    }

    // Dual-scale rotated Perlin FBM foam lace (zero pixelation, smooth vertical-depth shoreline wash).
    let foam_fade = 1.0 - smoothstep(140.0, 480.0, best_t);
    let bubble_mid = fbm2(hit_pos.xz * 1.35 + vec2<f32>(time * 0.18, -time * 0.12));
    let bubble_fine = grad_noise(hit_pos.xz * 4.4 - vec2<f32>(time * 0.24, time * 0.19));
    let lace = mix(bubble_mid, bubble_mid * 0.62 + bubble_fine * 0.38, foam_fade);

    // Gentle animated shore wash tied strictly to vertical water depth.
    let wash = 0.08 * sin(time * 1.65 + bubble_mid * 4.5);
    let shore_band = (1.0 - smoothstep(0.0, 0.92, water_depth + wash))
        * smoothstep(0.02, 0.16, water_depth);
    let shore_foam = shore_band * smoothstep(0.36, 0.68, lace);

    // Subtle steep-crest whitecaps + lacy interactive wake foam.
    let crest_cap = smoothstep(0.46, 0.88, disp_y / max(w_amp, 0.28)) * smoothstep(0.44, 0.76, lace) * 0.34 * depth_atten;
    let wake_lacy = smoothstep(0.05, 0.65, wake_foam) * smoothstep(0.32, 0.68, lace);
    let total_foam = clamp((shore_foam * 0.62 + crest_cap + wake_lacy * 0.58) * u.optics.w, 0.0, 0.84);
    let foam_albedo = clamp(u.ambient_color.rgb * 0.46 + sun_col * 0.38, vec3<f32>(0.18), vec3<f32>(0.88));
    final_col = mix(final_col, foam_albedo, total_foam);

    // Aerial perspective fog matching world atmosphere.
    let fog_f = smoothstep(420.0, 3000.0, best_t);
    final_col = mix(final_col, u.fog_color.rgb, fog_f * 0.78);

    textureStore(out_water, vec2<i32>(gid.xy), vec4<f32>(final_col * edge_alpha, edge_alpha));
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
        assert_eq!(resolution_extent((1920, 1080), WaterQuality::Low), (960, 540));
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
