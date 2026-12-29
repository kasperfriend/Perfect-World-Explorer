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
                                1.25 + speed * 0.04,
                                (0.28 + speed * 0.045) * interaction,
                            ];
                            impulse_count += 1;
                            impulses[impulse_count] = [
                                stern.x,
                                stern.z,
                                1.05,
                                -(0.18 + speed * 0.03) * interaction,
                            ];
                            impulse_count += 1;
                        } else if frame.frame % 14 == 0 {
                            // Subtle concentric idle breathing ripple.
                            impulses[impulse_count] = [wp.x, wp.z, 1.0, 0.14 * interaction];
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
                    frame.frame,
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
            vel += clamp(imp.w, -1.2, 1.2) * ring * 0.42;
            // Foam forms only around the thin crest edge, never a solid filled disk.
            let edge_ring = smoothstep(0.35, 0.78, t) * (1.0 - smoothstep(0.78, 1.0, t));
            foam = clamp(foam + abs(imp.w) * edge_ring * 0.55, 0.0, 1.0);
        }
    }

    // Subtle ambient droplet ripples so still lakes feel alive.
    if (u.counts.w != 0u) {
        let f = f32(u.counts.y);
        let rnd = hash21(vec2<f32>(px) * 0.17 + vec2<f32>(f * 0.43, f * 0.79));
        if (rnd > 0.99978) {
            vel -= 0.16;
        }
    }

    // Natural curvature foam from steep wave intersections.
    let lap = abs(avg - height);
    foam = clamp(foam + max(lap - 0.06, 0.0) * 1.4, 0.0, 1.0);

    // Smooth border fade prevents seam reflections along the moving sim window.
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    let border = smoothstep(0.0, 0.09, edge);
    textureStore(next_sim, px, vec4<f32>(height * border, vel * border, foam * border, 0.0));
}
"#;

    pub(crate) const SHADE_SHADER: &str = r#"
struct WaterUniforms {
    inv_view_projection: mat4x4<f32>,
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

const PI: f32 = 3.14159265;
const SIM_WORLD: f32 = 96.0;

fn gerstner_wave(
    xz: vec2<f32>,
    dir: vec2<f32>,
    freq: f32,
    speed: f32,
    amp: f32,
    time: f32,
    slope: ptr<function, vec2<f32>>,
) -> f32 {
    let phase = dot(xz, dir) * freq + time * speed;
    let s = sin(phase);
    let c = cos(phase);
    (*slope) += dir * (amp * freq * c);
    return amp * s;
}

fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(127.1, 311.7));
    q += dot(q, q + 19.19);
    return fract(q.x * q.y);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let w = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}

fn fbm2(p: vec2<f32>) -> f32 {
    return value_noise(p) * 0.55
        + value_noise(p * 2.13 + vec2<f32>(3.7, 1.9)) * 0.30
        + value_noise(p * 4.31 - vec2<f32>(2.1, 5.3)) * 0.15;
}

// Fine animated capillary ripple normal in continuous world space (never tiles per plane).
fn capillary_slope(xz: vec2<f32>, time: f32) -> vec2<f32> {
    let p1 = xz * 0.75 + vec2<f32>(time * 0.42, time * 0.19);
    let p2 = xz * 1.45 + vec2<f32>(-time * 0.31, time * 0.53);
    let e = 0.08;
    let dx1 = value_noise(p1 + vec2<f32>(e, 0.0)) - value_noise(p1 - vec2<f32>(e, 0.0));
    let dz1 = value_noise(p1 + vec2<f32>(0.0, e)) - value_noise(p1 - vec2<f32>(0.0, e));
    let dx2 = value_noise(p2 + vec2<f32>(e, 0.0)) - value_noise(p2 - vec2<f32>(e, 0.0));
    let dz2 = value_noise(p2 + vec2<f32>(0.0, e)) - value_noise(p2 - vec2<f32>(0.0, e));
    return (vec2<f32>(dx1, dz1) * 0.85 + vec2<f32>(dx2, dz2) * 0.45) * 1.35;
}

fn caustic_pattern(xz: vec2<f32>, time: f32) -> f32 {
    let p1 = xz * 0.28 + vec2<f32>(time * 0.24, -time * 0.15);
    let p2 = xz * 0.41 + vec2<f32>(-time * 0.19, time * 0.27);
    let n1 = abs(sin(p1.x + value_noise(p1) * 3.2) * cos(p1.y - value_noise(p1.yx) * 2.5));
    let n2 = abs(sin(p2.x - value_noise(p2) * 2.9) * cos(p2.y + value_noise(p2.yx) * 2.7));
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

fn sky_reflection(dir: vec3<f32>, sun_dir: vec3<f32>, sun_col: vec3<f32>, amb: vec3<f32>, fog: vec3<f32>) -> vec3<f32> {
    let up_t = pow(clamp(dir.y, 0.0, 1.0), 0.52);
    let zenith = max(amb * 1.1, vec3<f32>(fog.r * 0.58, fog.g * 0.80, fog.b * 1.18));
    var col = mix(fog, zenith, up_t);
    let sd = max(dot(normalize(dir), sun_dir), 0.0);
    col += sun_col * pow(sd, 128.0) * 1.1;
    return col;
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
    let time = u.params.y;
    let clarity = max(u.optics.y, 0.1);
    let sigma = vec3<f32>(0.42, 0.13, 0.06) / clarity;
    let daylight = max(u.sun_dir.w, 0.18);
    // Clamp raw HDR sun radiance so foam and specular sparkle naturally without blinding white blobs.
    let sun_dir = normalize(u.sun_dir.xyz);
    let sun_col = min(u.sun_color.rgb * u.sun_color.w, vec3<f32>(1.8)) * daylight;
    let deep_scatter = vec3<f32>(0.018, 0.105, 0.165) * daylight;
    let shallow_tint = vec3<f32>(0.04, 0.24, 0.26) * daylight;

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
                under_col += sun_col * c * u.optics.z * 0.30 * trans;
            }
            textureStore(out_water, vec2<i32>(gid.xy), vec4<f32>(under_col, 1.0));
            return;
        }
    }

    // Intersect closest active water plane; expand bounds slightly so adjacent tiles union seamlessly.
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

    let hit_pos = eye + ray_dir * best_t;
    let water_depth = max(scene_dist - best_t, 0.0);
    // Soft shoreline fade on true riverbed depth — never inflated by wake foam.
    let edge_alpha = smoothstep(0.0, 0.45, water_depth);
    if (edge_alpha <= 0.002) {
        textureStore(out_water, vec2<i32>(gid.xy), vec4<f32>(0.0));
        return;
    }

    // 6-wave continuous world-space Gerstner spectrum (zero seams across water blocks).
    let wave_h = max(u.optics.x, 0.0);
    let depth_atten = smoothstep(0.0, 3.2, water_depth);
    let w_amp = wave_h * mix(0.32, 1.0, depth_atten);
    var slope = vec2<f32>(0.0);
    var disp_y = 0.0;
    disp_y += gerstner_wave(hit_pos.xz, normalize(vec2<f32>(0.86, 0.51)), 0.13, 1.25, 0.24 * w_amp, time, &slope);
    disp_y += gerstner_wave(hit_pos.xz, normalize(vec2<f32>(-0.39, 0.92)), 0.23, 1.72, 0.14 * w_amp, time, &slope);
    disp_y += gerstner_wave(hit_pos.xz, normalize(vec2<f32>(0.24, -0.97)), 0.43, 2.18, 0.075 * w_amp, time, &slope);
    disp_y += gerstner_wave(hit_pos.xz, normalize(vec2<f32>(-0.84, -0.54)), 0.78, 2.75, 0.042 * w_amp, time, &slope);
    disp_y += gerstner_wave(hit_pos.xz, normalize(vec2<f32>(0.61, -0.79)), 1.31, 3.40, 0.022 * w_amp, time, &slope);
    disp_y += gerstner_wave(hit_pos.xz, normalize(vec2<f32>(-0.67, 0.74)), 2.05, 4.10, 0.012 * w_amp, time, &slope);

    // Distance-faded capillary micro-ripples keep close and mid water visibly shimmering.
    let cap_fade = 1.0 - smoothstep(80.0, 620.0, best_t);
    slope += capillary_slope(hit_pos.xz, time) * cap_fade * (0.4 + 0.6 * min(wave_h, 1.5));

    // Blend interactive 256x256 wave simulation ripples + foam with smooth border fade.
    let sim_uv = (hit_pos.xz - u.params.zw) / SIM_WORLD + vec2<f32>(0.5);
    var wake_foam = 0.0;
    if (all(sim_uv > vec2<f32>(0.02)) && all(sim_uv < vec2<f32>(0.98))) {
        let texel = 1.0 / 256.0;
        let sim_c = textureSampleLevel(sim_tex, linear_samp, sim_uv, 0.0);
        let h_l = textureSampleLevel(sim_tex, linear_samp, sim_uv - vec2<f32>(texel, 0.0), 0.0).r;
        let h_r = textureSampleLevel(sim_tex, linear_samp, sim_uv + vec2<f32>(texel, 0.0), 0.0).r;
        let h_d = textureSampleLevel(sim_tex, linear_samp, sim_uv - vec2<f32>(0.0, texel), 0.0).r;
        let h_u = textureSampleLevel(sim_tex, linear_samp, sim_uv + vec2<f32>(0.0, texel), 0.0).r;
        let sim_edge = min(min(sim_uv.x, 1.0 - sim_uv.x), min(sim_uv.y, 1.0 - sim_uv.y));
        let sim_fade = smoothstep(0.02, 0.12, sim_edge);
        slope += vec2<f32>(h_r - h_l, h_u - h_d) * 3.8 * sim_fade;
        wake_foam = sim_c.b * sim_fade;
    }

    let normal = normalize(vec3<f32>(-slope.x, 1.0, -slope.y));
    let v = -ray_dir;
    let ndotv = max(dot(normal, v), 0.001);
    let fresnel = fresnel_water(ndotv);

    // Screen-space refraction over the true submerged riverbed (never self-warping).
    let refract_scale = clamp(water_depth * 0.008, 0.0, 0.022);
    let refract_uv = clamp(uv + normal.xz * refract_scale, vec2<f32>(0.001), vec2<f32>(0.999));
    let bed_col = select(shallow_tint, textureSampleLevel(raster_bg, linear_samp, refract_uv, 0.0).rgb, u.flags.z != 0u);

    // Beer-Lambert absorption + emerald-shallow to sapphire-deep in-scattering.
    let trans = exp(-sigma * water_depth);
    let scatter_col = mix(shallow_tint, deep_scatter, smoothstep(0.5, 14.0, water_depth));
    var water_col = bed_col * trans + scatter_col * (1.0 - trans);

    // Dual-layer projected solar caustics on submerged geometry.
    if (depth > 0.00001 && u.optics.z > 0.01 && water_depth < 42.0) {
        let c1 = caustic_pattern(scene_world.xz, time);
        let c_val = select(
            c1,
            max(c1, caustic_pattern(scene_world.xz * 1.41 + vec2<f32>(3.1, 1.7), time * 0.82)),
            u.flags.y >= 1u,
        );
        let c_fade = exp(-water_depth * 0.11 / clarity) * smoothstep(0.0, 0.55, water_depth);
        water_col += sun_col * c_val * c_fade * u.optics.z * 0.42 * trans;
    }

    // Subsurface scattering emerald glow through thin wave crests.
    let crest = clamp(disp_y * 2.1 + 0.25, 0.0, 1.0);
    let sss_dir = normalize(-sun_dir + normal * 0.35);
    let sss = pow(max(dot(v, sss_dir), 0.0), 4.0) * crest * (1.0 - exp(-water_depth * 0.3)) * u.params.x;
    water_col += vec3<f32>(0.06, 0.48, 0.44) * sun_col * sss * 0.48;

    // Sky reflection + dual-lobe GGX sun glitter track.
    let refl_dir = reflect(ray_dir, normal);
    let refl_col = sky_reflection(refl_dir, sun_dir, sun_col, u.ambient_color.rgb, u.fog_color.rgb);
    let spec_sharp = ggx_spec(normal, v, sun_dir, 0.038) * 0.24;
    let spec_broad = ggx_spec(normal, v, sun_dir, 0.18) * 0.08;
    var final_col = mix(water_col, refl_col, fresnel) + sun_col * (spec_sharp + spec_broad);

    // Lacy shoreline foam + bubble-broken interactive wake foam (clamped albedo — never HDR white blob!).
    let bubble = fbm2(hit_pos.xz * 1.25 + vec2<f32>(time * 0.28, -time * 0.19));
    let shore_band = (1.0 - smoothstep(0.0, 1.65, water_depth))
        * smoothstep(0.04, 0.25, water_depth);
    let shore_foam = shore_band * smoothstep(0.36, 0.74, bubble + 0.12 * sin(time * 2.1 + hit_pos.x * 0.9));
    let wake_lacy = wake_foam * smoothstep(0.28, 0.72, bubble);
    let total_foam = clamp((shore_foam * 0.68 + wake_lacy * 0.78) * u.optics.w, 0.0, 0.88);
    let foam_albedo = clamp(u.ambient_color.rgb * 0.48 + sun_col * 0.36, vec3<f32>(0.18), vec3<f32>(0.92));
    final_col = mix(final_col, foam_albedo, total_foam);

    // Aerial perspective fog matching world atmosphere.
    let fog_f = smoothstep(420.0, 3000.0, best_t);
    final_col = mix(final_col, u.fog_color.rgb, fog_f * 0.78);

    let _unused_y = best_y;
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
