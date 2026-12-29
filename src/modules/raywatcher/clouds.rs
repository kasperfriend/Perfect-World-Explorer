//! RDR2-style procedural volumetric clouds for Raywatcher.
//!
//! Designed to look rich and cinematic while staying cheap on GPU:
//! - Compact tileable 3D noise textures (`64^3` Perlin-Worley shape + `32^3`
//!   Worley detail erosion + `128^2` domain-warped weather map) baked once on
//!   GPU initialization (~1.2 MB total VRAM).
//! - Dual-lobe Henyey-Greenstein phase function (strong silver-lining forward
//!   lobe + soft back-scattering lobe) paired with Beer-Powder transmittance
//!   and a 3-octave multi-scattering approximation for luminous sunlit cores.
//! - Half- or quarter-resolution primary ray march with interleaved gradient
//!   noise jitter, exponential sky-direction temporal reprojection, and
//!   depth-aware premultiplied alpha compositing so terrain and models cleanly
//!   occlude distant cloudbanks.

/// Render resolution and ray-march budget tier for volumetric clouds.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum CloudQuality {
    /// Quarter resolution, 24 primary steps, 4 sun-march taps.
    Low,
    /// Half resolution, 36 primary steps, 5 sun-march taps.
    #[default]
    Medium,
    /// Half resolution, 56 primary steps, 6 sun-march taps.
    High,
}

impl CloudQuality {
    pub const ALL: [CloudQuality; 3] = [Self::Low, Self::Medium, Self::High];

    pub fn label(self) -> &'static str {
        match self {
            Self::Low => "Low (1/4 res, 24 steps)",
            Self::Medium => "Medium (1/2 res, 36 steps)",
            Self::High => "High (1/2 res, 56 steps)",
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
            Self::Low => 4,
            Self::Medium | Self::High => 2,
        }
    }

    pub fn primary_steps(self) -> u32 {
        match self {
            Self::Low => 24,
            Self::Medium => 36,
            Self::High => 56,
        }
    }

    pub fn light_steps(self) -> u32 {
        match self {
            Self::Low => 4,
            Self::Medium => 5,
            Self::High => 6,
        }
    }
}

/// Valid user-configurable parameter ranges for volumetric clouds.
pub const COVERAGE_RANGE: (f32, f32) = (0.0, 1.0);
pub const DENSITY_RANGE: (f32, f32) = (0.0, 2.0);
pub const ALTITUDE_RANGE: (f32, f32) = (200.0, 2500.0);
pub const THICKNESS_RANGE: (f32, f32) = (100.0, 1200.0);
pub const WIND_SPEED_RANGE: (f32, f32) = (0.0, 5.0);
pub const SILVER_LINING_RANGE: (f32, f32) = (0.0, 2.0);

/// Compute the offscreen cloud render target size for `full` render extent.
pub fn resolution_extent(full: (u32, u32), quality: CloudQuality) -> (u32, u32) {
    let div = quality.resolution_divisor().max(1);
    (full.0.max(1).div_ceil(div), full.1.max(1).div_ceil(div))
}

/// Dual-lobe Henyey-Greenstein phase function matching RDR2-style silver lining.
pub fn dual_lobe_hg(cos_theta: f32, g_forward: f32, g_back: f32, blend: f32) -> f32 {
    let hg = |c: f32, g: f32| {
        let g2 = g * g;
        let denom = (1.0 + g2 - 2.0 * g * c).max(1e-4);
        (1.0 - g2) / (4.0 * std::f32::consts::PI * denom * denom.sqrt())
    };
    let b = blend.clamp(0.0, 1.0);
    hg(cos_theta, g_forward) * b + hg(cos_theta, g_back) * (1.0 - b)
}

/// Beer-Powder energy function combining exponential extinction with backlit
/// rim brightening ("powder sugar" effect on sunlit cumulus edges).
pub fn beer_powder(optical_depth: f32, cos_theta: f32) -> f32 {
    let od = optical_depth.max(0.0);
    let beer = (-od).exp();
    let powder = 1.0 - (-2.0 * od).exp();
    let forward_mix = (0.5 - 0.5 * cos_theta).clamp(0.0, 1.0);
    beer * (1.0 + powder * forward_mix * 0.85)
}

/// Three-octave multi-scattering approximation (Wrenninge / Nubis).
pub fn multi_scatter_energy(optical_depth: f32, cos_theta: f32, silver_lining: f32) -> f32 {
    let mut sum = 0.0;
    let mut attenuation = 1.0;
    let mut contribution = 1.0;
    let mut eccentricity = 1.0;
    let g_fwd = 0.78 * silver_lining.clamp(0.0, 2.0).min(1.15);
    for _ in 0..3 {
        let phase = dual_lobe_hg(cos_theta, g_fwd * eccentricity, -0.28 * eccentricity, 0.72);
        let energy = beer_powder(optical_depth * attenuation, cos_theta);
        sum += energy * phase * contribution;
        attenuation *= 0.5;
        contribution *= 0.5;
        eccentricity *= 0.55;
    }
    sum
}

/// Vertical cloud density gradient by cloud type (`0` stratus, `0.5` cumulus, `1` cumulonimbus).
pub fn height_gradient(height_fraction: f32, cloud_type: f32) -> f32 {
    let h = height_fraction.clamp(0.0, 1.0);
    let t = cloud_type.clamp(0.0, 1.0);
    let smoothstep = |e0: f32, e1: f32, x: f32| {
        let v = ((x - e0) / (e1 - e0).max(1e-5)).clamp(0.0, 1.0);
        v * v * (3.0 - 2.0 * v)
    };
    let stratus = smoothstep(0.0, 0.12, h) * (1.0 - smoothstep(0.28, 0.45, h));
    let cumulus = smoothstep(0.0, 0.18, h) * (1.0 - smoothstep(0.55, 0.85, h));
    let cumulonimbus = smoothstep(0.0, 0.12, h) * (1.0 - smoothstep(0.82, 1.0, h));
    if t < 0.5 {
        let k = t * 2.0;
        stratus * (1.0 - k) + cumulus * k
    } else {
        let k = (t - 0.5) * 2.0;
        cumulus * (1.0 - k) + cumulonimbus * k
    }
}

/// Slab intersection distances `(t_enter, t_exit)` for a horizontal cloud layer
/// spanning `[bottom_y, top_y]` from `eye_y` along a normalized ray `dir_y`.
/// Returns `None` if the ray misses the slab or points away from it.
pub fn slab_intersection(
    eye_y: f32,
    dir_y: f32,
    bottom_y: f32,
    top_y: f32,
    max_dist: f32,
) -> Option<(f32, f32)> {
    let lo = bottom_y.min(top_y);
    let hi = bottom_y.max(top_y);
    if dir_y.abs() < 1e-4 {
        if eye_y >= lo && eye_y <= hi {
            return Some((0.0, max_dist));
        }
        return None;
    }
    let t0 = (lo - eye_y) / dir_y;
    let t1 = (hi - eye_y) / dir_y;
    let enter = t0.min(t1).max(0.0);
    let exit = t0.max(t1).min(max_dist);
    if exit <= enter {
        None
    } else {
        Some((enter, exit))
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod gpu {
    use super::*;
    use crate::modules::raywatcher::{frame::FrameParams, plan::Settings};
    use bytemuck::{Pod, Zeroable};

    const SHAPE_SIZE: u32 = 64;
    const DETAIL_SIZE: u32 = 32;
    const WEATHER_SIZE: u32 = 128;

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct CloudUniforms {
        inv_view_projection: [[f32; 4]; 4],
        prev_vp_times_curr_inv: [[f32; 4]; 4],
        eye: [f32; 4],
        sun_dir: [f32; 4],
        sun_color: [f32; 4],
        ambient_color: [f32; 4],
        fog_color: [f32; 4],
        /// `x` bottom_y, `y` top_y, `z` coverage, `w` density
        layer: [f32; 4],
        /// `x` time, `y` wind_speed, `z` silver_lining, `w` max_dist
        anim: [f32; 4],
        /// `x` full_w, `y` full_h, `z` cloud_w, `w` cloud_h
        extents: [u32; 4],
        /// `x` primary_steps, `y` light_steps, `z` frame, `w` history_valid
        config: [u32; 4],
    }

    struct CloudTargets {
        extent: (u32, u32),
        raw_tex: wgpu::Texture,
        raw_view: wgpu::TextureView,
        history_tex: [wgpu::Texture; 2],
        history_views: [wgpu::TextureView; 2],
    }

    impl CloudTargets {
        fn new(device: &wgpu::Device, extent: (u32, u32)) -> Self {
            let size = wgpu::Extent3d {
                width: extent.0.max(1),
                height: extent.1.max(1),
                depth_or_array_layers: 1,
            };
            let usage = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
            let make = |label: &str| {
                let tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage,
                    view_formats: &[],
                });
                let view = tex.create_view(&Default::default());
                (tex, view)
            };
            let (raw_tex, raw_view) = make("raywatcher volumetric clouds raw");
            let (h0_tex, h0_view) = make("raywatcher volumetric clouds history 0");
            let (h1_tex, h1_view) = make("raywatcher volumetric clouds history 1");
            Self {
                extent,
                raw_tex,
                raw_view,
                history_tex: [h0_tex, h1_tex],
                history_views: [h0_view, h1_view],
            }
        }
    }

    pub(crate) struct VolumetricCloudsGpu {
        shape_view: wgpu::TextureView,
        detail_view: wgpu::TextureView,
        weather_view: wgpu::TextureView,
        sampler: wgpu::Sampler,
        noise_baked: bool,
        shape_bake_pipeline: wgpu::ComputePipeline,
        detail_bake_pipeline: wgpu::ComputePipeline,
        weather_bake_pipeline: wgpu::ComputePipeline,
        shape_bake_layout: wgpu::BindGroupLayout,
        detail_bake_layout: wgpu::BindGroupLayout,
        weather_bake_layout: wgpu::BindGroupLayout,

        uniform_buf: wgpu::Buffer,
        march_layout: wgpu::BindGroupLayout,
        march_pipeline: wgpu::ComputePipeline,
        temporal_layout: wgpu::BindGroupLayout,
        temporal_pipeline: wgpu::ComputePipeline,
        composite_layout: wgpu::BindGroupLayout,
        composite_module: wgpu::ShaderModule,
        composite_pipelines: Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>,

        targets: CloudTargets,
        history_index: usize,
        history_valid: bool,
        previous_vp: glam::Mat4,
        time_seconds: f32,
        active: bool,
        quality: CloudQuality,
    }

    impl VolumetricCloudsGpu {
        pub(crate) fn new(
            device: &wgpu::Device,
            render_extent: (u32, u32),
            quality: CloudQuality,
        ) -> Self {
            let make_3d = |label: &str, size: u32| {
                let tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: size,
                        height: size,
                        depth_or_array_layers: size,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D3,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                });
                tex.create_view(&Default::default())
            };
            let shape_view = make_3d("raywatcher cloud shape 3d noise", SHAPE_SIZE);
            let detail_view = make_3d("raywatcher cloud detail 3d noise", DETAIL_SIZE);
            let weather_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("raywatcher cloud weather 2d map"),
                size: wgpu::Extent3d {
                    width: WEATHER_SIZE,
                    height: WEATHER_SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let weather_view = weather_tex.create_view(&Default::default());
            let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("raywatcher cloud linear repeat sampler"),
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::Repeat,
                address_mode_w: wgpu::AddressMode::Repeat,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Nearest,
                ..Default::default()
            });

            let pipeline_cache = super::super::shader_cache::pipeline_cache(device);

            let storage_3d_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    view_dimension: wgpu::TextureViewDimension::D3,
                },
                count: None,
            };
            let storage_2d_rgba8_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            };

            let noise_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("raywatcher cloud noise bake"),
                source: wgpu::ShaderSource::Wgsl(NOISE_BAKE_SHADER.into()),
            });
            let shape_bake_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("raywatcher cloud shape bake layout"),
                    entries: &[storage_3d_entry(0)],
                });
            let detail_bake_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("raywatcher cloud detail bake layout"),
                    entries: &[storage_3d_entry(0)],
                });
            let weather_bake_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("raywatcher cloud weather bake layout"),
                    entries: &[storage_2d_rgba8_entry(0)],
                });
            let make_compute = |label: &str,
                                layout: &wgpu::BindGroupLayout,
                                module: &wgpu::ShaderModule,
                                entry: &str| {
                let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(label),
                    bind_group_layouts: &[Some(layout)],
                    immediate_size: 0,
                });
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pl),
                    module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: pipeline_cache.as_ref(),
                })
            };
            let shape_bake_pipeline = make_compute(
                "raywatcher cloud shape bake",
                &shape_bake_layout,
                &noise_module,
                "bake_shape",
            );
            let detail_bake_pipeline = make_compute(
                "raywatcher cloud detail bake",
                &detail_bake_layout,
                &noise_module,
                "bake_detail",
            );
            let weather_bake_pipeline = make_compute(
                "raywatcher cloud weather bake",
                &weather_bake_layout,
                &noise_module,
                "bake_weather",
            );

            let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("raywatcher cloud uniforms"),
                size: std::mem::size_of::<CloudUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let march_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("raywatcher volumetric cloud march"),
                source: wgpu::ShaderSource::Wgsl(MARCH_SHADER.into()),
            });
            let march_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("raywatcher volumetric cloud march layout"),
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
                            view_dimension: wgpu::TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D3,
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
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 6,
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
            let march_pipeline = make_compute(
                "raywatcher volumetric cloud march",
                &march_layout,
                &march_module,
                "main",
            );

            let temporal_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("raywatcher volumetric cloud temporal"),
                source: wgpu::ShaderSource::Wgsl(TEMPORAL_SHADER.into()),
            });
            let temporal_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("raywatcher volumetric cloud temporal layout"),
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
                                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 3,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Depth,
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
            let temporal_pipeline = make_compute(
                "raywatcher volumetric cloud temporal",
                &temporal_layout,
                &temporal_module,
                "main",
            );

            let composite_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("raywatcher volumetric cloud composite"),
                source: wgpu::ShaderSource::Wgsl(COMPOSITE_SHADER.into()),
            });
            let composite_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("raywatcher volumetric cloud composite layout"),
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
                                sample_type: wgpu::TextureSampleType::Depth,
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
                    ],
                });

            super::super::shader_cache::save_pipeline_cache(pipeline_cache.as_ref());

            let target_extent = resolution_extent(render_extent, quality);
            Self {
                shape_view,
                detail_view,
                weather_view,
                sampler,
                noise_baked: false,
                shape_bake_pipeline,
                detail_bake_pipeline,
                weather_bake_pipeline,
                shape_bake_layout,
                detail_bake_layout,
                weather_bake_layout,
                uniform_buf,
                march_layout,
                march_pipeline,
                temporal_layout,
                temporal_pipeline,
                composite_layout,
                composite_module,
                composite_pipelines: Vec::new(),
                targets: CloudTargets::new(device, target_extent),
                history_index: 0,
                history_valid: false,
                previous_vp: glam::Mat4::IDENTITY,
                time_seconds: 0.0,
                active: false,
                quality,
            }
        }

        pub(crate) fn invalidate_history(&mut self) {
            self.history_valid = false;
            self.active = false;
        }

        fn ensure_noise_baked(&mut self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) {
            if self.noise_baked {
                return;
            }
            let shape_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raywatcher cloud shape bake bg"),
                layout: &self.shape_bake_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.shape_view),
                }],
            });
            let detail_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raywatcher cloud detail bake bg"),
                layout: &self.detail_bake_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.detail_view),
                }],
            });
            let weather_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raywatcher cloud weather bake bg"),
                layout: &self.weather_bake_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.weather_view),
                }],
            });

            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("raywatcher cloud noise bake pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.shape_bake_pipeline);
                pass.set_bind_group(0, &shape_bg, &[]);
                pass.dispatch_workgroups(SHAPE_SIZE / 4, SHAPE_SIZE / 4, SHAPE_SIZE / 4);

                pass.set_pipeline(&self.detail_bake_pipeline);
                pass.set_bind_group(0, &detail_bg, &[]);
                pass.dispatch_workgroups(DETAIL_SIZE / 4, DETAIL_SIZE / 4, DETAIL_SIZE / 4);

                pass.set_pipeline(&self.weather_bake_pipeline);
                pass.set_bind_group(0, &weather_bg, &[]);
                pass.dispatch_workgroups(WEATHER_SIZE / 8, WEATHER_SIZE / 8, 1);
            }
            self.noise_baked = true;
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
            unjittered_vp: glam::Mat4,
        ) {
            if !settings.volumetric_clouds_active() {
                self.invalidate_history();
                return;
            }
            self.ensure_noise_baked(device, encoder);

            let quality = settings.volumetric_clouds_quality;
            let target_extent = resolution_extent(render_extent, quality);
            if target_extent != self.targets.extent || quality != self.quality {
                self.targets = CloudTargets::new(device, target_extent);
                self.quality = quality;
                self.history_valid = false;
            }

            // Smoothly advance cloud drift (~60 Hz fallback cadence).
            self.time_seconds += 1.0 / 60.0;

            let bottom_y = settings.volumetric_clouds_altitude;
            let top_y = bottom_y + settings.volumetric_clouds_thickness.max(50.0);
            let max_dist = frame.far.max(6000.0).min(18000.0);
            let sun_dir = frame.sun.direction.normalize_or_zero();
            let valid_hist = self.history_valid && frame.history_valid != 0;

            let uniforms = CloudUniforms {
                inv_view_projection: frame.inv_view_projection.to_cols_array_2d(),
                prev_vp_times_curr_inv: (self.previous_vp * frame.inv_view_projection)
                    .to_cols_array_2d(),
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
                layer: [
                    bottom_y,
                    top_y,
                    settings.volumetric_clouds_coverage,
                    settings.volumetric_clouds_density,
                ],
                anim: [
                    self.time_seconds,
                    settings.volumetric_clouds_wind_speed,
                    settings.volumetric_clouds_silver_lining,
                    max_dist,
                ],
                extents: [
                    render_extent.0.max(1),
                    render_extent.1.max(1),
                    target_extent.0,
                    target_extent.1,
                ],
                config: [
                    quality.primary_steps(),
                    quality.light_steps(),
                    frame.frame,
                    u32::from(valid_hist),
                ],
            };
            queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

            let read_idx = self.history_index;
            let write_idx = 1 - read_idx;

            let march_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raywatcher cloud march bg"),
                layout: &self.march_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&self.shape_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&self.detail_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&self.weather_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(&self.targets.raw_view),
                    },
                ],
            });

            let temporal_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raywatcher cloud temporal bg"),
                layout: &self.temporal_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&self.targets.raw_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(
                            &self.targets.history_views[read_idx],
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(
                            &self.targets.history_views[write_idx],
                        ),
                    },
                ],
            });

            let wg_x = target_extent.0.div_ceil(8);
            let wg_y = target_extent.1.div_ceil(8);
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("raywatcher volumetric clouds pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.march_pipeline);
                pass.set_bind_group(0, &march_bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);

                pass.set_pipeline(&self.temporal_pipeline);
                pass.set_bind_group(0, &temporal_bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }

            self.history_index = write_idx;
            self.history_valid = true;
            self.previous_vp = unjittered_vp;
            self.active = true;
        }

        pub(crate) fn composite(
            &mut self,
            device: &wgpu::Device,
            encoder: &mut wgpu::CommandEncoder,
            destination: &wgpu::Texture,
            depth_view: &wgpu::TextureView,
        ) {
            if !self.active {
                return;
            }
            let format = destination.format();
            if !self.composite_pipelines.iter().any(|(f, _)| *f == format) {
                let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("raywatcher volumetric cloud composite layout"),
                    bind_group_layouts: &[Some(&self.composite_layout)],
                    immediate_size: 0,
                });
                let pipeline_cache = super::super::shader_cache::pipeline_cache(device);
                let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("raywatcher volumetric cloud composite"),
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
                            // Premultiplied alpha: clouds emit (inscatter * 1.0, alpha)
                            // so sky behind thick cumulus darkens while clear sky stays intact.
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
                label: Some("raywatcher volumetric cloud composite bg"),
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
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            let view = destination.create_view(&Default::default());
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("raywatcher volumetric cloud composite pass"),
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

    pub(crate) const NOISE_BAKE_SHADER: &str = r#"
@group(0) @binding(0) var out_3d: texture_storage_3d<rgba8unorm, write>;

fn hash3(p: vec3<f32>) -> vec3<f32> {
    var q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yxz + 33.33);
    return fract((q.xxy + q.yxx) * q.zyx);
}

fn tileable_worley(uvw: vec3<f32>, freq: f32) -> f32 {
    let p = uvw * freq;
    let id = floor(p);
    let f = fract(p);
    var min_d = 1.0;
    for (var z: i32 = -1; z <= 1; z = z + 1) {
        for (var y: i32 = -1; y <= 1; y = y + 1) {
            for (var x: i32 = -1; x <= 1; x = x + 1) {
                let off = vec3<f32>(f32(x), f32(y), f32(z));
                let cell = ((id + off) % vec3<f32>(freq) + vec3<f32>(freq)) % vec3<f32>(freq);
                let rnd = hash3(cell);
                let diff = off + rnd - f;
                min_d = min(min_d, dot(diff, diff));
            }
        }
    }
    return 1.0 - clamp(sqrt(min_d), 0.0, 1.0);
}

fn tileable_cell_hash(id: vec3<f32>, off: vec3<f32>, freq: f32) -> f32 {
    let cell = ((id + off) % vec3<f32>(freq) + vec3<f32>(freq)) % vec3<f32>(freq);
    return hash3(cell).x;
}

fn tileable_value(uvw: vec3<f32>, freq: f32) -> f32 {
    let p = uvw * freq;
    let id = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let x00 = mix(tileable_cell_hash(id, vec3<f32>(0.0, 0.0, 0.0), freq), tileable_cell_hash(id, vec3<f32>(1.0, 0.0, 0.0), freq), u.x);
    let x10 = mix(tileable_cell_hash(id, vec3<f32>(0.0, 1.0, 0.0), freq), tileable_cell_hash(id, vec3<f32>(1.0, 1.0, 0.0), freq), u.x);
    let x01 = mix(tileable_cell_hash(id, vec3<f32>(0.0, 0.0, 1.0), freq), tileable_cell_hash(id, vec3<f32>(1.0, 0.0, 1.0), freq), u.x);
    let x11 = mix(tileable_cell_hash(id, vec3<f32>(0.0, 1.0, 1.0), freq), tileable_cell_hash(id, vec3<f32>(1.0, 1.0, 1.0), freq), u.x);
    let y0 = mix(x00, x10, u.y);
    let y1 = mix(x01, x11, u.y);
    return mix(y0, y1, u.z);
}

fn perlin_fbm(uvw: vec3<f32>) -> f32 {
    var sum = 0.0;
    sum += 0.50 * tileable_value(uvw, 4.0);
    sum += 0.25 * tileable_value(uvw, 8.0);
    sum += 0.15 * tileable_value(uvw, 16.0);
    sum += 0.10 * tileable_value(uvw, 32.0);
    return sum;
}

@compute @workgroup_size(4, 4, 4)
fn bake_shape(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(out_3d);
    if (any(gid >= dims)) { return; }
    let uvw = (vec3<f32>(gid) + vec3<f32>(0.5)) / vec3<f32>(dims);
    let pf = perlin_fbm(uvw);
    let w1 = tileable_worley(uvw, 4.0);
    let w2 = tileable_worley(uvw, 8.0);
    let w3 = tileable_worley(uvw, 16.0);
    let worley_fbm = w1 * 0.625 + w2 * 0.25 + w3 * 0.125;
    let perlin_worley = clamp(pf * 0.72 + worley_fbm * 0.48 - 0.12, 0.0, 1.0);
    textureStore(out_3d, vec3<i32>(gid), vec4<f32>(perlin_worley, w1, w2, w3));
}

@compute @workgroup_size(4, 4, 4)
fn bake_detail(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(out_3d);
    if (any(gid >= dims)) { return; }
    let uvw = (vec3<f32>(gid) + vec3<f32>(0.5)) / vec3<f32>(dims);
    let w1 = tileable_worley(uvw, 4.0);
    let w2 = tileable_worley(uvw, 8.0);
    let w3 = tileable_worley(uvw, 16.0);
    textureStore(out_3d, vec3<i32>(gid), vec4<f32>(w1, w2, w3, 1.0));
}

@group(0) @binding(0) var out_2d: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8, 1)
fn bake_weather(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(out_2d);
    if (any(gid.xy >= dims)) { return; }
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(dims);
    let p = vec3<f32>(uv, 0.17);
    let warp_x = tileable_value(p + vec3<f32>(0.31, 0.12, 0.0), 4.0) - 0.5;
    let warp_y = tileable_value(p + vec3<f32>(0.73, 0.49, 0.0), 4.0) - 0.5;
    let wp = vec3<f32>(fract(uv + vec2<f32>(warp_x, warp_y) * 0.18), 0.17);
    let coverage = clamp(
        tileable_value(wp, 3.0) * 0.55
        + tileable_value(wp, 6.0) * 0.30
        + tileable_value(wp, 12.0) * 0.15,
        0.0, 1.0
    );
    let cloud_type = clamp(
        tileable_value(vec3<f32>(fract(uv + vec2<f32>(0.41, 0.27)), 0.61), 2.0) * 0.65
        + tileable_value(vec3<f32>(uv, 0.61), 5.0) * 0.35,
        0.0, 1.0
    );
    let anvil = clamp(tileable_worley(vec3<f32>(uv, 0.33), 4.0), 0.0, 1.0);
    textureStore(out_2d, vec2<i32>(gid.xy), vec4<f32>(coverage, cloud_type, anvil, 1.0));
}
"#;

    pub(crate) const MARCH_SHADER: &str = r#"
struct CloudUniforms {
    inv_view_projection: mat4x4<f32>,
    prev_vp_times_curr_inv: mat4x4<f32>,
    eye: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    ambient_color: vec4<f32>,
    fog_color: vec4<f32>,
    layer: vec4<f32>,
    anim: vec4<f32>,
    extents: vec4<u32>,
    config: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: CloudUniforms;
@group(0) @binding(1) var shape_tex: texture_3d<f32>;
@group(0) @binding(2) var detail_tex: texture_3d<f32>;
@group(0) @binding(3) var weather_tex: texture_2d<f32>;
@group(0) @binding(4) var linear_samp: sampler;
@group(0) @binding(5) var scene_depth: texture_depth_2d;
@group(0) @binding(6) var out_raw: texture_storage_2d<rgba16float, write>;

const PI: f32 = 3.14159265;

fn ign(pixel: vec2<f32>, frame: f32) -> f32 {
    let p = pixel + vec2<f32>(frame * 5.588238, frame * 5.588238);
    return fract(52.9829189 * fract(0.06711056 * p.x + 0.00583715 * p.y));
}

fn hg(cos_t: f32, g: f32) -> f32 {
    let g2 = g * g;
    let d = max(1.0 + g2 - 2.0 * g * cos_t, 1e-4);
    return (1.0 - g2) / (4.0 * PI * d * sqrt(d));
}

fn dual_lobe_hg(cos_t: f32, silver: f32) -> f32 {
    let g_fwd = clamp(0.76 * min(silver, 1.25), 0.1, 0.88);
    return hg(cos_t, g_fwd) * 0.72 + hg(cos_t, -0.28) * 0.28;
}

fn height_gradient(h: f32, ctype: f32) -> f32 {
    let stratus = smoothstep(0.0, 0.12, h) * (1.0 - smoothstep(0.28, 0.45, h));
    let cumulus = smoothstep(0.0, 0.18, h) * (1.0 - smoothstep(0.55, 0.85, h));
    let cb = smoothstep(0.0, 0.12, h) * (1.0 - smoothstep(0.82, 1.0, h));
    if (ctype < 0.5) {
        return mix(stratus, cumulus, ctype * 2.0);
    }
    return mix(cumulus, cb, (ctype - 0.5) * 2.0);
}

fn sample_cloud_density(pos: vec3<f32>, cheap: bool) -> f32 {
    let bottom_y = u.layer.x;
    let top_y = u.layer.y;
    let thickness = max(top_y - bottom_y, 1.0);
    let h = clamp((pos.y - bottom_y) / thickness, 0.0, 1.0);
    if (h <= 0.0 || h >= 1.0) { return 0.0; }

    let time = u.anim.x;
    let wind = u.anim.y;
    let drift = vec2<f32>(time * wind * 8.0, time * wind * 3.5);
    let weather_uv = (pos.xz + drift) * 0.00018;
    let weather = textureSampleLevel(weather_tex, linear_samp, weather_uv, 0.0);

    let global_cov = u.layer.z;
    let local_cov = clamp(mix(weather.r, 1.0, max(global_cov - 0.5, 0.0) * 1.4) * global_cov * 1.85, 0.0, 1.0);
    let h_grad = height_gradient(h, weather.g);
    if (h_grad <= 0.001 || local_cov <= 0.05) { return 0.0; }

    let shape_uv = (pos + vec3<f32>(drift.x, 0.0, drift.y)) * 0.00062;
    let s = textureSampleLevel(shape_tex, linear_samp, shape_uv, 0.0);
    let shape_fbm = s.g * 0.625 + s.b * 0.25 + s.a * 0.125;
    var base = mix(s.r, shape_fbm, 0.35) * h_grad;
    let threshold = 1.0 - local_cov;
    base = clamp((base - threshold * 0.72) / max(1.0 - threshold * 0.72, 0.05), 0.0, 1.0);
    if (base <= 0.002) { return 0.0; }

    if (!cheap) {
        let detail_uv = (pos + vec3<f32>(drift.x * 1.4, time * wind * 1.5, drift.y * 1.4)) * 0.0031;
        let d = textureSampleLevel(detail_tex, linear_samp, detail_uv, 0.0);
        let detail_fbm = d.r * 0.625 + d.g * 0.25 + d.b * 0.125;
        // Billowy cumulus erosion near tops, softer wisps near bases.
        let erode_mod = mix(detail_fbm, 1.0 - detail_fbm, clamp(h * 1.8, 0.0, 1.0));
        base = clamp((base - erode_mod * 0.34 * (1.0 - base)) / max(1.0 - erode_mod * 0.22, 0.1), 0.0, 1.0);
    }

    return base * u.layer.w * 0.018;
}

fn light_march(pos: vec3<f32>, sun_dir: vec3<f32>, light_steps: u32) -> f32 {
    let thickness = max(u.layer.y - u.layer.x, 1.0);
    var od = 0.0;
    var step_len = thickness * 0.06;
    for (var i = 0u; i < light_steps; i = i + 1u) {
        let sp = pos + sun_dir * (step_len * (f32(i) + 0.5) * 1.4);
        od += sample_cloud_density(sp, i >= 2u) * step_len;
        step_len *= 1.38;
    }
    return od;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cw = u.extents.z;
    let ch = u.extents.w;
    if (gid.x >= cw || gid.y >= ch) { return; }

    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(f32(cw), f32(ch));
    let full_dim = vec2<i32>(textureDimensions(scene_depth));
    let full_px = clamp(vec2<i32>(uv * vec2<f32>(full_dim)), vec2<i32>(0), full_dim - vec2<i32>(1));
    let depth = textureLoad(scene_depth, full_px, 0);

    // Reversed-Z: depth > 0.0 means solid geometry sits in front of the sky.
    if (depth > 0.00001) {
        textureStore(out_raw, vec2<i32>(gid.xy), vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }

    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let far_h = u.inv_view_projection * vec4<f32>(ndc, 0.0001, 1.0);
    let eye = u.eye.xyz;
    let ray_dir = normalize(far_h.xyz / max(far_h.w, 1e-6) - eye);

    // Skip downward rays that never reach the cloud slab.
    let bottom_y = u.layer.x;
    let top_y = u.layer.y;
    let max_dist = u.anim.w;
    if (eye.y < bottom_y && ray_dir.y <= 0.015) {
        textureStore(out_raw, vec2<i32>(gid.xy), vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }
    var enter = 0.0;
    var exit_t = max_dist;
    if (abs(ray_dir.y) > 0.0002) {
        let t0 = (bottom_y - eye.y) / ray_dir.y;
        let t1 = (top_y - eye.y) / ray_dir.y;
        enter = max(min(t0, t1), 0.0);
        exit_t = min(max(t0, t1), max_dist);
    }
    if (exit_t <= enter) {
        textureStore(out_raw, vec2<i32>(gid.xy), vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }

    let steps = max(u.config.x, 8u);
    let light_steps = max(u.config.y, 2u);
    let step_len = (exit_t - enter) / f32(steps);
    let jitter = ign(vec2<f32>(gid.xy), f32(u.config.z & 63u));

    let sun_dir = normalize(u.sun_dir.xyz);
    let daylight = u.sun_dir.w;
    let cos_t = dot(ray_dir, sun_dir);
    let silver = u.anim.z;
    let phase = dual_lobe_hg(cos_t, silver);

    // Warm golden sunlit tint + cool blue sky underside fill (RDR2 palette).
    let sun_elev = clamp(sun_dir.y, 0.0, 1.0);
    let sunset_tint = mix(vec3<f32>(1.0, 0.56, 0.32), vec3<f32>(1.0, 0.98, 0.94), smoothstep(0.05, 0.38, sun_elev));
    let sun_rad = u.sun_color.rgb * u.sun_color.w * sunset_tint * max(daylight, 0.14) * 2.4;
    let sky_fill = mix(u.ambient_color.rgb * 0.45, u.fog_color.rgb * 0.72, 0.45) * max(daylight, 0.18);

    var transmittance = 1.0;
    var light_accum = vec3<f32>(0.0);
    var weighted_dist = 0.0;
    var weight_sum = 0.0;

    for (var i = 0u; i < steps; i = i + 1u) {
        if (transmittance < 0.015) { break; }
        let t = enter + (f32(i) + jitter) * step_len;
        let pos = eye + ray_dir * t;
        let density = sample_cloud_density(pos, false);
        if (density <= 0.0001) { continue; }

        let h = clamp((pos.y - bottom_y) / max(top_y - bottom_y, 1.0), 0.0, 1.0);
        let od_sun = light_march(pos, sun_dir, light_steps);

        // Multi-scattering approximation (3 octaves) for glowing cumulus cores.
        var scatter_e = 0.0;
        var att = 1.0;
        var contrib = 1.0;
        var p_mix = 1.0;
        for (var o = 0; o < 3; o = o + 1) {
            let beer = exp(-od_sun * att);
            let powder = 1.0 - exp(-2.0 * od_sun * att);
            let bp = beer * (1.0 + powder * (0.5 - 0.5 * cos_t) * 0.75);
            scatter_e += bp * mix(0.28, phase, p_mix) * contrib;
            att *= 0.5;
            contrib *= 0.5;
            p_mix *= 0.45;
        }

        let ambient_grad = mix(0.45, 1.0, smoothstep(0.05, 0.85, h));
        let sample_lit = sun_rad * scatter_e + sky_fill * ambient_grad;

        let step_trans = exp(-density * step_len);
        let integ = (sample_lit - sample_lit * step_trans);
        light_accum += transmittance * integ;
        weighted_dist += transmittance * t;
        weight_sum += transmittance;
        transmittance *= step_trans;
    }

    var alpha = clamp(1.0 - transmittance, 0.0, 1.0);
    // Soft aerial perspective into the horizon fog so clouds merge naturally.
    let avg_dist = select(enter, weighted_dist / max(weight_sum, 1e-4), weight_sum > 1e-4);
    let horizon_fade = 1.0 - smoothstep(max_dist * 0.45, max_dist * 0.96, avg_dist);
    let rgb = mix(u.fog_color.rgb * alpha, light_accum, horizon_fade);
    alpha *= smoothstep(0.01, 0.14, ray_dir.y);

    // Output premultiplied colour + alpha.
    textureStore(out_raw, vec2<i32>(gid.xy), vec4<f32>(rgb * smoothstep(0.01, 0.14, ray_dir.y), alpha));
}
"#;

    pub(crate) const TEMPORAL_SHADER: &str = r#"
struct CloudUniforms {
    inv_view_projection: mat4x4<f32>,
    prev_vp_times_curr_inv: mat4x4<f32>,
    eye: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    ambient_color: vec4<f32>,
    fog_color: vec4<f32>,
    layer: vec4<f32>,
    anim: vec4<f32>,
    extents: vec4<u32>,
    config: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: CloudUniforms;
@group(0) @binding(1) var raw_clouds: texture_2d<f32>;
@group(0) @binding(2) var history_clouds: texture_2d<f32>;
@group(0) @binding(3) var scene_depth: texture_depth_2d;
@group(0) @binding(4) var linear_samp: sampler;
@group(0) @binding(5) var out_history: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cw = u.extents.z;
    let ch = u.extents.w;
    if (gid.x >= cw || gid.y >= ch) { return; }

    let curr = textureLoad(raw_clouds, vec2<i32>(gid.xy), 0);
    if (u.config.w == 0u) {
        textureStore(out_history, vec2<i32>(gid.xy), curr);
        return;
    }

    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(f32(cw), f32(ch));
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let prev_clip = u.prev_vp_times_curr_inv * vec4<f32>(ndc, 0.0001, 1.0);
    if (prev_clip.w <= 1e-4) {
        textureStore(out_history, vec2<i32>(gid.xy), curr);
        return;
    }
    let prev_ndc = prev_clip.xy / prev_clip.w;
    let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
    if (any(prev_uv < vec2<f32>(0.0)) || any(prev_uv > vec2<f32>(1.0))) {
        textureStore(out_history, vec2<i32>(gid.xy), curr);
        return;
    }

    let hist = textureSampleLevel(history_clouds, linear_samp, prev_uv, 0.0);

    // 3x3 neighbourhood clamp eliminates ghosting during fast camera pans.
    var n_min = curr;
    var n_max = curr;
    let max_px = vec2<i32>(i32(cw) - 1, i32(ch) - 1);
    for (var y: i32 = -1; y <= 1; y = y + 1) {
        for (var x: i32 = -1; x <= 1; x = x + 1) {
            let p = clamp(vec2<i32>(gid.xy) + vec2<i32>(x, y), vec2<i32>(0), max_px);
            let s = textureLoad(raw_clouds, p, 0);
            n_min = min(n_min, s);
            n_max = max(n_max, s);
        }
    }
    let clamped_hist = clamp(hist, n_min, n_max);
    let motion = length(prev_uv - uv);
    let hist_weight = mix(0.86, 0.45, clamp(motion * 22.0, 0.0, 1.0));
    let out_val = mix(curr, clamped_hist, hist_weight);
    textureStore(out_history, vec2<i32>(gid.xy), out_val);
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

@group(0) @binding(0) var cloud_tex: texture_2d<f32>;
@group(0) @binding(1) var scene_depth: texture_depth_2d;
@group(0) @binding(2) var linear_samp: sampler;

@fragment
fn fs(input: VOut) -> @location(0) vec4<f32> {
    let full = vec2<i32>(textureDimensions(scene_depth));
    let px = clamp(vec2<i32>(input.pos.xy), vec2<i32>(0), full - vec2<i32>(1));
    let z = textureLoad(scene_depth, px, 0);
    if (z > 0.00001) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    return textureSampleLevel(cloud_tex, linear_samp, input.uv, 0.0);
}
"#;
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use gpu::VolumetricCloudsGpu;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn shader_sources() -> [(&'static str, &'static str); 4] {
    [
        ("raywatcher cloud noise bake", gpu::NOISE_BAKE_SHADER),
        ("raywatcher volumetric cloud march", gpu::MARCH_SHADER),
        ("raywatcher volumetric cloud temporal", gpu::TEMPORAL_SHADER),
        ("raywatcher volumetric cloud composite", gpu::COMPOSITE_SHADER),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cloud_quality_round_trips_and_scales() {
        for q in CloudQuality::ALL {
            assert_eq!(CloudQuality::parse(q.token()), Some(q));
            assert!(q.primary_steps() >= 16);
            assert!(q.light_steps() >= 3);
        }
        assert_eq!(resolution_extent((1920, 1080), CloudQuality::Low), (480, 270));
        assert_eq!(resolution_extent((1920, 1080), CloudQuality::Medium), (960, 540));
        assert_eq!(resolution_extent((1920, 1080), CloudQuality::High), (960, 540));
    }

    #[test]
    fn dual_lobe_phase_peaks_toward_the_sun() {
        let forward = dual_lobe_hg(0.98, 0.78, -0.28, 0.72);
        let side = dual_lobe_hg(0.0, 0.78, -0.28, 0.72);
        let back = dual_lobe_hg(-0.98, 0.78, -0.28, 0.72);
        assert!(forward > side * 4.0, "silver lining should strongly peak forward");
        assert!(back > side * 0.5, "back lobe preserves cloud fullness");
    }

    #[test]
    fn beer_powder_and_multi_scatter_stay_finite_and_ordered() {
        let thin = multi_scatter_energy(0.1, 0.8, 1.0);
        let thick = multi_scatter_energy(4.0, 0.8, 1.0);
        assert!(thin.is_finite() && thick.is_finite());
        assert!(thin > thick);
        assert!(beer_powder(0.4, -0.8) > (-0.4f32).exp());
    }

    #[test]
    fn slab_intersection_handles_above_inside_below_and_horizontal() {
        assert!(slab_intersection(0.0, 0.5, 600.0, 1000.0, 10000.0).is_some());
        assert!(slab_intersection(0.0, -0.5, 600.0, 1000.0, 10000.0).is_none());
        let inside = slab_intersection(800.0, 0.0, 600.0, 1000.0, 5000.0).unwrap();
        assert_eq!(inside, (0.0, 5000.0));
        assert!(slab_intersection(0.0, 0.0, 600.0, 1000.0, 5000.0).is_none());
    }

    #[test]
    fn height_gradient_fades_cleanly_at_layer_bounds() {
        for ctype in [0.0, 0.5, 1.0] {
            assert_eq!(height_gradient(0.0, ctype), 0.0);
            assert_eq!(height_gradient(1.0, ctype), 0.0);
            assert!(height_gradient(0.25, ctype) > 0.2);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn all_cloud_wgsl_shaders_parse_and_validate() {
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        for (label, source) in shader_sources() {
            let module = naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|e| panic!("{label} WGSL parse failed:\n{}", e.emit_to_string(source)));
            validator
                .validate(&module)
                .unwrap_or_else(|e| panic!("{label} WGSL validation failed:\n{e:?}"));
        }
    }
}
