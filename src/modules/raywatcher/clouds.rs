//! RDR2-style procedural volumetric clouds for Raywatcher.
//!
//! Optimized for both visual richness and low GPU cost:
//! - Compact tileable 3D noise textures (`64^3` Perlin-Worley shape + `32^3`
//!   Worley detail erosion + `128^2` domain-warped weather map) baked once on
//!   GPU initialization (~1.2 MB total VRAM).
//! - Curved atmospheric cloud shell so cloudbanks naturally arch down toward
//!   the horizon instead of reading as a flat floating sheet.
//! - Adaptive empty-space step skipping (`2x` coarse steps in clear air, fine
//!   `1x` steps inside clouds), conditional detail erosion (skipped on far or
//!   faint outer fringes), and early transmittance exit (`< 0.03`).
//! - Dual-lobe Henyey-Greenstein phase function (silver-lining forward lobe +
//!   soft back-scattering lobe), Beer-Powder rim brightening, and 2-octave
//!   multi-scattering approximation with warm twilight bounce.
//! - Default `Medium` tier runs at 1/3 resolution (28 steps, 4 light taps)
//!   with IGN jitter and `3x3`-clamped temporal sky reprojection.

/// Render resolution and ray-march budget tier for volumetric clouds.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum CloudQuality {
    /// Quarter resolution, 20 primary steps, 3 sun-march taps.
    Low,
    /// Third resolution, 28 primary steps, 4 sun-march taps.
    #[default]
    Medium,
    /// Half resolution, 42 primary steps, 5 sun-march taps.
    High,
}

impl CloudQuality {
    pub const ALL: [CloudQuality; 3] = [Self::Low, Self::Medium, Self::High];

    pub fn label(self) -> &'static str {
        match self {
            Self::Low => "Low (1/4 res, 20 steps)",
            Self::Medium => "Medium (1/3 res, 28 steps)",
            Self::High => "High (1/2 res, 42 steps)",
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
            Self::Medium => 3,
            Self::High => 2,
        }
    }

    pub fn primary_steps(self) -> u32 {
        match self {
            Self::Low => 24,
            Self::Medium => 34,
            Self::High => 48,
        }
    }

    pub fn light_steps(self) -> u32 {
        match self {
            Self::Low => 3,
            Self::Medium => 4,
            Self::High => 5,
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
        let g_c = g.clamp(-0.95, 0.95);
        let g2_c = g_c * g_c;
        let c_clamped = if c.is_finite() {
            c.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let denom_c = (1.0 + g2_c - 2.0 * g_c * c_clamped).max(1e-4);
        (1.0 - g2_c) / (4.0 * std::f32::consts::PI * denom_c * denom_c.sqrt())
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

/// Two-octave multi-scattering approximation (fast Nubis/RDR2 energy conservation).
pub fn multi_scatter_energy(optical_depth: f32, cos_theta: f32, silver_lining: f32) -> f32 {
    let mut sum = 0.0;
    let mut attenuation = 1.0;
    let mut contribution = 1.0;
    let mut eccentricity = 1.0;
    let g_fwd = 0.78 * silver_lining.clamp(0.0, 2.0).min(1.15);
    for _ in 0..2 {
        let phase = dual_lobe_hg(cos_theta, g_fwd * eccentricity, -0.28 * eccentricity, 0.72);
        let energy = beer_powder(optical_depth * attenuation, cos_theta);
        sum += energy * phase * contribution;
        attenuation *= 0.45;
        contribution *= 0.52;
        eccentricity *= 0.5;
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
    let stratus = smoothstep(0.0, 0.10, h) * (1.0 - smoothstep(0.24, 0.42, h));
    let cumulus = smoothstep(0.0, 0.12, h) * (1.0 - smoothstep(0.50, 0.82, h));
    let cumulonimbus = smoothstep(0.0, 0.09, h) * (1.0 - smoothstep(0.78, 1.0, h));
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
    let t0 = (lo - eye_y)
        / if dir_y >= 0.0 {
            dir_y.max(1e-6)
        } else {
            dir_y.min(-1e-6)
        };
    let t1 = (hi - eye_y)
        / if dir_y >= 0.0 {
            dir_y.max(1e-6)
        } else {
            dir_y.min(-1e-6)
        };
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
        /// `xy` projected sun UV, `z` screen/horizon visibility, `w` godrays coexistence scale
        sun_screen: [f32; 4],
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
        last_shadow_params: [f32; 4],
        last_eye_y: f32,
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

            let noise_module = super::super::shader_cache::create_shader_module(
                device,
                "raywatcher cloud noise bake",
                NOISE_BAKE_SHADER,
            );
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

            let march_module = super::super::shader_cache::create_shader_module(
                device,
                "raywatcher volumetric cloud march",
                MARCH_SHADER,
            );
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

            let temporal_module = super::super::shader_cache::create_shader_module(
                device,
                "raywatcher volumetric cloud temporal",
                TEMPORAL_SHADER,
            );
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

            let composite_module = super::super::shader_cache::create_shader_module(
                device,
                "raywatcher volumetric cloud composite",
                COMPOSITE_SHADER,
            );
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
                        wgpu::BindGroupLayoutEntry {
                            binding: 3,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: None,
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
                last_shadow_params: [0.0; 4],
                last_eye_y: 0.0,
                quality,
            }
        }

        pub(crate) fn current_cloud_view(&self) -> Option<&wgpu::TextureView> {
            self.active
                .then(|| &self.targets.history_views[self.history_index])
        }

        pub(crate) fn weather_view(&self) -> &wgpu::TextureView {
            &self.weather_view
        }

        pub(crate) fn cloud_shadow_params(&self) -> [f32; 4] {
            if self.active {
                self.last_shadow_params
            } else {
                [0.0; 4]
            }
        }

        pub(crate) fn camera_above_base(&self) -> bool {
            self.active && self.last_eye_y > self.last_shadow_params[0]
        }

        pub(crate) fn invalidate_history(&mut self) {
            self.history_valid = false;
            self.active = false;
        }

        fn ensure_noise_baked(
            &mut self,
            device: &wgpu::Device,
            encoder: &mut wgpu::CommandEncoder,
        ) {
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
            if target_extent.0 == 0 || target_extent.1 == 0 {
                self.invalidate_history();
                return;
            }
            if target_extent != self.targets.extent || quality != self.quality {
                self.targets = CloudTargets::new(device, target_extent);
                self.quality = quality;
                self.history_valid = false;
            }

            if !self.time_seconds.is_finite() || self.time_seconds > 86400.0 {
                self.time_seconds = 0.0;
            }
            self.time_seconds += 1.0 / 60.0;

            let bottom_y = if settings.volumetric_clouds_altitude.is_finite() {
                settings.volumetric_clouds_altitude
            } else {
                420.0
            };
            let top_y = bottom_y
                + if settings.volumetric_clouds_thickness.is_finite() {
                    settings.volumetric_clouds_thickness.max(80.0)
                } else {
                    400.0
                };
            let max_dist = if frame.far.is_finite() {
                frame.far.clamp(6000.0, 14000.0)
            } else {
                10000.0
            };
            let sun_dir = if frame.sun.direction.is_finite() {
                frame.sun.direction.normalize_or_zero()
            } else {
                glam::Vec3::Y
            };
            let valid_hist = self.history_valid && frame.history_valid != 0;
            let sun_clip = if frame.eye.is_finite() && sun_dir.is_finite() {
                unjittered_vp * (frame.eye + sun_dir * 4000.0).extend(1.0)
            } else {
                glam::Vec4::ZERO
            };
            let sun_screen = if sun_clip.is_finite() && sun_clip.w > 0.05 && sun_dir.y > -0.04 {
                let inv_sw = 1.0 / sun_clip.w.max(1e-4);
                let suv_x = (sun_clip.x * inv_sw) * 0.5 + 0.5;
                let suv_y = 0.5 - (sun_clip.y * inv_sw) * 0.5;
                if !suv_x.is_finite() || !suv_y.is_finite() {
                    [0.5, 0.5, 0.0, 0.0]
                } else {
                    let dx = (suv_x - 0.5).abs();
                    let dy = (suv_y - 0.5).abs();
                    let on_screen = (1.0 - ((dx - 0.55) / 0.55).clamp(0.0, 1.0))
                        * (1.0 - ((dy - 0.55) / 0.55).clamp(0.0, 1.0));
                    let elev_vis = ((sun_dir.y + 0.04) / 0.22).clamp(0.0, 1.0);
                    let coexist = if settings.godrays_active() { 0.42 } else { 1.0 };
                    let day = if frame.lighting.daylight.is_finite() {
                        frame.lighting.daylight.max(0.15)
                    } else {
                        0.5
                    };
                    [
                        suv_x.clamp(-1.0, 2.0),
                        suv_y.clamp(-1.0, 2.0),
                        (on_screen * elev_vis * day).clamp(0.0, 1.0),
                        coexist,
                    ]
                }
            } else {
                [0.5, 0.5, 0.0, 0.0]
            };

            // Use unjittered VP inverse so volumetric clouds remain world-locked with zero camera-relative crawl/jitter.
            if !unjittered_vp.is_finite() || unjittered_vp.determinant().abs() <= 1e-12 {
                self.invalidate_history();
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
                self.invalidate_history();
                return;
            }
            let prev_reproj = if valid_hist && self.previous_vp.is_finite() {
                let m = crate::reprojection::clip_to_prev_clip(unjittered_vp, self.previous_vp);
                if m.is_finite() {
                    m
                } else {
                    glam::Mat4::IDENTITY
                }
            } else {
                glam::Mat4::IDENTITY
            };
            let uniforms = CloudUniforms {
                inv_view_projection: unjittered_inv_vp.to_cols_array_2d(),
                prev_vp_times_curr_inv: prev_reproj.to_cols_array_2d(),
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
                layer: [
                    bottom_y,
                    top_y,
                    if settings.volumetric_clouds_coverage.is_finite() {
                        settings.volumetric_clouds_coverage.clamp(0.0, 1.0)
                    } else {
                        0.5
                    },
                    if settings.volumetric_clouds_density.is_finite() {
                        settings.volumetric_clouds_density.max(0.0)
                    } else {
                        1.0
                    },
                ],
                anim: [
                    self.time_seconds,
                    if settings.volumetric_clouds_wind_speed.is_finite() {
                        settings.volumetric_clouds_wind_speed.clamp(0.0, 10.0)
                    } else {
                        1.0
                    },
                    if settings.volumetric_clouds_silver_lining.is_finite() {
                        settings.volumetric_clouds_silver_lining.max(0.0)
                    } else {
                        0.5
                    },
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
                sun_screen,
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
                if wg_x > 0 && wg_y > 0 {
                    pass.dispatch_workgroups(wg_x, wg_y, 1);

                    pass.set_pipeline(&self.temporal_pipeline);
                    pass.set_bind_group(0, &temporal_bg, &[]);
                    pass.dispatch_workgroups(wg_x, wg_y, 1);
                }
            }

            self.history_index = write_idx;
            self.history_valid = true;
            let wind = if settings.volumetric_clouds_wind_speed.is_finite() {
                settings.volumetric_clouds_wind_speed.clamp(0.0, 10.0)
            } else {
                1.0
            };
            self.last_shadow_params = [
                bottom_y,
                self.time_seconds * wind * 8.0,
                self.time_seconds * wind * 3.5,
                if settings.volumetric_clouds_coverage.is_finite() {
                    settings.volumetric_clouds_coverage.clamp(0.0, 1.0)
                } else {
                    0.5
                },
            ];
            if unjittered_vp.is_finite() {
                self.previous_vp = unjittered_vp;
            }
            self.last_eye_y = if frame.eye.y.is_finite() {
                frame.eye.y
            } else {
                0.0
            };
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
            let view = destination.create_view(&Default::default());
            self.composite_to_view(device, encoder, &view, destination.format(), depth_view);
        }

        pub(crate) fn composite_to_view(
            &mut self,
            device: &wgpu::Device,
            encoder: &mut wgpu::CommandEncoder,
            destination_view: &wgpu::TextureView,
            format: wgpu::TextureFormat,
            depth_view: &wgpu::TextureView,
        ) {
            if !self.active || self.targets.extent.0 == 0 || self.targets.extent.1 == 0 {
                return;
            }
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
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&self.weather_view),
                    },
                ],
            });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("raywatcher volumetric cloud composite pass"),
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

    pub(crate) const NOISE_BAKE_SHADER: &str = r#"
@group(0) @binding(0) var out_3d: texture_storage_3d<rgba8unorm, write>;

fn hash3(p: vec3<f32>) -> vec3<f32> {
    var q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yxz + 33.33);
    return fract((q.xxy + q.yxx) * q.zyx);
}

fn hash3_u(ci: vec3<u32>) -> vec3<f32> {
    // High-precision integer hash avoids float32 sin() banding and axis-aligned seams.
    var h = ci.x * 374761393u + ci.y * 668265263u + ci.z * 2147483647u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    let h2 = (h * 2246822519u) ^ (h >> 11u);
    let h3 = (h2 * 3266489917u) ^ (h2 >> 15u);
    return vec3<f32>(
        f32(h & 0xFFFFu),
        f32(h2 & 0xFFFFu),
        f32(h3 & 0xFFFFu),
    ) * (1.0 / 65535.0);
}

fn tileable_worley(uvw: vec3<f32>, freq: f32) -> f32 {
    let p = uvw * freq;
    let id = floor(p);
    let f = fract(p);
    let fi = max(i32(round(freq)), 1);
    let k_smooth = 12.0;
    var acc = 0.0;
    for (var z: i32 = -1; z <= 1; z = z + 1) {
        for (var y: i32 = -1; y <= 1; y = y + 1) {
            for (var x: i32 = -1; x <= 1; x = x + 1) {
                let off = vec3<f32>(f32(x), f32(y), f32(z));
                let ci = vec3<i32>(floor(id + off + vec3<f32>(0.5)));
                let wrapped = ((ci % vec3<i32>(fi)) + vec3<i32>(fi)) % vec3<i32>(fi);
                let rnd = hash3_u(vec3<u32>(wrapped)) * 0.72 + vec3<f32>(0.14);
                let diff = off + rnd - f;
                let d = sqrt(dot(diff, diff) + 1e-6);
                acc += exp(-k_smooth * d);
            }
        }
    }
    // Log-sum-exp smooth-F1 Worley: velvety convex cauliflower bulbs with zero seams or blockiness.
    let sd = -log(max(acc, 1e-8)) * (1.0 / k_smooth);
    let t = saturate(1.0 - sd * 1.15);
    return t * t * (3.0 - 2.0 * t);
}

fn tileable_cell_hash(id: vec3<f32>, off: vec3<f32>, freq: f32) -> f32 {
    let fi = max(i32(round(freq)), 1);
    let ci = vec3<i32>(floor(id + off + vec3<f32>(0.5)));
    let cell = vec3<f32>(((ci % vec3<i32>(fi)) + vec3<i32>(fi)) % vec3<i32>(fi));
    return hash3(cell).x;
}

fn tileable_value(uvw: vec3<f32>, freq: f32) -> f32 {
    let safe_f = max(freq, 1.0);
    let p = uvw * safe_f;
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
    let uvw = (vec3<f32>(gid) + vec3<f32>(0.5)) / max(vec3<f32>(dims), vec3<f32>(1.0));
    let pf = perlin_fbm(uvw);
    let w1 = tileable_worley(uvw, 4.0);
    let w2 = tileable_worley(uvw, 8.0);
    let w3 = tileable_worley(uvw, 16.0);
    let worley_fbm = w1 * 0.56 + w2 * 0.28 + w3 * 0.16;
    // Pure convex multi-octave cauliflower bank mass fused with broad Perlin envelope (no flat blobs).
    let perlin_worley = saturate(pf * 0.42 + worley_fbm * 0.72 - 0.10);
    textureStore(out_3d, vec3<i32>(gid), clamp(vec4<f32>(perlin_worley, w1, w2, w3), vec4<f32>(0.0), vec4<f32>(1.0)));
}

@compute @workgroup_size(4, 4, 4)
fn bake_detail(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(out_3d);
    if (any(gid >= dims)) { return; }
    let uvw = (vec3<f32>(gid) + vec3<f32>(0.5)) / max(vec3<f32>(dims), vec3<f32>(1.0));
    let w1 = tileable_worley(uvw, 4.0);
    let w2 = tileable_worley(uvw, 8.0);
    let w3 = tileable_worley(uvw, 16.0);
    textureStore(out_3d, vec3<i32>(gid), clamp(vec4<f32>(w1, w2, w3, 1.0), vec4<f32>(0.0), vec4<f32>(1.0)));
}

@group(0) @binding(0) var out_2d: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8, 1)
fn bake_weather(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(out_2d);
    if (any(gid.xy >= dims)) { return; }
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / max(vec2<f32>(dims), vec2<f32>(1.0));
    let p = vec3<f32>(uv, 0.17);
    let warp_x = tileable_value(p + vec3<f32>(0.31, 0.12, 0.0), 4.0) - 0.5;
    let warp_y = tileable_value(p + vec3<f32>(0.73, 0.49, 0.0), 4.0) - 0.5;
    let wp = vec3<f32>(fract(uv + vec2<f32>(warp_x, warp_y) * 0.22 + vec2<f32>(1.0)), 0.17);
    let coverage = saturate(tileable_value(wp, 3.0) * 0.52
        + tileable_value(wp, 6.0) * 0.30
        + tileable_value(wp, 12.0) * 0.18);
    let cloud_type = saturate(tileable_value(vec3<f32>(fract(uv + vec2<f32>(0.41, 0.27)), 0.61), 2.0) * 0.65
        + tileable_value(vec3<f32>(uv, 0.61), 5.0) * 0.35);
    let anvil = saturate(tileable_worley(vec3<f32>(uv, 0.33), 4.0));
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
    sun_screen: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: CloudUniforms;
@group(0) @binding(1) var shape_tex: texture_3d<f32>;
@group(0) @binding(2) var detail_tex: texture_3d<f32>;
@group(0) @binding(3) var weather_tex: texture_2d<f32>;
@group(0) @binding(4) var linear_samp: sampler;
@group(0) @binding(5) var scene_depth: texture_depth_2d;
@group(0) @binding(6) var out_raw: texture_storage_2d<rgba16float, write>;

const PI: f32 = 3.14159265;
const EARTH_RADIUS: f32 = 85000.0;

fn ign(pixel: vec2<f32>, frame: f32) -> f32 {
    // Spatiotemporal blue-noise-like R2 + golden-ratio phase for rapid temporal convergence.
    let r2 = fract(0.754877666 * pixel.x + 0.569840291 * pixel.y);
    let base = fract(52.9829189 * fract(0.06711056 * pixel.x + 0.00583715 * pixel.y));
    return fract(mix(base, r2, 0.45) + frame * 0.61803398875);
}

fn hg(cos_t: f32, g: f32) -> f32 {
    let gg = clamp(g, -0.95, 0.95);
    let g2 = gg * gg;
    let d = max(1.0 + g2 - 2.0 * gg * clamp(cos_t, -1.0, 1.0), 1e-4);
    return (1.0 - g2) / (4.0 * PI * d * sqrt(d));
}

fn dual_lobe_hg(cos_t: f32, silver: f32) -> f32 {
    let g_fwd = clamp(0.72 * min(silver, 1.3), 0.12, 0.86);
    return hg(cos_t, g_fwd) * 0.70 + hg(cos_t, -0.32) * 0.30;
}

// Curved atmospheric cloud shell gives natural RDR2 horizon dome perspective.
fn shell_height(pos: vec3<f32>, eye_xz: vec2<f32>) -> f32 {
    let dx = pos.x - eye_xz.x;
    let dz = pos.z - eye_xz.y;
    let drop = min((dx * dx + dz * dz) * (1.0 / (2.0 * EARTH_RADIUS)), 8000.0);
    let bottom_y = u.layer.x;
    let top_y = u.layer.y;
    return saturate((pos.y + drop - bottom_y) / max(top_y - bottom_y, 1.0));
}

// Nubis/RDR2 vertical cloud profiles: flat dense bases, billowy towering crowns.
fn height_gradient(h: f32, ctype: f32) -> f32 {
    let ct = saturate(ctype);
    let stratus = smoothstep(0.0, 0.08, h) * (1.0 - smoothstep(0.28, 0.48, h));
    let cumulus = smoothstep(0.0, 0.10, h) * (1.0 - smoothstep(0.58, 0.90, h));
    let cb = smoothstep(0.0, 0.07, h) * (1.0 - smoothstep(0.80, 1.0, h));
    if (ct < 0.5) {
        return mix(stratus, cumulus, ct * 2.0);
    }
    return mix(cumulus, cb, (ct - 0.5) * 2.0);
}

fn remap(v: f32, l0: f32, h0: f32, l1: f32, h1: f32) -> f32 {
    return clamp(l1 + (v - l0) * (h1 - l1) / max(h0 - l0, 1e-4), min(l1, h1), max(l1, h1));
}

fn rot3d_octave(uv: vec3<f32>, c: f32, s: f32) -> vec3<f32> {
    let x = uv.x * c - uv.z * s;
    let z = uv.x * s + uv.z * c;
    let y = uv.y * c - z * s * 0.5;
    let z2 = uv.y * s * 0.5 + z * c;
    return vec3<f32>(x, y, z2);
}

fn sample_cloud_density(pos: vec3<f32>, eye_xz: vec2<f32>, detail_fade: f32) -> f32 {
    if (u.layer.z <= 0.001 || u.layer.w <= 0.001) { return 0.0; }
    let h_raw = shell_height(pos, eye_xz);
    if (h_raw <= 0.001 || h_raw >= 0.999) { return 0.0; }

    let time = u.anim.x;
    let wind = u.anim.y;
    let drift = vec2<f32>(time * wind * 8.0, time * wind * 3.5);
    // Analytic divergence-free curl swirl gives clouds organic billowing motion instead of rigid translation.
    let cp = pos.xz * 0.00038 + vec2<f32>(time * wind * 0.018, -time * wind * 0.014);
    let curl = vec2<f32>(
        cos(cp.y * 2.1 + sin(cp.x * 1.3)) * 52.0,
        -sin(cp.x * 2.1 + cos(cp.y * 1.3)) * 52.0,
    ) * (0.35 + 0.65 * h_raw);
    // Broad cohesive weather cells group cumulus into large real cloud banks instead of separate round spheres.
    let weather_uv = (pos.xz + drift + curl * 0.65) * 0.000105;
    let weather = textureSampleLevel(weather_tex, linear_samp, weather_uv, 0.0);

    // Drifting macro weather front modulates bank density & cumulus tower height.
    let front_uv = (pos.xz + drift * 0.35) * 0.000038;
    let front = 0.5 + 0.5 * sin(front_uv.x * 2.3 + cos(front_uv.y * 1.9 + time * wind * 0.006));
    let front_boost = mix(0.86, 1.26, smoothstep(0.22, 0.76, front));

    // Vary local turret altitude per weather cell so tops step organically across each bank.
    let h = saturate(h_raw * mix(0.80, 1.22, weather.b) * mix(1.06, 0.90, smoothstep(0.35, 0.85, front)));
    if (h <= 0.001 || h >= 0.999) { return 0.0; }

    let global_cov = saturate(u.layer.z);
    let w_cov = smoothstep(0.22, 0.72, weather.r * front_boost);
    let base_cov = smoothstep(0.0, 0.90, global_cov);
    let overcast_fill = smoothstep(0.68, 1.0, global_cov);
    let local_cov = saturate(mix(w_cov * base_cov * 1.42, 1.0, overcast_fill * 0.72) * smoothstep(0.0, 0.08, global_cov));
    let anvil = smoothstep(0.50, 0.84, weather.r) * smoothstep(0.52, 0.86, h);
    let h_grad = saturate(height_gradient(h, mix(weather.g, 0.66, 0.38)) + anvil * 0.28);
    if (h_grad <= 0.004 || local_cov <= 0.03) { return 0.0; }

    // Wind-sheared 3D billow coordinates tilt towering bunches and break horizontal slicing.
    let shear = vec3<f32>(h * 125.0, 0.0, -h * 78.0);
    let base_uv = (pos + shear + vec3<f32>(drift.x + curl.x, 0.0, drift.y + curl.y)) * 0.00135;
    // Domain-warp once so neighboring towers fuse, twist, and stack into connected cauliflower bunches.
    let warp_s = textureSampleLevel(shape_tex, linear_samp, base_uv * 0.58 + vec3<f32>(0.37, 0.19, 0.73), 0.0);
    let twist = (warp_s.rgb - vec3<f32>(0.5)) * 0.26;
    let s = textureSampleLevel(shape_tex, linear_samp, base_uv + twist, 0.0);
    let s2 = textureSampleLevel(shape_tex, linear_samp, rot3d_octave(base_uv, 0.802, 0.597) * 1.72 + vec3<f32>(0.11, 0.53, 0.29), 0.0);
    // Convex additive Worley displacement across 3 harmonic octaves (carves crisp V-notch cauliflower creases).
    let b1 = s.g;
    let b2 = s2.b;
    let b3 = s.a;
    let domes = max(b1 * 0.96, max(b2 * 0.90, b3 * 0.78));
    let billow = b1 * 0.54 + b2 * 0.30 + b3 * 0.16;
    let cauli = saturate(mix(billow, domes, 0.52));
    let bank_mass = mix(s.r, cauli, 0.64);
    let turret_h = h_grad * (0.68 + 0.56 * max(s.r, b1 * 0.88));
    let env = local_cov * turret_h * 1.48;
    // Push convex cauliflower bulbs outward from the connected bank mass (zero isolated spheres).
    var base = saturate(env + (bank_mass - 0.52) * 1.18 - 0.06);
    if (base <= 0.004) { return 0.0; }

    // Velvety convex micro-bulb relief on outer shell (no spiky static noise erosion).
    let safe_df = saturate(detail_fade);
    if (safe_df > 0.01 && base > 0.008) {
        let d_pos = pos + shear * 1.04 + vec3<f32>(drift.x * 1.12, time * wind * 0.6, drift.y * 1.12);
        let d1 = textureSampleLevel(detail_tex, linear_samp, rot3d_octave(d_pos * 0.0036, 0.868, -0.497), 0.0);
        let floret = saturate(d1.r * 0.56 + d1.g * 0.30 + d1.b * 0.14);
        let shell_mask = (1.0 - smoothstep(0.36, 0.92, base)) * smoothstep(0.008, 0.07, base);
        base = saturate(base + (floret - 0.46) * 0.42 * safe_df * shell_mask);
    }

    // Sharp sculpted cumulonimbus silhouette prevents sky or distant terrain bleeding through.
    let crisp = smoothstep(0.055, 0.125, base);
    return crisp * base * u.layer.w * 0.34;
}

// Upper altocumulus / cirrocumulus volumetric deck (independent wind shear & altitude).
fn sample_alto_density(pos: vec3<f32>, eye_xz: vec2<f32>) -> f32 {
    let alto_bottom = u.layer.y + 420.0;
    let alto_top = u.layer.y + 780.0;
    let dx = pos.x - eye_xz.x;
    let dz = pos.z - eye_xz.y;
    let drop = min((dx * dx + dz * dz) * (1.0 / (2.0 * EARTH_RADIUS)), 8000.0);
    let h = saturate((pos.y + drop - alto_bottom) * (1.0 / 360.0));
    if (h <= 0.002 || h >= 0.998) { return 0.0; }
    let time = u.anim.x;
    let wind = u.anim.y;
    // Independent cross-wind drift separates upper layer motion from lower cumulus towers.
    let drift = vec2<f32>(-time * wind * 4.4, time * wind * 6.8);
    let w_uv = (pos.xz + drift) * 0.00011 + vec2<f32>(0.29, 0.71);
    let w = textureSampleLevel(weather_tex, linear_samp, w_uv, 0.0);
    let h_env = smoothstep(0.0, 0.28, h) * (1.0 - smoothstep(0.55, 1.0, h));
    let g_cov = saturate(u.layer.z);
    let cov = smoothstep(0.36, 0.84, w.r * 0.65 + w.g * 0.35) * smoothstep(0.05, 0.65, g_cov) * (0.20 + 0.80 * g_cov);
    let max_d = cov * h_env;
    if (max_d <= 0.05) { return 0.0; }
    let s_uv = (pos + vec3<f32>(drift.x + h * 95.0, 0.0, drift.y + h * 40.0)) * vec3<f32>(0.00048, 0.0014, 0.00032);
    let s = textureSampleLevel(shape_tex, linear_samp, s_uv, 0.0);
    let puffs = s.r * 0.45 + s.g * 0.35 + s.b * 0.20;
    let d = saturate(max_d - (1.0 - puffs) * 0.52);
    return max(d - 0.05, 0.0) * 0.011;
}

fn light_march(pos: vec3<f32>, sun_dir: vec3<f32>, eye_xz: vec2<f32>, light_steps: u32, jitter: f32) -> f32 {
    let thickness = max(u.layer.y - u.layer.x, 1.0);
    var od = 0.0;
    var step_len = thickness * 0.042;
    let j_bias = 0.62 + (jitter - 0.5) * 0.36;
    for (var i = 0u; i < light_steps; i = i + 1u) {
        if (od > 4.5) { break; }
        let sp = pos + sun_dir * (step_len * (f32(i) + j_bias) * 1.18);
        od += sample_cloud_density(sp, eye_xz, 0.0) * step_len;
        step_len *= 1.38;
    }
    return od;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cw = u.extents.z;
    let ch = u.extents.w;
    if (gid.x >= cw || gid.y >= ch) { return; }

    // March every pixel on all presets (no 2x2 checkerboard mosaic on Low/Medium).

    let inv_c = 1.0 / max(vec2<f32>(f32(cw), f32(ch)), vec2<f32>(1.0));
    let uv = (vec2<f32>(gid.xy) + 0.5) * inv_c;
    let full_dim = max(vec2<i32>(textureDimensions(scene_depth)), vec2<i32>(1));
    let full_px = clamp(vec2<i32>(uv * vec2<f32>(full_dim)), vec2<i32>(0), max(full_dim - vec2<i32>(1), vec2<i32>(0)));
    let depth = textureLoad(scene_depth, full_px, 0);

    let bottom_y = u.layer.x;
    let top_y = u.layer.y;
    let alto_b = top_y + 420.0;
    let alto_t = top_y + 780.0;
    let eye = u.eye.xyz;

    // Reversed-Z: depth > 0.0 means solid geometry sits in front of the sky.
    // From below the cloud deck, terrain always occludes clouds; from above, clamp the ray
    // against scene depth so cloud tops remain visible over lower terrain while peaks poke through.
    if (depth > 0.00001 && eye.y <= bottom_y) {
        textureStore(out_raw, vec2<i32>(gid.xy), vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }

    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let near_h = u.inv_view_projection * vec4<f32>(ndc, 1.0, 1.0);
    let far_h = u.inv_view_projection * vec4<f32>(ndc, 0.001, 1.0);
    let near_w = max(abs(near_h.w), 1e-6) * select(-1.0, 1.0, near_h.w >= 0.0);
    let far_w = max(abs(far_h.w), 1e-6) * select(-1.0, 1.0, far_h.w >= 0.0);
    let rd_raw = (far_h.xyz / far_w) - (near_h.xyz / near_w);
    let ray_dir = rd_raw * inverseSqrt(max(dot(rd_raw, rd_raw), 1e-8));

    let max_dist = u.anim.w;
    var scene_dist = max_dist * 4.0;
    if (depth > 0.00001) {
        let hit_h = u.inv_view_projection * vec4<f32>(ndc, depth, 1.0);
        if (abs(hit_h.w) > 1e-5) {
            let hit_w = hit_h.xyz / hit_h.w;
            scene_dist = length(hit_w - eye);
        }
    }

    let max_drop = min(max_dist * max_dist * (1.0 / (2.0 * EARTH_RADIUS)), 320.0);
    let eff_bottom = bottom_y - max_drop;
    if (eye.y < eff_bottom && ray_dir.y <= 0.002) {
        textureStore(out_raw, vec2<i32>(gid.xy), vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }
    if (eye.y > alto_t && ray_dir.y >= 0.035) {
        textureStore(out_raw, vec2<i32>(gid.xy), vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }

    var enter = 0.0;
    var exit_t = min(max_dist, scene_dist);
    if (abs(ray_dir.y) > 0.0002) {
        let t0 = (bottom_y - eye.y) / (max(abs(ray_dir.y), 1e-4) * select(-1.0, 1.0, ray_dir.y >= 0.0));
        let t1 = (top_y - eye.y) / (max(abs(ray_dir.y), 1e-4) * select(-1.0, 1.0, ray_dir.y >= 0.0));
        let inside_layer = eye.y >= bottom_y && eye.y <= top_y;
        enter = select(max(min(t0, t1), 0.0), 0.0, inside_layer);
        exit_t = min(min(max(t0, t1), max_dist), scene_dist);
    }
    let lower_valid = exit_t > enter && !(eye.y > top_y && ray_dir.y >= 0.025);

    let steps = max(u.config.x, 12u);
    let light_steps = max(u.config.y, 2u);
    let inv_steps = 1.0 / max(f32(steps), 1.0);
    let base_step = max(exit_t - enter, 0.0) * inv_steps;
    let drift_main = vec2<f32>(u.anim.x * u.anim.y * 8.0, u.anim.x * u.anim.y * 3.5);
    let jitter = ign(vec2<f32>(gid.xy), f32(u.config.z & 63u));

    let sd_l2 = dot(u.sun_dir.xyz, u.sun_dir.xyz);
    let sun_dir = select(vec3<f32>(0.0, 1.0, 0.0), u.sun_dir.xyz * inverseSqrt(max(sd_l2, 1e-8)), sd_l2 > 1e-8);
    let daylight = saturate(u.sun_dir.w);
    let cos_t = dot(ray_dir, sun_dir);
    let phase = dual_lobe_hg(cos_t, u.anim.z);

    // Rich sunlit white-cream tops vs crisp atmospheric blue-slate undersides (never muddy grey).
    let sun_elev = saturate(sun_dir.y);
    let night_w = 1.0 - smoothstep(0.0, 0.14, max(sun_dir.y + 0.04, 0.0));
    let day_sun = vec3<f32>(1.0, 0.96, 0.88);
    let sunset_sun = vec3<f32>(1.0, 0.50, 0.24);
    let moon_col = vec3<f32>(0.46, 0.58, 0.82);
    let sun_tint = mix(mix(sunset_sun, day_sun, smoothstep(0.06, 0.34, sun_elev)), moon_col, night_w * 0.78);
    let raw_sun = clamp(u.sun_color.rgb * u.sun_color.w, vec3<f32>(0.35), vec3<f32>(2.4));
    let sun_rad = mix(raw_sun, sun_tint * 1.85, 0.70) * max(daylight, 0.14) * mix(2.35, 1.25, night_w);

    // Earth-shadow twilight belt dims cloud bottoms slightly as sun sinks below horizon.
    let earth_shadow = 1.0 - smoothstep(-0.02, 0.10, sun_dir.y);
    let twilight_dim = mix(0.68, 1.0, smoothstep(0.01, 0.16, sun_dir.y));
    let shadow_blue = mix(vec3<f32>(0.14, 0.21, 0.36), vec3<f32>(0.20, 0.29, 0.44), smoothstep(0.04, 0.42, sun_elev));
    let warm_bounce = mix(sunset_sun * 0.28, vec3<f32>(0.48, 0.53, 0.60), smoothstep(0.06, 0.35, sun_elev));
    let bottom_fill = mix(warm_bounce, shadow_blue, 0.62) * max(daylight, 0.14) * twilight_dim;
    let top_fill = mix(vec3<f32>(0.68, 0.78, 0.92), sun_tint * 0.85, 0.40) * max(daylight, 0.16) * (0.95 + 0.05 * earth_shadow);

    var transmittance = 1.0;
    var light_accum = vec3<f32>(0.0);
    var weighted_dist = 0.0;
    var weight_sum = 0.0;
    var t = enter + jitter * base_step;
    var step_mult = 1.55;
    var empty_streak = 0u;
    var was_empty = true;

    let alto_mid_y = top_y + 600.0;
    let inv_sun_y = 1.0 / max(sun_dir.y, 1e-3);
    let low_sun_w = 1.0 - smoothstep(0.08, 0.42, sun_dir.y);
    let ct_p = max(cos_t, 0.0);
    let ct2 = ct_p * ct_p;
    let ct4 = ct2 * ct2;
    let golden_rim = (ct4 * ct4 * ct2) * (1.0 - smoothstep(0.08, 0.45, sun_elev)) * 0.55;
    let dusk_bounce_s = 1.0 - smoothstep(0.04, 0.22, sun_elev);
    let do_clouds = lower_valid && u.layer.z > 0.001 && u.layer.w > 0.001;

    for (var i = 0u; i < steps; i = i + 1u) {
        if (!do_clouds || t >= exit_t || transmittance < 0.025) { break; }
        let grow = 1.0 + 0.022 * f32(i);
        let empty_accel = select(1.0, 1.38, empty_streak >= 3u);
        let step_len = base_step * step_mult * grow * empty_accel;
        let pos_probe = eye + ray_dir * t;
        let detail_fade = 1.0 - smoothstep(max_dist * 0.36, max_dist * 0.78, t);
        var density = sample_cloud_density(pos_probe, eye.xz, detail_fade);
        if (density <= 0.0002) {
            empty_streak += 1u;
            was_empty = true;
            if (empty_streak >= 2u) { step_mult = 1.55; }
            t += step_len;
            continue;
        }

        // Half-step backtrack on first cloud hit eliminates front-silhouette slice rings.
        var sample_t = t;
        if (was_empty && t > enter + base_step * 0.5) {
            let bt = max(enter, t - step_len * 0.45);
            let bd = sample_cloud_density(eye + ray_dir * bt, eye.xz, detail_fade);
            if (bd > 0.0002) {
                sample_t = bt;
                density = bd;
            }
        }
        was_empty = false;
        empty_streak = 0u;
        step_mult = 1.0;

        let pos = eye + ray_dir * sample_t;
        let h = shell_height(pos, eye.xz);
        var od_sun = light_march(pos, sun_dir, eye.xz, light_steps, jitter);
        if (sun_dir.y > 0.04 && od_sun < 4.5) {
            let ta = (alto_mid_y - pos.y) * inv_sun_y;
            if (ta > 0.0 && ta < 9000.0) {
                od_sun += sample_alto_density(pos + sun_dir * ta, eye.xz) * 260.0;
            }
            // Long-range cloud-to-cloud shadow across macro weather grid at low sun angles.
            if (low_sun_w > 0.001 && od_sun < 4.5) {
                let far_xz = pos.xz + sun_dir.xz * 1550.0;
                let far_cov = textureSampleLevel(weather_tex, linear_samp, (far_xz + drift_main) * 0.00014, 0.0).r;
                od_sun += smoothstep(0.42, 0.85, far_cov) * low_sun_w * 0.65;
            }
        }

        // Short-range sun-offset bump tap only on visible foreground/midground lobes (huge 3D-tap savings).
        var bump_relief = 1.0;
        if (detail_fade > 0.05 && transmittance > 0.08) {
            let bump_d = sample_cloud_density(pos + sun_dir * 32.0, eye.xz, detail_fade * 0.75);
            bump_relief = clamp(1.0 + (density - bump_d) * 15.5, 0.38, 1.62);
        }

        // 4-octave Frostbite/Nubis-2 energy-conserving multi-scattering (unrolled).
        let beer0 = exp2(clamp(od_sun, 0.0, 43.47826) * -1.3272794);
        let powder = select(1.0, 1.0 - exp2(clamp(od_sun, 0.0, 18.181818) * -3.173929), od_sun <= 3.5);
        let rim = mix(0.56, 1.48, powder) * mix(0.76, 1.32, h) + golden_rim;
        let oct_rim_hi = mix(0.82, 1.12, h);
        let b1 = sqrt(max(beer0, 0.0));
        let b2 = sqrt(max(b1, 0.0));
        let b3 = sqrt(max(b2, 0.0));
        let scatter = (
            beer0 * phase * (rim * bump_relief)
            + 0.50 * b1 * mix(0.30, phase, 0.50) * oct_rim_hi
            + 0.25 * b2 * mix(0.30, phase, 0.25) * oct_rim_hi
            + 0.125 * b3 * mix(0.30, phase, 0.125) * oct_rim_hi
        ) * 0.95;

        // Vertical warm-top / cool-base tinting + cooler deep-shadow indigo shift + low-sun underside peach bounce.
        let height_tint = mix(vec3<f32>(0.86, 0.93, 1.07), vec3<f32>(1.06, 1.02, 0.94), smoothstep(0.18, 0.85, h));
        let deep_shadow = 1.0 - smoothstep(0.06, 0.28, beer0);
        let shadow_tint = mix(vec3<f32>(1.0), vec3<f32>(0.76, 0.86, 1.06), deep_shadow * 0.62);
        let dusk_bounce = dusk_bounce_s * (1.0 - smoothstep(0.08, 0.38, h));
        let base_ao = 1.0 - (1.0 - smoothstep(0.0, 0.36, h)) * clamp(density * 14.0, 0.0, 0.42);
        let amb = (mix(bottom_fill, top_fill, smoothstep(0.10, 0.78, h)) * base_ao)
            + vec3<f32>(0.24, 0.13, 0.07) * max(daylight, 0.12) * dusk_bounce * 0.45;
        let sample_lit = (sun_rad * scatter + amb * mix(0.62, 1.15, h)) * height_tint * shadow_tint;

        let march_len = base_step * grow;
        let step_trans = exp2(clamp(density * march_len, 0.0, 40.0) * -1.442695);
        light_accum += transmittance * (sample_lit - sample_lit * step_trans);
        weighted_dist += transmittance * sample_t;
        weight_sum += transmittance;
        transmittance *= step_trans;
        t = sample_t + march_len;
    }

    // Physical Beer-Lambert alpha with subtle pixel-stable dither (anti-banding) and faint-dust trim.
    let alpha_dither = (jitter - 0.5) * 0.014;
    let raw_alpha = saturate(1.0 - transmittance);
    var alpha = raw_alpha * smoothstep(0.025, 0.135, max(raw_alpha + alpha_dither, 0.0));
    let avg_dist = select(enter, weighted_dist / max(weight_sum, 1e-4), weight_sum > 1e-4);
    var avg_dist_xz = 0.0;
    if (raw_alpha > 1e-4) {
        let rxz2 = dot(ray_dir.xz, ray_dir.xz);
        avg_dist_xz = avg_dist * (rxz2 * inverseSqrt(max(rxz2, 1e-8)));
    }
    let horizon_fade = 1.0 - smoothstep(max_dist * 0.68, max_dist * 0.98, avg_dist);
    // Analytic thin-edge Mie sun-halo glow (peaks at translucent cloud fringes near sun_dir).
    let edge_weight = (1.0 - transmittance) * transmittance * 4.0;
    let ct_pos = max(cos_t, 0.0);
    let ct_sq = ct_pos * ct_pos;
    var sun_halo = 0.0;
    if (edge_weight > 1e-4) {
        let ct_q4 = ct_sq * ct_sq;
        let ct_q8 = ct_q4 * ct_q4;
        let ct_18 = (ct_q8 * ct_q8) * ct_sq;
        sun_halo = ct_18 * edge_weight * (0.42 + 0.38 * (1.0 - smoothstep(0.05, 0.42, sun_elev)));
    }
    // Symmetric horizon fade so clouds are physically visible from below, inside, AND above!
    var elev_fade = 1.0;
    if (eye.y < bottom_y) {
        elev_fade = smoothstep(0.008, 0.075, ray_dir.y);
    } else if (eye.y > top_y) {
        elev_fade = smoothstep(-0.025, 0.045, -ray_dir.y);
    }
    let premul_scale = select(0.0, alpha / max(raw_alpha, 1e-4), raw_alpha > 1e-4);
    let base_rgb = (light_accum + sun_rad * sun_halo * 0.55) * premul_scale;
    // Horizon aerial perspective: softly haze distant cloud banks toward sky/fog and lift shadows.
    let aerial_haze = smoothstep(max_dist * 0.24, max_dist * 0.94, avg_dist_xz);
    let fog_blend = clamp(max((1.0 - horizon_fade) * 0.55, aerial_haze * 0.48), 0.0, 0.68);
    // Sky-dome matched Rayleigh/Mie horizon haze (warm rose/amber dusk, cyan noon, silver moonlight).
    let zenith_col = mix(vec3<f32>(0.06, 0.10, 0.18), vec3<f32>(0.24, 0.44, 0.78), smoothstep(0.06, 0.42, sun_elev)) * max(daylight, 0.14);
    let dusk_glow = (1.0 - smoothstep(0.04, 0.28, sun_elev)) * (ct_sq * ct_pos);
    let sky_match = mix(u.fog_color.rgb, zenith_col, smoothstep(0.08, 0.62, max(ray_dir.y, 0.0)))
        + sunset_sun * dusk_glow * 0.35 * max(daylight, 0.12);
    let grazing_soft = smoothstep(0.015, 0.14, abs(ray_dir.y));
    let lifted_rgb = mix(base_rgb, max(base_rgb, top_fill * alpha * 0.58), aerial_haze * 0.28);
    let grazed_rgb = mix(sky_match * alpha, lifted_rgb, mix(0.45, 1.0, grazing_soft));
    var rgb = mix(grazed_rgb, sky_match * alpha, fog_blend) * elev_fade;
    alpha *= elev_fade;

    // Secondary volumetric upper altocumulus/cirrocumulus deck (5 jittered steps, independent wind shear & sunset glow).
    var a_enter = 0.0;
    var a_exit = max_dist * 3.2;
    var a_valid = true;
    if (abs(ray_dir.y) > 1e-4) {
        let inv_ry = 1.0 / (max(abs(ray_dir.y), 1e-4) * select(-1.0, 1.0, ray_dir.y >= 0.0));
        let at0 = (alto_b - eye.y) * inv_ry;
        let at1 = (alto_t - eye.y) * inv_ry;
        a_enter = max(min(at0, at1), 0.0);
        a_exit = min(min(max(at0, at1), max_dist * 3.2), scene_dist);
    } else if (eye.y < alto_b || eye.y > alto_t) {
        a_valid = false;
    }
    if (alpha < 0.96 && a_valid && a_exit > a_enter && a_enter < max_dist * 3.0) {
        let a_len = max(a_exit - a_enter, 0.0);
        if (a_len > 1.0) {
            let a_step = a_len * 0.2;
            var a_trans = 1.0;
            var a_lit = vec3<f32>(0.0);
            // Upper deck stays warmly sunlit slightly longer at sunset/sunrise.
            let alto_sun_elev = saturate(sun_elev + 0.075);
            let alto_sun_col = mix(sunset_sun * 1.15, day_sun, smoothstep(0.05, 0.30, alto_sun_elev));
            let c_pos = max(cos_t, 0.0);
            let c2 = c_pos * c_pos;
            let c4 = c2 * c2;
            let c8 = c4 * c4;
            let alto_silver = c8 * 0.65 + (c8 * c8 * c8 * c4) * 0.95;
            let a_daylight = max(daylight, 0.16);
            let a_top_base = top_fill * 0.85;
            let a_sun_peak = alto_sun_col * 1.25;
            let a_silver_add = alto_sun_col * (alto_silver * 0.55);
            for (var ai = 0u; ai < 5u; ai = ai + 1u) {
                if (a_trans < 0.015) { break; }
                let at = a_enter + (f32(ai) + jitter) * a_step;
                let ap = eye + ray_dir * at;
                let ad = sample_alto_density(ap, eye.xz);
                if (ad > 0.0001) {
                    let ah = saturate((ap.y - alto_b) * (1.0 / 360.0));
                    let a_shade = mix(a_top_base, a_sun_peak, smoothstep(0.15, 0.85, ah)) + a_silver_add;
                    let a_st = exp2(clamp(ad * a_step, 0.0, 55.555557) * -1.0387404);
                    a_lit += a_trans * max(a_shade * a_daylight, vec3<f32>(0.0)) * (1.0 - a_st);
                    a_trans *= a_st;
                }
            }
            let alto_elev_fade = select(
                smoothstep(0.015, 0.14, abs(ray_dir.y)),
                1.0,
                eye.y >= alto_b && eye.y <= alto_t,
            );
            let a_alpha = clamp((1.0 - a_trans) * 0.68 * alto_elev_fade, 0.0, 0.65);
            let behind = 1.0 - alpha;
            rgb += a_lit * 0.68 * alto_elev_fade * behind;
            alpha = saturate(alpha + a_alpha * behind);
        }
    }

    textureStore(out_raw, vec2<i32>(gid.xy), vec4<f32>(max(rgb, vec3<f32>(0.0)), saturate(alpha)));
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
    sun_screen: vec4<f32>,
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

    let inv_c = 1.0 / max(vec2<f32>(f32(cw), f32(ch)), vec2<f32>(1.0));
    let uv = (vec2<f32>(gid.xy) + 0.5) * inv_c;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let max_px = max(vec2<i32>(i32(cw) - 1, i32(ch) - 1), vec2<i32>(0));
    let prev_clip = u.prev_vp_times_curr_inv * vec4<f32>(ndc, 0.0001, 1.0);
    let prev_ndc3 = prev_clip.xyz / max(prev_clip.w, 1e-3);
    let prev_uv = vec2<f32>(prev_ndc3.x * 0.5 + 0.5, 0.5 - prev_ndc3.y * 0.5);
    let hist_in_bounds = prev_clip.w > 1e-3
        && prev_ndc3.z >= 0.0 && prev_ndc3.z <= 1.0
        && all(prev_uv >= vec2<f32>(0.0)) && all(prev_uv <= vec2<f32>(1.0));

    // When reprojection goes off-screen (newly revealed pan edges), fill checkerboard-skipped pixels
    // from valid 3x3 raw neighbors instead of writing empty sentinel values (fixes side culling).
    if (!hist_in_bounds) {
        if (curr.a < 0.0) {
            var e_sum = vec4<f32>(0.0);
            var e_cnt = 0.0;
            for (var y: i32 = -1; y <= 1; y = y + 1) {
                for (var x: i32 = -1; x <= 1; x = x + 1) {
                    let p = clamp(vec2<i32>(gid.xy) + vec2<i32>(x, y), vec2<i32>(0), max_px);
                    let s = textureLoad(raw_clouds, p, 0);
                    if (s.a >= 0.0) {
                        e_sum += s;
                        e_cnt += 1.0;
                    }
                }
            }
            let fill = select(vec4<f32>(0.0), e_sum * (1.0 / max(e_cnt, 1e-5)), e_cnt > 0.5);
            textureStore(out_history, vec2<i32>(gid.xy), vec4<f32>(clamp(fill.rgb, vec3<f32>(0.0), vec3<f32>(64.0)), saturate(fill.a)));
        } else {
            textureStore(out_history, vec2<i32>(gid.xy), vec4<f32>(clamp(curr.rgb, vec3<f32>(0.0), vec3<f32>(64.0)), saturate(curr.a)));
        }
        return;
    }

    // Check scene_depth so panning off foreground terrain/trees does not smear sky history,
    // while still allowing cloud reprojection when the camera is above the cloud base.
    let full_dim = max(vec2<i32>(textureDimensions(scene_depth)), vec2<i32>(1));
    let full_max = max(full_dim - vec2<i32>(1), vec2<i32>(0));
    let depth_px = clamp(vec2<i32>(uv * vec2<f32>(full_dim)), vec2<i32>(0), full_max);
    let curr_z = textureLoad(scene_depth, depth_px, 0);
    if (curr_z > 0.00001 && u.eye.y <= u.layer.x) {
        textureStore(out_history, vec2<i32>(gid.xy), vec4<f32>(0.0));
        return;
    }

    let hist = textureSampleLevel(history_clouds, linear_samp, prev_uv, 0.0);

    // If this pixel was skipped by 2x2 checkerboard marching (curr.a < 0.0), reproject history cleanly
    // and fall back to valid neighbors in the 3x3 quad if history is missing/disoccluded.
    if (curr.a < 0.0) {
        var n_sum = vec4<f32>(0.0);
        var n_min = vec4<f32>(1e9);
        var n_max = vec4<f32>(-1e9);
        var n_cnt = 0.0;
        for (var y: i32 = -1; y <= 1; y = y + 1) {
            for (var x: i32 = -1; x <= 1; x = x + 1) {
                let p = clamp(vec2<i32>(gid.xy) + vec2<i32>(x, y), vec2<i32>(0), max_px);
                let s = textureLoad(raw_clouds, p, 0);
                if (s.a >= 0.0) {
                    n_sum += s;
                    n_min = min(n_min, s);
                    n_max = max(n_max, s);
                    n_cnt += 1.0;
                }
            }
        }
        var neigh = hist;
        var clamped_hist = hist;
        if (n_cnt > 0.5) {
            neigh = n_sum * (1.0 / max(n_cnt, 1e-5));
            clamped_hist = clamp(hist, n_min, n_max);
        }
        let md_s = prev_uv - uv;
        let md_s2 = dot(md_s, md_s);
        let motion_s = md_s2 * inverseSqrt(max(md_s2, 1e-12));
        let blend_s = mix(0.82, 0.35, saturate(motion_s * 24.0));
        let out_skip = mix(neigh, clamped_hist, blend_s);
        textureStore(out_history, vec2<i32>(gid.xy), vec4<f32>(max(out_skip.rgb, vec3<f32>(0.0)), saturate(out_skip.a)));
        return;
    }

    // YCoCg + Alpha variance-guided 3x3 neighborhood clamping (sharper silhouettes, zero ghosting).
    var m1 = vec4<f32>(0.0);
    var m2 = vec4<f32>(0.0);
    var m_cnt = 0.0;
    for (var y: i32 = -1; y <= 1; y = y + 1) {
        for (var x: i32 = -1; x <= 1; x = x + 1) {
            let p = clamp(vec2<i32>(gid.xy) + vec2<i32>(x, y), vec2<i32>(0), max_px);
            let s = textureLoad(raw_clouds, p, 0);
            if (s.a < 0.0) { continue; }
            let rb_p = 0.25 * (s.r + s.b);
            let g_h = 0.5 * s.g;
            let ycocg = vec4<f32>(rb_p + g_h, 0.5 * (s.r - s.b), g_h - rb_p, s.a);
            m1 += ycocg;
            m2 += ycocg * ycocg;
            m_cnt += 1.0;
        }
    }
    let inv_n = 1.0 / max(m_cnt, 1.0);
    let mean = m1 * inv_n;
    let variance = max(m2 * inv_n - mean * mean, vec4<f32>(0.0));
    let stddev = sqrt(max(variance, vec4<f32>(0.0)));

    let md = prev_uv - uv;
    let md2 = dot(md, md);
    let motion = md2 * inverseSqrt(max(md2, 1e-12));
    let gamma = mix(1.65, 1.05, saturate(motion * 28.0));
    let h_rb_p = 0.25 * (hist.r + hist.b);
    let h_g_h = 0.5 * hist.g;
    let h_ycocg = vec4<f32>(h_rb_p + h_g_h, 0.5 * (hist.r - hist.b), h_g_h - h_rb_p, hist.a);
    let dev = stddev * gamma;
    let c_ycocg = clamp(h_ycocg, mean - dev, mean + dev);
    let clamped_hist = vec4<f32>(
        max(c_ycocg.x + c_ycocg.y - c_ycocg.z, 0.0),
        max(c_ycocg.x + c_ycocg.z, 0.0),
        max(c_ycocg.x - c_ycocg.y - c_ycocg.z, 0.0),
        saturate(c_ycocg.w),
    );
    let alpha_jump = abs(hist.a - curr.a);
    let disocc_reject = smoothstep(0.28, 0.65, alpha_jump) * 0.45;
    let hist_weight = clamp(mix(0.86, 0.22, saturate(motion * 26.0)) - disocc_reject, 0.12, 0.88);
    textureStore(out_history, vec2<i32>(gid.xy), mix(curr, clamped_hist, hist_weight));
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
    sun_screen: vec4<f32>,
};

@group(0) @binding(0) var cloud_tex: texture_2d<f32>;
@group(0) @binding(1) var scene_depth: texture_depth_2d;
@group(0) @binding(2) var linear_samp: sampler;
@group(0) @binding(3) var<uniform> u: CloudUniforms;
@group(0) @binding(4) var weather_tex: texture_2d<f32>;

@fragment
fn fs(input: VOut) -> @location(0) vec4<f32> {
    let full = max(vec2<i32>(textureDimensions(scene_depth)), vec2<i32>(1));
    let full_max = max(full - vec2<i32>(1), vec2<i32>(0));
    let px = clamp(vec2<i32>(input.uv * vec2<f32>(full)), vec2<i32>(0), full_max);
    let z = textureLoad(scene_depth, px, 0);
    var out_col = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    let show_clouds = z <= 0.00001 || u.eye.y > u.layer.x;
    if (show_clouds) {
        let s0 = clamp(textureSampleLevel(cloud_tex, linear_samp, clamp(input.uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0), vec4<f32>(0.0), vec4<f32>(64.0));
        if (s0.a > 0.002) {
            // Tight edge-preserving bilateral upsample keeps cauliflower contours sharp without pixelation on all presets.
            let cdim = max(vec2<f32>(textureDimensions(cloud_tex)), vec2<f32>(1.0));
            let texel = 1.0 / max(cdim, vec2<f32>(1.0));
            let uv_max = vec2<f32>(1.0);
            let s1 = textureSampleLevel(cloud_tex, linear_samp, clamp(input.uv + vec2<f32>(texel.x * 0.75, 0.0), vec2<f32>(0.0), uv_max), 0.0);
            let s2 = textureSampleLevel(cloud_tex, linear_samp, clamp(input.uv - vec2<f32>(texel.x * 0.75, 0.0), vec2<f32>(0.0), uv_max), 0.0);
            let s3 = textureSampleLevel(cloud_tex, linear_samp, clamp(input.uv + vec2<f32>(0.0, texel.y * 0.75), vec2<f32>(0.0), uv_max), 0.0);
            let s4 = textureSampleLevel(cloud_tex, linear_samp, clamp(input.uv - vec2<f32>(0.0, texel.y * 0.75), vec2<f32>(0.0), uv_max), 0.0);
            let s5 = textureSampleLevel(cloud_tex, linear_samp, clamp(input.uv + texel * vec2<f32>(0.55, 0.55), vec2<f32>(0.0), uv_max), 0.0);
            let s6 = textureSampleLevel(cloud_tex, linear_samp, clamp(input.uv + texel * vec2<f32>(-0.55, 0.55), vec2<f32>(0.0), uv_max), 0.0);
            let s7 = textureSampleLevel(cloud_tex, linear_samp, clamp(input.uv + texel * vec2<f32>(0.55, -0.55), vec2<f32>(0.0), uv_max), 0.0);
            let s8 = textureSampleLevel(cloud_tex, linear_samp, clamp(input.uv + texel * vec2<f32>(-0.55, -0.55), vec2<f32>(0.0), uv_max), 0.0);
            let w1 = exp2(-min(abs(s1.a - s0.a) * 10.0, 24.0));
            let w2 = exp2(-min(abs(s2.a - s0.a) * 10.0, 24.0));
            let w3 = exp2(-min(abs(s3.a - s0.a) * 10.0, 24.0));
            let w4 = exp2(-min(abs(s4.a - s0.a) * 10.0, 24.0));
            let w5 = exp2(-min(abs(s5.a - s0.a) * 10.0, 24.0)) * 0.65;
            let w6 = exp2(-min(abs(s6.a - s0.a) * 10.0, 24.0)) * 0.65;
            let w7 = exp2(-min(abs(s7.a - s0.a) * 10.0, 24.0)) * 0.65;
            let w8 = exp2(-min(abs(s8.a - s0.a) * 10.0, 24.0)) * 0.65;
            let inv_w_sum = 1.0 / max(2.4 + w1 + w2 + w3 + w4 + w5 + w6 + w7 + w8, 1e-4);
            let bi_col = max((s0 * 2.4 + s1 * w1 + s2 * w2 + s3 * w3 + s4 * w4 + s5 * w5 + s6 * w6 + s7 * w7 + s8 * w8) * inv_w_sum, vec4<f32>(0.0));
            var peak_soft = 1.0;
            if (bi_col.a < 0.72 && z <= 0.00001) {
                let d_l = textureLoad(scene_depth, clamp(px + vec2<i32>(-2, 0), vec2<i32>(0), full_max), 0);
                let d_r = textureLoad(scene_depth, clamp(px + vec2<i32>( 2, 0), vec2<i32>(0), full_max), 0);
                let d_u = textureLoad(scene_depth, clamp(px + vec2<i32>(0, -2), vec2<i32>(0), full_max), 0);
                let d_d = textureLoad(scene_depth, clamp(px + vec2<i32>(0,  2), vec2<i32>(0), full_max), 0);
                let sil_edge = select(0.0, 1.0, (d_l > 0.00001 || d_r > 0.00001 || d_u > 0.00001 || d_d > 0.00001));
                peak_soft = mix(1.0, 0.86, sil_edge * (1.0 - smoothstep(0.18, 0.72, bi_col.a)));
            }
            let solid_a = mix(bi_col.a, 1.0, smoothstep(0.62, 0.90, bi_col.a));
            let final_a = saturate(solid_a * peak_soft);
            let solid_scale = select(1.0, final_a / max(bi_col.a, 1e-4), bi_col.a > 0.01);
            out_col = vec4<f32>(max(bi_col.rgb * solid_scale, vec3<f32>(0.0)), final_a);
        }
    }
    if (z > 0.00001 && out_col.a < 0.05 && u.sun_dir.y > 0.06 && u.sun_dir.w > 0.14) {
        // Unified drifting cloud shadows projected onto terrain, trees, rocks & buildings (matches water shadows).
        let ndc = vec2<f32>(input.uv.x * 2.0 - 1.0, 1.0 - input.uv.y * 2.0);
        let wh = u.inv_view_projection * vec4<f32>(ndc, z, 1.0);
        if (wh.w > 1e-4) {
            let world_pos = wh.xyz / max(wh.w, 1e-4);
            let to_w = world_pos - u.eye.xyz;
            let dist2 = dot(to_w, to_w);
            let dist = dist2 * inverseSqrt(max(dist2, 1e-12));
            let dist_fade = select(1.0 - smoothstep(420.0, 2100.0, dist), 0.0, dist2 >= 2100.0 * 2100.0);
            let bottom_y = u.layer.x;
            if (dist_fade > 0.01 && world_pos.y < bottom_y) {
                let sdir_l2 = dot(u.sun_dir.xyz, u.sun_dir.xyz);
    let sdir = select(vec3<f32>(0.0, 1.0, 0.0), u.sun_dir.xyz * inverseSqrt(max(sdir_l2, 1e-8)), sdir_l2 > 1e-8);
                let t_hit = (bottom_y - world_pos.y) / max(sdir.y, 0.08);
                let cloud_xz = world_pos.xz + sdir.xz * min(t_hit, 7000.0);
                let wind_t = u.anim.x * u.anim.y;
                let drift = vec2<f32>(wind_t * 8.0, wind_t * 3.5);
                let w_cov = textureSampleLevel(weather_tex, linear_samp, fract((cloud_xz + drift) * 0.00014 + vec2<f32>(1.0)), 0.0).r;
                let global_cov = saturate(u.layer.z);
                let occ = smoothstep(0.36, 0.86, w_cov * smoothstep(0.0, 0.92, global_cov) * 1.35) * smoothstep(0.0, 0.08, global_cov);
                let shadow_a = occ * dist_fade * smoothstep(0.06, 0.22, sdir.y) * 0.26;
                let shadow_tint = clamp(u.ambient_color.rgb * 0.24 + vec3<f32>(0.01, 0.02, 0.05), vec3<f32>(0.0), vec3<f32>(0.18));
                out_col = vec4<f32>(shadow_tint * shadow_a, shadow_a);
            }
        }
    }

    // Screen-space crepuscular shafts from live cloud gaps (12 dithered taps, softened when Raywatcher GodRaysGpu is active).
    let sun_vis = u.sun_screen.z * u.sun_screen.w;
    if (sun_vis > 0.01) {
        let sun_uv = u.sun_screen.xy;
        if (all(sun_uv >= vec2<f32>(-0.5)) && all(sun_uv <= vec2<f32>(1.5))) {
        let to_sun = sun_uv - input.uv;
        let dist2 = dot(to_sun, to_sun);
        if (dist2 > 0.000025 && dist2 < 0.8464) {
            let dist = sqrt(max(dist2, 0.0));
            let dither = fract(52.9829189 * fract(0.06711056 * input.pos.x + 0.00583715 * input.pos.y));
            let step_uv = to_sun * 0.065;
            var shaft_sum = 0.0;
            var decay = 1.0;
            var cur_uv = input.uv + step_uv * dither;
            for (var i = 0; i < 12; i = i + 1) {
                if (all(cur_uv >= vec2<f32>(0.0)) && all(cur_uv <= vec2<f32>(1.0))) {
                    let ca = textureSampleLevel(cloud_tex, linear_samp, cur_uv, 0.0).a;
                    // Transmittance open gap through cloud fringes drives crisp shafts.
                    shaft_sum += (1.0 - ca) * decay;
                }
                cur_uv += step_uv;
                decay *= 0.91;
            }
            let radial = (1.0 - smoothstep(0.0, 0.92, dist));
            let edge_boost = select(0.06, 0.58, z <= 0.00001);
            let shaft_strength = (shaft_sum * (1.0 / 12.0)) * radial * radial * sun_vis * edge_boost * 0.24;
            let shaft_tint = mix(u.fog_color.rgb, clamp(u.sun_color.rgb * u.sun_color.w, vec3<f32>(0.35), vec3<f32>(1.8)), 0.72);
            out_col = vec4<f32>(out_col.rgb + shaft_tint * shaft_strength, out_col.a);
        }
        }
    }
    return out_col;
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
        (
            "raywatcher volumetric cloud composite",
            gpu::COMPOSITE_SHADER,
        ),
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
        assert_eq!(
            resolution_extent((1920, 1080), CloudQuality::Low),
            (480, 270)
        );
        assert_eq!(
            resolution_extent((1920, 1080), CloudQuality::Medium),
            (640, 360)
        );
        assert_eq!(
            resolution_extent((1920, 1080), CloudQuality::High),
            (960, 540)
        );
    }

    #[test]
    fn dual_lobe_phase_peaks_toward_the_sun() {
        let forward = dual_lobe_hg(0.98, 0.78, -0.28, 0.72);
        let side = dual_lobe_hg(0.0, 0.78, -0.28, 0.72);
        let back = dual_lobe_hg(-0.98, 0.78, -0.28, 0.72);
        assert!(forward > side * 4.0);
        assert!(back > side * 0.5);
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
}
