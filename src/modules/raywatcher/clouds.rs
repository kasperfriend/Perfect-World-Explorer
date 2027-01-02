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

/// Volumetric cloud renderer implementation.
/// - `Style1`: Faithful port of `evroon/bevy-volumetric-clouds` (Horizon Zero Dawn + Frostbite).
/// - `Style2`: Faithful port of `joshbrew/webgpu_realtime_clouds` (`roundedCloudBody` + Beer-Powder).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum CloudStyle {
    /// Style 1: Bevy volumetric clouds (Horizon Zero Dawn + Frostbite).
    #[default]
    Style1,
    /// Style 2: WebGPU realtime clouds (`roundedCloudBody` convective banks & anvils).
    Style2,
}

impl CloudStyle {
    pub const ALL: [CloudStyle; 2] = [Self::Style1, Self::Style2];

    pub fn label(self) -> &'static str {
        match self {
            Self::Style1 => "Style 1 (Bevy / Horizon Zero Dawn)",
            Self::Style2 => "Style 2 (WebGPU Realtime Clouds)",
        }
    }

    pub fn token(self) -> &'static str {
        match self {
            Self::Style1 => "style1",
            Self::Style2 => "style2",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "style1" | "style_1" | "1" | "bevy" | "hzd" => Some(Self::Style1),
            "style2" | "style_2" | "2" | "webgpu" | "rounded" => Some(Self::Style2),
            _ => None,
        }
    }

    pub fn index(self) -> f32 {
        match self {
            Self::Style1 => 0.0,
            Self::Style2 => 1.0,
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
// Style 1 (Bevy / Horizon Zero Dawn) tweak ranges
pub const BASE_SCALE_RANGE: (f32, f32) = (0.4, 4.0);
pub const DETAIL_SCALE_RANGE: (f32, f32) = (8.0, 80.0);
pub const DETAIL_STRENGTH_RANGE: (f32, f32) = (0.0, 0.8);
pub const EDGE_SOFTNESS_RANGE: (f32, f32) = (0.01, 0.45);
pub const BOTTOM_SOFTNESS_RANGE: (f32, f32) = (0.02, 0.75);
pub const SCATTERING_LERP_RANGE: (f32, f32) = (0.0, 1.0);
// Style 2 (WebGPU Realtime Clouds) tweak ranges
pub const PUFF_SCALE_RANGE: (f32, f32) = (0.4, 2.5);
pub const FLUFF_FACTOR_RANGE: (f32, f32) = (0.2, 2.5);
pub const DEFINITION_RANGE: (f32, f32) = (0.0, 1.5);
pub const SPARSITY_RANGE: (f32, f32) = (0.0, 1.0);
pub const ANVIL_AMOUNT_RANGE: (f32, f32) = (0.0, 1.0);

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
    const BEVY_ATLAS_SIZE: u32 = 512;
    const BEVY_WORLEY_SIZE: u32 = 32;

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
        /// Style 1 (Bevy): `x` base_scale, `y` detail_scale, `z` detail_strength, `w` edge_softness
        bevy_params: [f32; 4],
        /// `x` bevy_bottom_softness, `y` wgpu_puff_scale, `z` wgpu_fluff_factor, `w` wgpu_definition
        style_params: [f32; 4],
        /// `x` style_index (0=Style1, 1=Style2), `y` wgpu_sparsity, `z` wgpu_anvil_amount, `w` bevy_scattering_lerp
        extra_params: [f32; 4],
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
        bevy_atlas_view: wgpu::TextureView,
        bevy_worley_view: wgpu::TextureView,
        sampler: wgpu::Sampler,
        noise_baked: bool,
        shape_bake_pipeline: wgpu::ComputePipeline,
        detail_bake_pipeline: wgpu::ComputePipeline,
        weather_bake_pipeline: wgpu::ComputePipeline,
        bevy_atlas_bake_pipeline: wgpu::ComputePipeline,
        bevy_worley_bake_pipeline: wgpu::ComputePipeline,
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
            let bevy_atlas_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("raywatcher bevy cloud atlas 2d"),
                size: wgpu::Extent3d {
                    width: BEVY_ATLAS_SIZE,
                    height: BEVY_ATLAS_SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let bevy_atlas_view = bevy_atlas_tex.create_view(&Default::default());
            let bevy_worley_view = make_3d("raywatcher bevy cloud worley 3d", BEVY_WORLEY_SIZE);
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
            let bevy_atlas_bake_pipeline = make_compute(
                "raywatcher bevy cloud atlas bake",
                &weather_bake_layout,
                &noise_module,
                "bake_bevy_atlas",
            );
            let bevy_worley_bake_pipeline = make_compute(
                "raywatcher bevy cloud worley bake",
                &detail_bake_layout,
                &noise_module,
                "bake_bevy_worley",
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
                            view_dimension: wgpu::TextureViewDimension::D3,
                            multisampled: false,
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
                bevy_atlas_view,
                bevy_worley_view,
                sampler,
                noise_baked: false,
                shape_bake_pipeline,
                detail_bake_pipeline,
                weather_bake_pipeline,
                bevy_atlas_bake_pipeline,
                bevy_worley_bake_pipeline,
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
            let bevy_atlas_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raywatcher bevy cloud atlas bake bg"),
                layout: &self.weather_bake_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.bevy_atlas_view),
                }],
            });
            let bevy_worley_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raywatcher bevy cloud worley bake bg"),
                layout: &self.detail_bake_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.bevy_worley_view),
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

                pass.set_pipeline(&self.bevy_atlas_bake_pipeline);
                pass.set_bind_group(0, &bevy_atlas_bg, &[]);
                pass.dispatch_workgroups(BEVY_ATLAS_SIZE / 8, BEVY_ATLAS_SIZE / 8, 1);

                pass.set_pipeline(&self.bevy_worley_bake_pipeline);
                pass.set_bind_group(0, &bevy_worley_bg, &[]);
                pass.dispatch_workgroups(
                    BEVY_WORLEY_SIZE / 4,
                    BEVY_WORLEY_SIZE / 4,
                    BEVY_WORLEY_SIZE / 4,
                );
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
                bevy_params: [
                    settings
                        .volumetric_clouds_base_scale
                        .clamp(BASE_SCALE_RANGE.0, BASE_SCALE_RANGE.1),
                    settings
                        .volumetric_clouds_detail_scale
                        .clamp(DETAIL_SCALE_RANGE.0, DETAIL_SCALE_RANGE.1),
                    settings
                        .volumetric_clouds_detail_strength
                        .clamp(DETAIL_STRENGTH_RANGE.0, DETAIL_STRENGTH_RANGE.1),
                    settings
                        .volumetric_clouds_edge_softness
                        .clamp(EDGE_SOFTNESS_RANGE.0, EDGE_SOFTNESS_RANGE.1),
                ],
                style_params: [
                    settings
                        .volumetric_clouds_bottom_softness
                        .clamp(BOTTOM_SOFTNESS_RANGE.0, BOTTOM_SOFTNESS_RANGE.1),
                    settings
                        .volumetric_clouds_puff_scale
                        .clamp(PUFF_SCALE_RANGE.0, PUFF_SCALE_RANGE.1),
                    settings
                        .volumetric_clouds_fluff_factor
                        .clamp(FLUFF_FACTOR_RANGE.0, FLUFF_FACTOR_RANGE.1),
                    settings
                        .volumetric_clouds_definition
                        .clamp(DEFINITION_RANGE.0, DEFINITION_RANGE.1),
                ],
                extra_params: [
                    settings.volumetric_clouds_style.index(),
                    settings
                        .volumetric_clouds_sparsity
                        .clamp(SPARSITY_RANGE.0, SPARSITY_RANGE.1),
                    settings
                        .volumetric_clouds_anvil_amount
                        .clamp(ANVIL_AMOUNT_RANGE.0, ANVIL_AMOUNT_RANGE.1),
                    settings
                        .volumetric_clouds_scattering_lerp
                        .clamp(SCATTERING_LERP_RANGE.0, SCATTERING_LERP_RANGE.1),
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
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(&self.bevy_atlas_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(&self.bevy_worley_view),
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

// --- Faithful port of evroon/bevy-volumetric-clouds common.wgsl noise bakers ---
fn bevy_hash13(p3_in: vec3<f32>) -> f32 {
    var p3 = fract(p3_in * 1031.1031);
    p3 += dot(p3, p3.yzx + 19.19);
    return fract((p3.x + p3.y) * p3.z);
}

fn bevy_value_hash(p3_in: vec3<f32>) -> f32 {
    var p3 = fract(p3_in * 0.1031);
    p3 += dot(p3, p3.yzx + 19.19);
    return fract((p3.x + p3.y) * p3.z);
}

fn bevy_wrap3(p: vec3<f32>, tile: f32) -> vec3<f32> {
    let t = max(tile, 1.0);
    return ((p % vec3<f32>(t)) + vec3<f32>(t)) % vec3<f32>(t);
}

fn bevy_hash_based_noise(x: vec3<f32>, tile: f32) -> f32 {
    let p = floor(x);
    var f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    let c000 = bevy_value_hash(bevy_wrap3(p, tile));
    let c100 = bevy_value_hash(bevy_wrap3(p + vec3<f32>(1.0, 0.0, 0.0), tile));
    let c010 = bevy_value_hash(bevy_wrap3(p + vec3<f32>(0.0, 1.0, 0.0), tile));
    let c110 = bevy_value_hash(bevy_wrap3(p + vec3<f32>(1.0, 1.0, 0.0), tile));
    let c001 = bevy_value_hash(bevy_wrap3(p + vec3<f32>(0.0, 0.0, 1.0), tile));
    let c101 = bevy_value_hash(bevy_wrap3(p + vec3<f32>(1.0, 0.0, 1.0), tile));
    let c011 = bevy_value_hash(bevy_wrap3(p + vec3<f32>(0.0, 1.0, 1.0), tile));
    let c111 = bevy_value_hash(bevy_wrap3(p + vec3<f32>(1.0, 1.0, 1.0), tile));
    return mix(
        mix(mix(c000, c100, f.x), mix(c010, c110, f.x), f.y),
        mix(mix(c001, c101, f.x), mix(c011, c111, f.x), f.y),
        f.z,
    );
}

fn bevy_voronoi(x: vec3<f32>, tile: f32) -> f32 {
    let p = floor(x);
    let f = fract(x);
    var res = 100.0;
    for (var k: i32 = -1; k <= 1; k = k + 1) {
        for (var j: i32 = -1; j <= 1; j = j + 1) {
            for (var i: i32 = -1; i <= 1; i = i + 1) {
                let b = vec3<f32>(f32(i), f32(j), f32(k));
                let cc = bevy_wrap3(p + b, tile);
                let r = b - f + vec3<f32>(bevy_hash13(cc));
                let d = dot(r, r);
                res = min(res, d);
            }
        }
    }
    return clamp(1.0 - res, 0.0, 1.0);
}

fn bevy_tilable_voronoi(p: vec3<f32>, octaves: i32, freq_in: f32) -> f32 {
    var freq = freq_in;
    var amp = 1.0;
    var noise = 0.0;
    var w = 0.0;
    let max_oct = min(octaves, 5);
    for (var i: i32 = 0; i < max_oct; i = i + 1) {
        noise += amp * bevy_voronoi(p * freq, freq);
        freq *= 2.0;
        w += amp;
        amp *= 0.5;
    }
    return noise / max(w, 1e-6);
}

fn bevy_tilable_perlin_fbm(p: vec3<f32>, octaves: i32, freq_in: f32) -> f32 {
    var freq = freq_in;
    var amp = 1.0;
    var noise = 0.0;
    var w = 0.0;
    let max_oct = min(octaves, 6);
    for (var i: i32 = 0; i < max_oct; i = i + 1) {
        noise += amp * bevy_hash_based_noise(p * freq, freq);
        freq *= 2.0;
        w += amp;
        amp *= 0.5;
    }
    return noise / max(w, 1e-6);
}

@compute @workgroup_size(8, 8, 1)
fn bake_bevy_atlas(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(out_2d);
    if (any(gid.xy >= dims)) { return; }
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / max(vec2<f32>(dims), vec2<f32>(1.0));
    let coord = vec3<f32>(uv, 0.5);
    let mfbm = 0.9;
    let mvor = 0.7;
    let r = mix(1.0, bevy_tilable_perlin_fbm(coord, 7, 4.0), mfbm)
        * mix(1.0, bevy_tilable_voronoi(coord, 8, 9.0), mvor);
    let g_raw = 0.625 * bevy_tilable_voronoi(coord, 3, 15.0)
        + 0.250 * bevy_tilable_voronoi(coord, 3, 19.0)
        + 0.125 * bevy_tilable_voronoi(coord, 3, 23.0)
        - 1.0;
    // Remap signed G into [0,1] for Rgba8Unorm storage (decoded in shader via g - 0.5).
    let g = clamp(g_raw + 0.5, 0.0, 1.0);
    let b = clamp(1.0 - bevy_tilable_voronoi(coord + vec3<f32>(0.5), 6, 9.0), 0.0, 1.0);
    textureStore(out_2d, vec2<i32>(gid.xy), vec4<f32>(clamp(r, 0.0, 1.0), g, b, 1.0));
}

@compute @workgroup_size(4, 4, 4)
fn bake_bevy_worley(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(out_3d);
    if (any(gid >= dims)) { return; }
    let coord = (vec3<f32>(gid) + vec3<f32>(0.5)) / max(vec3<f32>(dims), vec3<f32>(1.0));
    let r = bevy_tilable_voronoi(coord, 5, 3.0);
    let g = bevy_tilable_voronoi(coord, 4, 8.0);
    let b = bevy_tilable_voronoi(coord, 4, 16.0);
    let c = clamp(1.0 - (r + g * 0.5 + b * 0.25) / 1.75, 0.0, 1.0);
    textureStore(out_3d, vec3<i32>(gid), vec4<f32>(c, c, c, 1.0));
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
    bevy_params: vec4<f32>,
    style_params: vec4<f32>,
    extra_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: CloudUniforms;
@group(0) @binding(1) var shape_tex: texture_3d<f32>;
@group(0) @binding(2) var detail_tex: texture_3d<f32>;
@group(0) @binding(3) var weather_tex: texture_2d<f32>;
@group(0) @binding(4) var linear_samp: sampler;
@group(0) @binding(5) var depth_tex: texture_depth_2d;
@group(0) @binding(6) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var bevy_atlas_tex: texture_2d<f32>;
@group(0) @binding(8) var bevy_worley_tex: texture_3d<f32>;

const PI: f32 = 3.14159265;
const BEVY_PLANET_RADIUS: f32 = 6371000.0;

fn linearstep(s: f32, e: f32, v: f32) -> f32 {
    return clamp((v - s) / max(e - s, 1e-6), 0.0, 1.0);
}

fn linearstep0(e: f32, v: f32) -> f32 {
    return clamp(v / max(e, 1e-6), 0.0, 1.0);
}

fn remap(v: f32, s: f32, e: f32) -> f32 {
    return (v - s) / max(e - s, 1e-6);
}

fn hash13_bevy(p3_in: vec3<f32>) -> f32 {
    var p3 = fract(p3_in * 1031.1031);
    p3 += dot(p3, p3.yzx + 19.19);
    return fract((p3.x + p3.y) * p3.z);
}

fn henyey_greenstein_bevy(ray_dot_sun: f32, g: f32) -> f32 {
    let g_sq = g * g;
    let denom = max(1.0 + g_sq - 2.0 * g * ray_dot_sun, 1e-4);
    return (1.0 - g_sq) / pow(denom, 1.5);
}

// ============================================================================
// STYLE 1: Faithful port of evroon/bevy-volumetric-clouds (HZD + Frostbite)
// ============================================================================
// Exact ray-sphere intersection from camera position `oc` (relative to planet center).
fn bevy_sphere_roots(oc: vec3<f32>, rd: vec3<f32>, radius: f32) -> vec2<f32> {
    let b = dot(oc, rd);
    let c = dot(oc, oc) - radius * radius;
    let disc = b * b - c;
    if (disc < 0.0) {
        return vec2<f32>(-1.0, -1.0);
    }
    let sq = sqrt(disc);
    return vec2<f32>(-b - sq, -b + sq);
}

// World-anchored curved height fraction (never shifts with camera altitude).
fn bevy_norm_height(world_pos: vec3<f32>, eye_xz: vec2<f32>) -> f32 {
    let bottom_h = u.layer.x;
    let top_h = u.layer.y;
    let h = max(top_h - bottom_h, 1.0);
    let dx = world_pos.x - eye_xz.x;
    let dz = world_pos.z - eye_xz.y;
    let drop = min((dx * dx + dz * dz) / (2.0 * BEVY_PLANET_RADIUS), 2000.0);
    return (world_pos.y + drop - bottom_h) / h;
}

fn bevy_cloud_map_base(p: vec3<f32>, nh: f32) -> f32 {
    let base_scale = max(u.bevy_params.x, 0.1);
    let uv = p.xz * (0.00018 * base_scale);
    let cloud_raw = textureSampleLevel(bevy_atlas_tex, linear_samp, uv, 0.0).rgb;
    let n = nh * nh * (cloud_raw.b * 0.45) + pow(max(1.0 - nh, 0.0), 8.0) * 0.55;
    // Remap cleanly so sky stays open between cloud banks (never solid overcast wall).
    return clamp((cloud_raw.r - n * 0.65) * 1.35, 0.0, 1.0);
}

fn bevy_cloud_map_detail(position: vec3<f32>) -> f32 {
    let base_scale = max(u.bevy_params.x, 0.1);
    let detail_scale = max(u.bevy_params.y, 1.0);
    let uvw = position * (0.000045 * base_scale * detail_scale);
    return textureSampleLevel(bevy_worley_tex, linear_samp, uvw, 0.0).r;
}

fn bevy_cloud_gradient(nh: f32) -> f32 {
    return linearstep(0.0, 0.12, nh) * (1.0 - linearstep(0.75, 1.0, nh));
}

fn bevy_density(world_pos: vec3<f32>, eye_xz: vec2<f32>, wind_xz: vec2<f32>) -> f32 {
    let nh = bevy_norm_height(world_pos, eye_xz);
    if (nh <= 0.001 || nh >= 0.999) { return 0.0; }
    let ps = vec3<f32>(world_pos.x - wind_xz.x, world_pos.y, world_pos.z - wind_xz.y);
    var m = bevy_cloud_map_base(ps, nh) * bevy_cloud_gradient(nh);
    let d_str = smoothstep(1.0, 0.45, m);
    if (d_str > 0.0) {
        m -= bevy_cloud_map_detail(ps) * d_str * u.bevy_params.z;
    }
    let edge_soft = max(u.bevy_params.w, 0.01);
    let bot_soft = max(u.style_params.x, 0.02);
    let cov_thresh = 1.0 - clamp(u.layer.z, 0.0, 1.0);
    m = smoothstep(0.0, edge_soft, m - cov_thresh * 0.72);
    m *= linearstep0(bot_soft, nh);
    let dens = max(u.layer.w, 0.0) * 0.012;
    return clamp(m * dens, 0.0, 1.0);
}

fn bevy_shadow(origin: vec3<f32>, sun_dir: vec3<f32>, eye_xz: vec2<f32>, wind_xz: vec2<f32>) -> f32 {
    var step_size = 24.0;
    var dist = step_size * 0.5;
    var tr = 1.0;
    let steps = max(i32(u.config.y), 1);
    for (var s: i32 = 0; s < steps; s = s + 1) {
        let pos = origin + sun_dir * dist;
        if (bevy_norm_height(pos, eye_xz) > 1.0) { return tr; }
        let d = bevy_density(pos, eye_xz, wind_xz);
        tr *= exp(-d * step_size);
        step_size *= 1.3;
        dist += step_size;
    }
    return tr;
}

fn bevy_raymarch(eye: vec3<f32>, ray_dir: vec3<f32>, max_dist: f32) -> vec4<f32> {
    let bottom_h = u.layer.x;
    let top_h = u.layer.y;
    let oc = vec3<f32>(0.0, eye.y + BEVY_PLANET_RADIUS, 0.0);
    let r_bot = BEVY_PLANET_RADIUS + bottom_h;
    let r_top = BEVY_PLANET_RADIUS + top_h;
    let bot_roots = bevy_sphere_roots(oc, ray_dir, r_bot);
    let top_roots = bevy_sphere_roots(oc, ray_dir, r_top);

    var t_start = 0.0;
    var t_end = 0.0;
    if (eye.y < bottom_h) {
        // Below cloud deck: only march upward rays between bottom and top shell.
        if (ray_dir.y <= 0.005 || top_roots.y <= 0.0) {
            return vec4<f32>(0.0, 0.0, 0.0, 0.0);
        }
        t_start = max(bot_roots.y, 0.0);
        t_end = top_roots.y;
    } else if (eye.y <= top_h) {
        // Inside cloud deck: fly right through clouds in every direction!
        t_start = 0.0;
        if (bot_roots.x > 0.0) {
            t_end = bot_roots.x;
        } else {
            t_end = max(top_roots.y, 0.0);
        }
    } else {
        // Above cloud deck: only march rays that enter the top shell from above.
        if (top_roots.x < 0.0) {
            return vec4<f32>(0.0, 0.0, 0.0, 0.0);
        }
        t_start = top_roots.x;
        t_end = select(top_roots.y, bot_roots.x, bot_roots.x > top_roots.x);
    }

    t_start = max(t_start, 0.0);
    t_end = min(t_end, max_dist);
    if (t_start >= t_end) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }

    let time = u.anim.x;
    let wind_speed = u.anim.y;
    let wind_xz = vec2<f32>(-1.1, 2.3) * (time * wind_speed * 14.0);
    let steps = max(i32(u.config.x), 8);
    let step_len = (t_end - t_start) / f32(steps);
    let jitter = hash13_bevy(ray_dir + vec3<f32>(fract(time)));
    var t = t_start + step_len * jitter;

    let sd_l2 = dot(u.sun_dir.xyz, u.sun_dir.xyz);
    let sun_dir = select(vec3<f32>(0.0, 1.0, 0.0), u.sun_dir.xyz * inverseSqrt(max(sd_l2, 1e-8)), sd_l2 > 1e-8);
    let daylight = max(u.sun_dir.w, 0.08);
    let sun_col = clamp(u.sun_color.rgb * max(u.sun_color.w, 0.0), vec3<f32>(0.0), vec3<f32>(2.4)) * 1.25;
    let amb_top = mix(u.ambient_color.rgb, vec3<f32>(0.78, 0.88, 1.05) * daylight, 0.65);
    let amb_bot = mix(u.ambient_color.rgb * 0.55, vec3<f32>(0.24, 0.38, 0.54) * daylight, 0.65);

    let ray_dot_sun = dot(ray_dir, sun_dir);
    let fwd_g = clamp(0.8 * u.anim.z, 0.0, 0.90);
    let scattering = mix(
        henyey_greenstein_bevy(ray_dot_sun, fwd_g),
        henyey_greenstein_bevy(ray_dot_sun, -0.2),
        u.extra_params.w,
    ) * (1.0 / (4.0 * PI));

    var scattered = vec3<f32>(0.0);
    var tr = 1.0;
    var first_dist = max_dist;
    for (var s: i32 = 0; s < steps; s = s + 1) {
        let wp = eye + ray_dir * t;
        let d = bevy_density(wp, eye.xz, wind_xz);
        if (d > 0.0001) {
            first_dist = min(first_dist, t);
            let nh = clamp(bevy_norm_height(wp, eye.xz), 0.0, 1.0);
            let amb = mix(amb_bot, amb_top, nh);
            let sh = bevy_shadow(wp, sun_dir, eye.xz, wind_xz);
            let sc = d * (amb + sun_col * (min(scattering * 4.0, 2.2) + 0.35) * sh);
            let dt = exp(-d * step_len);
            let integ = sc * (1.0 - dt) / max(d, 1e-6);
            scattered += tr * integ;
            tr *= dt;
            if (tr <= 0.04) { break; }
        }
        t += step_len;
        if (t > t_end) { break; }
    }
    if (tr >= 0.999) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let outside_slab = eye.y < bottom_h || eye.y > top_h;
    let horizon_fade = select(1.0, smoothstep(0.012, 0.16, abs(ray_dir.y)), outside_slab);
    let dist_fog = 1.0 - exp(-0.00010 * first_dist);
    let haze_mix = clamp(max(dist_fog * 0.85, (1.0 - horizon_fade) * 0.78), 0.0, 0.92);
    let alpha = saturate((1.0 - tr) * horizon_fade);
    let fog_col = max(u.fog_color.rgb, vec3<f32>(0.0));
    let rgb = clamp(mix(scattered, fog_col * (1.0 - tr), haze_mix) * horizon_fade, vec3<f32>(0.0), vec3<f32>(4.0));
    return vec4<f32>(rgb, alpha);
}

// ============================================================================
// STYLE 2: Faithful port of joshbrew/webgpu_realtime_clouds
//          (cloudFields.wgsl roundedCloudBody + cloudCommon.wgsl lighting)
// ============================================================================
fn wgpu_contrast01(x: f32, c: f32) -> f32 {
    return clamp((x - 0.5) * c + 0.5, 0.0, 1.0);
}

fn wgpu_ridge01(x: f32) -> f32 {
    return 1.0 - abs(x * 2.0 - 1.0);
}

fn wgpu_cell_rand(cell: vec2<f32>, off: f32) -> f32 {
    var p = vec3<f32>(cell.x + off, cell.y - off * 0.73, cell.x * 0.37 + cell.y * 0.61 + off);
    p = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.x + p.y) * p.z);
}

fn wgpu_ellipsoid(p: vec3<f32>, center: vec3<f32>, radius: vec3<f32>) -> f32 {
    let q = (p - center) / max(radius, vec3<f32>(1.0));
    return 1.0 - length(q);
}

fn wgpu_soft_union(a: f32, b: f32) -> f32 {
    let k = 0.24;
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(a, b, h) + k * h * (1.0 - h);
}

fn wgpu_cloud_phase(cos_angle: f32, silver: f32) -> f32 {
    let g_fwd = clamp(0.76 * silver, 0.0, 0.90);
    let g_back = -0.25;
    let hg_f = (1.0 - g_fwd * g_fwd) / (4.0 * PI * pow(max(1.0 + g_fwd * g_fwd - 2.0 * g_fwd * cos_angle, 1e-4), 1.5));
    let hg_b = (1.0 - g_back * g_back) / (4.0 * PI * pow(max(1.0 + g_back * g_back - 2.0 * g_back * cos_angle, 1e-4), 1.5));
    return mix(hg_b, hg_f, 0.68);
}

fn wgpu_beer_powder(od: f32, cos_angle: f32) -> f32 {
    let beer = exp(-max(od, 0.0));
    let powder = 1.0 - exp(-max(od, 0.0) * 2.2);
    let fwd = clamp(0.5 + 0.5 * cos_angle, 0.0, 1.0);
    return beer * (1.0 + powder * mix(0.35, 1.05, fwd));
}

fn wgpu_rounded_cloud_density(p: vec3<f32>, detailed: bool) -> f32 {
    let bottom_y = u.layer.x;
    let top_y = u.layer.y;
    let layer_h = max(top_y - bottom_y, 80.0);
    let ph = clamp((p.y - bottom_y) / layer_h, 0.0, 1.0);
    if (ph <= 0.002 || ph >= 0.998) { return 0.0; }

    let time = u.anim.x;
    let wind = u.anim.y;
    let wind_off = vec2<f32>(time * wind * 22.0, time * wind * 9.5);
    let puff_scale = max(u.style_params.y, 0.35);
    let fluff = max(u.style_params.z, 0.2);
    let definition = max(u.style_params.w, 0.0);
    let sparsity = clamp(u.extra_params.y, 0.0, 1.0);
    let anvil_amt = clamp(u.extra_params.z, 0.0, 1.0);

    let cell_size = layer_h * 2.25 * puff_scale;
    let cell_id = floor((p.xz + wind_off) / cell_size);

    let s_uv = (p + vec3<f32>(wind_off.x, 0.0, wind_off.y)) / (layer_h * 2.4);
    let shape = textureSampleLevel(shape_tex, linear_samp, s_uv, 0.0);
    let fbm = dot(shape.gba, vec3<f32>(0.625, 0.25, 0.125));
    let base_shape = wgpu_contrast01(shape.r, 1.24 + definition * 0.38);
    let shelf_shape = clamp((base_shape - fbm * 0.72) / max(1.0 - fbm * 0.72, 0.08), 0.0, 1.0);

    var erosion = 0.0;
    if (detailed) {
        let d_uv = (p + vec3<f32>(wind_off.x * 1.1, 0.0, wind_off.y * 1.1)) / (layer_h * 0.78);
        let det = textureSampleLevel(detail_tex, linear_samp, d_uv, 0.0).rgb;
        let det_mid = dot(det, vec3<f32>(0.42, 0.34, 0.24));
        let scallop_sig = mix(max(max(det.r, det.g), det.b), 1.0 - min(min(det.r, det.g), det.b), 0.42);
        let valley = pow(max(1.0 - wgpu_ridge01(wgpu_contrast01(scallop_sig, 2.4)), 0.0), 1.35);
        erosion = det_mid * 0.10 + valley * mix(0.08, 0.20, clamp(definition, 0.0, 1.0));
    }

    let structure = (shelf_shape - 0.22) * 0.55 + (fbm - 0.5) * 0.20;
    var best_fine = 0.0;

    for (var cz: i32 = -1; cz <= 1; cz = cz + 1) {
        for (var cx: i32 = -1; cx <= 1; cx = cx + 1) {
            let id = cell_id + vec2<f32>(f32(cx), f32(cz));
            let r0 = wgpu_cell_rand(id, 3.1);
            let r1 = wgpu_cell_rand(id, 17.3);
            let r2 = wgpu_cell_rand(id, 41.7);
            let mat_cxz = (id + vec2<f32>(0.5) + (vec2<f32>(r0, r1) - vec2<f32>(0.5)) * 0.42) * cell_size;
            let cxz = mat_cxz - wind_off;
            let w_uv = mat_cxz * 0.00018;
            let weather = textureSampleLevel(weather_tex, linear_samp, w_uv, 0.0);

            let cov = clamp(u.layer.z * mix(0.76, 1.0, weather.r) * mix(1.0, 0.68, sparsity), 0.0, 1.0);
            let maturity = smoothstep(r2 - 0.36, r2 + 0.36, cov);
            let presence = maturity * smoothstep(0.0, 0.12, u.layer.z);
            if (presence <= 0.001) { continue; }

            let rel = p.xz - cxz;
            let max_r = cell_size * 0.92;
            if (abs(rel.x) > max_r || abs(rel.y) > max_r) { continue; }

            let col_h = layer_h * mix(0.56, 0.95, r1);
            let base_y = bottom_y + layer_h * 0.07;
            let rad_xz = cell_size * mix(0.28, 0.43, r0);
            let core_ry = min(col_h * 0.24, rad_xz * 0.78);
            let core_c = vec3<f32>(cxz.x, base_y + core_ry * 0.9, cxz.y);
            var local_body = wgpu_ellipsoid(p, core_c, vec3<f32>(rad_xz * 1.18, core_ry, rad_xz * 1.02));

            // 3 staggered tiers x 2 lobes = 6 cauliflower billows + attached buds (fast & sculpted).
            for (var lobe: i32 = 0; lobe < 6; lobe = lobe + 1) {
                let seed = f32(lobe) * 19.71 + 63.2;
                let a = wgpu_cell_rand(id, seed);
                let b = wgpu_cell_rand(id, seed + 7.9);
                let tier = f32(lobe / 2);
                let ang = f32(lobe % 2) * PI + tier * 1.12 + r0 * 6.28318;
                let off = vec2<f32>(cos(ang), sin(ang)) * rad_xz * mix(0.48, 0.78, a);
                let h_rad = rad_xz * mix(0.56, 0.84, b) * clamp(fluff * 0.75 + 0.55, 0.65, 1.35);
                let ry = min(h_rad * mix(0.92, 1.16, a), col_h * 0.26);
                let hy = base_y + col_h * (0.20 + tier * 0.24 + (a - 0.5) * 0.12);
                let head = vec3<f32>(cxz.x + off.x, hy, cxz.y + off.y);
                let hf = wgpu_ellipsoid(p, head, vec3<f32>(h_rad, ry, h_rad * mix(0.86, 1.14, b)));
                local_body = wgpu_soft_union(local_body, hf);

                let bud_r = h_rad * 0.56;
                let bud = head + vec3<f32>(off.x * 0.22, ry * mix(0.36, 0.64, b), off.y * 0.22);
                local_body = wgpu_soft_union(local_body, wgpu_ellipsoid(p, bud, vec3<f32>(bud_r, bud_r * 0.85, bud_r)));
            }

            if (anvil_amt > 0.25 && maturity > 0.35) {
                let spread = 1.0 + anvil_amt * 1.35;
                let cap_c = vec3<f32>(cxz.x + rad_xz * 0.22, base_y + col_h * 0.82, cxz.y);
                let cap_r = vec3<f32>(rad_xz * spread, col_h * 0.11, rad_xz * (spread * 0.88));
                local_body = wgpu_soft_union(local_body, wgpu_ellipsoid(p, cap_c, cap_r));
            }

            let macro_s = local_body * 0.85 + structure;
            let fine_s = macro_s - erosion;
            let interior = smoothstep(0.05, 0.42, local_body + structure * 0.40 - erosion * 0.20)
                * smoothstep(0.20, 1.0, maturity);
            let fine_d = max(smoothstep(-0.025, 0.22, fine_s), interior * 1.25);
            let vol_var = mix(0.65, 1.0, shelf_shape);
            best_fine = max(best_fine, presence * fine_d * vol_var);
        }
    }

    let h_fade = smoothstep(0.0, 0.08, ph) * (1.0 - smoothstep(0.88, 1.0, ph));
    return clamp(best_fine * h_fade * u.layer.w * 0.018, 0.0, 1.0);
}

fn wgpu_raymarch(eye: vec3<f32>, ray_dir: vec3<f32>, max_dist: f32) -> vec4<f32> {
    let bottom_y = u.layer.x;
    let top_y = u.layer.y;
    var t0 = (bottom_y - eye.y) / select(min(ray_dir.y, -1e-4), max(ray_dir.y, 1e-4), ray_dir.y >= 0.0);
    var t1 = (top_y - eye.y) / select(min(ray_dir.y, -1e-4), max(ray_dir.y, 1e-4), ray_dir.y >= 0.0);
    var enter = max(min(t0, t1), 0.0);
    var exit_t = min(max(t0, t1), max_dist);
    if (eye.y < bottom_y && ray_dir.y <= 0.01) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    if (eye.y > top_y && ray_dir.y >= -0.01) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    if (exit_t <= enter) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }

    let steps = max(i32(u.config.x), 8);
    let step_len = (exit_t - enter) / f32(steps);
    let jitter = hash13_bevy(ray_dir + vec3<f32>(fract(u.anim.x * 1.3)));
    var t = enter + step_len * jitter;

    let sd_l2 = dot(u.sun_dir.xyz, u.sun_dir.xyz);
    let sun_dir = select(vec3<f32>(0.0, 1.0, 0.0), u.sun_dir.xyz * inverseSqrt(max(sd_l2, 1e-8)), sd_l2 > 1e-8);
    let daylight = max(u.sun_dir.w, 0.05);
    let sun_col = max(u.sun_color.rgb * max(u.sun_color.w, 0.0), vec3<f32>(0.0)) * 1.5;
    let amb_top = mix(u.ambient_color.rgb, vec3<f32>(0.82, 0.94, 1.15) * daylight, 0.65);
    let amb_bot = mix(u.ambient_color.rgb * 0.55, vec3<f32>(0.24, 0.36, 0.54) * daylight, 0.65);
    let cos_theta = dot(ray_dir, sun_dir);
    let phase = wgpu_cloud_phase(cos_theta, u.anim.z) * 4.2 + 0.36;

    let l_steps = max(i32(u.config.y), 2);
    let l_step_len = max((top_y - bottom_y) * 0.14, 18.0);
    var scattered = vec3<f32>(0.0);
    var tr = 1.0;
    var first_dist = max_dist;
    for (var s: i32 = 0; s < steps; s = s + 1) {
        let wp = eye + ray_dir * t;
        let d = wgpu_rounded_cloud_density(wp, t < max_dist * 0.65);
        if (d > 0.0001) {
            first_dist = min(first_dist, t);
            var od = 0.0;
            for (var ls: i32 = 0; ls < l_steps; ls = ls + 1) {
                let lpos = wp + sun_dir * (l_step_len * (f32(ls) + 0.5));
                od += wgpu_rounded_cloud_density(lpos, false) * l_step_len;
            }
            let light_e = wgpu_beer_powder(od, cos_theta);
            let h_frac = clamp((wp.y - bottom_y) / max(top_y - bottom_y, 1.0), 0.0, 1.0);
            let amb = mix(amb_bot, amb_top, h_frac);
            let lum = amb + sun_col * phase * light_e;
            let dt = exp(-d * step_len);
            scattered += tr * lum * (1.0 - dt);
            tr *= dt;
            if (tr <= 0.03) { break; }
        }
        t += step_len;
        if (t > exit_t) { break; }
    }
    if (tr >= 0.999) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let outside_slab = eye.y < bottom_y || eye.y > top_y;
    let horizon_fade = select(1.0, smoothstep(0.012, 0.16, abs(ray_dir.y)), outside_slab);
    let dist_fog = 1.0 - exp(-0.00010 * first_dist);
    let haze_mix = clamp(max(dist_fog * 0.85, (1.0 - horizon_fade) * 0.78), 0.0, 0.92);
    let alpha = saturate((1.0 - tr) * horizon_fade);
    let fog_col = max(u.fog_color.rgb, vec3<f32>(0.0));
    let rgb = clamp(mix(scattered, fog_col * (1.0 - tr), haze_mix) * horizon_fade, vec3<f32>(0.0), vec3<f32>(4.0));
    return vec4<f32>(rgb, alpha);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cw = u.extents.z;
    let ch = u.extents.w;
    if (gid.x >= cw || gid.y >= ch) { return; }

    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / max(vec2<f32>(f32(cw), f32(ch)), vec2<f32>(1.0));
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    let world_h = u.inv_view_projection * ndc;
    let world_p = world_h.xyz / max(world_h.w, 1e-6);
    let ray_dir = normalize(world_p - u.eye.xyz);
    var max_dist = max(u.anim.w, 14000.0);
    let d_dims = vec2<f32>(textureDimensions(depth_tex));
    let d_px = clamp(vec2<i32>(uv * d_dims), vec2<i32>(0), vec2<i32>(d_dims) - vec2<i32>(1));
    let scene_d = textureLoad(depth_tex, d_px, 0);
    if (scene_d > 0.00001) {
        let s_ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, scene_d, 1.0);
        let s_wh = u.inv_view_projection * s_ndc;
        let s_wp = s_wh.xyz / max(s_wh.w, 1e-6);
        max_dist = min(max_dist, length(s_wp - u.eye.xyz));
    }

    var result = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    if (u.extra_params.x < 0.5) {
        result = bevy_raymarch(u.eye.xyz, ray_dir, max_dist);
    } else {
        result = wgpu_raymarch(u.eye.xyz, ray_dir, max_dist);
    }

    textureStore(out_tex, vec2<i32>(gid.xy), result);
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
    bevy_params: vec4<f32>,
    style_params: vec4<f32>,
    extra_params: vec4<f32>,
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
    let final_h = mix(curr, clamped_hist, hist_weight);
    textureStore(out_history, vec2<i32>(gid.xy), vec4<f32>(clamp(final_h.rgb, vec3<f32>(0.0), vec3<f32>(64.0)), saturate(final_h.a)));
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
    bevy_params: vec4<f32>,
    style_params: vec4<f32>,
    extra_params: vec4<f32>,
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
        let s0 = clamp(textureSampleLevel(cloud_tex, linear_samp, clamp(input.uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0), vec4<f32>(0.0), vec4<f32>(16.0));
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
                let shadow_a = clamp(occ * dist_fade * smoothstep(0.06, 0.22, sdir.y) * 0.26, 0.0, 0.28);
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
            let shaft_tint = mix(max(u.fog_color.rgb, vec3<f32>(0.0)), clamp(u.sun_color.rgb * max(u.sun_color.w, 0.0), vec3<f32>(0.35), vec3<f32>(1.8)), 0.72);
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

    #[test]
    fn cloud_style_round_trips() {
        for s in CloudStyle::ALL {
            assert_eq!(CloudStyle::parse(s.token()), Some(s));
        }
        assert_eq!(CloudStyle::parse("bevy"), Some(CloudStyle::Style1));
        assert_eq!(CloudStyle::parse("webgpu"), Some(CloudStyle::Style2));
        assert_eq!(CloudStyle::parse("unknown"), None);
    }
}
