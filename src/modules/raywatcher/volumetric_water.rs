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

/// GodotOceanWaves 1:1 FFT ocean simulation constants (respecting wgpu default 256-thread limit).
const FFT_MAP_SIZE: u32 = 128;
const FFT_STAGES: u32 = 7;
const FFT_CASCADES: u32 = 3;
const FFT_SPECTRA: u32 = 4;
const FFT_DEPTH: f32 = 20.0;
const FFT_G: f32 = 9.81;

#[derive(Clone, Copy)]
struct FftCascadeConfig {
    tile_x: f32,
    tile_y: f32,
    wind_speed: f32,
    fetch_km: f32,
    swell: f32,
    spread: f32,
    detail: f32,
    whitecap: f32,
    foam_amount: f32,
    seed: [i32; 2],
    wind_angle: f32,
}

/// Exact default cascades from GodotOceanWaves main.tscn (88, 57, 16 m tiles).
const FFT_CASCADE_CONFIGS: [FftCascadeConfig; FFT_CASCADES as usize] = [
    FftCascadeConfig {
        tile_x: 88.0,
        tile_y: 88.0,
        wind_speed: 10.0,
        fetch_km: 150.0,
        swell: 0.8,
        spread: 0.2,
        detail: 1.0,
        whitecap: 0.5,
        foam_amount: 8.0,
        seed: [1234, 5678],
        wind_angle: 0.4126,
    },
    FftCascadeConfig {
        tile_x: 57.0,
        tile_y: 57.0,
        wind_speed: 5.0,
        fetch_km: 150.0,
        swell: 0.8,
        spread: 0.4,
        detail: 1.0,
        whitecap: 0.5,
        foam_amount: 0.0,
        seed: [-4321, 8765],
        wind_angle: 0.4126,
    },
    FftCascadeConfig {
        tile_x: 16.0,
        tile_y: 16.0,
        wind_speed: 20.0,
        fetch_km: 550.0,
        swell: 0.8,
        spread: 0.4,
        detail: 1.0,
        whitecap: 0.25,
        foam_amount: 3.0,
        seed: [9876, -2468],
        wind_angle: 0.4126,
    },
];

fn jonswap_alpha(wind_speed: f32, fetch_m: f32) -> f32 {
    0.076 * (wind_speed * wind_speed / (fetch_m * FFT_G)).powf(0.22)
}

fn jonswap_peak_omega(wind_speed: f32, fetch_m: f32) -> f32 {
    22.0 * (FFT_G * FFT_G / (wind_speed * fetch_m)).powf(1.0 / 3.0)
}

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

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct FftUniforms {
        /// `x` seed.x, `y` seed.y, `z` cascade_index, `w` reserved
        seed_and_cascade: [i32; 4],
        /// `x` tile_x, `y` tile_y, `z` depth, `w` time
        tile_depth_time: [f32; 4],
        /// `x` alpha, `y` peak_frequency, `z` wind_speed, `w` wind_angle
        spectrum: [f32; 4],
        /// `x` swell, `y` detail, `z` spread, `w` reserved
        shape: [f32; 4],
        /// `x` whitecap, `y` foam_grow_rate, `z` foam_decay_rate, `w` reserved
        foam: [f32; 4],
    }

    struct OpticalTarget {
        extent: (u32, u32),
        _tex: wgpu::Texture,
        view: wgpu::TextureView,
        _depth_tex: wgpu::Texture,
        depth_view: wgpu::TextureView,
    }

    impl OpticalTarget {
        fn new(device: &wgpu::Device, extent: (u32, u32)) -> Self {
            let size = wgpu::Extent3d {
                width: extent.0.max(1),
                height: extent.1.max(1),
                depth_or_array_layers: 1,
            };
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("raywatcher volumetric water optical"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let view = tex.create_view(&Default::default());
            let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("raywatcher volumetric water mesh depth"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor {
                aspect: wgpu::TextureAspect::DepthOnly,
                ..Default::default()
            });
            Self {
                extent,
                _tex: tex,
                view,
                _depth_tex: depth_tex,
                depth_view,
            }
        }
    }

    const OCEAN_GRID_N: u32 = 160;

    fn build_ocean_grid_mesh(device: &wgpu::Device) -> (wgpu::Buffer, wgpu::Buffer, u32) {
        use wgpu::util::DeviceExt;
        let n = OCEAN_GRID_N as usize;
        let mut verts: Vec<[f32; 2]> = Vec::with_capacity((n + 1) * (n + 1));
        for z in 0..=n {
            let vz = (z as f32 / n as f32) * 2.0 - 1.0;
            for x in 0..=n {
                let vx = (x as f32 / n as f32) * 2.0 - 1.0;
                // Concentric non-linear density: dense sub-meter quads near camera, sweeping to horizon.
                let rx = vx.signum() * vx.abs().powf(2.15) * 460.0;
                let rz = vz.signum() * vz.abs().powf(2.15) * 460.0;
                verts.push([rx, rz]);
            }
        }
        let mut indices: Vec<u32> = Vec::with_capacity(n * n * 6);
        let stride = (n + 1) as u32;
        for z in 0..n as u32 {
            for x in 0..n as u32 {
                let i0 = z * stride + x;
                let i1 = i0 + 1;
                let i2 = i0 + stride;
                let i3 = i2 + 1;
                indices.push(i0);
                indices.push(i2);
                indices.push(i1);
                indices.push(i1);
                indices.push(i2);
                indices.push(i3);
            }
        }
        let vbuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("raywatcher ocean mesh vertices"),
            contents: bytemuck::cast_slice(&verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ibuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("raywatcher ocean mesh indices"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        (vbuf, ibuf, indices.len() as u32)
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

        fft_initialized: bool,
        fft_uniforms: [wgpu::Buffer; FFT_CASCADES as usize],
        fft_butterfly_pipeline: wgpu::ComputePipeline,
        fft_butterfly_bg: wgpu::BindGroup,
        fft_spectrum_pipeline: wgpu::ComputePipeline,
        fft_spectrum_bgs: [wgpu::BindGroup; FFT_CASCADES as usize],
        fft_modulate_pipeline: wgpu::ComputePipeline,
        fft_modulate_bgs: [wgpu::BindGroup; FFT_CASCADES as usize],
        fft_compute_pipeline: wgpu::ComputePipeline,
        fft_compute_bgs: [wgpu::BindGroup; FFT_CASCADES as usize],
        fft_transpose_pipeline: wgpu::ComputePipeline,
        fft_transpose_bgs: [wgpu::BindGroup; FFT_CASCADES as usize],
        fft_unpack_pipeline: wgpu::ComputePipeline,
        fft_unpack_bgs: [wgpu::BindGroup; FFT_CASCADES as usize],
        _fft_disp_tex: wgpu::Texture,
        fft_disp_view: wgpu::TextureView,
        _fft_norm_tex: wgpu::Texture,
        fft_norm_view: wgpu::TextureView,
        fft_sampler: wgpu::Sampler,

        ocean_mesh_layout: wgpu::BindGroupLayout,
        ocean_mesh_pipeline: wgpu::RenderPipeline,
        ocean_vbuf: wgpu::Buffer,
        ocean_ibuf: wgpu::Buffer,
        ocean_index_count: u32,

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
                    wgpu::BindGroupLayoutEntry {
                        binding: 9,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 10,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2Array,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 11,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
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

            // --- GodotOceanWaves 1:1 Stockham FFT Ocean Cascade Setup ---
            let map_px = (FFT_MAP_SIZE * FFT_MAP_SIZE) as u64;
            let butterfly_bytes = (FFT_STAGES as u64) * (FFT_MAP_SIZE as u64) * 16;
            let spectrum_bytes = (FFT_CASCADES as u64) * map_px * 16;
            let fft_bytes = (FFT_CASCADES as u64) * map_px * (FFT_SPECTRA as u64) * 2 * 8;
            let foam_bytes = (FFT_CASCADES as u64) * map_px * 4;

            let butterfly_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("raywatcher fft butterfly"),
                size: butterfly_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let spectrum_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("raywatcher fft spectrum"),
                size: spectrum_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let fft_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("raywatcher fft data"),
                size: fft_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let foam_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("raywatcher fft foam"),
                size: foam_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let make_fft_tex = |label: &str| {
                device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: FFT_MAP_SIZE,
                        height: FFT_MAP_SIZE,
                        depth_or_array_layers: FFT_CASCADES,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
            };
            let fft_disp_tex = make_fft_tex("raywatcher fft displacement");
            let fft_norm_tex = make_fft_tex("raywatcher fft normal");
            let fft_disp_view = fft_disp_tex.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            });
            let fft_norm_view = fft_norm_tex.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            });
            let fft_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("raywatcher fft repeat sampler"),
                address_mode_u: wgpu::AddressMode::Repeat,
                address_mode_v: wgpu::AddressMode::Repeat,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                ..Default::default()
            });
            let fft_uniforms: [wgpu::Buffer; FFT_CASCADES as usize] = std::array::from_fn(|i| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(if i == 0 {
                        "raywatcher fft uniforms 0"
                    } else if i == 1 {
                        "raywatcher fft uniforms 1"
                    } else {
                        "raywatcher fft uniforms 2"
                    }),
                    size: std::mem::size_of::<FftUniforms>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            });

            let ubo_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            };
            let sbuf_entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            };
            let stex_arr_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba16Float,
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                },
                count: None,
            };

            let make_comp = |label: &'static str,
                             wgsl: &'static str,
                             layout: &wgpu::BindGroupLayout| {
                let module = super::super::shader_cache::create_shader_module(device, label, wgsl);
                let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(label),
                    bind_group_layouts: &[Some(layout)],
                    immediate_size: 0,
                });
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pl),
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: pipeline_cache.as_ref(),
                })
            };

            let bf_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("raywatcher fft butterfly layout"),
                entries: &[sbuf_entry(0, false)],
            });
            let fft_butterfly_pipeline =
                make_comp("raywatcher fft butterfly", FFT_BUTTERFLY_SHADER, &bf_layout);
            let fft_butterfly_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raywatcher fft butterfly bg"),
                layout: &bf_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: butterfly_buf.as_entire_binding(),
                }],
            });

            let spec_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("raywatcher fft spectrum layout"),
                entries: &[ubo_entry(0), sbuf_entry(1, false)],
            });
            let fft_spectrum_pipeline =
                make_comp("raywatcher fft spectrum", FFT_SPECTRUM_SHADER, &spec_layout);
            let fft_spectrum_bgs: [wgpu::BindGroup; FFT_CASCADES as usize] =
                std::array::from_fn(|i| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("raywatcher fft spectrum bg"),
                        layout: &spec_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: fft_uniforms[i].as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: spectrum_buf.as_entire_binding(),
                            },
                        ],
                    })
                });

            let mod_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("raywatcher fft modulate layout"),
                entries: &[ubo_entry(0), sbuf_entry(1, true), sbuf_entry(2, false)],
            });
            let fft_modulate_pipeline =
                make_comp("raywatcher fft modulate", FFT_MODULATE_SHADER, &mod_layout);
            let fft_modulate_bgs: [wgpu::BindGroup; FFT_CASCADES as usize] =
                std::array::from_fn(|i| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("raywatcher fft modulate bg"),
                        layout: &mod_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: fft_uniforms[i].as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: spectrum_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: fft_buf.as_entire_binding(),
                            },
                        ],
                    })
                });

            let fft_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("raywatcher fft compute layout"),
                entries: &[ubo_entry(0), sbuf_entry(1, true), sbuf_entry(2, false)],
            });
            let fft_compute_pipeline =
                make_comp("raywatcher fft compute", FFT_COMPUTE_SHADER, &fft_layout);
            let fft_transpose_pipeline = make_comp(
                "raywatcher fft transpose",
                FFT_TRANSPOSE_SHADER,
                &fft_layout,
            );
            let fft_compute_bgs: [wgpu::BindGroup; FFT_CASCADES as usize] =
                std::array::from_fn(|i| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("raywatcher fft compute bg"),
                        layout: &fft_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: fft_uniforms[i].as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: butterfly_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: fft_buf.as_entire_binding(),
                            },
                        ],
                    })
                });
            let fft_transpose_bgs: [wgpu::BindGroup; FFT_CASCADES as usize] =
                std::array::from_fn(|i| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("raywatcher fft transpose bg"),
                        layout: &fft_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: fft_uniforms[i].as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: butterfly_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: fft_buf.as_entire_binding(),
                            },
                        ],
                    })
                });

            let unpack_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("raywatcher fft unpack layout"),
                entries: &[
                    ubo_entry(0),
                    sbuf_entry(1, true),
                    sbuf_entry(2, false),
                    stex_arr_entry(3),
                    stex_arr_entry(4),
                ],
            });
            let fft_unpack_pipeline =
                make_comp("raywatcher fft unpack", FFT_UNPACK_SHADER, &unpack_layout);
            let fft_unpack_bgs: [wgpu::BindGroup; FFT_CASCADES as usize] =
                std::array::from_fn(|i| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("raywatcher fft unpack bg"),
                        layout: &unpack_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: fft_uniforms[i].as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: fft_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: foam_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(&fft_disp_view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::TextureView(&fft_norm_view),
                            },
                        ],
                    })
                });

            let ocean_mesh_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("raywatcher ocean mesh layout"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 2,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Depth,
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 3,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 4,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 5,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 6,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 7,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 8,
                            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                                view_dimension: wgpu::TextureViewDimension::D2Array,
                                multisampled: false,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 9,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                                view_dimension: wgpu::TextureViewDimension::D2Array,
                                multisampled: false,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 10,
                            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                            count: None,
                        },
                    ],
                });
            let ocean_mesh_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("raywatcher ocean mesh shader"),
                source: wgpu::ShaderSource::Wgsl(OCEAN_MESH_SHADER.into()),
            });
            let ocean_mesh_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("raywatcher ocean mesh pipeline layout"),
                bind_group_layouts: &[Some(&ocean_mesh_layout)],
                immediate_size: 0,
            });
            let ocean_mesh_pipeline =
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("raywatcher ocean mesh pipeline"),
                    layout: Some(&ocean_mesh_pl),
                    vertex: wgpu::VertexState {
                        module: &ocean_mesh_module,
                        entry_point: Some("vs_ocean"),
                        buffers: &[Some(wgpu::VertexBufferLayout {
                            array_stride: std::mem::size_of::<[f32; 2]>() as u64,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &wgpu::vertex_attr_array![0 => Float32x2],
                        })],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &ocean_mesh_module,
                        entry_point: Some("fs_ocean"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rgba16Float,
                            blend: Some(wgpu::BlendState {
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
                            }),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: Some(true),
                        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: pipeline_cache.as_ref(),
                });
            let (ocean_vbuf, ocean_ibuf, ocean_index_count) = build_ocean_grid_mesh(device);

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
                fft_initialized: false,
                fft_uniforms,
                fft_butterfly_pipeline,
                fft_butterfly_bg,
                fft_spectrum_pipeline,
                fft_spectrum_bgs,
                fft_modulate_pipeline,
                fft_modulate_bgs,
                fft_compute_pipeline,
                fft_compute_bgs,
                fft_transpose_pipeline,
                fft_transpose_bgs,
                fft_unpack_pipeline,
                fft_unpack_bgs,
                _fft_disp_tex: fft_disp_tex,
                fft_disp_view,
                _fft_norm_tex: fft_norm_tex,
                fft_norm_view,
                fft_sampler,
                ocean_mesh_layout,
                ocean_mesh_pipeline,
                ocean_vbuf,
                ocean_ibuf,
                ocean_index_count,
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
                            // Tightly scoped bow crest & stern trough hugging the Walker silhouette.
                            let bow = wp + fwd * 0.42;
                            let stern = wp - fwd * 0.36;
                            impulses[impulse_count] = [
                                bow.x,
                                bow.z,
                                0.48 + speed * 0.02,
                                (0.18 + speed * 0.025) * interaction,
                            ];
                            impulse_count += 1;
                            impulses[impulse_count] = [
                                stern.x,
                                stern.z,
                                0.42 + speed * 0.015,
                                -(0.12 + speed * 0.018) * interaction,
                            ];
                            impulse_count += 1;
                        } else if frame.frame % 20 == 0 {
                            // Compact wading ripple tightly hugging the stationary Walker.
                            impulses[impulse_count] = [wp.x, wp.z, 0.42, 0.06 * interaction];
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
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: wgpu::BindingResource::TextureView(&self.fft_disp_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: wgpu::BindingResource::TextureView(&self.fft_norm_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: wgpu::BindingResource::Sampler(&self.fft_sampler),
                    },
                ],
            });

            // Write per-cascade GodotOceanWaves uniforms (PI * i offset avoids interference).
            let fft_dt = 1.0_f32 / 60.0_f32;
            for (ci, cfg) in FFT_CASCADE_CONFIGS.iter().enumerate() {
                let fetch_m = cfg.fetch_km * 1000.0;
                let fft_u = FftUniforms {
                    seed_and_cascade: [cfg.seed[0], cfg.seed[1], ci as i32, 0],
                    tile_depth_time: [
                        cfg.tile_x,
                        cfg.tile_y,
                        FFT_DEPTH,
                        self.time_seconds + 120.0 + std::f32::consts::PI * (ci as f32),
                    ],
                    spectrum: [
                        jonswap_alpha(cfg.wind_speed, fetch_m),
                        jonswap_peak_omega(cfg.wind_speed, fetch_m),
                        cfg.wind_speed,
                        cfg.wind_angle,
                    ],
                    shape: [cfg.swell, cfg.detail, cfg.spread, 0.0],
                    foam: [
                        cfg.whitecap,
                        fft_dt * cfg.foam_amount * 7.5,
                        fft_dt * (10.0 - cfg.foam_amount).max(0.5) * 1.15,
                        0.0,
                    ],
                };
                queue.write_buffer(&self.fft_uniforms[ci], 0, bytemuck::bytes_of(&fft_u));
            }

            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("raywatcher volumetric water pass"),
                    timestamp_writes: None,
                });
                if !self.fft_initialized {
                    pass.set_pipeline(&self.fft_butterfly_pipeline);
                    pass.set_bind_group(0, &self.fft_butterfly_bg, &[]);
                    pass.dispatch_workgroups(FFT_MAP_SIZE / 2 / 64, FFT_STAGES, 1);

                    pass.set_pipeline(&self.fft_spectrum_pipeline);
                    for ci in 0..FFT_CASCADES as usize {
                        pass.set_bind_group(0, &self.fft_spectrum_bgs[ci], &[]);
                        pass.dispatch_workgroups(FFT_MAP_SIZE / 16, FFT_MAP_SIZE / 16, 1);
                    }
                    self.fft_initialized = true;
                }
                for ci in 0..FFT_CASCADES as usize {
                    pass.set_pipeline(&self.fft_modulate_pipeline);
                    pass.set_bind_group(0, &self.fft_modulate_bgs[ci], &[]);
                    pass.dispatch_workgroups(FFT_MAP_SIZE / 16, FFT_MAP_SIZE / 16, 1);

                    pass.set_pipeline(&self.fft_compute_pipeline);
                    pass.set_bind_group(0, &self.fft_compute_bgs[ci], &[]);
                    pass.dispatch_workgroups(1, FFT_MAP_SIZE, FFT_SPECTRA);

                    pass.set_pipeline(&self.fft_transpose_pipeline);
                    pass.set_bind_group(0, &self.fft_transpose_bgs[ci], &[]);
                    pass.dispatch_workgroups(FFT_MAP_SIZE / 16, FFT_MAP_SIZE / 16, FFT_SPECTRA);

                    pass.set_pipeline(&self.fft_compute_pipeline);
                    pass.set_bind_group(0, &self.fft_compute_bgs[ci], &[]);
                    pass.dispatch_workgroups(1, FFT_MAP_SIZE, FFT_SPECTRA);

                    pass.set_pipeline(&self.fft_unpack_pipeline);
                    pass.set_bind_group(0, &self.fft_unpack_bgs[ci], &[]);
                    pass.dispatch_workgroups(FFT_MAP_SIZE / 16, FFT_MAP_SIZE / 16, 1);
                }

                pass.set_pipeline(&self.sim_pipeline);
                pass.set_bind_group(0, &sim_bg, &[]);
                if SIM_SIZE >= 8 {
                    pass.dispatch_workgroups(SIM_SIZE / 8, SIM_SIZE / 8, 1);
                }

                let eye_underwater = water.iter().take(count).any(|w| {
                    frame.eye.x >= w.bounds[0] - 1.5
                        && frame.eye.x <= w.bounds[1] + 1.5
                        && frame.eye.z >= w.bounds[2] - 1.5
                        && frame.eye.z <= w.bounds[3] + 1.5
                        && frame.eye.y <= w.height + settings.volumetric_water_wave_height.max(0.5) * 1.4
                });
                if eye_underwater {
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
            }

            let eye_underwater = water.iter().take(count).any(|w| {
                frame.eye.x >= w.bounds[0] - 1.5
                    && frame.eye.x <= w.bounds[1] + 1.5
                    && frame.eye.z >= w.bounds[2] - 1.5
                    && frame.eye.z <= w.bounds[3] + 1.5
                    && frame.eye.y <= w.height + settings.volumetric_water_wave_height.max(0.5) * 1.4
            });
            if !eye_underwater && count > 0 && target_extent.0 > 0 && target_extent.1 > 0 {
                let ocean_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("raywatcher ocean mesh bg"),
                    layout: &self.ocean_mesh_layout,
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
                            resource: wgpu::BindingResource::TextureView(sky_env_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::TextureView(
                                cloud_view.unwrap_or(&self.sim_views[write_idx]),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: wgpu::BindingResource::TextureView(
                                cloud_weather_view.unwrap_or(&self.sim_views[write_idx]),
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: wgpu::BindingResource::TextureView(&self.fft_disp_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: wgpu::BindingResource::TextureView(&self.fft_norm_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 10,
                            resource: wgpu::BindingResource::Sampler(&self.fft_sampler),
                        },
                    ],
                });
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("raywatcher 3d ocean mesh pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.target.view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.target.depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                rpass.set_pipeline(&self.ocean_mesh_pipeline);
                rpass.set_bind_group(0, &ocean_bg, &[]);
                rpass.set_vertex_buffer(0, self.ocean_vbuf.slice(..));
                rpass.set_index_buffer(self.ocean_ibuf.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..self.ocean_index_count, 0, 0..count as u32);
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

    pub(crate) const FFT_BUTTERFLY_SHADER: &str = r#"
const PI: f32 = 3.141592653589793;
const MAP_SIZE: u32 = 128u;

@group(0) @binding(0) var<storage, read_write> butterfly: array<vec4<f32>>;

fn exp_complex(x: f32) -> vec2<f32> {
    return vec2<f32>(cos(x), sin(x));
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    let stage = gid.y;
    let stride = 1u << stage;
    let mid = MAP_SIZE >> (stage + 1u);
    let i = col >> stage;
    let j = col % stride;

    let twiddle = exp_complex((PI / f32(stride)) * f32(j));
    let r0 = stride * (i + 0u) + j;
    let r1 = stride * (i + mid) + j;
    let w0 = stride * (2u * i + 0u) + j;
    let w1 = stride * (2u * i + 1u) + j;

    let read_idx = vec2<f32>(bitcast<f32>(r0), bitcast<f32>(r1));
    butterfly[stage * MAP_SIZE + w0] = vec4<f32>(read_idx, twiddle);
    butterfly[stage * MAP_SIZE + w1] = vec4<f32>(read_idx, -twiddle);
}
"#;

    pub(crate) const FFT_SPECTRUM_SHADER: &str = r#"
const PI: f32 = 3.141592653589793;
const G: f32 = 9.81;
const MAP_SIZE: u32 = 128u;

struct FftUniforms {
    seed_and_cascade: vec4<i32>,
    tile_depth_time: vec4<f32>,
    spectrum: vec4<f32>,
    shape: vec4<f32>,
    foam: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FftUniforms;
@group(0) @binding(1) var<storage, read_write> out_spectrum: array<vec4<f32>>;

fn hash2(x: vec2<u32>) -> vec2<f32> {
    var h32 = x.y + 374761393u + x.x * 3266489917u;
    h32 = 2246822519u * (h32 ^ (h32 >> 15u));
    h32 = 3266489917u * (h32 ^ (h32 >> 13u));
    let n = h32 ^ (h32 >> 16u);
    let rz = vec2<u32>(n, n * 48271u);
    let m = (rz >> vec2<u32>(1u)) & vec2<u32>(0x7FFFFFFFu);
    return vec2<f32>(f32(m.x), f32(m.y)) / f32(0x7FFFFFFFu);
}

fn gaussian(x: vec2<f32>) -> vec2<f32> {
    let r = sqrt(-2.0 * log(max(x.x, 1e-6)));
    let theta = 2.0 * PI * x.y;
    return vec2<f32>(r * cos(theta), r * sin(theta));
}

fn conj_complex(x: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(x.x, -x.y);
}

fn dispersion_relation(k: f32, depth: f32) -> vec2<f32> {
    let a = min(k * depth, 20.0);
    let b = tanh(a);
    let w = sqrt(max(G * k * b, 1e-8));
    let dw = 0.5 * G * (b + a * (1.0 - b * b)) / w;
    return vec2<f32>(w, dw);
}

fn longuet_higgins_norm(s: f32) -> f32 {
    let a = sqrt(max(s, 1e-6));
    if (s < 0.4) {
        return (0.5 / PI) + s * (0.220636 + s * (-0.109 + s * 0.090));
    }
    return inverseSqrt(PI) * (a * 0.5 + (1.0 / a) * 0.0625);
}

fn hasselmann_spread(w: f32, w_p: f32, wind_speed: f32, angle: f32, swell: f32, theta: f32) -> f32 {
    let p = w / max(w_p, 1e-5);
    let s = select(
        9.77 * pow(max(abs(p), 1e-5), -2.33 - 1.45 * (wind_speed * w_p / G - 1.17)),
        6.97 * pow(max(abs(p), 1e-5), 4.06),
        w <= w_p,
    );
    let s_xi = 16.0 * tanh(min(w_p / max(w, 1e-5), 20.0)) * swell * swell;
    let total_s = max(s + s_xi, 0.0);
    let c = max(abs(cos((theta - angle) * 0.5)), 1e-5);
    return longuet_higgins_norm(total_s) * pow(c, 2.0 * total_s);
}

fn tma_spectrum(w: f32, w_p: f32, alpha: f32, depth: f32) -> f32 {
    let beta = 1.25;
    let gamma = 3.3;
    let sigma = select(0.09, 0.07, w <= w_p);
    let diff = w - w_p;
    let r = exp(-(diff * diff) / max(2.0 * sigma * sigma * w_p * w_p, 1e-8));
    let wp_w = w_p / max(w, 1e-5);
    let jonswap = (alpha * G * G) / max(pow(max(w, 1e-4), 5.0), 1e-8)
        * exp(-beta * min(pow(wp_w, 4.0), 40.0))
        * pow(gamma, r);
    let w_h = min(w * sqrt(max(depth / G, 1e-5)), 2.0);
    let kita = select(
        1.0 - 0.5 * (2.0 - w_h) * (2.0 - w_h),
        0.5 * w_h * w_h,
        w_h <= 1.0,
    );
    return max(jonswap * kita, 0.0);
}

fn get_amp(id: vec2<i32>) -> vec2<f32> {
    let tile = max(u.tile_depth_time.xy, vec2<f32>(1.0));
    let depth = max(u.tile_depth_time.z, 0.5);
    let alpha = u.spectrum.x;
    let w_p = u.spectrum.y;
    let wind_speed = u.spectrum.z;
    let wind_angle = u.spectrum.w;
    let swell = u.shape.x;
    let detail = u.shape.y;
    let spread = u.shape.z;

    let dk = (2.0 * PI) / tile;
    let half = f32(MAP_SIZE) * 0.5;
    let k_vec = (vec2<f32>(f32(id.x), f32(id.y)) - vec2<f32>(half)) * dk;
    let k = length(k_vec) + 1e-6;
    let theta = atan2(k_vec.x, k_vec.y);

    let disp = dispersion_relation(k, depth);
    let w = disp.x;
    let w_norm = disp.y / k * dk.x * dk.y;
    let s = tma_spectrum(w, w_p, alpha, depth);
    let d_dir = mix(
        0.5 / PI,
        hasselmann_spread(w, w_p, wind_speed, wind_angle, swell, theta),
        1.0 - spread,
    ) * exp(-(1.0 - detail) * (1.0 - detail) * k * k);
    let sx = bitcast<u32>(id.x + u.seed_and_cascade.x);
    let sy = bitcast<u32>(id.y + u.seed_and_cascade.y);
    return gaussian(hash2(vec2<u32>(sx, sy))) * sqrt(max(2.0 * s * d_dir * w_norm, 0.0));
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= MAP_SIZE || gid.y >= MAP_SIZE) { return; }
    let ci = u32(u.seed_and_cascade.z);
    let id0 = vec2<i32>(i32(gid.x), i32(gid.y));
    let id1 = vec2<i32>(
        i32((MAP_SIZE - gid.x) % MAP_SIZE),
        i32((MAP_SIZE - gid.y) % MAP_SIZE),
    );
    let idx = ci * MAP_SIZE * MAP_SIZE + gid.y * MAP_SIZE + gid.x;
    out_spectrum[idx] = vec4<f32>(get_amp(id0), conj_complex(get_amp(id1)));
}
"#;

    pub(crate) const FFT_MODULATE_SHADER: &str = r#"
const PI: f32 = 3.141592653589793;
const G: f32 = 9.81;
const MAP_SIZE: u32 = 128u;
const NUM_SPECTRA: u32 = 4u;

struct FftUniforms {
    seed_and_cascade: vec4<i32>,
    tile_depth_time: vec4<f32>,
    spectrum: vec4<f32>,
    shape: vec4<f32>,
    foam: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FftUniforms;
@group(0) @binding(1) var<storage, read> in_spectrum: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> fft_data: array<vec2<f32>>;

fn exp_complex(x: f32) -> vec2<f32> {
    return vec2<f32>(cos(x), sin(x));
}

fn mul_complex(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn conj_complex(x: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(x.x, -x.y);
}

fn dispersion(k: f32, depth: f32) -> f32 {
    return sqrt(max(G * k * tanh(min(k * depth, 20.0)), 0.0));
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= MAP_SIZE || gid.y >= MAP_SIZE) { return; }
    let ci = u32(u.seed_and_cascade.z);
    let tile = max(u.tile_depth_time.xy, vec2<f32>(1.0));
    let depth = max(u.tile_depth_time.z, 0.5);
    let time = u.tile_depth_time.w;

    let half = f32(MAP_SIZE) * 0.5;
    let k_vec = (vec2<f32>(f32(gid.x), f32(gid.y)) - vec2<f32>(half)) * (2.0 * PI) / tile;
    let k = length(k_vec) + 1e-6;
    let k_unit = k_vec / k;

    let stride = MAP_SIZE * MAP_SIZE;
    let h0 = in_spectrum[ci * stride + gid.y * MAP_SIZE + gid.x];
    let mod_v = exp_complex(dispersion(k, depth) * time);
    let h = mul_complex(h0.xy, mod_v) + mul_complex(h0.zw, conj_complex(mod_v));
    let h_inv = vec2<f32>(-h.y, h.x);

    let hx = h_inv * k_unit.y;
    let hy = h;
    let hz = h_inv * k_unit.x;
    let dhy_dx = h_inv * k_vec.y;
    let dhy_dz = h_inv * k_vec.x;
    let dhx_dx = -h * k_vec.y * k_unit.y;
    let dhz_dz = -h * k_vec.x * k_unit.x;
    let dhz_dx = -h * k_vec.y * k_unit.x;

    let base = ci * stride * NUM_SPECTRA * 2u + gid.y * MAP_SIZE + gid.x;
    fft_data[base + 0u * stride] = vec2<f32>(hx.x - hy.y, hx.y + hy.x);
    fft_data[base + 1u * stride] = vec2<f32>(hz.x - dhy_dx.y, hz.y + dhy_dx.x);
    fft_data[base + 2u * stride] = vec2<f32>(dhy_dz.x - dhx_dx.y, dhy_dz.y + dhx_dx.x);
    fft_data[base + 3u * stride] = vec2<f32>(dhz_dz.x - dhz_dx.y, dhz_dz.y + dhz_dx.x);
}
"#;

    pub(crate) const FFT_COMPUTE_SHADER: &str = r#"
const MAP_SIZE: u32 = 128u;
const NUM_STAGES: u32 = 7u;
const NUM_SPECTRA: u32 = 4u;

struct FftUniforms {
    seed_and_cascade: vec4<i32>,
    tile_depth_time: vec4<f32>,
    spectrum: vec4<f32>,
    shape: vec4<f32>,
    foam: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FftUniforms;
@group(0) @binding(1) var<storage, read> butterfly: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> fft_data: array<vec2<f32>>;

var<workgroup> row_shared: array<vec2<f32>, 256>;

fn mul_complex(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ci = u32(u.seed_and_cascade.z);
    let col = gid.x;
    let row = gid.y;
    let spec = gid.z;
    let stride = MAP_SIZE * MAP_SIZE;
    let base_in = ci * stride * NUM_SPECTRA * 2u + spec * stride + row * MAP_SIZE + col;
    let base_out = base_in + NUM_SPECTRA * stride;

    row_shared[col] = fft_data[base_in];
    for (var stage: u32 = 0u; stage < NUM_STAGES; stage = stage + 1u) {
        workgroupBarrier();
        let read_off = (stage & 1u) * MAP_SIZE;
        let write_off = ((stage + 1u) & 1u) * MAP_SIZE;
        let bf = butterfly[stage * MAP_SIZE + col];
        let r0 = bitcast<u32>(bf.x);
        let r1 = bitcast<u32>(bf.y);
        let twiddle = bf.zw;
        let upper = row_shared[read_off + r0];
        let lower = row_shared[read_off + r1];
        row_shared[write_off + col] = upper + mul_complex(lower, twiddle);
    }
    workgroupBarrier();
    fft_data[base_out] = row_shared[(NUM_STAGES & 1u) * MAP_SIZE + col];
}
"#;

    pub(crate) const FFT_TRANSPOSE_SHADER: &str = r#"
const TILE_SIZE: u32 = 16u;
const MAP_SIZE: u32 = 128u;
const NUM_SPECTRA: u32 = 4u;

struct FftUniforms {
    seed_and_cascade: vec4<i32>,
    tile_depth_time: vec4<f32>,
    spectrum: vec4<f32>,
    shape: vec4<f32>,
    foam: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FftUniforms;
@group(0) @binding(1) var<storage, read> butterfly: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> fft_data: array<vec2<f32>>;

var<workgroup> tile: array<array<vec2<f32>, 17>, 16>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let ci = u32(u.seed_and_cascade.z);
    let spec = gid.z;
    let stride = MAP_SIZE * MAP_SIZE;
    let base_c = ci * stride * NUM_SPECTRA * 2u + spec * stride;
    let in_idx = base_c + NUM_SPECTRA * stride + gid.y * MAP_SIZE + gid.x;
    tile[lid.y][lid.x] = fft_data[in_idx];
    workgroupBarrier();

    let ox = wid.y * TILE_SIZE + lid.x;
    let oy = wid.x * TILE_SIZE + lid.y;
    let out_idx = base_c + oy * MAP_SIZE + ox;
    fft_data[out_idx] = tile[lid.x][lid.y];
}
"#;

    pub(crate) const FFT_UNPACK_SHADER: &str = r#"
const MAP_SIZE: u32 = 128u;
const NUM_SPECTRA: u32 = 4u;

struct FftUniforms {
    seed_and_cascade: vec4<i32>,
    tile_depth_time: vec4<f32>,
    spectrum: vec4<f32>,
    shape: vec4<f32>,
    foam: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FftUniforms;
@group(0) @binding(1) var<storage, read> fft_data: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> foam_data: array<f32>;
@group(0) @binding(3) var displacement_map: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(4) var normal_map: texture_storage_2d_array<rgba16float, write>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= MAP_SIZE || gid.y >= MAP_SIZE) { return; }
    let ci = u32(u.seed_and_cascade.z);
    let stride = MAP_SIZE * MAP_SIZE;
    let base = ci * stride * NUM_SPECTRA * 2u + NUM_SPECTRA * stride + gid.y * MAP_SIZE + gid.x;
    let sign_shift = select(1.0, -1.0, ((gid.x & 1u) ^ (gid.y & 1u)) != 0u);

    let s0 = fft_data[base + 0u * stride];
    let s1 = fft_data[base + 1u * stride];
    let s2 = fft_data[base + 2u * stride];
    let s3 = fft_data[base + 3u * stride];

    let hx = s0.x * sign_shift;
    let hy = s0.y * sign_shift;
    let hz = s1.x * sign_shift;
    textureStore(displacement_map, vec2<i32>(gid.xy), i32(ci), vec4<f32>(hx, hy, hz, 0.0));

    let dhy_dx = s1.y * sign_shift;
    let dhy_dz = s2.x * sign_shift;
    let dhx_dx = s2.y * sign_shift;
    let dhz_dz = s3.x * sign_shift;
    let dhz_dx = s3.y * sign_shift;

    let whitecap = u.foam.x;
    let grow_rate = u.foam.y;
    let decay_rate = u.foam.z;
    let jacobian = (1.0 + dhx_dx) * (1.0 + dhz_dz) - dhz_dx * dhz_dx;
    let foam_factor = -min(0.0, jacobian - whitecap);

    let fidx = ci * stride + gid.y * MAP_SIZE + gid.x;
    var foam = foam_data[fidx];
    foam = foam * exp(-decay_rate) + foam_factor * grow_rate;
    foam = clamp(foam, 0.0, 1.0);
    foam_data[fidx] = foam;

    let grad = vec2<f32>(dhy_dx, dhy_dz) / (vec2<f32>(1.0) + abs(vec2<f32>(dhx_dx, dhz_dz)));
    textureStore(normal_map, vec2<i32>(gid.xy), i32(ci), vec4<f32>(grad, dhx_dx, foam));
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
@group(0) @binding(9) var fft_disp_tex: texture_2d_array<f32>;
@group(0) @binding(10) var fft_norm_tex: texture_2d_array<f32>;
@group(0) @binding(11) var fft_samp: sampler;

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

// Precision-safe unit-circle gradient hash (no box-corner bias or square artifacts).
fn hash22(p: vec2<f32>) -> vec2<f32> {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    let ang = fract((p3.x + p3.y) * p3.z) * (2.0 * PI);
    return vec2<f32>(cos(ang), sin(ang));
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
    // Non-harmonic golden-angle rotations prevent repeated lattice alignment in foam.
    let rot1 = mat2x2<f32>(vec2<f32>(-0.7374, 0.6755), vec2<f32>(-0.6755, -0.7374));
    let rot2 = mat2x2<f32>(vec2<f32>(0.0875, -0.9962), vec2<f32>(0.9962, 0.0875));
    var q = p;
    var sum = grad_noise(q) * 0.54;
    q = rot1 * q * 2.13 + vec2<f32>(5.2, 1.3);
    sum += grad_noise(q) * (0.54 * 0.48);
    q = rot2 * q * 2.19 + vec2<f32>(11.7, 3.9);
    sum += grad_noise(q) * (0.54 * 0.48 * 0.48);
    return sum;
}

// Fast world-locked organic foam grain & speckle (zero 3x3 cell loops for fast shader compile).
fn foam_grain(p: vec2<f32>, time: f32) -> vec2<f32> {
    let n1 = grad_noise(p * 1.35 + vec2<f32>(time * 0.14, -time * 0.10));
    let n2 = grad_noise(p * 3.10 + vec2<f32>(-time * 0.18 + 7.3, time * 0.15 + 3.1));
    let n3 = grad_noise(p * 8.40 + vec2<f32>(13.7, -9.2));
    let speck = smoothstep(0.60, 0.88, n3 * 0.65 + n2 * 0.35);
    return vec2<f32>(saturate(n1 * 0.52 + n2 * 0.34 + speck * 0.38), speck);
}

// GodotOceanWaves 1:1 bicubic B-spline filtering (water.gdshader).
fn cubic_weights(a: f32) -> vec4<f32> {
    let a2 = a * a;
    let a3 = a2 * a;
    let w0 = -a3 + a2 * 3.0 - a * 3.0 + 1.0;
    let w1 = a3 * 3.0 - a2 * 6.0 + 4.0;
    let w2 = -a3 * 3.0 + a2 * 3.0 + a * 3.0 + 1.0;
    let w3 = a3;
    return vec4<f32>(w0, w1, w2, w3) * (1.0 / 6.0);
}

fn texture_bicubic_arr(uv: vec2<f32>, layer: i32) -> vec4<f32> {
    let dims = vec2<f32>(128.0, 128.0);
    let dims_inv = vec2<f32>(1.0 / 128.0);
    let uvt = uv * dims + vec2<f32>(0.5);
    let fuv = fract(uvt);
    let wx = cubic_weights(fuv.x);
    let wy = cubic_weights(fuv.y);
    let g = vec4<f32>(wx.xz + wx.yw, wy.xz + wy.yw);
    let fl = floor(uvt);
    let h = (vec4<f32>(wx.yw, wy.yw) / g + vec4<f32>(-1.5, 0.5, -1.5, 0.5) + vec4<f32>(fl.x, fl.x, fl.y, fl.y)) * vec4<f32>(dims_inv.x, dims_inv.x, dims_inv.y, dims_inv.y);
    let w = g.xz / (g.xz + g.yw);
    let s00 = textureSampleLevel(fft_norm_tex, fft_samp, vec2<f32>(h.y, h.w), layer, 0.0);
    let s10 = textureSampleLevel(fft_norm_tex, fft_samp, vec2<f32>(h.x, h.w), layer, 0.0);
    let s01 = textureSampleLevel(fft_norm_tex, fft_samp, vec2<f32>(h.y, h.z), layer, 0.0);
    let s11 = textureSampleLevel(fft_norm_tex, fft_samp, vec2<f32>(h.x, h.z), layer, 0.0);
    return mix(mix(s00, s10, w.x), mix(s01, s11, w.x), w.y);
}

// GodotOceanWaves 3-cascade FFT displacement sum (88 m, 57 m, 16 m — main.tscn).
fn sample_fft_disp(xz: vec2<f32>) -> vec3<f32> {
    let d0 = textureSampleLevel(fft_disp_tex, fft_samp, xz * (1.0 / 88.0), 0, 0.0).xyz * 1.0;
    let d1 = textureSampleLevel(fft_disp_tex, fft_samp, xz * (1.0 / 57.0), 1, 0.0).xyz * 0.75;
    let d2 = textureSampleLevel(fft_disp_tex, fft_samp, xz * (1.0 / 16.0), 2, 0.0).xyz * 0.35;
    return d0 + d1 + d2;
}

fn swell_height(xz: vec2<f32>, w_amp: f32, _time: f32) -> f32 {
    // 2-step choppy horizontal Gerstner inversion gives true GodotOceanWaves pinched 3D crests.
    let scale = w_amp * 1.15;
    let d0 = sample_fft_disp(xz) * scale;
    let d1 = sample_fft_disp(xz - d0.xz * 0.65) * scale;
    return d1.y;
}

// Unidirectional forward-moving 3D curling wave barrel SDF (never rolls backwards from shore).
fn curl_barrel_sdf(
    p: vec3<f32>,
    water_y: f32,
    shore_dir: vec2<f32>,
    barrel_h: f32,
    time: f32,
) -> f32 {
    let s_perp = vec2<f32>(-shore_dir.y, shore_dir.x);
    let across = dot(p.xz, s_perp);
    let section_mask = smoothstep(0.08, 0.78, 0.5 + 0.5 * sin(across * 0.085 + time * 0.12));
    let peak_wave = 0.5 + 0.5 * sin(across * 0.20 + time * 0.14);
    let h = max(barrel_h * section_mask * (0.48 + 0.62 * peak_wave * peak_wave), 0.06);
    let curve = 1.55 * sin(across * 0.24 + 0.3) + 0.68 * cos(across * 0.57 - 0.7);
    let period = 24.0;
    // Strictly forward phase (minus time * speed) eliminates backward rollback at shore.
    let along = dot(p.xz, shore_dir) - time * 4.5 - curve;
    let s = (fract(along / period) - 0.5) * period;
    // Fade barrel smoothly before period wrap boundary to prevent seam walls.
    let wrap_fade = 1.0 - smoothstep(0.30, 0.48, abs(s) / period);
    let h_eff = max(h * wrap_fade, 0.04);
    let y_rel = p.y - water_y;

    let y_norm = saturate(y_rel / max(h_eff, 0.08));
    let r = h_eff * 0.56;
    let cx = h_eff * (0.23 * y_norm * y_norm);
    let cy = r * 0.92;
    let ds = s - cx;
    let dy = y_rel - cy;
    let rad = length(vec2<f32>(ds * 0.92, dy));

    let inv_rad = inverseSqrt(max(ds * ds + dy * dy, 1e-5));
    let dir_y = dy * inv_rad;
    let dir_s = ds * inv_rad;
    let is_lip = smoothstep(0.35, 0.92, dir_y);
    let wall_t = mix(0.30, 0.14, is_lip) * h_eff;
    let mouth_open = smoothstep(-0.15, -0.75, dir_y) * smoothstep(0.05, -0.65, dir_s) * h_eff * 0.34;
    let ribs = sin(across * 1.85 + y_rel * 1.4) * 0.025 * h_eff;

    let shell = abs(rad - r) - (wall_t + ribs) + mouth_open;
    let floor_d = y_rel + 0.04;
    let k = 0.26 * max(h_eff, 0.25);
    let sh = saturate(0.5 + 0.5 * (floor_d - shell) / k);
    return mix(floor_d, shell, sh) - k * sh * (1.0 - sh);
}

fn eval_waves_gerstner(
    xz: vec2<f32>,
    w_amp: f32,
    _time: f32,
    dist: f32,
    _shore_dir: vec2<f32>,
    _shore_blend: f32,
    slope: ptr<function, vec2<f32>>,
    jacobian: ptr<function, f32>,
) -> f32 {
    let dist_falloff = min(exp(-(dist - 150.0) * 0.007), 1.0);
    let disp = sample_fft_disp(xz) * w_amp * 1.15 * dist_falloff;

    // Sample all 3 GodotOceanWaves cascades (bicubic/bilinear blend by pixels per meter).
    let uv0 = xz * (1.0 / 88.0);
    let uv1 = xz * (1.0 / 57.0);
    let uv2 = xz * (1.0 / 16.0);
    let n0 = textureSampleLevel(fft_norm_tex, fft_samp, uv0, 0, 0.0);
    let n1 = textureSampleLevel(fft_norm_tex, fft_samp, uv1, 1, 0.0);
    let n2 = textureSampleLevel(fft_norm_tex, fft_samp, uv2, 2, 0.0);

    let norm_fade = mix(0.08, 1.0, exp(-dist * 0.0175));
    let grad = (n0.xy * 1.0 + n1.xy * 1.0 + n2.xy * 0.25) * norm_fade * clamp(0.45 + w_amp * 0.42, 0.25, 1.85);
    (*slope) += grad;

    // Convert FFT accumulated foam (n0.a + n2.a) directly into negative-Jacobian breaking energy.
    let fft_foam = clamp((n0.a * 0.85 + n2.a * 0.35) * 0.85, 0.0, 1.4);
    (*jacobian) = 1.0 - fft_foam;
    return disp.y;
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

// Organic world-locked refracted solar caustics using rotated noise ridges (zero checkerboard grid).
fn caustic_pattern(xz: vec2<f32>, time: f32) -> f32 {
    let n1 = grad_noise(xz * 0.58 + vec2<f32>(time * 0.14, -time * 0.10));
    let rx = xz.x * 0.768 - xz.y * 0.576;
    let rz = xz.x * 0.576 + xz.y * 0.768;
    let n2 = grad_noise(vec2<f32>(rx - time * 0.12 + 13.7, rz + time * 0.11 + 5.1));
    let ridge = 1.0 - abs(n1 + n2 - 1.0);
    return pow(max(saturate(ridge), 1e-4), 3.2);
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

// Fast 8-step SSR march with 1-step binary refinement for quick shader compile and clean reflections.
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
    for (var i = 0; i < 8; i = i + 1) {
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
            if (sh.w <= 1e-4) { prev_t = t; t += step_len; step_len *= 1.52; continue; }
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
                let col = c0 * 0.50 + (c1 + c2) * 0.25;
                return vec4<f32>(max(col, vec3<f32>(0.0)), saturate(screen_fade * dist_fade * thick_fade));
                    }
                }
            }
        }
        prev_t = t;
        t += step_len;
        step_len *= 1.52;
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
    let curl_waves_enabled = false;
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
                let step_len = max_ray * (1.0 / 6.0);
                let inv_sun_y_u = 1.0 / max(sun_dir.y, 0.14);
                let jitter_u = fract(52.9829189 * fract(0.06711056 * f32(gid.x) + 0.00583715 * f32(gid.y)));
                let rs = max(dot(ray_dir, sun_dir), 0.0);
                let rs2 = rs * rs;
                let phase_u = 0.28 + 0.72 * (rs2 * rs2);
                var shaft_acc = 0.0;
                for (var si = 0; si < 6; si = si + 1) {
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
                under_col += shaft_tint * sun_col * (shaft_acc * (1.0 / 6.0)) * phase_u * u.optics.z * 0.52;
            }
            textureStore(out_water, vec2<i32>(gid.xy), vec4<f32>(max(under_col, vec3<f32>(0.0)), 1.0));
            return;
        }
    }

    // True 3D GodotOceanWaves choppy FFT heightfield raymarch (sub-meter near steps + 6-step bisection).
    let wave_h_raw = max(u.optics.x, 0.0);
    let wave_env = max(wave_h_raw * 3.0, 0.65);
    let march_max = 280.0;
    var best_t = 1e20;
    var best_y = 0.0;
    var hit = false;
    for (var wi = 0u; wi < water_count; wi = wi + 1u) {
        let b = u.water_planes[wi];
        let h = u.water_heights[wi / 4u][wi % 4u];
        let y_lo = h - wave_env;
        let y_hi = h + wave_env;
        var t_enter = 0.05;
        var t_exit = min(scene_dist, march_max);
        if (abs(ray_dir.y) >= 1e-4) {
            let inv_y = 1.0 / ray_dir.y;
            let t0 = (y_lo - eye.y) * inv_y;
            let t1 = (y_hi - eye.y) * inv_y;
            t_enter = max(t_enter, min(t0, t1));
            t_exit = min(t_exit, max(t0, t1));
        } else if (eye.y < y_lo || eye.y > y_hi) {
            continue;
        }
        if (t_enter >= t_exit) {
            if (abs(ray_dir.y) >= 1e-4) {
                let t_far = (h - eye.y) / ray_dir.y;
                if (t_far > 0.05 && t_far < best_t && t_far <= scene_dist) {
                    let pf = eye + ray_dir * t_far;
                    if (pf.x >= b.x - 1.5 && pf.x <= b.y + 1.5 && pf.z >= b.z - 1.5 && pf.z <= b.w + 1.5) {
                        best_t = t_far;
                        best_y = h;
                        hit = true;
                    }
                }
            }
            continue;
        }
        let march_end = min(t_exit, min(best_t, scene_dist));
        let span = march_end - t_enter;
        var plane_hit = false;
        if (span > 0.001) {
            // Adaptive distance-concentrated stepping catches sharp 3D wave crests from side views.
            let steps = 56;
            var prev_t = t_enter;
            var prev_d = (eye.y + ray_dir.y * prev_t) - (h + swell_height((eye + ray_dir * prev_t).xz, wave_h_raw, time));
            for (var si = 1; si <= steps; si = si + 1) {
                let u_s = f32(si) / f32(steps);
                // Quadratic bias packs dense sub-meter steps close to the camera while still reaching march_end.
                let cur_t = t_enter + span * (u_s * u_s * 0.65 + u_s * 0.35);
                let cp = eye + ray_dir * cur_t;
                let cur_d = cp.y - (h + swell_height(cp.xz, wave_h_raw, time));
                if (cur_d <= 0.0 && prev_d >= 0.0) {
                    var lo = prev_t;
                    var hi = cur_t;
                    for (var bi = 0; bi < 6; bi = bi + 1) {
                        let mid = (lo + hi) * 0.5;
                        let mp = eye + ray_dir * mid;
                        let md = mp.y - (h + swell_height(mp.xz, wave_h_raw, time));
                        if (md > 0.0) { lo = mid; } else { hi = mid; }
                    }
                    let ht = (lo + hi) * 0.5;
                    let hp = eye + ray_dir * ht;
                    if (ht > 0.05 && ht < best_t && ht <= scene_dist && hp.x >= b.x - 1.5 && hp.x <= b.y + 1.5 && hp.z >= b.z - 1.5 && hp.z <= b.w + 1.5) {
                        best_t = ht;
                        best_y = hp.y;
                        hit = true;
                        plane_hit = true;
                    }
                    break;
                }
                prev_t = cur_t;
                prev_d = cur_d;
            }
        }
        // Only fall back to analytic plane beyond the near 3D raymarch horizon (never flatten near crests).
        if (!plane_hit && march_end >= march_max - 1.0 && abs(ray_dir.y) >= 1e-4) {
            let t_pl = (h - eye.y) / ray_dir.y;
            if (t_pl >= march_max - 1.0 && t_pl > 0.05 && t_pl < best_t && t_pl <= scene_dist) {
                let pp = eye + ray_dir * t_pl;
                if (pp.x >= b.x - 1.5 && pp.x <= b.y + 1.5 && pp.z >= b.z - 1.5 && pp.z <= b.w + 1.5) {
                    best_t = t_pl;
                    best_y = h;
                    hit = true;
                }
            }
        }
    }

    if (!hit) {
        textureStore(out_water, vec2<i32>(gid.xy), vec4<f32>(0.0));
        return;
    }

    // True vertical water depth prevents stretched/vanishing shoreline foam at grazing angles.
    let signed_depth = select(80.0, best_y - scene_world.y, depth > 0.00001);
    // Smooth wet shoreline band without linear sinusoidal wave stripes.
    let wet_min = -0.24;
    if (signed_depth < wet_min) {
        textureStore(out_water, vec2<i32>(gid.xy), vec4<f32>(0.0));
        return;
    }
    // Wet-bank darkening & glossy sheen slightly above waterline eliminates hard shore seam.
    let wet_top = 0.01;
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
    // Visibly rolling 3D swells across open water that shoal taller near shorelines.
    let shore_prox = 1.0 - smoothstep(1.2, 14.0, water_depth);
    let shoal = 1.0 + 0.52 * smoothstep(0.28, 1.35, water_depth) * (1.0 - smoothstep(2.2, 8.5, water_depth));
    let w_amp = wave_h * mix(0.85, 1.42, shore_prox) * mix(0.28, 1.0, depth_atten) * shoal;

    let hit_pos = eye + ray_dir * best_t;

    // Continuous world-space wave heading (never screen-space terrain-triangle depth gradients).
    let dir_bend = sin(hit_pos.x * 0.035 + hit_pos.z * 0.027) * 0.16;
    let s_dir_raw = vec2<f32>(0.916, 0.401) + vec2<f32>(-0.401, 0.916) * dir_bend;
    let shore_dir = s_dir_raw * inverseSqrt(max(dot(s_dir_raw, s_dir_raw), 1e-8));
    let shore_blend = shore_prox * 0.72;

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

    // Smooth world-space sun-projected caustics (zero screen-space normal snapping / camera sliding).
    if (depth > 0.00001 && u.optics.z > 0.01 && water_depth < 24.0) {
        let c_fade = exp2(-clamp(water_depth * (0.28 / max(clarity, 0.05)), 0.0, 57.707802)) * smoothstep(0.0, 0.55, water_depth);
        if (c_fade > 0.004) {
            let c_uv = scene_world.xz + sun_dir.xz * (water_depth * 0.42);
            let c_val = caustic_pattern(c_uv, time);
            water_col += lit_sun * vec3<f32>(0.94, 0.99, 0.96) * c_val * c_fade * u.optics.z * 0.20 * trans;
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
        let froth_macro = fbm2(hit_pos.xz * 1.45 + f_warp * 2.1 + f_drift);
        let froth_grain_a = foam_grain(hit_pos.xz + f_warp * 0.9, time);
        let froth_fine = froth_grain_a.x;
        let froth_cloud = saturate(froth_macro * 0.54 + froth_fine * 0.46);

        // Soft organic particle-like seafoam speckle (zero 3x3 loops or sharp contour rings).
        let lace_ribbons = saturate(froth_fine * 0.58 + froth_grain_a.y * 0.62);

        // Drive breaking foam strictly from FFT crest steepness & Jacobian fold (zero sharp shore contours).
        let crest_norm = saturate(disp_y / max(w_amp, 0.20) * 0.55 + 0.45);
        let break_energy = saturate(wave_steepness * 0.92 + crest_norm * 0.32 + fold * 1.15 - 0.92);
        let seafoam_mint = vec3<f32>(0.14, 0.82, 0.76) * max(daylight, 0.18) * mix(0.85, 1.15, brightness * 0.5);

        // Organic FFT whitecap froth only (no depth-contour meniscus or shore surf lines).
        lip_foam = smoothstep(0.24, 0.68, break_energy)
            * smoothstep(0.36, 0.74, froth_cloud)
            * depth_atten;
        shore_surf_out = 0.0;

        let wake_lacy = smoothstep(0.12, 0.65, wake_foam) * smoothstep(0.34, 0.76, froth_cloud * 0.62 + lace_ribbons * 0.48);

        let total_foam = clamp((lip_foam * 0.92 + wake_lacy * 0.38) * u.optics.w, 0.0, 0.95);
        total_foam_out = total_foam;
        if (total_foam > 0.01) {
            let foam_white = clamp(vec3<f32>(0.93, 0.96, 0.99) * (0.55 + 0.45 * max(daylight, 0.22)) + sun_col * 0.14, vec3<f32>(0.24), vec3<f32>(1.0));
            let foam_shadow_blue = vec3<f32>(0.28, 0.47, 0.64) * max(daylight, 0.20);
            let foam_aqua = mix(seafoam_mint * 1.15, foam_white, 0.40);

            // Smooth, low-gain foam shading avoids grid cell facets while preserving soft depth.
            let foam_gx = fbm2(hit_pos.xz * 1.45 + f_warp * 2.1 + f_drift + vec2<f32>(0.28, 0.0)) - froth_macro;
            let foam_gz = fbm2(hit_pos.xz * 1.45 + f_warp * 2.1 + f_drift + vec2<f32>(0.0, 0.28)) - froth_macro;
            let fn_raw = normal + vec3<f32>(-foam_gx * 0.65, 0.0, -foam_gz * 0.65) * total_foam;
            let foam_n = fn_raw * inverseSqrt(max(dot(fn_raw, fn_raw), 1e-8));

            let foam_ndotl = max(dot(foam_n, sun_dir), 0.0);
            let lit_w = saturate(foam_ndotl * 0.68 + smoothstep(0.30, 0.82, froth_cloud) * 0.42);
            let foam_core = mix(foam_shadow_blue, foam_white, smoothstep(0.18, 0.82, lit_w));
            let foam_albedo = mix(foam_aqua, foam_core, smoothstep(0.16, 0.56, total_foam));
            final_col = mix(final_col, foam_albedo, total_foam);
        }
    }
    // Delicate sparkling airborne spray droplets bursting off the breaking crest lip.
    let edge_fringe = smoothstep(0.04, 0.48, lip_foam * 1.25 + shore_surf_out * 0.35 + wake_foam * 0.35)
        * (1.0 - smoothstep(0.68, 0.98, total_foam_out));
    if (edge_fringe > 0.02 && foam_fade > 0.01) {
        let mist_n = fbm2(hit_pos.xz * 1.3 - vec2<f32>(time * 0.48, time * 0.24));
        let fg_a = foam_grain(hit_pos.xz * 1.45 - vec2<f32>(time * 0.45, -time * 0.25), time * 1.2);
        let spray_a = saturate(edge_fringe * (smoothstep(0.28, 0.76, mist_n) * 0.36 + fg_a.y * 0.78 + fg_a.x * 0.24) * u.optics.w * foam_fade);
        let sp = max(dot(ray_dir, sun_dir), 0.0);
        let spray_fwd = 0.74 + 0.58 * (sp * sp * sp);
        let spray_col = mix(vec3<f32>(0.82, 0.94, 0.96) * max(daylight, 0.18), lit_sun * 1.05 + u.ambient_color.rgb * 0.36, 0.60) * spray_fwd;
        final_col += spray_col * spray_a * 0.92;
    }

    // Optional 3D raymarched plunging curling wave barrels (12 adaptive steps + 2-step bisection refinement).
    // Plunging shore barrel SDF disabled: avoids sharp contour lines hugging walls and ledges.
    if (false && curl_waves_enabled && shore_prox > 0.10 && best_t < 115.0 && water_depth > 0.30 && water_depth < 14.5 && wave_h > 0.06) {
        let barrel_h = clamp(wave_h * (1.35 + 1.35 * shore_prox), 0.35, 3.15) * smoothstep(0.10, 0.42, shore_prox);
        let t_start = max(best_t - barrel_h * 4.4, 0.15);
        let t_end = best_t + barrel_h * 0.40;
        let min_step = max((t_end - t_start) / 14.0, 0.06);
        var hit_b = false;
        var prev_t = t_start;
        var tm = t_start;
        var min_bd = 99.0;
        var min_by = best_y;
        for (var bi: i32 = 0; bi < 12; bi = bi + 1) {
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
            // 2-iteration binary bisection snaps thin overhanging wave lips cleanly without compile bloat.
            var lo = prev_t;
            var hi = tm;
            for (var ri: i32 = 0; ri < 2; ri = ri + 1) {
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
            let b_rib_a = fbm2(vec2<f32>(b_across * 1.45, b_h * 4.8 + dot(b_pos.xz, shore_dir) * 0.65));
            let b_rib_b = fbm2(vec2<f32>(b_across * 3.1 - b_h * 1.2, b_pos.y * 4.2 + dot(b_pos.xz, shore_dir) * 1.1));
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
            let b_warp = fbm2(vec2<f32>(b_across * 1.15, b_pos.y * 1.35 + time * 0.12));
            let b_froth_m = fbm2(b_pos.xz * 1.85 + vec2<f32>(b_warp * 1.6, -time * 0.14) + b_pos.y * 1.45);
            let b_froth_f = fbm2(vec2<f32>(b_across * 4.8 - b_warp * 1.1, b_pos.y * 5.2 + dot(b_pos.xz, shore_dir) * 2.4));
            let b_froth = saturate(b_froth_m * 0.54 + b_froth_f * 0.46);
            let front_lip = smoothstep(0.15, -0.55, dot(bn.xz, shore_dir));
            let crest_drive = b_h * 1.10 + (b_froth - 0.44) * 0.54 + front_lip * 0.18;
            let lip_mask = smoothstep(0.54, 0.78, crest_drive) * u.optics.w;
            let fall_rib = fbm2(vec2<f32>(b_across * 3.8 + b_warp * 0.8, b_pos.y * 0.95 - b_froth_m * 0.5));
            let cascade_mask = smoothstep(0.46, 0.78, front_lip * smoothstep(0.08, 0.88, b_h) * 0.85 + (fall_rib * 0.58 + b_froth * 0.42 - 0.42) * 0.85) * u.optics.w;
            let lace_w = fbm2(vec2<f32>(b_across * 2.6 + b_warp * 1.3, b_h * 5.2 + b_froth_m * 1.1));
            let lace_mask = smoothstep(0.06, 0.78, b_h) * smoothstep(0.68, 0.92, lace_w) * 0.76 * u.optics.w;
            let base_lace = fbm2(b_pos.xz * 1.9 + vec2<f32>(b_warp * 1.4, -b_froth_m * 1.1));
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
            let b_blend = smoothstep(0.12, 0.48, shore_prox) * smoothstep(0.0, 0.24, b_h) * (1.0 - smoothstep(75.0, 115.0, best_t));
            final_col = mix(final_col, b_col, b_blend * 0.92);
        }

        // True airborne crest mist & sparkling droplets radiating off the breaking lip into the sky.
        let spray_halo = exp(-max(min_bd, 0.0) * 2.4) * smoothstep(barrel_h * 0.36, barrel_h * 0.88, min_by - best_y) * smoothstep(0.10, 0.42, shore_prox) * (1.0 - smoothstep(75.0, 110.0, best_t));
        if (spray_halo > 0.015) {
            let s_uv = (eye.xz + ray_dir.xz * best_t) * 1.25 + vec2<f32>(time * 0.18, -time * 0.12);
            let s_mist = fbm2(s_uv * 0.85);
            let s_fg = foam_grain(s_uv * 1.35, time * 1.2);
            let s_alpha = saturate(spray_halo * (smoothstep(0.32, 0.82, s_mist) * 0.44 + s_fg.y * 0.78 + s_fg.x * 0.28)) * u.optics.w;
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

    pub(crate) const OCEAN_MESH_SHADER: &str = r#"
// Faithful 1:1 port of 2Retr0/GodotOceanWaves (assets/shaders/spatial/water.gdshader + main.tscn)
// paired with PWE's reverse-Z depth intersection, Beer-Lambert shallow absorption, and wake sim.
struct WaterUniforms {
    inv_view_projection: mat4x4<f32>,
    view_projection: mat4x4<f32>,
    eye: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    ambient_color: vec4<f32>,
    fog_color: vec4<f32>,
    params: vec4<f32>,
    optics: vec4<f32>,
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
@group(0) @binding(5) var sky_env_tex: texture_2d<f32>;
@group(0) @binding(6) var cloud_tex: texture_2d<f32>;
@group(0) @binding(7) var cloud_weather_tex: texture_2d<f32>;
@group(0) @binding(8) var fft_disp_tex: texture_2d_array<f32>;
@group(0) @binding(9) var fft_norm_tex: texture_2d_array<f32>;
@group(0) @binding(10) var fft_samp: sampler;

const PI: f32 = 3.141592653589793;
const REFLECTANCE: f32 = 0.02;
const SIM_WORLD: f32 = 96.0;
const FFT_MAP_SIZE: f32 = 128.0;

// Exact map_scales from GodotOceanWaves main.tscn / mat_water.tres:
// [uv_scale_x, uv_scale_y, displacement_scale, normal_scale]
const SCALE_0: vec4<f32> = vec4<f32>(0.0113636, 0.0113636, 1.0, 1.0);   // 88m tile
const SCALE_1: vec4<f32> = vec4<f32>(0.0175439, 0.0175439, 0.75, 1.0);  // 57m tile
const SCALE_2: vec4<f32> = vec4<f32>(0.0625,    0.0625,    0.0, 0.25);  // 16m tile (normal/foam only)

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) uv_xz: vec2<f32>,
    @location(2) wave_height: f32,
};

@vertex
fn vs_ocean(@location(0) local_xz: vec2<f32>, @builtin(instance_index) wi: u32) -> VOut {
    let b = u.water_planes[wi];
    let water_y = u.water_heights[wi / 4u][wi % 4u];

    // Snap grid center to 2m steps so 3D mesh vertices never crawl/swim.
    let snap = 2.0;
    let cx = floor(u.eye.x / snap) * snap;
    let cz = floor(u.eye.z / snap) * snap;
    var uv_xz = vec2<f32>(cx, cz) + local_xz;
    uv_xz = vec2<f32>(
        clamp(uv_xz.x, b.x - 1.5, b.y + 1.5),
        clamp(uv_xz.y, b.z - 1.5, b.w + 1.5),
    );

    // Exact GodotOceanWaves vertex distance_factor: displacement falls off after 150m.
    let distance_factor = min(exp(-(length(uv_xz - u.eye.xz) - 150.0) * 0.007), 1.0);
    let amp_scale = max(u.optics.x, 0.0);

    // Exact GodotOceanWaves displacement sum (cascade 2 has displacement_scale = 0.0).
    let d0 = textureSampleLevel(fft_disp_tex, fft_samp, uv_xz * SCALE_0.xy, 0, 0.0).xyz * SCALE_0.z;
    let d1 = textureSampleLevel(fft_disp_tex, fft_samp, uv_xz * SCALE_1.xy, 1, 0.0).xyz * SCALE_1.z;
    let displacement = (d0 + d1) * amp_scale;

    let world_pos = vec3<f32>(
        uv_xz.x + displacement.x * distance_factor,
        water_y + displacement.y * distance_factor,
        uv_xz.y + displacement.z * distance_factor,
    );

    var out: VOut;
    out.pos = u.view_projection * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.uv_xz = uv_xz;
    out.wave_height = displacement.y;
    return out;
}

// Exact cubic B-spline filter weights from GodotOceanWaves water.gdshader
fn cubic_weights(a: f32) -> vec4<f32> {
    let a2 = a * a;
    let a3 = a2 * a;
    let w0 = -a3 + a2 * 3.0 - a * 3.0 + 1.0;
    let w1 = a3 * 3.0 - a2 * 6.0 + 4.0;
    let w2 = -a3 * 3.0 + a2 * 3.0 + a * 3.0 + 1.0;
    let w3 = a3;
    return vec4<f32>(w0, w1, w2, w3) / 6.0;
}

// Exact bicubic B-spline texture lookup from GodotOceanWaves water.gdshader
fn texture_bicubic(uv_in: vec2<f32>, layer: i32) -> vec4<f32> {
    let dims = vec2<f32>(FFT_MAP_SIZE, FFT_MAP_SIZE);
    let dims_inv = 1.0 / dims;
    let uvt = uv_in * dims + 0.5;
    let fuv = fract(uvt);
    let wx = cubic_weights(fuv.x);
    let wy = cubic_weights(fuv.y);
    let g = vec4<f32>(wx.xz + wx.yw, wy.xz + wy.yw);
    let fl = floor(uvt);
    let h = (vec4<f32>(wx.yw, wy.yw) / g + vec4<f32>(-1.5, 0.5, -1.5, 0.5) + vec4<f32>(fl.x, fl.x, fl.y, fl.y)) * vec4<f32>(dims_inv.x, dims_inv.x, dims_inv.y, dims_inv.y);
    let w = g.xz / (g.xz + g.yw);
    let s00 = textureSampleLevel(fft_norm_tex, fft_samp, vec2<f32>(h.y, h.w), layer, 0.0);
    let s10 = textureSampleLevel(fft_norm_tex, fft_samp, vec2<f32>(h.x, h.w), layer, 0.0);
    let s01 = textureSampleLevel(fft_norm_tex, fft_samp, vec2<f32>(h.y, h.z), layer, 0.0);
    let s11 = textureSampleLevel(fft_norm_tex, fft_samp, vec2<f32>(h.x, h.z), layer, 0.0);
    return mix(mix(s00, s10, w.x), mix(s01, s11, w.x), w.y);
}

fn sample_cascade_normal(uv_xz: vec2<f32>, scales: vec4<f32>, layer: i32) -> vec3<f32> {
    let coords = uv_xz * scales.xy;
    let ppm = FFT_MAP_SIZE * min(scales.x, scales.y);
    let bic = texture_bicubic(coords, layer);
    let bil = textureSampleLevel(fft_norm_tex, fft_samp, coords, layer, 0.0);
    let n = mix(bic, bil, min(1.0, ppm * 0.1));
    return vec3<f32>(n.x * scales.w, n.y * scales.w, n.w);
}

// Exact Smith masking-shadowing from GodotOceanWaves water.gdshader
fn smith_masking_shadowing(cos_theta: f32, alpha: f32) -> f32 {
    let ct = clamp(cos_theta, 0.001, 0.9999);
    let a = ct / max(alpha * sqrt(max(1.0 - ct * ct, 1e-6)), 1e-5);
    let a_sq = a * a;
    return select(0.0, (1.0 - 1.259 * a + 0.396 * a_sq) / max(3.535 * a + 2.181 * a_sq, 1e-5), a < 1.6);
}

// Exact GGX distribution from GodotOceanWaves water.gdshader
fn ggx_distribution(cos_theta: f32, alpha: f32) -> f32 {
    let a_sq = alpha * alpha;
    let d = 1.0 + (a_sq - 1.0) * cos_theta * cos_theta;
    return a_sq / max(PI * d * d, 1e-6);
}

fn sample_sky_env(dir: vec3<f32>) -> vec3<f32> {
    let d = normalize(dir);
    let u_s = atan2(d.z, d.x) * (1.0 / (2.0 * PI)) + 0.5;
    let v_s = acos(clamp(d.y, -1.0, 1.0)) * (1.0 / PI);
    return max(textureSampleLevel(sky_env_tex, linear_samp, vec2<f32>(u_s, v_s), 0.0).rgb, vec3<f32>(0.0));
}

@fragment
fn fs_ocean(input: VOut) -> @location(0) vec4<f32> {
    let target_dim = max(vec2<f32>(u.extents.zw), vec2<f32>(1.0));
    let full_dim = max(vec2<i32>(textureDimensions(scene_depth)), vec2<i32>(1));
    let full_max = max(full_dim - vec2<i32>(1), vec2<i32>(0));
    let uv = clamp(input.pos.xy / target_dim, vec2<f32>(0.0), vec2<f32>(1.0));
    let px = clamp(vec2<i32>(uv * vec2<f32>(full_dim)), vec2<i32>(0), full_max);
    let scene_d = textureLoad(scene_depth, px, 0);

    // Reverse-Z occlusion test: real 3D wave geometry intersects terrain, docks, walls, and characters.
    if (scene_d > 0.00001 && input.pos.z < scene_d) {
        discard;
    }

    var signed_depth = 80.0;
    if (scene_d > 0.00001) {
        let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
        let s_wh = u.inv_view_projection * vec4<f32>(ndc, scene_d, 1.0);
        let s_wp = s_wh.xyz / max(s_wh.w, 1e-6);
        signed_depth = input.world_pos.y - s_wp.y;
    }
    if (signed_depth <= 0.0) {
        discard;
    }
    let water_depth = max(signed_depth, 0.0);
    let edge_alpha = smoothstep(0.0, 0.22, water_depth);
    if (edge_alpha <= 0.002) {
        discard;
    }

    let to_cam = u.eye.xyz - input.world_pos;
    let dist = length(to_cam);
    let v = to_cam / max(dist, 1e-5);
    let sun_l2 = dot(u.sun_dir.xyz, u.sun_dir.xyz);
    let l = select(vec3<f32>(0.0, 1.0, 0.0), u.sun_dir.xyz * inverseSqrt(max(sun_l2, 1e-8)), sun_l2 > 1e-8);
    let daylight = max(u.sun_dir.w, 0.08);
    let light_color = max(u.sun_color.rgb * max(u.sun_color.w, 0.0), vec3<f32>(0.0));
    let amb_color = max(u.ambient_color.rgb, vec3<f32>(0.02));
    let fog_color = max(u.fog_color.rgb, vec3<f32>(0.0));
    let clarity = max(u.optics.y, 0.1);
    let foam_amt = max(u.optics.w, 0.0);
    let brightness = max(u.color.x, 0.0);
    let blue_mix = clamp(u.color.y, 0.0, 2.0);

    // Exact GodotOceanWaves 3-cascade bicubic/bilinear normal & foam accumulation.
    var gradient = sample_cascade_normal(input.uv_xz, SCALE_0, 0)
        + sample_cascade_normal(input.uv_xz, SCALE_1, 1)
        + sample_cascade_normal(input.uv_xz, SCALE_2, 2);

    var foam_factor = smoothstep(0.0, 1.0, gradient.z * 0.75) * exp(-dist * 0.0075) * foam_amt;

    // Interactive wake ripples/foam from PWE's 256x256 damped-wave sim.
    let sim_uv = (input.uv_xz - u.params.zw) / max(SIM_WORLD, 1e-3) + vec2<f32>(0.5);
    if (all(sim_uv > vec2<f32>(0.03)) && all(sim_uv < vec2<f32>(0.97))) {
        let tx = 1.0 / 256.0;
        let sim_c = textureSampleLevel(sim_tex, linear_samp, sim_uv, 0.0);
        let s_l = textureSampleLevel(sim_tex, linear_samp, sim_uv + vec2<f32>(-tx, 0.0), 0.0);
        let s_r = textureSampleLevel(sim_tex, linear_samp, sim_uv + vec2<f32>( tx, 0.0), 0.0);
        let s_u = textureSampleLevel(sim_tex, linear_samp, sim_uv + vec2<f32>(0.0, -tx), 0.0);
        let s_d = textureSampleLevel(sim_tex, linear_samp, sim_uv + vec2<f32>(0.0,  tx), 0.0);
        let sim_edge = min(min(sim_uv.x, 1.0 - sim_uv.x), min(sim_uv.y, 1.0 - sim_uv.y));
        let sim_fade = smoothstep(0.03, 0.14, sim_edge) * smoothstep(0.08, 0.75, water_depth);
        gradient.x += (s_r.r - s_l.r) * 1.1 * sim_fade;
        gradient.y += (s_d.r - s_u.r) * 1.1 * sim_fade;
        let wake_foam = (sim_c.b * 0.4 + (s_l.b + s_r.b + s_u.b + s_d.b) * 0.15) * sim_fade * foam_amt;
        foam_factor = clamp(foam_factor + wake_foam * 0.65, 0.0, 1.0);
    }

    // Exact GodotOceanWaves distance normal fade & normal vector.
    let norm_strength = 1.0;
    let g_xy = gradient.xy * mix(0.015, norm_strength, exp(-dist * 0.0175));
    let n = normalize(vec3<f32>(-g_xy.x, 1.0, -g_xy.y));

    let dot_nv = max(dot(n, v), 2e-5);
    let dot_nl = max(dot(n, l), 2e-5);

    // Exact GodotOceanWaves mat_water.tres roughness = 0.65 & Fresnel formulation.
    let base_roughness = 0.65;
    let fresnel = mix(
        pow(max(1.0 - dot_nv, 0.0), 5.0 * exp(-2.69 * base_roughness))
            / (1.0 + 22.7 * pow(base_roughness, 1.5)),
        1.0,
        REFLECTANCE,
    );
    let roughness = clamp((1.0 - fresnel) * foam_factor + 0.4, 0.08, 1.0);

    // Exact GodotOceanWaves light() BRDF: Smith masking-shadowing + GGX specular.
    let halfway = normalize(l + v);
    let light_mask = smith_masking_shadowing(dot_nv, roughness);
    let view_mask = smith_masking_shadowing(dot_nl, roughness);
    let microfacet = ggx_distribution(max(dot(n, halfway), 0.0), roughness);
    let geo_atten = 1.0 / (1.0 + light_mask + view_mask);
    let spec_light = fresnel * microfacet * geo_atten / (4.0 * dot_nv + 0.1) * light_color;

    // Exact GodotOceanWaves subsurface scattering (2019 GDC Atlas model).
    let sss_modifier = vec3<f32>(0.9, 1.15, 0.85);
    let sss_height = max(0.0, input.wave_height + 2.5)
        * pow(max(dot(l, -v), 0.0), 4.0)
        * pow(max(0.5 - 0.5 * dot(l, n), 0.0), 3.0);
    let sss_near = 0.5 * pow(dot_nv, 2.0);
    let lambertian = 0.5 * dot_nl;

    let water_base = mix(vec3<f32>(0.02, 0.13, 0.17), vec3<f32>(0.015, 0.145, 0.22), saturate(blue_mix * 0.5)) * brightness;
    let foam_color = vec3<f32>(0.88, 0.92, 0.96) * clamp(daylight + 0.18, 0.25, 1.25);

    // Beer-Lambert shallow refraction of scene bed behind real 3D wave surface.
    let sigma = mix(vec3<f32>(0.42, 0.11, 0.08), vec3<f32>(0.46, 0.10, 0.05), saturate(blue_mix * 0.5)) / clarity;
    let trans = exp(-sigma * clamp(water_depth / max(dot_nv, 0.35), 0.0, 42.0));
    var bed_col = water_base * daylight;
    if (u.flags.z != 0u) {
        let refract_uv = clamp(uv + n.xz * clamp(water_depth * 0.005, 0.0, 0.014), vec2<f32>(0.001), vec2<f32>(0.999));
        bed_col = max(textureSampleLevel(raster_bg, linear_samp, refract_uv, 0.0).rgb, vec3<f32>(0.0));
    }

    let diffuse_sss = (sss_height + sss_near) * sss_modifier / (1.0 + light_mask) + lambertian;
    let lit_water = mix(water_base * (amb_color * 0.55 + diffuse_sss * light_color), foam_color, foam_factor) * (1.0 - fresnel);
    let refl_dir = reflect(-v, n);
    let sky_refl = sample_sky_env(vec3<f32>(refl_dir.x, max(refl_dir.y, 0.02), refl_dir.z)) * (0.75 + daylight * 0.35);

    var col = mix(bed_col, lit_water + sky_refl * fresnel, saturate(1.0 - trans * (1.0 - fresnel - foam_factor))) + spec_light;

    let fog_f = clamp(1.0 - exp(-max(dist - 120.0, 0.0) * 0.00055), 0.0, 0.85);
    col = mix(col, fog_color, fog_f);

    let alpha = saturate(edge_alpha);
    return vec4<f32>(max(col, vec3<f32>(0.0)) * alpha, alpha);
}
"#;
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use gpu::VolumetricWaterGpu;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn shader_sources() -> [(&'static str, &'static str); 10] {
    [
        ("raywatcher fft butterfly", gpu::FFT_BUTTERFLY_SHADER),
        ("raywatcher fft spectrum", gpu::FFT_SPECTRUM_SHADER),
        ("raywatcher fft modulate", gpu::FFT_MODULATE_SHADER),
        ("raywatcher fft compute", gpu::FFT_COMPUTE_SHADER),
        ("raywatcher fft transpose", gpu::FFT_TRANSPOSE_SHADER),
        ("raywatcher fft unpack", gpu::FFT_UNPACK_SHADER),
        ("raywatcher water wave simulation", gpu::SIM_SHADER),
        ("raywatcher volumetric water shade", gpu::SHADE_SHADER),
        (
            "raywatcher volumetric water ocean mesh",
            gpu::OCEAN_MESH_SHADER,
        ),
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
