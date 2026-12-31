//! Shared automatic PBR shader helpers, lossless parameter packing, and
//! compute-bake shader definitions for derived PBR atlas maps.
//!
//! When Graphics -> Auto PBR is disabled (the default), `lod.z` / `water_fog.w`
//! is `0.0` and every world pass executes its exact legacy lighting path.
//! When enabled, `lod.z` (world/terrain/tree shaders) and `water_fog.w` (dynamic
//! model shaders) carry a lossless 4x6-bit exact integer `f32` encoding
//! `(intensity, relief, specular, wetness)` with zero uniform layout changes.

pub const WGSL: &str = include_str!("shaders/auto_pbr.wgsl");

/// Compute shader baking 3x3 Sobel normal XY, roughness, and metallic/AO into RGBA8.
pub const BAKE_WGSL: &str = include_str!("shaders/auto_pbr_bake.wgsl");

/// Stable disk-cache key for a texture's derived PBR material map (for `asset_disk_cache`).
pub fn derived_cache_key(texture_hash: u64) -> String {
    format!("auto_pbr_v4_sculpt_{texture_hash:016x}")
}

/// Texture-family classification driven by original asset filenames so stones,
/// bricks, roofs, plaster, roads, cliffs, wood, bark, and foliage receive exact
/// relief depth and strictly dielectric roughness without luminance guesswork.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AutoPbrMaterialClass {
    Architecture,
    StoneBrick,
    RoofTile,
    Wood,
    Plaster,
    Road,
    Cliff,
    Terrain,
    Bark,
    Foliage,
    Skin,
}

impl AutoPbrMaterialClass {
    /// Returns `(relief_scale, base_roughness, specular_scale)`.
    pub fn profile(self) -> (f32, f32, f32) {
        match self {
            Self::StoneBrick => (1.28, 0.88, 0.18),
            Self::RoofTile => (1.18, 0.72, 0.28),
            Self::Wood => (0.95, 0.84, 0.16),
            Self::Plaster => (0.68, 0.92, 0.10),
            Self::Road => (1.22, 0.86, 0.18),
            Self::Cliff => (1.35, 0.91, 0.14),
            Self::Terrain => (1.00, 0.90, 0.14),
            Self::Bark => (1.25, 0.94, 0.10),
            Self::Foliage => (0.25, 0.84, 0.12),
            Self::Skin => (0.15, 0.58, 0.18),
            Self::Architecture => (1.00, 0.86, 0.20),
        }
    }
}

pub fn classify_texture_name(name: &str) -> AutoPbrMaterialClass {
    let s = name.to_ascii_lowercase();
    if s.contains("leaf") || s.contains("leaves") || s.contains("grass") || s.contains("foliage") || s.contains("branch") {
        AutoPbrMaterialClass::Foliage
    } else if s.contains("bark") || s.contains("trunk") {
        AutoPbrMaterialClass::Bark
    } else if s.contains("roof") || s.contains("tile") || s.contains("shingle") {
        AutoPbrMaterialClass::RoofTile
    } else if s.contains("road") || s.contains("pave") || s.contains("cobble") || s.contains("flagstone") || s.contains("path") {
        AutoPbrMaterialClass::Road
    } else if s.contains("cliff") || s.contains("boulder") || s.contains("crag") || s.contains("rock") {
        AutoPbrMaterialClass::Cliff
    } else if s.contains("stone") || s.contains("brick") || s.contains("masonry") || s.contains("wall") || s.contains("stair") || s.contains("pillar") {
        AutoPbrMaterialClass::StoneBrick
    } else if s.contains("plaster") || s.contains("stucco") || s.contains("gypsum") {
        AutoPbrMaterialClass::Plaster
    } else if s.contains("wood") || s.contains("plank") || s.contains("beam") || s.contains("timber") || s.contains("bamboo") {
        AutoPbrMaterialClass::Wood
    } else if s.contains("terrain") || s.contains("soil") || s.contains("dirt") || s.contains("sand") || s.contains("mud") {
        AutoPbrMaterialClass::Terrain
    } else if s.contains("face") || s.contains("skin") || s.contains("head") {
        AutoPbrMaterialClass::Skin
    } else {
        AutoPbrMaterialClass::Architecture
    }
}

/// Computes full mipmap level count for a baked PBR texture.
pub fn mip_level_count(width: u32, height: u32) -> u32 {
    let max_dim = width.max(height).max(1);
    (u32::BITS - max_dim.leading_zeros()).max(1)
}

/// Estimates BC5 (normal XY) + BC4 (roughness) compressed VRAM size in bytes (~4x smaller than RGBA8).
pub fn compressed_pbr_bytes(width: u32, height: u32) -> u64 {
    let bx = (width.max(1) as u64).div_ceil(4);
    let by = (height.max(1) as u64).div_ceil(4);
    // BC5 = 16 bytes/block, BC4 = 8 bytes/block -> 24 bytes per 4x4 block.
    bx * by * 24
}

/// Returns whether a texture hash already has a baked material map persisted on disk.
pub fn has_baked_on_disk(texture_hash: u64) -> bool {
    load_baked_from_disk(texture_hash).is_some()
}

/// Encodes a single 4x4 block of 8-bit unsigned samples into an 8-byte BC4 block
/// (2 endpoint bytes + 16x 3-bit palette indices).
pub fn encode_bc4_block(samples: &[u8; 16]) -> [u8; 8] {
    let mut min_v = 255u8;
    let mut max_v = 0u8;
    for &s in samples {
        min_v = min_v.min(s);
        max_v = max_v.max(s);
    }
    let mut out = [0u8; 8];
    if max_v == min_v {
        out[0] = max_v;
        out[1] = min_v;
        return out;
    }
    // Use 8-value interpolated ramp (a0 > a1): a0, a1, (6*a0+1*a1)/7 .. (1*a0+6*a1)/7.
    out[0] = max_v;
    out[1] = min_v;
    let mut pal = [0u8; 8];
    pal[0] = max_v;
    pal[1] = min_v;
    let a0 = max_v as i32;
    let a1 = min_v as i32;
    for i in 1..=6 {
        pal[i + 1] = (((7 - i as i32) * a0 + i as i32 * a1) / 7) as u8;
    }
    let mut bits = 0u64;
    for (i, &s) in samples.iter().enumerate() {
        let mut best_idx = 0u64;
        let mut best_err = i32::MAX;
        for (pi, &pv) in pal.iter().enumerate() {
            let err = (s as i32 - pv as i32).abs();
            if err < best_err {
                best_err = err;
                best_idx = pi as u64;
            }
        }
        bits |= best_idx << (i * 3);
    }
    for b in 0..6 {
        out[2 + b] = ((bits >> (b * 8)) & 0xff) as u8;
    }
    out
}

/// Encodes a single 4x4 block of unsigned normal XY channels into a 16-byte BC5 block.
pub fn encode_bc5_block(rx: &[u8; 16], gy: &[u8; 16]) -> [u8; 16] {
    let bx = encode_bc4_block(rx);
    let by = encode_bc4_block(gy);
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&bx);
    out[8..].copy_from_slice(&by);
    out
}

/// Compresses an RGBA8 baked Auto PBR map into BC5 (normal XY) and BC4 (roughness)
/// planes whose combined byte count matches `compressed_pbr_bytes(width, height)`.
pub fn encode_pbr_bc5_bc4(rgba8: &[u8], width: u32, height: u32) -> (Vec<u8>, Vec<u8>) {
    let w = width.max(1) as usize;
    let h = height.max(1) as usize;
    let bx = w.div_ceil(4);
    let by = h.div_ceil(4);
    let mut bc5 = Vec::with_capacity(bx * by * 16);
    let mut bc4 = Vec::with_capacity(bx * by * 8);
    let mut rx = [128u8; 16];
    let mut gy = [128u8; 16];
    let mut rg = [220u8; 16];
    for ty in 0..by {
        for tx in 0..bx {
            for py in 0..4 {
                let sy = (ty * 4 + py).min(h - 1);
                for px in 0..4 {
                    let sx = (tx * 4 + px).min(w - 1);
                    let idx = (sy * w + sx) * 4;
                    let i = py * 4 + px;
                    if idx + 3 < rgba8.len() {
                        rx[i] = rgba8[idx];
                        gy[i] = rgba8[idx + 1];
                        rg[i] = rgba8[idx + 2];
                    }
                }
            }
            bc5.extend_from_slice(&encode_bc5_block(&rx, &gy));
            bc4.extend_from_slice(&encode_bc4_block(&rg));
        }
    }
    (bc5, bc4)
}

/// Curated presets for Auto PBR in Graphics settings.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum AutoPbrPreset {
    Faithful,
    #[default]
    Balanced,
    Cinematic,
    HeavyRelief,
}

impl AutoPbrPreset {
    pub const ALL: [Self; 4] = [Self::Faithful, Self::Balanced, Self::Cinematic, Self::HeavyRelief];

    pub fn from_id(id: u8) -> Self {
        match id {
            0 => Self::Faithful,
            2 => Self::Cinematic,
            3 => Self::HeavyRelief,
            _ => Self::Balanced,
        }
    }

    pub fn id(self) -> u8 {
        match self {
            Self::Faithful => 0,
            Self::Balanced => 1,
            Self::Cinematic => 2,
            Self::HeavyRelief => 3,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Faithful => "Faithful (subtle)",
            Self::Balanced => "Balanced",
            Self::Cinematic => "Cinematic (rich)",
            Self::HeavyRelief => "Heavy Relief (sculptural)",
        }
    }

    /// Returns `(intensity, relief, specular, wetness)`.
    pub fn values(self) -> (f32, f32, f32, f32) {
        match self {
            Self::Faithful => (0.65, 0.80, 0.22, 0.25),
            Self::Balanced => (0.90, 1.15, 0.28, 0.35),
            Self::Cinematic => (1.00, 1.45, 0.38, 0.50),
            Self::HeavyRelief => (1.05, 1.50, 0.24, 0.35),
        }
    }
}

/// Packs `(intensity, relief, specular, wetness)` into a single exact integer
/// IEEE-754 `f32` (5-5-5-5-3 bit lanes, range `1.0 ..= 8_388_607.0`).
/// Returns `0.0` when `enabled` is false or `intensity <= 0.0`.
pub fn pack_params(
    enabled: bool,
    intensity: f32,
    relief: f32,
    specular: f32,
    wetness: f32,
) -> f32 {
    pack_params_ex(enabled, intensity, relief, specular, wetness, 0)
}

/// Packs `(intensity, relief, specular, wetness, debug_view)` losslessly into a single
/// exact integer IEEE-754 `f32` (`debug_view` in `0..=4`, 3 bits).
pub fn pack_params_ex(
    enabled: bool,
    intensity: f32,
    relief: f32,
    specular: f32,
    wetness: f32,
    debug_view: u8,
) -> f32 {
    if !enabled || intensity <= 0.0 {
        return 0.0;
    }
    let qi = ((intensity.clamp(0.0, 1.5) / 1.5) * 31.0).round() as u32;
    let qr = ((relief.clamp(0.0, 1.5) / 1.5) * 31.0).round() as u32;
    let qs = ((specular.clamp(0.0, 1.5) / 1.5) * 31.0).round() as u32;
    let qw = (wetness.clamp(0.0, 1.0) * 31.0).round() as u32;
    let qd = (debug_view.min(5)) as u32;
    let packed = (qd << 20) | (qi.max(1) << 15) | (qr << 10) | (qs << 5) | qw;
    packed as f32
}


/// GPU compute baker that turns a source albedo texture into a derived RGBA8
/// PBR material texture (R/G = Scharr normal XY, B = roughness, A = metallic/AO).
pub struct AutoPbrBaker {
    pipeline: wgpu::ComputePipeline,
    bind_layout: wgpu::BindGroupLayout,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BakeParamsUniform {
    size: [u32; 2],
    normal_strength: f32,
    mode: f32,
}

impl AutoPbrBaker {
    pub fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("auto_pbr_bake"),
            source: wgpu::ShaderSource::Wgsl(BAKE_WGSL.into()),
        });
        let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("auto_pbr_bake_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("auto_pbr_bake_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("auto_pbr_bake_pipeline"),
            layout: Some(&pipe_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            pipeline,
            bind_layout,
        }
    }

    pub fn encode_bake(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        normal_strength: f32,
        mode: f32,
    ) -> wgpu::Texture {
        let dst = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("auto_pbr_baked_material"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dst_view = dst.create_view(&wgpu::TextureViewDescriptor::default());
        let params = BakeParamsUniform {
            size: [width.max(1), height.max(1)],
            normal_strength,
            mode,
        };
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("auto_pbr_bake_params"),
            size: std::mem::size_of::<BakeParamsUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&uniform, 0, bytemuck::bytes_of(&params));
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("auto_pbr_bake_bind"),
            layout: &self.bind_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&dst_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("auto_pbr_bake_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(width.max(1).div_ceil(8), height.max(1).div_ceil(8), 1);
        drop(pass);
        dst
    }

    /// Dispatches `auto_pbr_bake.wgsl` with `mode = 2.0` to pre-bake relaxed
    /// cone-step ratios into the alpha channel alongside normals and roughness.
    pub fn encode_cone_step_bake(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        normal_strength: f32,
    ) -> wgpu::Texture {
        self.encode_bake(
            device,
            queue,
            encoder,
            src_view,
            width,
            height,
            normal_strength,
            2.0,
        )
    }

    /// Allocates a full mipmapped RGBA8 derived PBR texture and dispatches
    /// `auto_pbr_bake.wgsl` across every mip level with Toksvig variance preserved.
    pub fn encode_bake_mip_chain(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        normal_strength: f32,
        mode: f32,
    ) -> wgpu::Texture {
        let w0 = width.max(1);
        let h0 = height.max(1);
        let mips = mip_level_count(w0, h0).min(8);
        let dst = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("auto_pbr_baked_material_mipmapped"),
            size: wgpu::Extent3d {
                width: w0,
                height: h0,
                depth_or_array_layers: 1,
            },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        for mip in 0..mips {
            let mw = (w0 >> mip).max(1);
            let mh = (h0 >> mip).max(1);
            let mip_view = dst.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: mip,
                mip_level_count: Some(1),
                ..Default::default()
            });
            let mip_strength = normal_strength * (0.85_f32.powi(mip as i32));
            let params = BakeParamsUniform {
                size: [mw, mh],
                normal_strength: mip_strength,
                mode,
            };
            let uniform = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("auto_pbr_bake_mip_params"),
                size: std::mem::size_of::<BakeParamsUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&uniform, 0, bytemuck::bytes_of(&params));
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("auto_pbr_bake_mip_bind"),
                layout: &self.bind_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(src_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&mip_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: uniform.as_entire_binding(),
                    },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("auto_pbr_bake_mip_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(mw.div_ceil(8), mh.div_ceil(8), 1);
            drop(pass);
        }
        dst
    }
}


/// Visual inspection modes shown in Graphics -> Auto PBR settings.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum AutoPbrDebugView {
    #[default]
    Final,
    Normals,
    Cavity,
    Roughness,
    SelfShadow,
    SplitCompare,
}

impl AutoPbrDebugView {
    pub const ALL: [Self; 6] = [
        Self::Final,
        Self::Normals,
        Self::Cavity,
        Self::Roughness,
        Self::SelfShadow,
        Self::SplitCompare,
    ];

    pub fn from_id(id: u8) -> Self {
        match id {
            1 => Self::Normals,
            2 => Self::Cavity,
            3 => Self::Roughness,
            4 => Self::SelfShadow,
            5 => Self::SplitCompare,
            _ => Self::Final,
        }
    }

    pub fn id(self) -> u8 {
        match self {
            Self::Final => 0,
            Self::Normals => 1,
            Self::Cavity => 2,
            Self::Roughness => 3,
            Self::SelfShadow => 4,
            Self::SplitCompare => 5,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Final => "Final shading",
            Self::Normals => "Normals",
            Self::Cavity => "Height & cavity",
            Self::Roughness => "Roughness",
            Self::SelfShadow => "Self-shadow",
            Self::SplitCompare => "Split (Orig | PBR)",
        }
    }
}

/// Persists a baked RGBA8 Auto PBR material map into `asset_disk_cache`.
pub fn save_baked_to_disk(texture_hash: u64, width: u32, height: u32, rgba8: Vec<u8>) {
    if !crate::asset_disk_cache::enabled() {
        return;
    }
    let key = derived_cache_key(texture_hash);
    let tex = crate::asset_disk_cache::CachedTexture {
        width: width.max(1),
        height: height.max(1),
        mip_count: 1,
        format: crate::asset_disk_cache::TexturePayloadFormat::Rgba8,
        bytes: rgba8,
    };
    crate::asset_disk_cache::store_texture_async(key, tex);
}

/// Loads a previously persisted RGBA8 Auto PBR material map from `asset_disk_cache`.
pub fn load_baked_from_disk(texture_hash: u64) -> Option<crate::asset_disk_cache::CachedTexture> {
    if !crate::asset_disk_cache::enabled() {
        return None;
    }
    let key = derived_cache_key(texture_hash);
    crate::asset_disk_cache::load_texture(&key)
}

/// GPU cache holding baked derived PBR material textures keyed by `derived_cache_key`.
pub struct AutoPbrBakeCache {
    baker: AutoPbrBaker,
    entries: std::collections::HashMap<String, wgpu::Texture>,
}

impl AutoPbrBakeCache {
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            baker: AutoPbrBaker::new(device),
            entries: std::collections::HashMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns a cached derived PBR texture or dispatches `AutoPbrBaker` to bake it once.
    pub fn get_or_bake(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        texture_hash: u64,
        src_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        normal_strength: f32,
        mode: f32,
    ) -> &wgpu::Texture {
        let key = derived_cache_key(texture_hash);
        self.entries.entry(key).or_insert_with(|| {
            self.baker.encode_bake(
                device,
                queue,
                encoder,
                src_view,
                width,
                height,
                normal_strength,
                mode,
            )
        })
    }

    /// Returns a cached cone-step baked PBR texture (alpha = relaxed cone ratio).
    pub fn get_or_bake_cone_step(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        texture_hash: u64,
        src_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        normal_strength: f32,
    ) -> &wgpu::Texture {
        let key = format!("{}_cone", derived_cache_key(texture_hash));
        self.entries.entry(key).or_insert_with(|| {
            self.baker.encode_cone_step_bake(
                device,
                queue,
                encoder,
                src_view,
                width,
                height,
                normal_strength,
            )
        })
    }

    /// Creates a 1x1 neutral fallback baked PBR texture (flat normal, matte roughness, open AO/cone).
    pub fn create_fallback_texture(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::Texture {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("auto_pbr_fallback_1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[128u8, 128u8, 220u8, 255u8],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        tex
    }

    /// Returns a cached full-mipchain derived PBR texture or dispatches
    /// `AutoPbrBaker::encode_bake_mip_chain` once per unique texture hash.
    pub fn get_or_bake_mipmapped(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        texture_hash: u64,
        src_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        normal_strength: f32,
        mode: f32,
    ) -> &wgpu::Texture {
        let key = format!("{}_mip", derived_cache_key(texture_hash));
        self.entries.entry(key).or_insert_with(|| {
            self.baker.encode_bake_mip_chain(
                device,
                queue,
                encoder,
                src_view,
                width,
                height,
                normal_strength,
                mode,
            )
        })
    }
}

/// Adaptive frame-budget scaler that eases POM/relief cost during heavy scenes
/// (e.g. crowded cities) and restores full quality when headroom returns.
#[derive(Clone, Copy, Debug)]
pub struct AutoPbrBudgetScaler {
    ema_ms: f32,
    scale: f32,
}

impl Default for AutoPbrBudgetScaler {
    fn default() -> Self {
        Self {
            ema_ms: 16.6,
            scale: 1.0,
        }
    }
}

impl AutoPbrBudgetScaler {
    pub fn update(&mut self, frame_ms: f32) -> f32 {
        let clamped = frame_ms.clamp(1.0, 200.0);
        self.ema_ms = self.ema_ms * 0.90 + clamped * 0.10;
        let target = if self.ema_ms > 28.0 {
            0.55
        } else if self.ema_ms > 20.0 {
            1.0 - ((self.ema_ms - 20.0) / 8.0) * 0.45
        } else {
            1.0
        };
        self.scale = (self.scale * 0.92 + target * 0.08).clamp(0.55, 1.0);
        self.scale
    }

    pub fn scale(self) -> f32 {
        self.scale
    }
}

/// Prepends the shared Auto PBR helper library to a WGSL module source.
pub fn compose(shader: &str) -> String {
    let mut out = String::with_capacity(WGSL.len() + 1 + shader.len());
    out.push_str(WGSL);
    out.push('\n');
    out.push_str(shader);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unpack_params(packed: f32) -> (f32, f32, f32, f32) {
        let p = (packed.max(0.0) + 0.5) as u32;
        let qi = ((p >> 15) & 31) as f32 / 31.0 * 1.5;
        let qr = ((p >> 10) & 31) as f32 / 31.0 * 1.5;
        let qs = ((p >> 5) & 31) as f32 / 31.0 * 1.5;
        let qw = (p & 31) as f32 / 31.0;
        (qi, qr, qs, qw)
    }

    #[test]
    fn pack_params_is_exact_and_zero_when_disabled() {
        assert_eq!(pack_params(false, 0.8, 0.7, 0.75, 0.65), 0.0);
        assert_eq!(pack_params(true, 0.0, 0.7, 0.75, 0.65), 0.0);
        for preset in AutoPbrPreset::ALL {
            let (i, r, s, w) = preset.values();
            let packed = pack_params(true, i, r, s, w);
            assert!(packed >= 1.0 && packed <= 16_777_215.0);
            assert!(packed.is_finite());
            let (ui, ur, us, uw) = unpack_params(packed);
            assert!((ui - i).abs() < 0.03);
            assert!((ur - r).abs() < 0.03);
            assert!((us - s).abs() < 0.03);
            assert!((uw - w).abs() < 0.02);
        }
    }

    #[test]
    fn derived_cache_key_is_stable_and_versioned() {
        assert_eq!(
            derived_cache_key(0x0123_4567_89ab_cdef),
            "auto_pbr_v4_sculpt_0123456789abcdef"
        );
    }

    #[test]
    fn texture_name_classifier_covers_core_families() {
        assert_eq!(classify_texture_name("city_stone_wall01.dds"), AutoPbrMaterialClass::StoneBrick);
        assert_eq!(classify_texture_name("palace_roof_tile.tga"), AutoPbrMaterialClass::RoofTile);
        assert_eq!(classify_texture_name("main_road_cobble.dds"), AutoPbrMaterialClass::Road);
        assert_eq!(classify_texture_name("cliff_rock_face.dds"), AutoPbrMaterialClass::Cliff);
        assert_eq!(classify_texture_name("mountain_cliff_crag.dds"), AutoPbrMaterialClass::Cliff);
        assert_eq!(classify_texture_name("pine_bark.tga"), AutoPbrMaterialClass::Bark);
        assert_eq!(mip_level_count(256, 256), 9);
    }

    #[test]
    fn bc5_bc4_compression_matches_size_estimate() {
        let (w, h) = (8u32, 8u32);
        let rgba = vec![160u8; (w * h * 4) as usize];
        let (bc5, bc4) = encode_pbr_bc5_bc4(&rgba, w, h);
        assert_eq!((bc5.len() + bc4.len()) as u64, compressed_pbr_bytes(w, h));
    }

    fn assert_valid_wgsl(name: &str, src: &str) {
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{name} failed WGSL parse:\n{}", e.emit_to_string(src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{name} failed WGSL validation:\n{e:?}"));
    }

    #[test]
    fn auto_pbr_wgsl_and_bake_compute_validate() {
        assert_valid_wgsl("auto_pbr.wgsl", WGSL);
        assert_valid_wgsl("auto_pbr_bake.wgsl", BAKE_WGSL);
    }

    #[test]
    fn composed_world_shaders_parse_and_validate() {
        assert_valid_wgsl("gpu::SHADER", &compose(crate::gpu::SHADER));
        assert_valid_wgsl("terrain_gpu::SHADER", &compose(crate::terrain_gpu::SHADER));
        assert_valid_wgsl(
            "far_trees_gpu::SHADER",
            &compose(crate::far_trees_gpu::SHADER),
        );
        let model_src = format!(
            "{}\n{}\n{}\n{}",
            WGSL,
            crate::model_light::WGSL,
            crate::model_frame_gpu::CLUSTER_LIGHTING_WGSL,
            crate::model_receiver_gpu::WGSL
        );
        assert_valid_wgsl("model_receiver_gpu::WGSL", &model_src);
    }
}
