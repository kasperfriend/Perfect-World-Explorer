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

/// Curated presets for Auto PBR in Graphics settings.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum AutoPbrPreset {
    Faithful,
    #[default]
    Balanced,
    Cinematic,
}

impl AutoPbrPreset {
    pub const ALL: [Self; 3] = [Self::Faithful, Self::Balanced, Self::Cinematic];

    pub fn from_id(id: u8) -> Self {
        match id {
            0 => Self::Faithful,
            2 => Self::Cinematic,
            _ => Self::Balanced,
        }
    }

    pub fn id(self) -> u8 {
        match self {
            Self::Faithful => 0,
            Self::Balanced => 1,
            Self::Cinematic => 2,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Faithful => "Faithful (subtle)",
            Self::Balanced => "Balanced",
            Self::Cinematic => "Cinematic (rich)",
        }
    }

    /// Returns `(intensity, relief, specular, wetness)`.
    pub fn values(self) -> (f32, f32, f32, f32) {
        match self {
            Self::Faithful => (0.65, 0.80, 0.22, 0.25),
            Self::Balanced => (0.90, 1.15, 0.28, 0.35),
            Self::Cinematic => (1.00, 1.45, 0.38, 0.50),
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
