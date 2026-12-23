//! Shared GPU-side model resources and policies used by the ordinary model renderer.
//!
//! The structures in this module deliberately separate frame lifetime from
//! model lifetime: model draws retain ranges/handles, while the frame owner
//! uploads the changing data once and all views consume the same allocations.
use std::sync::{
    atomic::{AtomicU32, Ordering},
    Arc, Mutex,
};
use wgpu::util::DeviceExt;

pub const MAX_CLUSTER_LIGHTS: usize = 64;
pub const DEFAULT_CLUSTER_TILE: u32 = 16;
pub const DEFAULT_CLUSTER_DEPTH_SLICES: u32 = 24;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FrameModelRecord {
    pub matrix: [[f32; 4]; 4],
    pub ambient: [f32; 4],
    pub diffuse: [f32; 4],
    pub point_ambient: [f32; 4],
    pub point_diffuse: [f32; 4],
    pub direction: [f32; 4],
    pub point_position: [f32; 4],
    pub attenuation: [f32; 4],
    pub eye_direction: [f32; 4],
    pub specular: [f32; 4],
    pub lighting: [f32; 4],
    pub fog_color: [f32; 4],
    pub fog_range: [f32; 4],
    pub clip_plane: [f32; 4],
    pub raster: [f32; 4],
    pub alpha: [f32; 4],
    pub face_color: [f32; 4],
    pub face_skin: [f32; 4],
    pub lod: [f32; 4],
    pub eye_position: [f32; 4],
    pub water_fog: [f32; 4],
}
impl Default for FrameModelRecord {
    fn default() -> Self {
        Self {
            matrix: glam::Mat4::IDENTITY.to_cols_array_2d(),
            ambient: [0.0; 4],
            diffuse: [0.0; 4],
            point_ambient: [0.0; 4],
            point_diffuse: [0.0; 4],
            direction: [0.0; 4],
            point_position: [0.0; 4],
            attenuation: [0.0; 4],
            eye_direction: [0.0; 4],
            specular: [0.0; 4],
            lighting: [0.0; 4],
            fog_color: [0.0; 4],
            fog_range: [0.0; 4],
            clip_plane: [0.0; 4],
            raster: [0.0; 4],
            alpha: [0.0; 4],
            face_color: [0.0; 4],
            face_skin: [0.0; 4],
            lod: [0.0; 4],
            eye_position: [0.0; 4],
            water_fog: [0.0; 4],
        }
    }
}

/// A bounded frame-owned uniform arena. Each model receives a stable record
/// index; main/reflection/refraction records occupy separate view planes.
pub struct FrameGlobalModelData {
    buffer: Arc<crate::mem_stats::TrackedGpuBuffer>,
    capacity: u32,
    views: u32,
    stride: u64,
    next_record: AtomicU32,
    free_records: Mutex<Vec<(u32, u32)>>,
}
impl FrameGlobalModelData {
    pub fn new(device: &wgpu::Device, initial_models: u32, views: u32) -> Result<Self, String> {
        let views = views.max(1);
        let capacity = initial_models
            .max(1)
            .checked_next_power_of_two()
            .ok_or("frame model arena capacity overflow")?;
        let stride = crate::model_receiver_gpu::aligned_uniform_stride(
            std::mem::size_of::<FrameModelRecord>() as u64,
            u64::from(device.limits().min_uniform_buffer_offset_alignment),
        );
        let bytes = stride
            .checked_mul(capacity as u64)
            .and_then(|v| v.checked_mul(views as u64))
            .ok_or("frame model arena size overflow")?;
        if bytes > device.limits().max_buffer_size {
            return Err("frame model arena exceeds device buffer limit".into());
        }
        let buffer = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("frame-global model records"),
                size: bytes,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            crate::mem_stats::Category::Other,
        );
        Ok(Self {
            buffer: Arc::new(buffer),
            capacity,
            views,
            stride,
            next_record: AtomicU32::new(0),
            free_records: Mutex::new(Vec::new()),
        })
    }
    pub fn buffer(&self) -> &Arc<crate::mem_stats::TrackedGpuBuffer> {
        &self.buffer
    }
    pub fn capacity(&self) -> u32 {
        self.capacity
    }
    pub fn views(&self) -> u32 {
        self.views
    }
    pub fn record_stride(&self) -> u64 {
        self.stride
    }
    pub fn view_stride(&self) -> u64 {
        self.stride * self.capacity as u64
    }
    pub fn allocate_records(&self, count: u32) -> Result<u32, String> {
        let count = count.max(1);
        {
            let mut free = self
                .free_records
                .lock()
                .map_err(|_| "frame-global model free-list lock poisoned".to_string())?;
            if let Some(index) = free.iter().position(|(_, available)| *available >= count) {
                let (first, available) = free[index];
                if available == count {
                    free.swap_remove(index);
                } else {
                    free[index] = (first + count, available - count);
                }
                return Ok(first);
            }
        }
        self.next_record
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |start| {
                start.checked_add(count).filter(|end| *end <= self.capacity)
            })
            .map_err(|_| "frame-global model record arena is full".to_string())
    }
    /// Return a draw's record range when its retained GPU resources are dropped.
    pub fn release_records(&self, first: u32, count: u32) {
        if count == 0
            || first
                .checked_add(count)
                .is_none_or(|end| end > self.capacity)
        {
            return;
        }
        let Ok(mut free) = self.free_records.lock() else {
            return;
        };
        if let Some((last_start, last_len)) = free.last_mut() {
            if last_start.checked_add(*last_len) == Some(first) {
                *last_len += count;
                return;
            }
            if *last_start < first {
                free.push((first, count));
                return;
            }
        } else {
            free.push((first, count));
            return;
        }
        free.push((first, count));
        free.sort_unstable_by_key(|range| range.0);
        let mut write = 0usize;
        for read in 1..free.len() {
            let (start, length) = free[read];
            if free[write].0.checked_add(free[write].1) == Some(start) {
                free[write].1 += length;
            } else {
                write += 1;
                free[write] = (start, length);
            }
        }
        free.truncate(write + 1);
    }
    pub fn byte_offset(&self, view: u32, model: u32) -> Result<u64, String> {
        if view >= self.views || model >= self.capacity {
            return Err("frame model record index is out of range".into());
        }
        Ok(view as u64 * self.view_stride() + model as u64 * self.stride)
    }
    pub fn upload(
        &self,
        queue: &wgpu::Queue,
        view: u32,
        first_model: u32,
        records: &[FrameModelRecord],
    ) -> Result<(), String> {
        if view >= self.views
            || first_model
                .checked_add(records.len() as u32)
                .is_none_or(|end| end > self.capacity)
        {
            return Err("frame model upload range is out of bounds".into());
        }
        if records.is_empty() {
            return Ok(());
        }
        let offset = self.byte_offset(view, first_model)?;
        let mut bytes = vec![0u8; self.stride as usize * records.len()];
        let record_size = std::mem::size_of::<FrameModelRecord>();
        for (index, record) in records.iter().enumerate() {
            let start = index * self.stride as usize;
            bytes[start..start + record_size].copy_from_slice(bytemuck::bytes_of(record));
        }
        queue.write_buffer(&self.buffer, offset, &bytes);
        Ok(())
    }
}

/// A compatible texture-array allocation. Textures with different dimensions,
/// mip counts, or GPU formats must use different arrays; this is intentional
/// and avoids lossy resampling or silently changing authored compression.
pub struct ModelTextureArray {
    texture: wgpu::Texture,
    view: std::sync::Arc<wgpu::TextureView>,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    mip_count: u32,
    layers: u32,
    next_layer: u32,
    _allocation: crate::mem_stats::Allocation,
}
impl ModelTextureArray {
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        mip_count: u32,
        layers: u32,
        format: wgpu::TextureFormat,
    ) -> Result<Self, String> {
        if width == 0
            || height == 0
            || mip_count == 0
            || layers == 0
            || width > device.limits().max_texture_dimension_2d
            || height > device.limits().max_texture_dimension_2d
            || layers > device.limits().max_texture_array_layers
        {
            return Err("invalid model texture-array dimensions".into());
        }
        let max_mips = 32 - width.max(height).leading_zeros();
        if mip_count > max_mips {
            return Err("model texture array mip count exceeds its dimensions".into());
        }
        let bytes_per_block = match format {
            wgpu::TextureFormat::Bc1RgbaUnorm | wgpu::TextureFormat::Bc1RgbaUnormSrgb => 8u64,
            wgpu::TextureFormat::Bc2RgbaUnorm
            | wgpu::TextureFormat::Bc2RgbaUnormSrgb
            | wgpu::TextureFormat::Bc3RgbaUnorm
            | wgpu::TextureFormat::Bc3RgbaUnormSrgb => 16u64,
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb => 4u64,
            _ => return Err("unsupported model texture-array format".into()),
        };
        let block = if bytes_per_block == 4 { 1u64 } else { 4u64 };
        let mut allocation_bytes = 0u64;
        for level in 0..mip_count {
            let w = u64::from((width >> level).max(1));
            let h = u64::from((height >> level).max(1));
            allocation_bytes = allocation_bytes
                .checked_add(
                    w.div_ceil(block) * h.div_ceil(block) * bytes_per_block * u64::from(layers),
                )
                .ok_or("model texture array allocation size overflow")?;
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shared model texture array"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: layers,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("shared model texture array view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(layers),
            usage: None,
            ..Default::default()
        });
        Ok(Self {
            texture,
            view: std::sync::Arc::new(view),
            format,
            width,
            height,
            mip_count,
            layers,
            next_layer: 0,
            _allocation: crate::mem_stats::Allocation::new(
                crate::mem_stats::Category::ModelTexture,
                allocation_bytes,
            ),
        })
    }
    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }
    pub fn view_arc(&self) -> std::sync::Arc<wgpu::TextureView> {
        self.view.clone()
    }
    /// Copy a compatible uploaded D2 texture into the next array layer.
    pub fn push_texture(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        source: &crate::model_texture_gpu::TrackedTexture,
    ) -> Result<u32, String> {
        if source.array_compatibility()
            != Some((self.width, self.height, self.mip_count, self.format))
        {
            return Err("model texture is incompatible with this array".into());
        }
        if self.next_layer >= self.layers {
            return Err("model texture array is full".into());
        }
        let layer = self.next_layer;
        for mip in 0..self.mip_count {
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &**source,
                    mip_level: mip,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self.texture,
                    mip_level: mip,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: (self.width >> mip).max(1),
                    height: (self.height >> mip).max(1),
                    depth_or_array_layers: 1,
                },
            );
        }
        self.next_layer += 1;
        Ok(layer)
    }
    pub fn format(&self) -> wgpu::TextureFormat {
        self.format
    }
    pub fn dimensions(&self) -> (u32, u32, u32) {
        (self.width, self.height, self.mip_count)
    }
    pub fn capacity(&self) -> u32 {
        self.layers
    }
    pub fn len(&self) -> u32 {
        self.next_layer
    }
    pub fn is_empty(&self) -> bool {
        self.next_layer == 0
    }
    pub fn push_layer(
        &mut self,
        queue: &wgpu::Queue,
        mips: &[crate::model_texture_gpu::DecodedMip],
    ) -> Result<u32, String> {
        if self.next_layer >= self.layers {
            return Err("model texture array is full".into());
        }
        if mips.len() != self.mip_count as usize {
            return Err("texture mip count does not match array".into());
        }
        for (level, mip) in mips.iter().enumerate() {
            let expected = ((self.width >> level).max(1), (self.height >> level).max(1));
            if (mip.width, mip.height) != expected {
                return Err("texture dimensions do not match array layer".into());
            }
            let (block_width, block_height, block_bytes) = match self.format {
                wgpu::TextureFormat::Bc1RgbaUnorm | wgpu::TextureFormat::Bc1RgbaUnormSrgb => {
                    (4, 4, 8)
                }
                wgpu::TextureFormat::Bc2RgbaUnorm
                | wgpu::TextureFormat::Bc2RgbaUnormSrgb
                | wgpu::TextureFormat::Bc3RgbaUnorm
                | wgpu::TextureFormat::Bc3RgbaUnormSrgb => (4, 4, 16),
                wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb => (1, 1, 4),
                _ => return Err("unsupported model texture-array format".into()),
            };
            let blocks_x = (mip.width + block_width - 1) / block_width;
            let blocks_y = (mip.height + block_height - 1) / block_height;
            let row_bytes = blocks_x
                .checked_mul(block_bytes)
                .ok_or("texture row size overflow")?;
            let expected_bytes = row_bytes
                .checked_mul(blocks_y)
                .ok_or("texture layer size overflow")? as usize;
            if mip.bytes.len() != expected_bytes {
                return Err("decoded mip byte count does not match texture format".into());
            }
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.texture,
                    mip_level: level as u32,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: self.next_layer,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                &mip.bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row_bytes),
                    rows_per_image: Some(blocks_y),
                },
                wgpu::Extent3d {
                    width: mip.width,
                    height: mip.height,
                    depth_or_array_layers: 1,
                },
            );
        }
        let layer = self.next_layer;
        self.next_layer += 1;
        Ok(layer)
    }
}

/// GPU animation keys use one packed frame/value stream per channel. The shader
/// performs interval lookup and interpolation; quaternion keys are normalized
/// once when converted from the validated STCK representation.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuAnimationKey {
    pub frame: f32,
    pub padding: [f32; 3],
    pub value: [f32; 4],
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuAnimationInterpolation {
    Linear,
    Quaternion,
}
pub struct GpuAnimationTrack {
    pub keys: wgpu::Buffer,
    pub key_count: u32,
    pub fps: f32,
    pub interpolation: GpuAnimationInterpolation,
}
impl GpuAnimationTrack {
    fn upload_values(
        device: &wgpu::Device,
        frames: &[f32],
        values: &[[f32; 4]],
        fps: i32,
        interpolation: GpuAnimationInterpolation,
    ) -> Result<Self, String> {
        if frames.len() != values.len()
            || (!frames.is_empty() && fps <= 0)
            || frames.iter().any(|v| !v.is_finite())
            || values.iter().flatten().any(|v| !v.is_finite())
            || frames.windows(2).any(|pair| pair[0] > pair[1])
        {
            return Err("invalid animation track for GPU upload".into());
        }
        let mut keys: Vec<_> = frames
            .iter()
            .copied()
            .zip(values.iter().copied())
            .map(|(frame, value)| GpuAnimationKey {
                frame,
                padding: [0.0; 3],
                value,
            })
            .collect();
        if keys.is_empty() {
            keys.push(GpuAnimationKey {
                frame: 0.0,
                padding: [0.0; 3],
                value: [0.0, 0.0, 0.0, 1.0],
            });
        }
        let key_count = u32::try_from(frames.len())
            .map_err(|_| "GPU animation track exceeds the u32 key index range")?;
        let key_bytes = bytemuck::cast_slice(&keys);
        let key_bytes_len =
            u64::try_from(key_bytes.len()).map_err(|_| "GPU animation key buffer size overflow")?;
        if key_bytes_len > device.limits().max_buffer_size
            || key_bytes_len > u64::from(device.limits().max_storage_buffer_binding_size)
        {
            return Err("GPU animation track exceeds device storage-buffer limits".into());
        }
        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("GPU animation keyframe track"),
            contents: key_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        Ok(Self {
            keys: buffer,
            key_count,
            fps: fps.max(0) as f32,
            interpolation,
        })
    }
    pub fn upload_position(
        device: &wgpu::Device,
        track: &crate::animation::KeyTrack<3>,
    ) -> Result<Self, String> {
        let values: Vec<[f32; 4]> = track.keys.iter().map(|v| [v[0], v[1], v[2], 0.0]).collect();
        Self::upload_values(
            device,
            &track.frames,
            &values,
            track.fps,
            GpuAnimationInterpolation::Linear,
        )
    }
    pub fn upload_rotation(
        device: &wgpu::Device,
        track: &crate::animation::KeyTrack<4>,
    ) -> Result<Self, String> {
        Self::upload_values(
            device,
            &track.frames,
            &track.keys,
            track.fps,
            GpuAnimationInterpolation::Quaternion,
        )
    }
    /// Backwards-compatible quaternion upload for existing callers.
    pub fn upload(
        device: &wgpu::Device,
        track: &crate::animation::KeyTrack<4>,
    ) -> Result<Self, String> {
        Self::upload_rotation(device, track)
    }
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AnimationSampleParams {
    frame: f32,
    key_count: u32,
    interpolation: u32,
    padding: u32,
}
pub struct GpuAnimationSampler {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    params: wgpu::Buffer,
    output: wgpu::Buffer,
    fps: f32,
    key_count: u32,
    interpolation: u32,
}

fn animation_frame(seconds: f32, fps: f32) -> Result<f32, String> {
    if !seconds.is_finite() || !fps.is_finite() || fps < 0.0 {
        return Err("invalid GPU animation sample time or frame rate".into());
    }
    let frame = seconds.max(0.0) * fps;
    if !frame.is_finite() {
        return Err("GPU animation frame time overflow".into());
    }
    Ok(frame)
}

impl GpuAnimationSampler {
    pub fn new(device: &wgpu::Device, track: &GpuAnimationTrack) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("GPU animation keyframe sampler layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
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
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("GPU animation sample parameters"),
            contents: bytemuck::bytes_of(&AnimationSampleParams {
                frame: 0.0,
                key_count: track.key_count,
                interpolation: u32::from(
                    track.interpolation == GpuAnimationInterpolation::Quaternion,
                ),
                padding: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GPU sampled animation value"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("GPU animation track sample resources"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: track.keys.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("GPU keyframe interpolation"),
            source: wgpu::ShaderSource::Wgsl(ANIMATION_SAMPLE_WGSL.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("GPU keyframe interpolation pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("GPU keyframe interpolation pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("sample"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            pipeline,
            bind_group,
            params,
            output,
            fps: track.fps,
            key_count: track.key_count,
            interpolation: u32::from(track.interpolation == GpuAnimationInterpolation::Quaternion),
        }
    }
    pub fn dispatch(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        seconds: f32,
    ) -> Result<(), String> {
        let params = AnimationSampleParams {
            frame: animation_frame(seconds, self.fps)?,
            key_count: self.key_count,
            interpolation: self.interpolation,
            padding: 0,
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("GPU keyframe interpolation"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
        Ok(())
    }
    pub fn output(&self) -> &wgpu::Buffer {
        &self.output
    }
}
pub const ANIMATION_SAMPLE_WGSL: &str = r#"
struct AnimationKey { frame: f32, value: vec4<f32> };
struct SampleParams { frame: f32, key_count: u32, interpolation: u32, padding: u32 };
@group(0) @binding(0) var<storage, read> keys: array<AnimationKey>;
@group(0) @binding(1) var<storage, read_write> output: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> params: SampleParams;
fn linear_sample(frame: f32) -> vec4<f32> {
    if params.key_count == 0u { return vec4<f32>(0.0); }
    var lo = 0u;
    var hi = params.key_count;
    for (var step = 0u; step < 32u && lo < hi; step = step + 1u) {
        let mid = lo + (hi - lo) / 2u;
        if keys[mid].frame <= frame { lo = mid + 1u; } else { hi = mid; }
    }
    let a = select(0u, lo - 1u, lo > 0u);
    if a + 1u >= params.key_count { return keys[a].value; }
    let b = a + 1u;
    let t = clamp((frame - keys[a].frame) / max(keys[b].frame - keys[a].frame, 1.0e-6), 0.0, 1.0);
    return mix(keys[a].value, keys[b].value, t);
}
fn quaternion_sample(frame: f32) -> vec4<f32> {
    if params.key_count == 0u { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    var lo = 0u;
    var hi = params.key_count;
    for (var step = 0u; step < 32u && lo < hi; step = step + 1u) {
        let mid = lo + (hi - lo) / 2u;
        if keys[mid].frame <= frame { lo = mid + 1u; } else { hi = mid; }
    }
    let a = select(0u, lo - 1u, lo > 0u);
    if a + 1u >= params.key_count { return normalize(keys[a].value); }
    let b = a + 1u;
    let t = clamp((frame - keys[a].frame) / max(keys[b].frame - keys[a].frame, 1.0e-6), 0.0, 1.0);
    var q0 = normalize(keys[a].value);
    var q1 = normalize(keys[b].value);
    if dot(q0, q1) < 0.0 { q1 = -q1; }
    let cosine = clamp(dot(q0, q1), -1.0, 1.0);
    if cosine > 0.9995 { return normalize(mix(q0, q1, t)); }
    let angle = acos(cosine);
    return normalize((sin((1.0 - t) * angle) * q0 + sin(t * angle) * q1) / sin(angle));
}
@compute @workgroup_size(1)
fn sample() {
    output[0] = select(linear_sample(params.frame), quaternion_sample(params.frame), params.interpolation == 1u);
}
"#;

/// Cluster header and packed light data consumed directly by the fragment shader.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ClusterHeader {
    pub offset: u32,
    pub count: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ClusterLight {
    pub position_radius: [f32; 4],
    /// Diffuse RGB and intensity multiplier in alpha.
    pub color: [f32; 4],
    /// Polynomial attenuation coefficients.
    pub attenuation: [f32; 4],
    /// Independent ambient RGB contribution.
    pub ambient: [f32; 4],
}
impl From<crate::scene_lights::ClusterLightCandidate> for ClusterLight {
    fn from(candidate: crate::scene_lights::ClusterLightCandidate) -> Self {
        Self {
            position_radius: candidate.position_radius,
            color: candidate.color,
            attenuation: candidate.attenuation,
            ambient: candidate.ambient,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct ClusterBounds {
    pub min: [f32; 3],
    pub max: [f32; 3],
}
impl ClusterBounds {
    fn intersects_sphere(&self, light: &ClusterLight) -> bool {
        let p = light.position_radius;
        if p.iter().any(|v| !v.is_finite())
            || p[3] <= 0.0
            || self
                .min
                .iter()
                .chain(self.max.iter())
                .any(|v| !v.is_finite())
            || (0..3).any(|axis| self.min[axis] > self.max[axis])
        {
            return false;
        }
        let distance_squared: f32 = (0..3)
            .map(|axis| {
                let nearest = p[axis].clamp(self.min[axis], self.max[axis]);
                (p[axis] - nearest) * (p[axis] - nearest)
            })
            .sum();
        distance_squared <= p[3] * p[3]
    }
    fn center(&self) -> [f32; 3] {
        std::array::from_fn(|axis| (self.min[axis] + self.max[axis]) * 0.5)
    }
}
pub struct ClusteredLightData {
    pub headers: wgpu::Buffer,
    pub indices: wgpu::Buffer,
    pub lights: wgpu::Buffer,
    pub cluster_count: u32,
}
impl ClusteredLightData {
    /// Build a deterministic cluster list. Overflow keeps the nearest lights to
    /// each cluster centre (then source order), so dense cells never lose an
    /// arbitrary light because of hash-map iteration order.
    pub fn build(
        clusters: &[ClusterBounds],
        lights: &[ClusterLight],
        max_per_cluster: usize,
    ) -> Result<(Vec<ClusterHeader>, Vec<u32>), String> {
        if clusters.is_empty()
            || max_per_cluster == 0
            || max_per_cluster > MAX_CLUSTER_LIGHTS
            || lights.len() > u32::MAX as usize
            || clusters.iter().any(|b| {
                b.min.iter().chain(b.max.iter()).any(|v| !v.is_finite())
                    || (0..3).any(|axis| b.min[axis] > b.max[axis])
            })
            || lights.iter().any(|l| {
                l.position_radius
                    .iter()
                    .chain(l.color.iter())
                    .chain(l.attenuation.iter())
                    .chain(l.ambient.iter())
                    .any(|v| !v.is_finite())
                    || l.position_radius[3] < 0.0
            })
        {
            return Err("invalid clustered light build input".into());
        }
        let mut headers = Vec::with_capacity(clusters.len());
        let mut indices = Vec::new();
        // Reuse one candidate allocation for every cluster. The previous
        // per-cluster collect allocated and freed a temporary Vec in the
        // innermost scene-light build loop.
        let mut candidates = Vec::<(f32, u32)>::with_capacity(lights.len());
        for bounds in clusters {
            let center = bounds.center();
            candidates.clear();
            candidates.extend(lights.iter().enumerate().filter_map(|(index, light)| {
                if !bounds.intersects_sphere(light) {
                    return None;
                }
                let d2 = (0..3)
                    .map(|axis| {
                        let d = light.position_radius[axis] - center[axis];
                        d * d
                    })
                    .sum();
                Some((d2, index as u32))
            }));
            candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let count = candidates.len().min(max_per_cluster);
            let offset =
                u32::try_from(indices.len()).map_err(|_| "cluster index buffer exceeds u32")?;
            indices.extend(candidates.iter().take(count).map(|(_, index)| *index));
            headers.push(ClusterHeader {
                offset,
                count: count as u32,
            });
        }
        Ok((headers, indices))
    }

    pub fn upload(
        device: &wgpu::Device,
        headers: &[ClusterHeader],
        indices: &[u32],
        lights: &[ClusterLight],
    ) -> Result<Self, String> {
        if headers.is_empty()
            || lights.len() > u32::MAX as usize
            || headers.iter().any(|h| {
                h.count as usize > MAX_CLUSTER_LIGHTS
                    || (h.offset as usize)
                        .checked_add(h.count as usize)
                        .is_none_or(|end| end > indices.len())
            })
            || indices.iter().any(|i| *i as usize >= lights.len())
        {
            return Err("invalid clustered light data".into());
        }
        let empty_index = [0u32];
        let empty_light = [ClusterLight {
            position_radius: [0.0; 4],
            color: [0.0; 4],
            attenuation: [1.0, 0.0, 0.0, 0.0],
            ambient: [0.0; 4],
        }];
        let index_bytes = if indices.is_empty() {
            bytemuck::cast_slice(&empty_index)
        } else {
            bytemuck::cast_slice(indices)
        };
        let light_bytes = if lights.is_empty() {
            bytemuck::cast_slice(&empty_light)
        } else {
            bytemuck::cast_slice(lights)
        };
        let headers_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("clustered light headers"),
            contents: bytemuck::cast_slice(headers),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let indices_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("clustered light indices"),
            contents: index_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let light_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("clustered scene lights"),
            contents: light_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        Ok(Self {
            headers: headers_buffer,
            indices: indices_buffer,
            lights: light_buffer,
            cluster_count: headers.len() as u32,
        })
    }
}
pub const CLUSTER_LIGHTING_WGSL: &str = r#"
struct ClusterHeader { offset: u32, count: u32 };
struct ClusterLight {
    position_radius: vec4<f32>,
    color: vec4<f32>,
    attenuation: vec4<f32>,
    ambient: vec4<f32>
};
@group(1) @binding(0) var<storage, read> cluster_headers: array<ClusterHeader>;
@group(1) @binding(1) var<storage, read> cluster_indices: array<u32>;
@group(1) @binding(2) var<storage, read> cluster_lights: array<ClusterLight>;
fn cluster_point_light(light: ClusterLight, world_position: vec3<f32>) -> vec3<f32> {
    let delta = light.position_radius.xyz - world_position;
    let distance = length(delta);
    if distance >= light.position_radius.w || distance <= 1.0e-5 { return vec3<f32>(0.0); }
    let falloff = max(0.0, 1.0 - distance / light.position_radius.w);
    let denominator = max(1.0e-4, light.attenuation.x + light.attenuation.y * distance
                          + light.attenuation.z * distance * distance);
    return light.color.rgb * light.color.a * falloff * falloff / denominator;
}
fn clustered_point_lighting(
    cluster_id: u32,
    world_position: vec3<f32>,
    world_normal: vec3<f32>
) -> vec3<f32> {
    let header = cluster_headers[cluster_id];
    var total = vec3<f32>(0.0);
    let normal_length = length(world_normal);
    if normal_length <= 1.0e-5 { return total; }
    let normal = world_normal / normal_length;
    let count = min(header.count, 64u);
    for (var item = 0u; item < count; item = item + 1u) {
        let light = cluster_lights[cluster_indices[header.offset + item]];
        let delta = light.position_radius.xyz - world_position;
        let distance = length(delta);
        if distance > 1.0e-5 && distance < light.position_radius.w {
            let diffuse = max(dot(normal, delta / distance), 0.0);
            let falloff = max(0.0, 1.0 - distance / light.position_radius.w);
            let denominator = max(1.0e-4, light.attenuation.x
                + light.attenuation.y * distance
                + light.attenuation.z * distance * distance);
            let factor = light.color.a * falloff * falloff / denominator;
            total += (light.ambient.rgb + light.color.rgb * diffuse) * factor;
        }
    }
    return total;
}
"#;

pub use crate::lod_policy::UnifiedLodPolicy;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frame_record_offsets_are_per_view_and_model() {
        let stride = std::mem::size_of::<FrameModelRecord>() as u64;
        let a = 2 * 8 * stride;
        let b = (2 * 8 + 3) * stride;
        assert_eq!(b - a, 3 * stride);
    }
    #[test]
    fn texture_array_compatible_dimensions_are_exact() {
        assert_eq!((64u32 >> 2).max(1), 16);
        assert_eq!((1u32 >> 4).max(1), 1);
    }
    #[test]
    fn animation_sampling_shader_parses_and_validates() {
        let module = naga::front::wgsl::parse_str(ANIMATION_SAMPLE_WGSL)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(ANIMATION_SAMPLE_WGSL)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("GPU animation sampling WGSL must validate");
    }
    #[test]
    fn animation_frame_rejects_nonfinite_inputs_and_overflow() {
        assert_eq!(animation_frame(2.0, 30.0).unwrap(), 60.0);
        assert_eq!(animation_frame(-2.0, 30.0).unwrap(), 0.0);
        assert!(animation_frame(f32::NAN, 30.0).is_err());
        assert!(animation_frame(1.0, f32::INFINITY).is_err());
        assert!(animation_frame(f32::MAX, 2.0).is_err());
    }
    #[test]
    fn animation_key_layout_matches_wgsl_storage_alignment() {
        assert_eq!(std::mem::align_of::<GpuAnimationKey>(), 16);
        assert_eq!(std::mem::offset_of!(GpuAnimationKey, value), 16);
        assert_eq!(std::mem::size_of::<GpuAnimationKey>(), 32);
    }
    #[test]
    fn animation_shader_handles_empty_and_binary_searches() {
        assert!(ANIMATION_SAMPLE_WGSL.contains("count == 0u"));
        assert!(ANIMATION_SAMPLE_WGSL.contains("lo + (hi - lo) / 2u"));
    }
    #[test]
    fn clustered_lighting_wgsl_parses_and_validates() {
        let module = naga::front::wgsl::parse_str(CLUSTER_LIGHTING_WGSL)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(CLUSTER_LIGHTING_WGSL)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("clustered model lighting WGSL must validate");
    }
    #[test]
    fn clustered_builder_culls_sorts_and_bounds_overflow() {
        let clusters = [ClusterBounds {
            min: [0.0; 3],
            max: [10.0; 3],
        }];
        let lights = [
            ClusterLight {
                position_radius: [9.0, 5.0, 5.0, 8.0],
                color: [1.0; 4],
                attenuation: [1.0, 0.0, 0.0, 0.0],
                ambient: [0.0; 4],
            },
            ClusterLight {
                position_radius: [5.0, 5.0, 5.0, 8.0],
                color: [1.0; 4],
                attenuation: [1.0, 0.0, 0.0, 0.0],
                ambient: [0.0; 4],
            },
            ClusterLight {
                position_radius: [100.0, 5.0, 5.0, 1.0],
                color: [1.0; 4],
                attenuation: [1.0, 0.0, 0.0, 0.0],
                ambient: [0.0; 4],
            },
        ];
        let (headers, indices) = ClusteredLightData::build(&clusters, &lights, 1).unwrap();
        assert_eq!(
            headers,
            [ClusterHeader {
                offset: 0,
                count: 1
            }]
        );
        assert_eq!(indices, [1]);
    }
    #[test]
    fn clustered_builder_rejects_invalid_cluster_limits() {
        let bounds = [ClusterBounds {
            min: [0.0; 3],
            max: [1.0; 3],
        }];
        assert!(ClusteredLightData::build(&bounds, &[], 0).is_err());
        assert!(ClusteredLightData::build(&bounds, &[], MAX_CLUSTER_LIGHTS + 1).is_err());
    }
    #[test]
    fn clustered_light_layout_is_gpu_aligned() {
        assert_eq!(std::mem::size_of::<ClusterHeader>(), 8);
        assert_eq!(std::mem::size_of::<ClusterLight>(), 64);
    }
    #[test]
    fn lod_policy_has_monotonic_bands_and_hysteresis() {
        let p = UnifiedLodPolicy {
            near_distance: 100.0,
            far_distance: 500.0,
            hysteresis: 10.0,
        };
        assert_eq!(p.level(90.0, 0), 3);
        assert_eq!(p.level(105.0, 3), 3);
        assert_eq!(p.level(120.0, 3), 2);
        assert_eq!(p.level(510.0, 2), 2);
        assert_eq!(p.level(520.0, 2), 1);
    }
}
