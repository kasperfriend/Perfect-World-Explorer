//! Raster receiver for ordinary pre-posed model meshes. Not used for baked BMD,
//! terrain or the approved tree fallback. Callers must supply verified material,
//! fog, clipping and sampler inputs; this does not schedule ECM actions/effects.
//! Uses an encoded UNORM attachment so SRCALPHA blending happens in the client's
//! encoded space. An sRGB scene must expose a compatible non-sRGB attachment view.
use std::sync::Mutex;
use wgpu::util::DeviceExt;

/// Main, reflection and refraction can each retain their own material constants.
/// Slots may be reused by later water views because their uploads and draws are
/// still ordered in the same command encoder.
pub const VIEW_UNIFORM_SLOTS: usize = 4;

pub fn aligned_uniform_stride(size: u64, alignment: u64) -> u64 {
    let alignment = alignment.max(1);
    size.div_ceil(alignment) * alignment
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub fog: f32,
}
/// Per-instance transform pair. Model-space positions are transformed into
/// world space before lighting, clipping, fog absorption and projection.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct InstanceData {
    pub model: [[f32; 4]; 4],
    pub normal: [[f32; 4]; 4],
}
impl InstanceData {
    pub const CAPACITY: usize = 64;
    pub fn from_model(model: glam::Mat4) -> Result<Self, String> {
        let determinant = model.determinant();
        if !model.is_finite() || !determinant.is_finite() || determinant.abs() < 1.0e-8 {
            return Err("non-invertible model instance transform".into());
        }
        let normal = model.inverse().transpose();
        if !normal.is_finite() {
            return Err("non-finite model instance normal transform".into());
        }
        Ok(Self {
            model: model.to_cols_array_2d(),
            normal: normal.to_cols_array_2d(),
        })
    }
    pub fn identity() -> Self {
        Self::from_model(glam::Mat4::IDENTITY).expect("identity transform is finite")
    }
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Params {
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
    /// power, point enabled, specular variant enabled, reserved.
    pub lighting: [f32; 4],
    pub fog_color: [f32; 4],
    /// Table fog: start, end, enabled, reserved. Disabled uses supplied vertex fog.
    pub fog_range: [f32; 4],
    /// World clip plane; zero disables clipping.
    pub clip_plane: [f32; 4],
    /// Two sided, reverse front face, D3DCMPFUNC (0 disables), alpha reference.
    pub raster: [f32; 4],
    /// x: base-texture alpha weight (0 for native armor/fashion, 1 otherwise).
    /// y: dedicated native shader (0 ordinary, 1 brow, 2 body, 3 eye, 4 eyeball).
    pub alpha: [f32; 4],
    /// Native part `c0` (`colorBrow`/`colorBody`/`colorEye`/`colorEyeBall`),
    /// and brow/eye `c1` (`colorFace`). Unused otherwise.
    pub face_color: [f32; 4],
    pub face_skin: [f32; 4],
    /// `x`: LOD bias for the object atlas (see `crate::render_scale::mip_bias`).
    pub lod: [f32; 4],
    /// World-space eye position used by the water absorption ray.
    pub eye_position: [f32; 4],
    /// Water plane Y, absorption density, enabled for clipped refraction, reserved.
    pub water_fog: [f32; 4],
}
/// Per-view reusable upload context. Staging copies are appended to the
/// caller's command encoder, preserving update-before-draw order without a
/// separate queue submission for every main/reflection/refraction model pass.
pub struct UploadContext<'a> {
    device: &'a wgpu::Device,
    encoder: &'a mut wgpu::CommandEncoder,
    belt: &'a mut wgpu::util::StagingBelt,
}
impl<'a> UploadContext<'a> {
    pub fn new(
        device: &'a wgpu::Device,
        encoder: &'a mut wgpu::CommandEncoder,
        belt: &'a mut wgpu::util::StagingBelt,
    ) -> Self {
        Self {
            device,
            encoder,
            belt,
        }
    }
    pub fn write(&mut self, target: &wgpu::Buffer, bytes: &[u8]) -> Result<(), String> {
        self.write_at(target, 0, bytes)
    }
    pub fn encoder_mut(&mut self) -> &mut wgpu::CommandEncoder {
        self.encoder
    }

    pub fn write_at(
        &mut self,
        target: &wgpu::Buffer,
        offset: u64,
        bytes: &[u8],
    ) -> Result<(), String> {
        if bytes.is_empty()
            || bytes.len() % wgpu::COPY_BUFFER_ALIGNMENT as usize != 0
            || offset % wgpu::COPY_BUFFER_ALIGNMENT != 0
        {
            return Err(
                "GPU staging upload size and offset must be nonzero/four-byte aligned".into(),
            );
        }
        let size =
            std::num::NonZeroU64::new(bytes.len() as u64).ok_or("empty GPU staging upload")?;
        let mut mapped = self
            .belt
            .write_buffer(self.encoder, target, offset, size, self.device);
        mapped.copy_from_slice(bytes);
        Ok(())
    }
}
pub struct Mesh {
    vertex: crate::mem_stats::TrackedGpuBuffer,
    index: crate::mem_stats::TrackedGpuBuffer,
    count: u32,
    vertices: usize,
    skin: Option<SkinBuffers>,
}
/// The renderer's fixed 48-byte vertex stream. CPU fallback vertices are
/// expanded into this layout; the compute shader writes the same structure
/// directly, allowing both paths to share one render pipeline.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuVertex {
    position: [f32; 4],
    normal: [f32; 4],
    uv_fog: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SkinSourceVertex {
    position: [f32; 4],
    normal: [f32; 4],
    uv: [f32; 4],
    joints: [u32; 4],
    weights: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct SkinParams {
    vertex_count: u32,
    palette_count: u32,
    rigid: u32,
    fog: f32,
    rigid_matrix: [[f32; 4]; 4],
}

fn fill_skin_palette_scratch(
    pose: &crate::model_asset::GpuSkinPose,
    expected_count: usize,
    scratch: &mut Vec<[[f32; 4]; 4]>,
) -> Result<(), String> {
    let count = if pose.rigid.is_some() {
        1
    } else {
        pose.palette.len()
    };
    if count != expected_count {
        return Err("GPU model skin palette changed size".into());
    }
    scratch.clear();
    if let Some(rigid) = pose.rigid {
        if !rigid.is_finite() {
            return Err("GPU model skin palette contains a nonfinite matrix".into());
        }
        scratch.push(rigid.to_cols_array_2d());
    } else {
        if pose.palette.iter().any(|matrix| !matrix.is_finite()) {
            return Err("GPU model skin palette contains a nonfinite matrix".into());
        }
        scratch.extend(pose.palette.iter().map(|matrix| matrix.to_cols_array_2d()));
    }
    Ok(())
}

/// One GPU palette shared by every mesh in one SKI.
pub struct SkinPaletteBuffer {
    buffer: crate::mem_stats::TrackedGpuBuffer,
    palette_count: usize,
    rigid: bool,
    /// Reused matrix conversion storage; uploaded once for the whole SKI.
    scratch: Mutex<Vec<[[f32; 4]; 4]>>,
}

pub(crate) fn skin_dispatch_params(
    mesh: &Mesh,
    pose: &crate::model_asset::GpuSkinPose,
    fog: f32,
) -> Result<SkinParams, String> {
    let skin = mesh
        .skin
        .as_ref()
        .ok_or("GPU skin update used with a CPU mesh")?;
    if !fog.is_finite() || pose.rigid.is_some() != skin.rigid {
        return Err("GPU model skin pose changed type or has nonfinite fog".into());
    }
    let palette_count = if skin.rigid { 1 } else { pose.palette.len() };
    if palette_count != skin.palette.palette_count {
        return Err("GPU model skin palette changed size".into());
    }
    Ok(SkinParams {
        vertex_count: mesh.vertices as u32,
        palette_count: palette_count as u32,
        rigid: u32::from(skin.rigid),
        fog,
        rigid_matrix: pose
            .rigid
            .unwrap_or(glam::Mat4::IDENTITY)
            .to_cols_array_2d(),
    })
}

struct SkinBuffers {
    source: crate::mem_stats::TrackedGpuBuffer,
    palette: std::sync::Arc<SkinPaletteBuffer>,
    params: std::sync::Arc<crate::mem_stats::TrackedGpuBuffer>,
    params_offset: u64,
    bind: wgpu::BindGroup,
    rigid: bool,
}
fn gpu_vertices(vertices: &[Vertex]) -> Vec<GpuVertex> {
    vertices
        .iter()
        .map(|v| GpuVertex {
            position: [v.position[0], v.position[1], v.position[2], 1.0],
            normal: [v.normal[0], v.normal[1], v.normal[2], 0.0],
            uv_fog: [v.uv[0], v.uv[1], v.fog, 0.0],
        })
        .collect()
}
fn create_skin_palette_buffer(
    device: &wgpu::Device,
    pose: &crate::model_asset::GpuSkinPose,
) -> Result<std::sync::Arc<SkinPaletteBuffer>, String> {
    let rigid = pose.rigid.is_some();
    let palette: Vec<glam::Mat4> = if let Some(matrix) = pose.rigid {
        vec![matrix]
    } else {
        pose.palette.as_ref().clone()
    };
    if palette.is_empty() || palette.iter().any(|matrix| !matrix.is_finite()) {
        return Err("GPU skinning requires a finite, non-empty bone palette".into());
    }
    let scratch: Vec<[[f32; 4]; 4]> = palette
        .iter()
        .map(|matrix| matrix.to_cols_array_2d())
        .collect();
    let buffer = crate::mem_stats::TrackedGpuBuffer::new(
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("shared GPU model skin palette"),
            contents: bytemuck::cast_slice(&scratch),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        }),
        crate::mem_stats::Category::Other,
    );
    Ok(std::sync::Arc::new(SkinPaletteBuffer {
        buffer,
        palette_count: palette.len(),
        rigid,
        scratch: Mutex::new(scratch),
    }))
}

impl Mesh {
    pub fn new(
        device: &wgpu::Device,
        vertices: &[Vertex],
        indices: &[u16],
    ) -> Result<Self, String> {
        if vertices.is_empty()
            || indices.is_empty()
            || indices.len() % 3 != 0            || indices.iter().any(|&i| i as usize >= vertices.len())
        {
            return Err("invalid model receiver triangle data".into());
        }
        validate_vertices(vertices)?;
        let vertices_gpu = gpu_vertices(vertices);
        Ok(Self {
            vertex: crate::mem_stats::TrackedGpuBuffer::new(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("posed model receiver vertices"),
                    contents: bytemuck::cast_slice(&vertices_gpu),
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                }),
                crate::mem_stats::Category::Other,
            ),
            index: crate::mem_stats::TrackedGpuBuffer::new(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("model receiver triangles"),
                    contents: bytemuck::cast_slice(indices),
                    usage: wgpu::BufferUsages::INDEX,
                }),
                crate::mem_stats::Category::Other,
            ),
            count: indices.len() as u32,
            vertices: vertices.len(),
            skin: None,
        })
    }
    fn new_skinned(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        source: &crate::skin::Mesh,
        indices: &[u16],
        pose: &crate::model_asset::GpuSkinPose,
    ) -> Result<Self, String> {
        let palette = create_skin_palette_buffer(device, pose)?;
        Self::new_skinned_with_palette(device, layout, source, indices, pose, palette)
    }

    fn new_skinned_with_palette(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        source: &crate::skin::Mesh,
        indices: &[u16],
        pose: &crate::model_asset::GpuSkinPose,
        palette: std::sync::Arc<SkinPaletteBuffer>,
    ) -> Result<Self, String> {
        let rigid = pose.rigid.is_some();
        let palette_count = if rigid { 1 } else { pose.palette.len() };
        let initial_params = SkinParams {
            vertex_count: source.vertices.len() as u32,
            palette_count: palette_count as u32,
            rigid: u32::from(rigid),
            fog: 0.0,
            rigid_matrix: pose
                .rigid
                .unwrap_or(glam::Mat4::IDENTITY)
                .to_cols_array_2d(),
        };
        let params_size = std::mem::size_of::<SkinParams>() as u64;
        let params_stride = aligned_uniform_stride(
            params_size,
            u64::from(device.limits().min_uniform_buffer_offset_alignment),
        );
        let mut params_bytes = vec![0u8; params_stride as usize];
        params_bytes[..params_size as usize].copy_from_slice(bytemuck::bytes_of(&initial_params));
        let params_buffer = std::sync::Arc::new(crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("GPU model skin dispatch constants"),
                contents: &params_bytes,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
            crate::mem_stats::Category::Other,
        ));
        Self::new_skinned_with_palette_and_params(
            device,
            layout,
            source,
            indices,
            pose,
            palette,
            params_buffer,
            0,
        )
    }

    fn new_skinned_with_palette_and_params(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        source: &crate::skin::Mesh,
        indices: &[u16],
        pose: &crate::model_asset::GpuSkinPose,
        palette: std::sync::Arc<SkinPaletteBuffer>,
        params_buffer: std::sync::Arc<crate::mem_stats::TrackedGpuBuffer>,
        params_offset: u64,
    ) -> Result<Self, String> {
        if source.vertices.is_empty()
            || indices.is_empty()
            || indices.len() % 3 != 0
            || indices.iter().any(|&i| i as usize >= source.vertices.len())
        {
            return Err("invalid GPU-skinned model triangle data".into());
        }
        let rigid = pose.rigid.is_some();
        let palette_count = if rigid { 1 } else { pose.palette.len() };
        if palette_count == 0
            || palette_count != palette.palette_count
            || rigid != palette.rigid
            || (!rigid && pose.palette.iter().any(|matrix| !matrix.is_finite()))
            || (rigid && pose.rigid.is_none_or(|matrix| !matrix.is_finite()))
        {
            return Err("GPU skinning palette does not match the retained SKI".into());
        }
        let mut input = Vec::with_capacity(source.vertices.len());
        for vertex in &source.vertices {
            if !vertex
                .position
                .iter()
                .chain(vertex.normal.iter())
                .chain(vertex.uv.iter())
                .all(|value| value.is_finite())
            {
                return Err("nonfinite GPU skin source vertex".into());
            }
            if !rigid
                && !crate::model_asset::has_nonfinite_weights(vertex)
                && vertex
                    .joints
                    .iter()
                    .any(|&joint| joint as usize >= palette_count)
            {
                return Err("skin palette index out of bounds".into());
            }
            input.push(SkinSourceVertex {
                position: [
                    vertex.position[0],
                    vertex.position[1],
                    vertex.position[2],
                    1.0,
                ],
                normal: [vertex.normal[0], vertex.normal[1], vertex.normal[2], 0.0],
                uv: [vertex.uv[0], vertex.uv[1], 0.0, 0.0],
                joints: vertex.joints.map(u32::from),
                // Retail uses only the first three stored weights; the fourth
                // is computed as 1-w0-w1-w2 in the shader.
                weights: [vertex.weights[0], vertex.weights[1], vertex.weights[2], 0.0],
            });
        }
        let params_size = std::mem::size_of::<SkinParams>() as u64;
        let params_end = params_offset
            .checked_add(params_size)
            .ok_or("GPU model skin parameter offset overflow")?;
        let alignment = u64::from(device.limits().min_uniform_buffer_offset_alignment).max(1);
        if params_offset % alignment != 0 || params_end > params_buffer.size() {
            return Err("GPU model skin parameter arena range/alignment is invalid".into());
        }
        let source_buffer = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("immutable source vertices for GPU model skinning"),
                contents: bytemuck::cast_slice(&input),
                usage: wgpu::BufferUsages::STORAGE,
            }),
            crate::mem_stats::Category::Other,
        );
        let vertex_buffer = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("GPU-deformed model vertices"),
                size: source.vertices.len() as u64 * std::mem::size_of::<GpuVertex>() as u64,
                usage: wgpu::BufferUsages::VERTEX
                    | wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            crate::mem_stats::Category::Other,
        );
        let index_buffer = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("GPU-skinned model triangles"),
                contents: bytemuck::cast_slice(indices),
                usage: wgpu::BufferUsages::INDEX,
            }),
            crate::mem_stats::Category::Other,
        );
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("retained GPU model skinning resources"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: source_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: palette.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: vertex_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &params_buffer,
                        offset: params_offset,
                        size: std::num::NonZeroU64::new(params_size),
                    }),
                },
            ],
        });
        Ok(Self {
            vertex: vertex_buffer,
            index: index_buffer,
            count: indices.len() as u32,
            vertices: source.vertices.len(),
            skin: Some(SkinBuffers {
                source: source_buffer,
                palette,
                params: params_buffer,
                params_offset,
                bind,
                rigid,
            }),
        })
    }
    pub fn is_gpu_skinned(&self) -> bool {
        self.skin.is_some()
    }
    pub fn update(&self, queue: &wgpu::Queue, vertices: &[Vertex]) -> Result<(), String> {
        if vertices.len() != self.vertices {
            return Err("model receiver update changes vertex count".into());
        }
        validate_vertices(vertices)?;
        let converted = gpu_vertices(vertices);
        queue.write_buffer(&self.vertex, 0, bytemuck::cast_slice(&converted));
        Ok(())
    }
    pub fn update_staged(
        &self,
        upload: &mut UploadContext<'_>,
        vertices: &[Vertex],
    ) -> Result<(), String> {
        if vertices.len() != self.vertices {
            return Err("model receiver update changes vertex count".into());
        }
        validate_vertices(vertices)?;
        let converted = gpu_vertices(vertices);
        upload.write(&self.vertex, bytemuck::cast_slice(&converted))
    }
}
fn validate_vertices(vertices: &[Vertex]) -> Result<(), String> {
    if bytemuck::cast_slice::<Vertex, f32>(vertices)
        .iter()
        .any(|v| !v.is_finite())
    {
        return Err("nonfinite model receiver vertex".into());
    }
    Ok(())
}
pub struct Binding {
    uniform: std::sync::Arc<crate::mem_stats::TrackedGpuBuffer>,
    instances: std::sync::Arc<crate::mem_stats::TrackedGpuBuffer>,
    bind: wgpu::BindGroup,
    uniform_base_offset: u64,
    uniform_slot_stride: u32,
    last_params: Mutex<[Option<Params>; VIEW_UNIFORM_SLOTS]>,
}
impl Binding {
    fn dynamic_offset(&self, slot: usize) -> u32 {
        self.uniform_slot_stride * (slot % VIEW_UNIFORM_SLOTS) as u32
    }
    pub fn update(&self, queue: &wgpu::Queue, params: &Params) -> Result<(), String> {
        self.update_slot(queue, params, 0)
    }
    pub fn update_slot(
        &self,
        queue: &wgpu::Queue,
        params: &Params,
        slot: usize,
    ) -> Result<(), String> {
        let slot = slot % VIEW_UNIFORM_SLOTS;
        let mut previous = self
            .last_params
            .lock()
            .map_err(|_| "model binding cache lock poisoned")?;
        if previous[slot]
            .is_some_and(|value| bytemuck::bytes_of(&value) == bytemuck::bytes_of(params))
        {
            return Ok(());
        }
        validate_params(params)?;
        queue.write_buffer(
            &self.uniform,
            self.uniform_base_offset + self.dynamic_offset(slot) as u64,
            bytemuck::bytes_of(params),
        );
        previous[slot] = Some(*params);
        Ok(())
    }
    pub fn update_instances(
        &self,        queue: &wgpu::Queue,
        instances: &[InstanceData],
    ) -> Result<(), String> {
        if instances.is_empty() || instances.len() > InstanceData::CAPACITY {
            return Err("model instance batch exceeds the retained GPU buffer capacity".into());
        }
        if instances
            .iter()
            .flat_map(|instance| instance.model.iter().chain(instance.normal.iter()))
            .flatten()
            .any(|value| !value.is_finite())
        {
            return Err("non-finite model instance transform".into());
        }
        queue.write_buffer(&self.instances, 0, bytemuck::cast_slice(instances));
        Ok(())
    }
    pub fn update_instances_staged(
        &self,
        upload: &mut UploadContext<'_>,
        instances: &[InstanceData],
    ) -> Result<(), String> {
        if instances.is_empty() || instances.len() > InstanceData::CAPACITY {
            return Err("model instance batch exceeds the retained GPU buffer capacity".into());
        }
        if instances
            .iter()
            .flat_map(|i| i.model.iter().chain(i.normal.iter()))
            .flatten()
            .any(|v| !v.is_finite())
        {
            return Err("non-finite model instance transform".into());
        }
        upload.write(&self.instances, bytemuck::cast_slice(instances))
    }
    pub fn update_staged(
        &self,
        upload: &mut UploadContext<'_>,
        params: &Params,
    ) -> Result<(), String> {
        self.update_staged_slot(upload, params, 0)
    }
    pub fn update_staged_slot(
        &self,
        upload: &mut UploadContext<'_>,
        params: &Params,
        slot: usize,
    ) -> Result<(), String> {
        let slot = slot % VIEW_UNIFORM_SLOTS;
        let mut previous = self
            .last_params
            .lock()
            .map_err(|_| "model binding cache lock poisoned")?;
        if previous[slot]
            .is_some_and(|value| bytemuck::bytes_of(&value) == bytemuck::bytes_of(params))
        {
            return Ok(());
        }
        validate_params(params)?;
        upload.write_at(
            &self.uniform,
            self.uniform_base_offset + self.dynamic_offset(slot) as u64,
            bytemuck::bytes_of(params),
        )?;
        previous[slot] = Some(*params);
        Ok(())
    }
}
fn validate_params(params: &Params) -> Result<(), String> {
    if bytemuck::cast_slice::<Params, f32>(std::slice::from_ref(params))
        .iter()
        .any(|v| !v.is_finite())
    {
        return Err("nonfinite model receiver constants".into());
    }
    Ok(())
}
pub struct Receiver {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    skin_layout: wgpu::BindGroupLayout,
    skin_pipeline: wgpu::ComputePipeline,
    format: wgpu::TextureFormat,
    depth_format: Option<wgpu::TextureFormat>,
}
impl Receiver {
    /// Ordinary MODULATE + SRCALPHA/INVSRCALPHA only. Other texture/shader/
    /// blend overrides must have their own verified pipeline, not be coerced here.
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        depth: Option<(wgpu::TextureFormat, wgpu::CompareFunction)>,
        depth_write: bool,
    ) -> Result<Self, String> {
        Self::with_blending(
            device,
            format,
            depth,
            depth_write,
            true,
            wgpu::BlendFactor::SrcAlpha,
            wgpu::BlendFactor::OneMinusSrcAlpha,
        )
    }
    /// Non-alpha skin queue: the retail caller disables blending, even when
    /// an ordinary DDS contains graded alpha. Alpha testing remains independent.
    pub fn new_opaque(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        depth: Option<(wgpu::TextureFormat, wgpu::CompareFunction)>,
        depth_write: bool,
    ) -> Result<Self, String> {
        Self::with_blending(
            device,
            format,
            depth,
            depth_write,
            false,
            wgpu::BlendFactor::SrcAlpha,
            wgpu::BlendFactor::OneMinusSrcAlpha,
        )
    }
    /// Retail alpha list: the model's authored D3D8 blend factors (0x7a76a0
    /// applies them) instead of the fixed MODULATE defaults. Factors with no
    /// `wgpu` equivalent are rejected by the caller before reaching here.
    pub fn new_blended(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        depth: Option<(wgpu::TextureFormat, wgpu::CompareFunction)>,
        depth_write: bool,
        source: wgpu::BlendFactor,
        destination: wgpu::BlendFactor,
    ) -> Result<Self, String> {
        Self::with_blending(
            device,
            format,
            depth,
            depth_write,
            true,
            source,
            destination,
        )
    }
    fn with_blending(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        depth: Option<(wgpu::TextureFormat, wgpu::CompareFunction)>,
        depth_write: bool,
        enabled: bool,
        src_factor: wgpu::BlendFactor,
        dst_factor: wgpu::BlendFactor,
    ) -> Result<Self, String> {
        if !matches!(
            format,
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm
        ) {
            return Err(
                "model receiver requires encoded UNORM attachment, not sRGB/linear blending".into(),
            );
        }
        let params_size = std::num::NonZeroU64::new(std::mem::size_of::<Params>() as u64).unwrap();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("retained model material/view binding layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: Some(params_size),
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let render_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("retained model material/view pipeline layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let source = format!("{}\n{}", crate::model_light::WGSL, WGSL);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ordinary model receiving shader"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let blend = wgpu::BlendComponent {
            src_factor,
            dst_factor,
            operation: wgpu::BlendOperation::Add,
        };
        const ATTRIBUTES: [wgpu::VertexAttribute; 4] = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 16,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: 32,
                shader_location: 2,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32,
                offset: 40,
                shader_location: 3,
            },
        ];
        let buffers = [wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &ATTRIBUTES,
        }];
        let targets = [Some(wgpu::ColorTargetState {
            format,
            blend: enabled.then_some(wgpu::BlendState {
                color: blend,
                alpha: blend,
            }),
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let depth_stencil = depth.map(|(format, depth_compare)| wgpu::DepthStencilState {
            format,
            depth_write_enabled: depth_write,
            depth_compare,
            stencil: Default::default(),
            bias: Default::default(),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("encoded ordinary model receiver"),
            layout: Some(&render_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs",
                buffers: &buffers,
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs",
                targets: &targets,
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil,
            multisample: Default::default(),
            multiview: None,
        });        let skin_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("GPU model skinning bind group layout"),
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
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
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
        let skin_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("production weighted/rigid model skinning"),
            source: wgpu::ShaderSource::Wgsl(SKIN_WGSL.into()),
        });
        let skin_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("production model skinning pipeline layout"),
            bind_group_layouts: &[&skin_layout],
            push_constant_ranges: &[],
        });
        let skin_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("production model skinning compute pipeline"),
            layout: Some(&skin_pipeline_layout),
            module: &skin_shader,
            entry_point: "skin",
        });
        Ok(Self {
            pipeline,
            layout,
            skin_layout,
            skin_pipeline,
            format,
            depth_format: depth.map(|(format, _)| format),
        })
    }
    pub fn binding(
        &self,
        device: &wgpu::Device,
        texture: &wgpu::TextureView,
        highlight: &wgpu::TextureView,
        gloss: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
        params: &Params,
        instances: &std::sync::Arc<crate::mem_stats::TrackedGpuBuffer>,
    ) -> Result<Binding, String> {
        validate_params(params)?;
        let params_size = std::mem::size_of::<Params>() as u64;
        let alignment = u64::from(device.limits().min_uniform_buffer_offset_alignment);
        let stride = aligned_uniform_stride(params_size, alignment);
        let mut ring_bytes = vec![0u8; stride as usize * VIEW_UNIFORM_SLOTS];
        let initial = bytemuck::bytes_of(params);
        for slot in 0..VIEW_UNIFORM_SLOTS {
            let start = slot * stride as usize;
            ring_bytes[start..start + initial.len()].copy_from_slice(initial);
        }
        let uniform = std::sync::Arc::new(crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("per-view model material/light uniform ring"),
                contents: &ring_bytes,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
            crate::mem_stats::Category::Other,
        ));
        self.binding_in_arena(
            device,
            texture,
            highlight,
            gloss,
            sampler,
            params,
            instances,
            &uniform,
            0,
            stride as u32,
        )
    }

    /// Bind one submesh's aligned record in a draw-level arena. All meshes in
    /// one Draw share a GPU allocation and one dynamic offset per view.
    pub fn binding_in_arena(
        &self,
        device: &wgpu::Device,
        texture: &wgpu::TextureView,
        highlight: &wgpu::TextureView,
        gloss: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
        params: &Params,
        instances: &std::sync::Arc<crate::mem_stats::TrackedGpuBuffer>,
        uniform: &std::sync::Arc<crate::mem_stats::TrackedGpuBuffer>,
        uniform_base_offset: u64,
        uniform_slot_stride: u32,
    ) -> Result<Binding, String> {
        validate_params(params)?;
        let params_size = std::mem::size_of::<Params>() as u64;
        let alignment = u64::from(device.limits().min_uniform_buffer_offset_alignment).max(1);
        let last_slot_offset = u64::from(uniform_slot_stride)
            .checked_mul((VIEW_UNIFORM_SLOTS - 1) as u64)
            .ok_or("model uniform ring offset overflow")?;
        let required_end = uniform_base_offset
            .checked_add(last_slot_offset)
            .and_then(|offset| offset.checked_add(params_size))
            .ok_or("model uniform ring size overflow")?;
        if uniform_base_offset % alignment != 0
            || u64::from(uniform_slot_stride) % alignment != 0
            || required_end > uniform.size()
        {
            return Err("model uniform arena range/alignment is invalid".into());
        }
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("model mesh binding in shared uniform arena"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: uniform,
                        offset: uniform_base_offset,
                        size: std::num::NonZeroU64::new(params_size),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(texture),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(highlight),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(gloss),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: instances.as_entire_binding(),
                },
            ],
        });
        Ok(Binding {
            uniform: uniform.clone(),
            instances: instances.clone(),
            bind,
            uniform_base_offset,
            uniform_slot_stride,
            last_params: Mutex::new([Some(*params); VIEW_UNIFORM_SLOTS]),
        })
    }
    pub fn new_skinned_mesh(
        &self,
        device: &wgpu::Device,
        source: &crate::skin::Mesh,
        indices: &[u16],
        pose: &crate::model_asset::GpuSkinPose,
    ) -> Result<Mesh, String> {
        Mesh::new_skinned(device, &self.skin_layout, source, indices, pose)
    }

    pub fn create_skin_palette(
        &self,
        device: &wgpu::Device,
        pose: &crate::model_asset::GpuSkinPose,
    ) -> Result<std::sync::Arc<SkinPaletteBuffer>, String> {
        create_skin_palette_buffer(device, pose)
    }

    pub fn new_skinned_mesh_with_palette(
        &self,
        device: &wgpu::Device,
        source: &crate::skin::Mesh,
        indices: &[u16],
        pose: &crate::model_asset::GpuSkinPose,
        palette: std::sync::Arc<SkinPaletteBuffer>,
    ) -> Result<Mesh, String> {
        Mesh::new_skinned_with_palette(device, &self.skin_layout, source, indices, pose, palette)
    }

    pub fn new_skinned_mesh_with_shared_params(
        &self,
        device: &wgpu::Device,
        source: &crate::skin::Mesh,
        indices: &[u16],
        pose: &crate::model_asset::GpuSkinPose,
        palette: std::sync::Arc<SkinPaletteBuffer>,
        params_buffer: std::sync::Arc<crate::mem_stats::TrackedGpuBuffer>,
        params_offset: u64,
    ) -> Result<Mesh, String> {
        Mesh::new_skinned_with_palette_and_params(
            device,
            &self.skin_layout,
            source,
            indices,
            pose,
            palette,
            params_buffer,
            params_offset,
        )
    }
    /// Upload the shared bone palette once for all submeshes using this SKI.
    pub fn update_skin_palette_staged(
        &self,
        upload: &mut UploadContext<'_>,
        mesh: &Mesh,
        pose: &crate::model_asset::GpuSkinPose,
    ) -> Result<(), String> {
        let skin = mesh
            .skin
            .as_ref()
            .ok_or("GPU skin palette update used with a CPU mesh")?;
        if pose.rigid.is_some() != skin.rigid {
            return Err("GPU model skin pose changed type".into());
        }
        let mut scratch = skin
            .palette
            .scratch
            .lock()
            .map_err(|_| "GPU skin palette scratch lock poisoned".to_string())?;
        fill_skin_palette_scratch(pose, skin.palette.palette_count, &mut scratch)?;
        upload.write(&skin.palette.buffer, bytemuck::cast_slice(&scratch))
    }

    pub fn update_skin_palette(
        &self,
        queue: &wgpu::Queue,
        mesh: &Mesh,
        pose: &crate::model_asset::GpuSkinPose,
    ) -> Result<(), String> {
        let skin = mesh
            .skin
            .as_ref()
            .ok_or("GPU skin palette update used with a CPU mesh")?;
        if pose.rigid.is_some() != skin.rigid {
            return Err("GPU model skin pose changed type".into());
        }
        let mut scratch = skin
            .palette
            .scratch
            .lock()
            .map_err(|_| "GPU skin palette scratch lock poisoned".to_string())?;
        fill_skin_palette_scratch(pose, skin.palette.palette_count, &mut scratch)?;
        queue.write_buffer(&skin.palette.buffer, 0, bytemuck::cast_slice(&scratch));
        Ok(())
    }

    pub fn write_skin_params_staged(
        &self,
        upload: &mut UploadContext<'_>,
        mesh: &Mesh,
        pose: &crate::model_asset::GpuSkinPose,
        fog: f32,
    ) -> Result<(), String> {
        let params = skin_dispatch_params(mesh, pose, fog)?;
        let skin = mesh
            .skin
            .as_ref()
            .ok_or("GPU skin update used with a CPU mesh")?;
        upload.write_at(
            &skin.params,
            skin.params_offset,
            bytemuck::bytes_of(&params),
        )
    }
