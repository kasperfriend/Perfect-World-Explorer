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
    pub const CAPACITY: usize = 256;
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
        let mut mapped = self.belt.write_buffer(self.encoder, target, offset, size);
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
    bone_count: u32,
    rigid: u32,
    fog: f32,
    rigid_bone: u32,
    padding: [u32; 2],
}

/// Conservative world-space sphere used to cull one static model instance.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct InstanceCullBounds {
    pub sphere: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct InstanceCullParams {
    pub planes: [[f32; 4]; 6],
    pub counts: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct DrawIndexedArgs {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub base_vertex: i32,
    pub first_instance: u32,
}

pub const INSTANCE_CULL_WGSL: &str = r#"
struct InstanceData { model: mat4x4<f32>, normal: mat4x4<f32> };
struct InstanceBounds { sphere: vec4<f32> };
struct CullParams {
    planes: array<vec4<f32>, 6>,
    counts: vec4<u32>,
};
struct DrawIndexedArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};
@group(0) @binding(0) var<storage, read> input_instances: array<InstanceData>;
@group(0) @binding(1) var<storage, read> bounds: array<InstanceBounds>;
@group(0) @binding(2) var<storage, read_write> output_instances: array<InstanceData>;
struct CullOutput {
    visible_count: atomic<u32>,
    draw_args: array<DrawIndexedArgs>,
};
@group(0) @binding(3) var<storage, read_write> cull_output: CullOutput;
@group(0) @binding(4) var<uniform> params: CullParams;

fn sphere_visible(sphere: vec4<f32>) -> bool {
    if any(sphere != sphere) || any(abs(sphere) > vec4<f32>(3.0e38)) || sphere.w < 0.0 {
        return true;
    }
    for (var plane_index = 0u; plane_index < 6u; plane_index += 1u) {
        let plane = params.planes[plane_index];
        let normal_length = length(plane.xyz);
        if normal_length > 0.0
            && dot(plane.xyz, sphere.xyz) + plane.w < -sphere.w * normal_length {
            return false;
        }
    }
    return true;
}

// The batch is capped at 256 instances. One workgroup handles the whole batch,
// which makes the reset/compact/finalize barriers global for this workgroup and
// avoids a second dispatch or CPU readback.
@compute @workgroup_size(64)
fn cull(@builtin(local_invocation_id) local: vec3<u32>) {
    if (local.x == 0u) {
        atomicStore(&cull_output.visible_count, 0u);
    }
    storageBarrier();
    workgroupBarrier();

    for (var index = local.x; index < params.counts.x; index += 64u) {
        if sphere_visible(bounds[index].sphere) {
            let destination = atomicAdd(&cull_output.visible_count, 1u);
            output_instances[destination] = input_instances[index];
        }
    }

    storageBarrier();
    workgroupBarrier();
    if (local.x == 0u) {
        let count = atomicLoad(&cull_output.visible_count);
        for (var mesh = 0u; mesh < params.counts.y; mesh += 1u) {
            cull_output.draw_args[mesh].instance_count = count;
        }
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PoseParams {
    bone_count: u32,
    padding: [u32; 3],
    model: [[f32; 4]; 4],
}

fn pose_params(pose: &crate::model_asset::GpuSkinPose) -> Result<PoseParams, String> {
    let hierarchy = &pose.hierarchy;
    let bone_count = hierarchy.local.len();
    if hierarchy.parents.len() != bone_count
        || hierarchy.inverse_bind.len() != bone_count
        || pose.remap.is_empty()
        || !hierarchy.model.is_finite()
        || hierarchy.local.iter().any(|matrix| !matrix.is_finite())
        || hierarchy
            .inverse_bind
            .iter()
            .any(|matrix| !matrix.is_finite())
        || hierarchy
            .parents
            .iter()
            .enumerate()
            .any(|(index, &parent)| {
                parent < -1 || parent >= bone_count as i32 || parent == index as i32
            })
        || pose.remap.iter().any(|&index| index as usize > bone_count)
        || pose
            .rigid_bone
            .is_some_and(|bone| bone as usize > bone_count)
    {
        return Err("GPU pose hierarchy is invalid or does not match its skeleton".into());
    }
    Ok(PoseParams {
        bone_count: u32::try_from(bone_count).map_err(|_| "skeleton exceeds GPU bone count")?,
        padding: [0; 3],
        model: hierarchy.model.to_cols_array_2d(),
    })
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AnimationSampleParams {
    seconds: f32,
    track_count: u32,
    bone_count: u32,
    padding: u32,
}

/// Immutable GPU copy of one packed action clip. It is shared by all
/// SKI palettes and retained model draws using that exact clip.
struct GpuAnimationStream {
    clip: std::sync::Arc<crate::skeleton_pose::GpuAnimationClip>,
    keys: crate::mem_stats::TrackedGpuBuffer,
    tracks: crate::mem_stats::TrackedGpuBuffer,
    track_count: u32,
}

impl GpuAnimationStream {
    fn create(
        device: &wgpu::Device,
        clip: std::sync::Arc<crate::skeleton_pose::GpuAnimationClip>,
    ) -> Result<std::sync::Arc<Self>, String> {
        if clip.keys.is_empty() || clip.tracks.is_empty() {
            return Err("GPU animation clip has no keyframes or tracks".into());
        }
        let key_bytes = bytemuck::cast_slice(clip.keys.as_slice());
        let track_bytes = bytemuck::cast_slice(clip.tracks.as_slice());
        let storage_limit = u64::from(device.limits().max_storage_buffer_binding_size);
        if key_bytes.len() as u64 > device.limits().max_buffer_size
            || key_bytes.len() as u64 > storage_limit
            || track_bytes.len() as u64 > device.limits().max_buffer_size
            || track_bytes.len() as u64 > storage_limit
        {
            return Err("GPU animation clip exceeds device storage-buffer limits".into());
        }
        let track_count = u32::try_from(clip.tracks.len())
            .map_err(|_| "GPU animation track count exceeds u32")?;
        let keys = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("shared packed GPU animation keyframes"),
                contents: key_bytes,
                usage: wgpu::BufferUsages::STORAGE,
            }),
            crate::mem_stats::Category::Other,
        );
        let tracks = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("shared packed GPU animation bone tracks"),
                contents: track_bytes,
                usage: wgpu::BufferUsages::STORAGE,
            }),
            crate::mem_stats::Category::Other,
        );
        Ok(std::sync::Arc::new(Self {
            clip,
            keys,
            tracks,
            track_count,
        }))
    }
}

struct GpuAnimationResources {
    stream: std::sync::Arc<GpuAnimationStream>,
    params: crate::mem_stats::TrackedGpuBuffer,
    bind: wgpu::BindGroup,
    track_count: u32,
}

pub const ANIMATION_POSE_WGSL: &str = r#"
struct AnimationKey { frame: f32, value: vec4<f32> };
struct AnimationTrack {
    bone: u32,
    position_offset: u32,
    position_count: u32,
    rotation_offset: u32,
    rotation_count: u32,
    position_fps: f32,
    rotation_fps: f32,
    padding: u32,
};
struct AnimationParams {
    seconds: f32,
    track_count: u32,
    bone_count: u32,
    padding: u32,
};
@group(0) @binding(0) var<storage, read> keys: array<AnimationKey>;
@group(0) @binding(1) var<storage, read> tracks: array<AnimationTrack>;
@group(0) @binding(2) var<storage, read_write> local: array<mat4x4<f32>>;
@group(0) @binding(3) var<uniform> params: AnimationParams;

fn sample_position(track: AnimationTrack) -> vec3<f32> {
    let frame = max(params.seconds, 0.0) * track.position_fps;
    var lo = 0u;
    var hi = track.position_count;
    for (var step = 0u; step < 32u && lo < hi; step = step + 1u) {
        let mid = lo + (hi - lo) / 2u;
        if keys[track.position_offset + mid].frame <= frame {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if lo == 0u {
        return keys[track.position_offset].value.xyz;
    }
    let a = lo - 1u;
    if lo >= track.position_count {
        return keys[track.position_offset + a].value.xyz;
    }
    let b = lo;
    let ka = keys[track.position_offset + a];
    let kb = keys[track.position_offset + b];
    let t = clamp((frame - ka.frame) / max(kb.frame - ka.frame, 1.0e-6), 0.0, 1.0);
    return mix(ka.value.xyz, kb.value.xyz, t);
}

fn sample_rotation(track: AnimationTrack) -> vec4<f32> {
    let frame = max(params.seconds, 0.0) * track.rotation_fps;
    var lo = 0u;
    var hi = track.rotation_count;
    for (var step = 0u; step < 32u && lo < hi; step = step + 1u) {
        let mid = lo + (hi - lo) / 2u;
        if keys[track.rotation_offset + mid].frame <= frame {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if lo == 0u {
        return normalize(keys[track.rotation_offset].value);
    }
    let a = lo - 1u;
    if lo >= track.rotation_count {
        return normalize(keys[track.rotation_offset + a].value);
    }
    let b = lo;
    var q0 = normalize(keys[track.rotation_offset + a].value);
    var q1 = normalize(keys[track.rotation_offset + b].value);
    let ka = keys[track.rotation_offset + a];
    let kb = keys[track.rotation_offset + b];
    let t = clamp((frame - ka.frame) / max(kb.frame - ka.frame, 1.0e-6), 0.0, 1.0);
    if dot(q0, q1) < 0.0 {
        q1 = -q1;
    }
    let cosine = clamp(dot(q0, q1), -1.0, 1.0);
    if cosine > 0.9995 {
        return normalize(mix(q0, q1, t));
    }
    let angle = acos(cosine);
    let sine = sin(angle);
    if abs(sine) < 1.0e-6 {
        return normalize(mix(q0, q1, t));
    }
    return normalize(
        (sin((1.0 - t) * angle) * q0 + sin(t * angle) * q1) / sine
    );
}

fn quaternion_matrix(value: vec4<f32>, translation: vec3<f32>) -> mat4x4<f32> {
    let q = normalize(value);
    let x = q.x;
    let y = q.y;
    let z = q.z;
    let w = q.w;
    let x2 = x + x;
    let y2 = y + y;
    let z2 = z + z;
    let column0 = vec4<f32>(
        1.0 - y * y2 - z * z2,
        x * y2 + w * z2,
        x * z2 - w * y2,
        0.0
    );
    let column1 = vec4<f32>(
        x * y2 - w * z2,
        1.0 - x * x2 - z * z2,
        y * z2 + w * x2,
        0.0
    );
    let column2 = vec4<f32>(
        x * z2 + w * y2,
        y * z2 - w * x2,
        1.0 - x * x2 - y * y2,
        0.0
    );
    let column3 = vec4<f32>(translation, 1.0);
    return mat4x4<f32>(column0, column1, column2, column3);
}

@compute @workgroup_size(64)
fn sample_pose(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if index >= params.track_count {
        return;
    }
    let track = tracks[index];
    if track.bone >= params.bone_count
        || track.position_count == 0u
        || track.rotation_count == 0u {
        return;
    }
    let position = sample_position(track);
    let rotation = sample_rotation(track);
    local[track.bone] = quaternion_matrix(rotation, position);
}
"#;

/// One GPU palette shared by every mesh in one SKI.
pub struct SkinPaletteBuffer {
    buffer: crate::mem_stats::TrackedGpuBuffer,
    local: crate::mem_stats::TrackedGpuBuffer,
    _parents: crate::mem_stats::TrackedGpuBuffer,
    _inverse_bind: crate::mem_stats::TrackedGpuBuffer,
    pose_params: crate::mem_stats::TrackedGpuBuffer,
    pose_bind: wgpu::BindGroup,
    remap: crate::mem_stats::TrackedGpuBuffer,
    palette_count: usize,
    bone_count: usize,
    local_scratch: Mutex<Vec<[[f32; 4]; 4]>>,
    animation: Option<GpuAnimationResources>,
}

fn same_animation_clip_content(
    left: &crate::skeleton_pose::GpuAnimationClip,
    right: &crate::skeleton_pose::GpuAnimationClip,
) -> bool {
    left.content_key == right.content_key
        && left.keys.len() == right.keys.len()
        && left.tracks.len() == right.tracks.len()
        && bytemuck::cast_slice::<crate::skeleton_pose::GpuAnimationKey, u8>(left.keys.as_slice())
            == bytemuck::cast_slice::<crate::skeleton_pose::GpuAnimationKey, u8>(
                right.keys.as_slice(),
            )
        && bytemuck::cast_slice::<crate::skeleton_pose::GpuAnimationTrack, u8>(
            left.tracks.as_slice(),
        ) == bytemuck::cast_slice::<crate::skeleton_pose::GpuAnimationTrack, u8>(
            right.tracks.as_slice(),
        )
}

fn animation_clip_matches(
    current: Option<&std::sync::Arc<crate::skeleton_pose::GpuAnimationClip>>,
    next: Option<&std::sync::Arc<crate::skeleton_pose::GpuAnimationClip>>,
) -> bool {
    match (current, next) {
        (None, None) => true,
        (Some(current), Some(next)) => same_animation_clip_content(current, next),
        _ => false,
    }
}

fn animation_params_for_pose(
    palette: &SkinPaletteBuffer,
    pose: &crate::model_asset::GpuSkinPose,
) -> Result<Option<AnimationSampleParams>, String> {
    match (&pose.hierarchy.animation, &palette.animation) {
        (Some(clip), Some(resources))
            if same_animation_clip_content(&resources.stream.clip, clip) =>
        {
            if !pose.hierarchy.animation_seconds.is_finite() {
                return Err("GPU animation sample time is nonfinite".into());
            }
            Ok(Some(AnimationSampleParams {
                seconds: pose.hierarchy.animation_seconds.max(0.0),
                track_count: resources.track_count,
                bone_count: u32::try_from(palette.bone_count)
                    .map_err(|_| "GPU animation skeleton exceeds u32 bone range")?,
                padding: 0,
            }))
        }
        (None, None) => Ok(None),
        _ => Err("GPU animation action changed; rebuild the retained model draw".into()),
    }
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
    if !fog.is_finite() || pose.rigid_bone.is_some() != skin.rigid {
        return Err("GPU model skin pose changed type or has nonfinite fog".into());
    }
    let palette_count = pose.remap.len();
    if palette_count != skin.palette.palette_count
        || pose.hierarchy.local.len() != skin.palette.bone_count
        || pose.rigid_bone.is_some() != skin.rigid
    {
        return Err("GPU model skin pose changed hierarchy or remap".into());
    }
    Ok(SkinParams {
        vertex_count: mesh.vertices as u32,
        palette_count: palette_count as u32,
        bone_count: skin.palette.bone_count as u32,
        rigid: u32::from(skin.rigid),
        fog,
        rigid_bone: pose.rigid_bone.unwrap_or(0),
        padding: [0; 2],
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
    pose_layout: &wgpu::BindGroupLayout,
    animation_layout: &wgpu::BindGroupLayout,
    pose: &crate::model_asset::GpuSkinPose,
    shared_animation_stream: Option<std::sync::Arc<GpuAnimationStream>>,
) -> Result<std::sync::Arc<SkinPaletteBuffer>, String> {
    let params = pose_params(pose)?;
    let bone_count = pose.hierarchy.local.len();
    let palette_count = pose.remap.len();
    let mut local_data: Vec<_> = pose
        .hierarchy
        .local
        .iter()
        .map(|matrix| matrix.to_cols_array_2d())
        .collect();
    let parent_data = if pose.hierarchy.parents.is_empty() {
        vec![-1]
    } else {
        pose.hierarchy.parents.as_ref().clone()
    };
    let mut inverse_data: Vec<_> = pose
        .hierarchy
        .inverse_bind
        .iter()
        .map(|matrix| matrix.to_cols_array_2d())
        .collect();
    if local_data.is_empty() {
        local_data.push(glam::Mat4::IDENTITY.to_cols_array_2d());
    }
    if inverse_data.is_empty() {
        inverse_data.push(glam::Mat4::IDENTITY.to_cols_array_2d());
    }
    let local = crate::mem_stats::TrackedGpuBuffer::new(
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sampled local model bone transforms"),
            contents: bytemuck::cast_slice(&local_data),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        }),
        crate::mem_stats::Category::Other,
    );
    let parents = crate::mem_stats::TrackedGpuBuffer::new(
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("validated model bone parent indices"),
            contents: bytemuck::cast_slice(&parent_data),
            usage: wgpu::BufferUsages::STORAGE,
        }),
        crate::mem_stats::Category::Other,
    );
    let inverse_bind = crate::mem_stats::TrackedGpuBuffer::new(
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("model bone inverse bind transforms"),
            contents: bytemuck::cast_slice(&inverse_data),
            usage: wgpu::BufferUsages::STORAGE,
        }),
        crate::mem_stats::Category::Other,
    );
    let remap = crate::mem_stats::TrackedGpuBuffer::new(
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("SKI-to-skeleton bone remap"),
            contents: bytemuck::cast_slice(pose.remap.as_slice()),
            usage: wgpu::BufferUsages::STORAGE,
        }),
        crate::mem_stats::Category::Other,
    );
    let buffer = crate::mem_stats::TrackedGpuBuffer::new(
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GPU evaluated model skeleton blend array"),
            size: (bone_count as u64 + 1) * std::mem::size_of::<[[f32; 4]; 4]>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
        crate::mem_stats::Category::Other,
    );
    let pose_params = crate::mem_stats::TrackedGpuBuffer::new(
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("GPU model hierarchy dispatch constants"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        }),
        crate::mem_stats::Category::Other,
    );
    let animation = if let Some(clip) = pose.hierarchy.animation.as_ref() {
        if !pose.hierarchy.animation_seconds.is_finite()
            || clip.keys.is_empty()
            || clip.tracks.is_empty()
            || clip.tracks.iter().any(|track| {
                track.bone as usize >= bone_count
                    || track.position_count == 0
                    || track.rotation_count == 0
                    || (track.position_offset as usize)
                        .checked_add(track.position_count as usize)
                        .is_none_or(|end| end > clip.keys.len())
                    || (track.rotation_offset as usize)
                        .checked_add(track.rotation_count as usize)
                        .is_none_or(|end| end > clip.keys.len())
                    || !track.position_fps.is_finite()
                    || !track.rotation_fps.is_finite()
                    || track.position_fps <= 0.0
                    || track.rotation_fps <= 0.0
            })
        {
            return Err("GPU animation clip does not match the retained skeleton".into());
        }
        let stream = match shared_animation_stream {
            Some(stream) if same_animation_clip_content(&stream.clip, clip) => stream,
            Some(_) => {
                return Err("shared GPU animation stream belongs to a different action".into())
            }
            None => GpuAnimationStream::create(device, std::sync::Arc::clone(clip))?,
        };
        let sample_params = AnimationSampleParams {
            seconds: pose.hierarchy.animation_seconds,
            track_count: stream.track_count,
            bone_count: u32::try_from(bone_count)
                .map_err(|_| "GPU animation bone count exceeds u32")?,
            padding: 0,
        };
        let params = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("GPU animation sample time and dimensions"),
                contents: bytemuck::bytes_of(&sample_params),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
            crate::mem_stats::Category::Other,
        );
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("GPU animation sampling resources"),
            layout: animation_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: stream.keys.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: stream.tracks.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: local.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        Some(GpuAnimationResources {
            track_count: stream.track_count,
            stream,
            params,
            bind,
        })
    } else {
        if shared_animation_stream.is_some() {
            return Err("GPU animation stream supplied for a bind pose".into());
        }
        None
    };
    let pose_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("GPU model skeleton hierarchy resources"),
        layout: pose_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: local.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: parents.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: inverse_bind.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: pose_params.as_entire_binding(),
            },
        ],
    });
    Ok(std::sync::Arc::new(SkinPaletteBuffer {
        buffer,
        local,
        _parents: parents,
        _inverse_bind: inverse_bind,
        pose_params,
        pose_bind,
        remap,
        palette_count,
        bone_count,
        local_scratch: Mutex::new(local_data),
        animation,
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
            || indices.len() % 3 != 0
            || indices.iter().any(|&i| i as usize >= vertices.len())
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
        pose_layout: &wgpu::BindGroupLayout,
        animation_layout: &wgpu::BindGroupLayout,
        source: &crate::skin::Mesh,
        indices: &[u16],
        pose: &crate::model_asset::GpuSkinPose,
    ) -> Result<Self, String> {
        let palette =
            create_skin_palette_buffer(device, pose_layout, animation_layout, pose, None)?;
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
        let rigid = pose.rigid_bone.is_some();
        let palette_count = pose.remap.len();
        let initial_params = SkinParams {
            vertex_count: source.vertices.len() as u32,
            palette_count: palette_count as u32,
            bone_count: pose.hierarchy.local.len() as u32,
            rigid: u32::from(rigid),
            fog: 0.0,
            rigid_bone: pose.rigid_bone.unwrap_or(0),
            padding: [0; 2],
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
        let rigid = pose.rigid_bone.is_some();
        let palette_count = pose.remap.len();
        if palette_count == 0
            || palette_count != palette.palette_count
            || pose.hierarchy.local.len() != palette.bone_count
            || pose.hierarchy.parents.len() != palette.bone_count
            || pose.hierarchy.inverse_bind.len() != palette.bone_count
            || rigid
                && pose
                    .rigid_bone
                    .is_some_and(|bone| bone as usize > palette.bone_count)
        {
            return Err("GPU skinning hierarchy does not match the retained SKI".into());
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
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: palette.remap.as_entire_binding(),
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
    _culled_instances: std::sync::Arc<crate::mem_stats::TrackedGpuBuffer>,
    bind: wgpu::BindGroup,
    culled_bind: wgpu::BindGroup,
    cluster_lighting: std::sync::Arc<ClusterLightingBuffers>,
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
        &self,
        queue: &wgpu::Queue,
        instances: &[InstanceData],
    ) -> Result<(), String> {
        if instances.is_empty() || instances.len() > InstanceData::CAPACITY {
            return Err("model instance batch exceeds the retained GPU buffer capacity".into());
        }
        debug_assert!(instances
            .iter()
            .flat_map(|instance| instance.model.iter().chain(instance.normal.iter()))
            .flatten()
            .all(|value| value.is_finite()));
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
        debug_assert!(instances
            .iter()
            .flat_map(|i| i.model.iter().chain(i.normal.iter()))
            .flatten()
            .all(|v| v.is_finite()));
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
/// Per-draw clustered point-light storage. Every model owns a distinct
/// binding so preparation of another model cannot overwrite its light list
/// before this draw is submitted.
pub struct ClusterLightingBuffers {
    headers: crate::mem_stats::TrackedGpuBuffer,
    indices: crate::mem_stats::TrackedGpuBuffer,
    lights: crate::mem_stats::TrackedGpuBuffer,
    bind: std::sync::Arc<wgpu::BindGroup>,
    capacity: usize,
}
impl ClusterLightingBuffers {
    fn create(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        capacity: usize,
    ) -> Result<std::sync::Arc<Self>, String> {
        let capacity = capacity.clamp(1, crate::model_frame_gpu::MAX_CLUSTER_LIGHTS);
        let header = crate::model_frame_gpu::ClusterHeader {
            offset: 0,
            count: 0,
        };
        let dummy_light = crate::model_frame_gpu::ClusterLight {
            position_radius: [0.0; 4],
            color: [0.0; 4],
            attenuation: [1.0, 0.0, 0.0, 0.0],
            ambient: [0.0; 4],
        };
        let headers = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("per-draw clustered light header"),
                contents: bytemuck::bytes_of(&header),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            }),
            crate::mem_stats::Category::Other,
        );
        let indices = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("per-draw clustered light indices"),
                contents: bytemuck::cast_slice(&vec![0u32; capacity]),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            }),
            crate::mem_stats::Category::Other,
        );
        let initial_lights = vec![dummy_light; capacity];
        let lights = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("per-draw clustered point lights"),
                contents: bytemuck::cast_slice(&initial_lights),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            }),
            crate::mem_stats::Category::Other,
        );
        let bind = std::sync::Arc::new(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("per-draw clustered lighting binding"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: headers.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: indices.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: lights.as_entire_binding(),
                },
            ],
        }));
        Ok(std::sync::Arc::new(Self {
            headers,
            indices,
            lights,
            bind,
            capacity,
        }))
    }

    pub fn update(
        &self,
        queue: &wgpu::Queue,
        lights: &[crate::model_frame_gpu::ClusterLight],
    ) -> Result<(), String> {
        if lights.len() > self.capacity {
            return Err("per-draw clustered light list exceeds its GPU capacity".into());
        }
        let header = crate::model_frame_gpu::ClusterHeader {
            offset: 0,
            count: u32::try_from(lights.len()).map_err(|_| "clustered light count exceeds u32")?,
        };
        queue.write_buffer(&self.headers, 0, bytemuck::bytes_of(&header));
        if !lights.is_empty() {
            let indices: Vec<u32> = (0..lights.len()).map(|index| index as u32).collect();
            queue.write_buffer(&self.indices, 0, bytemuck::cast_slice(&indices));
            queue.write_buffer(&self.lights, 0, bytemuck::cast_slice(lights));
        }
        Ok(())
    }

    fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind
    }
}

pub struct Receiver {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    skin_layout: wgpu::BindGroupLayout,
    skin_pipeline: wgpu::ComputePipeline,
    pose_layout: wgpu::BindGroupLayout,
    pose_pipeline: wgpu::ComputePipeline,
    animation_layout: wgpu::BindGroupLayout,
    animation_pipeline: wgpu::ComputePipeline,
    animation_streams: Mutex<ahash::AHashMap<u64, std::sync::Weak<GpuAnimationStream>>>,
    cluster_layout: wgpu::BindGroupLayout,
    empty_cluster_lighting: std::sync::Arc<ClusterLightingBuffers>,
    instance_cull_layout: wgpu::BindGroupLayout,
    instance_cull_pipeline: wgpu::ComputePipeline,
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
                        view_dimension: wgpu::TextureViewDimension::D2Array,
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
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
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
        let cluster_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("per-draw clustered model lighting layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let empty_cluster_lighting = ClusterLightingBuffers::create(device, &cluster_layout, 1)?;
        let render_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("retained model material/view pipeline layout"),
            bind_group_layouts: &[Some(&layout), Some(&cluster_layout)],
            immediate_size: 0,
        });
        let source = format!(
            "{}\n{}\n{}\n{}",
            crate::auto_pbr::WGSL,
            crate::model_light::WGSL,
            crate::model_frame_gpu::CLUSTER_LIGHTING_WGSL,
            WGSL
        );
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
        let buffers = [Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &ATTRIBUTES,
        })];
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
            depth_write_enabled: Some(depth_write),
            depth_compare: Some(depth_compare),
            stencil: Default::default(),
            bias: Default::default(),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("encoded ordinary model receiver"),
            layout: Some(&render_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                buffers: &buffers,
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                targets: &targets,
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let skin_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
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
            bind_group_layouts: &[Some(&skin_layout)],
            immediate_size: 0,
        });
        let skin_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("production model skinning compute pipeline"),
            layout: Some(&skin_pipeline_layout),
            module: &skin_shader,
            entry_point: Some("skin"),
            compilation_options: Default::default(),
            cache: None,
        });
        let pose_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("GPU skeleton hierarchy evaluation layout"),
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
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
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
        let pose_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("GPU skeleton hierarchy evaluator"),
            source: wgpu::ShaderSource::Wgsl(POSE_WGSL.into()),
        });
        let pose_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("GPU skeleton hierarchy pipeline layout"),
            bind_group_layouts: &[Some(&pose_layout)],
            immediate_size: 0,
        });
        let pose_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("GPU skeleton hierarchy compute pipeline"),
            layout: Some(&pose_pipeline_layout),
            module: &pose_shader,
            entry_point: Some("pose"),
            compilation_options: Default::default(),
            cache: None,
        });
        let animation_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("GPU animation clip sampling layout"),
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
        let animation_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("GPU animation keyframe sampler for model skeletons"),
            source: wgpu::ShaderSource::Wgsl(ANIMATION_POSE_WGSL.into()),
        });
        let animation_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("GPU animation sampler pipeline layout"),
                bind_group_layouts: &[Some(&animation_layout)],
                immediate_size: 0,
            });
        let animation_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("GPU animation pose sampling pipeline"),
            layout: Some(&animation_pipeline_layout),
            module: &animation_shader,
            entry_point: Some("sample_pose"),
            compilation_options: Default::default(),
            cache: None,
        });
        let instance_cull_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("static model instance compute-culling layout"),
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
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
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
        let instance_cull_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("static model instance culling and compaction"),
            source: wgpu::ShaderSource::Wgsl(INSTANCE_CULL_WGSL.into()),
        });
        let instance_cull_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("static model instance culling pipeline layout"),
                bind_group_layouts: &[Some(&instance_cull_layout)],
                immediate_size: 0,
            });
        let instance_cull_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("static model instance frustum culling"),
                layout: Some(&instance_cull_pipeline_layout),
                module: &instance_cull_shader,
                entry_point: Some("cull"),
                compilation_options: Default::default(),
                cache: None,
            });
        Ok(Self {
            pipeline,
            layout,
            skin_layout,
            skin_pipeline,
            pose_layout,
            pose_pipeline,
            animation_layout,
            animation_pipeline,
            animation_streams: Mutex::new(ahash::AHashMap::new()),
            cluster_layout,
            empty_cluster_lighting,
            instance_cull_layout,
            instance_cull_pipeline,
            format,
            depth_format: depth.map(|(format, _)| format),
        })
    }
    /// Encode compaction of a repeated static-model batch into a contiguous
    /// instance stream and write one indirect instance count for every mesh.
    pub fn dispatch_instance_culling(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input_instances: &crate::mem_stats::TrackedGpuBuffer,
        bounds: &crate::mem_stats::TrackedGpuBuffer,
        output_instances: &crate::mem_stats::TrackedGpuBuffer,
        draw_args: &crate::mem_stats::TrackedGpuBuffer,
        params: &InstanceCullParams,
    ) {
        use wgpu::util::DeviceExt;
        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("static model instance culling view parameters"),
            contents: bytemuck::bytes_of(params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("static model instance culling view resources"),
            layout: &self.instance_cull_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input_instances.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bounds.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output_instances.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: draw_args.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: params_buffer.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("compact static model instances by GPU frustum visibility"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.instance_cull_pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(1, 1, 1);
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
            instances,
            &uniform,
            0,
            stride as u32,
        )
    }

    fn shared_animation_stream(
        &self,
        device: &wgpu::Device,
        clip: Option<&std::sync::Arc<crate::skeleton_pose::GpuAnimationClip>>,
    ) -> Result<Option<std::sync::Arc<GpuAnimationStream>>, String> {
        let Some(clip) = clip else {
            return Ok(None);
        };
        let key = clip.content_key;
        let mut cache = self
            .animation_streams
            .lock()
            .map_err(|_| "GPU animation stream cache lock poisoned".to_string())?;
        if let Some(stream) = cache.get(&key).and_then(std::sync::Weak::upgrade) {
            if same_animation_clip_content(&stream.clip, clip) {
                return Ok(Some(stream));
            }
        }
        cache.retain(|_, stream| stream.strong_count() != 0);
        let stream = GpuAnimationStream::create(device, std::sync::Arc::clone(clip))?;
        cache.insert(key, std::sync::Arc::downgrade(&stream));
        Ok(Some(stream))
    }

    /// Whether a retained SKI palette already owns the exact action clip
    /// needed by this pose. A changed clip requires the caller to rebuild the
    /// draw-level animation resources rather than failing its live update.
    pub fn animation_clip_matches(
        &self,
        mesh: &Mesh,
        pose: &crate::model_asset::GpuSkinPose,
    ) -> Result<bool, String> {
        let skin = mesh
            .skin
            .as_ref()
            .ok_or("GPU animation clip check used with a CPU mesh")?;
        Ok(animation_clip_matches(
            skin.palette
                .animation
                .as_ref()
                .map(|resources| &resources.stream.clip),
            pose.hierarchy.animation.as_ref(),
        ))
    }

    pub fn create_cluster_lighting(
        &self,
        device: &wgpu::Device,
    ) -> Result<std::sync::Arc<ClusterLightingBuffers>, String> {
        ClusterLightingBuffers::create(
            device,
            &self.cluster_layout,
            crate::model_frame_gpu::MAX_CLUSTER_LIGHTS,
        )
    }

    /// Bind one submesh's aligned record in a draw-level arena using the
    /// receiver's empty cluster. Kept for single-mesh tools and old callers.
    pub fn binding_in_arena(
        &self,
        device: &wgpu::Device,
        texture: &wgpu::TextureView,
        highlight: &wgpu::TextureView,
        gloss: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
        params: &Params,
        instances: &std::sync::Arc<crate::mem_stats::TrackedGpuBuffer>,
        culled_instances: &std::sync::Arc<crate::mem_stats::TrackedGpuBuffer>,
        uniform: &std::sync::Arc<crate::mem_stats::TrackedGpuBuffer>,
        uniform_base_offset: u64,
        uniform_slot_stride: u32,
    ) -> Result<Binding, String> {
        self.binding_in_arena_with_clusters(
            device,
            texture,
            highlight,
            gloss,
            sampler,
            params,
            instances,
            culled_instances,
            uniform,
            uniform_base_offset,
            uniform_slot_stride,
            std::sync::Arc::clone(&self.empty_cluster_lighting),
        )
    }

    /// Bind one submesh's aligned record and its retained per-draw light cluster.
    pub fn binding_in_arena_with_clusters(
        &self,
        device: &wgpu::Device,
        texture: &wgpu::TextureView,
        highlight: &wgpu::TextureView,
        gloss: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
        params: &Params,
        instances: &std::sync::Arc<crate::mem_stats::TrackedGpuBuffer>,
        culled_instances: &std::sync::Arc<crate::mem_stats::TrackedGpuBuffer>,
        uniform: &std::sync::Arc<crate::mem_stats::TrackedGpuBuffer>,
        uniform_base_offset: u64,
        uniform_slot_stride: u32,
        cluster_lighting: std::sync::Arc<ClusterLightingBuffers>,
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
        let culled_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("model mesh binding with compacted visible instances"),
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
                    resource: culled_instances.as_entire_binding(),
                },
            ],
        });
        Ok(Binding {
            uniform: uniform.clone(),
            instances: instances.clone(),
            _culled_instances: culled_instances.clone(),
            bind,
            culled_bind,
            cluster_lighting,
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
        Mesh::new_skinned(
            device,
            &self.skin_layout,
            &self.pose_layout,
            &self.animation_layout,
            source,
            indices,
            pose,
        )
    }

    pub fn create_skin_palette(
        &self,
        device: &wgpu::Device,
        pose: &crate::model_asset::GpuSkinPose,
    ) -> Result<std::sync::Arc<SkinPaletteBuffer>, String> {
        let stream = self.shared_animation_stream(device, pose.hierarchy.animation.as_ref())?;
        create_skin_palette_buffer(
            device,
            &self.pose_layout,
            &self.animation_layout,
            pose,
            stream,
        )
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
        if pose.remap.len() != skin.palette.palette_count
            || pose.hierarchy.local.len() != skin.palette.bone_count
            || pose.rigid_bone.is_some() != skin.rigid
        {
            return Err("GPU model skin pose changed hierarchy or remap".into());
        }
        if let Some(sample) = animation_params_for_pose(&skin.palette, pose)? {
            let animation = skin
                .palette
                .animation
                .as_ref()
                .ok_or("GPU animation resources are missing")?;
            upload.write(&animation.params, bytemuck::bytes_of(&sample))?;
        } else if !pose.hierarchy.local.is_empty() {
            let mut scratch = skin
                .palette
                .local_scratch
                .lock()
                .map_err(|_| "GPU skin local-transform scratch lock poisoned".to_string())?;
            scratch.clear();
            scratch.extend(
                pose.hierarchy
                    .local
                    .iter()
                    .map(|matrix| matrix.to_cols_array_2d()),
            );
            upload.write(&skin.palette.local, bytemuck::cast_slice(&scratch))?;
        }
        let params = pose_params(pose)?;
        upload.write(&skin.palette.pose_params, bytemuck::bytes_of(&params))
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
        if pose.remap.len() != skin.palette.palette_count
            || pose.hierarchy.local.len() != skin.palette.bone_count
            || pose.rigid_bone.is_some() != skin.rigid
        {
            return Err("GPU model skin pose changed hierarchy or remap".into());
        }
        if let Some(sample) = animation_params_for_pose(&skin.palette, pose)? {
            let animation = skin
                .palette
                .animation
                .as_ref()
                .ok_or("GPU animation resources are missing")?;
            queue.write_buffer(&animation.params, 0, bytemuck::bytes_of(&sample));
        } else if !pose.hierarchy.local.is_empty() {
            let mut scratch = skin
                .palette
                .local_scratch
                .lock()
                .map_err(|_| "GPU skin local-transform scratch lock poisoned".to_string())?;
            scratch.clear();
            scratch.extend(
                pose.hierarchy
                    .local
                    .iter()
                    .map(|matrix| matrix.to_cols_array_2d()),
            );
            queue.write_buffer(&skin.palette.local, 0, bytemuck::cast_slice(&scratch));
        }
        let params = pose_params(pose)?;
        queue.write_buffer(&skin.palette.pose_params, 0, bytemuck::bytes_of(&params));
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

    pub fn write_skin_params(
        &self,
        queue: &wgpu::Queue,
        mesh: &Mesh,
        pose: &crate::model_asset::GpuSkinPose,
        fog: f32,
    ) -> Result<(), String> {
        let params = skin_dispatch_params(mesh, pose, fog)?;
        let skin = mesh
            .skin
            .as_ref()
            .ok_or("GPU skin update used with a CPU mesh")?;
        queue.write_buffer(
            &skin.params,
            skin.params_offset,
            bytemuck::bytes_of(&params),
        );
        Ok(())
    }

    pub fn begin_animation_compute_pass<'a>(
        &'a self,
        encoder: &'a mut wgpu::CommandEncoder,
    ) -> wgpu::ComputePass<'a> {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("GPU animation keyframe interpolation for model skeletons"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.animation_pipeline);
        pass
    }

    pub fn dispatch_animation<'a>(
        &'a self,
        pass: &mut wgpu::ComputePass<'a>,
        mesh: &'a Mesh,
    ) -> Result<(), String> {
        let skin = mesh
            .skin
            .as_ref()
            .ok_or("GPU animation dispatch used with a CPU mesh")?;
        if let Some(animation) = skin.palette.animation.as_ref() {
            pass.set_bind_group(0, &animation.bind, &[]);
            pass.dispatch_workgroups(animation.track_count.div_ceil(64), 1, 1);
        }
        Ok(())
    }

    pub fn begin_pose_compute_pass<'a>(
        &'a self,
        encoder: &'a mut wgpu::CommandEncoder,
    ) -> wgpu::ComputePass<'a> {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("batched GPU skeleton hierarchy evaluation"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pose_pipeline);
        pass
    }

    pub fn dispatch_pose_hierarchy<'a>(
        &'a self,
        pass: &mut wgpu::ComputePass<'a>,
        mesh: &'a Mesh,
    ) -> Result<(), String> {
        let skin = mesh
            .skin
            .as_ref()
            .ok_or("GPU pose dispatch used with a CPU mesh")?;
        pass.set_bind_group(0, &skin.palette.pose_bind, &[]);
        pass.dispatch_workgroups((skin.palette.bone_count as u32 + 1).div_ceil(64), 1, 1);
        Ok(())
    }

    /// Start one compute pass for every GPU-skinned submesh in this Draw.
    pub fn begin_skin_compute_pass<'a>(
        &'a self,
        encoder: &'a mut wgpu::CommandEncoder,
    ) -> wgpu::ComputePass<'a> {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("batched production model skinning"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.skin_pipeline);
        pass
    }

    pub fn dispatch_skin<'a>(
        &'a self,
        pass: &mut wgpu::ComputePass<'a>,
        mesh: &'a Mesh,
    ) -> Result<(), String> {
        let skin = mesh
            .skin
            .as_ref()
            .ok_or("GPU skin dispatch used with a CPU mesh")?;
        pass.set_bind_group(0, &skin.bind, &[]);
        pass.dispatch_workgroups((mesh.vertices as u32).div_ceil(64), 1, 1);
        Ok(())
    }

    pub fn update_skin_staged_without_palette(
        &self,
        upload: &mut UploadContext<'_>,
        mesh: &Mesh,
        pose: &crate::model_asset::GpuSkinPose,
        fog: f32,
    ) -> Result<(), String> {
        self.write_skin_params_staged(upload, mesh, pose, fog)?;
        {
            let mut animation_pass = self.begin_animation_compute_pass(upload.encoder_mut());
            self.dispatch_animation(&mut animation_pass, mesh)?;
        }
        {
            let mut pose_pass = self.begin_pose_compute_pass(upload.encoder_mut());
            self.dispatch_pose_hierarchy(&mut pose_pass, mesh)?;
        }
        let mut pass = self.begin_skin_compute_pass(upload.encoder_mut());
        self.dispatch_skin(&mut pass, mesh)
    }

    pub fn update_skin_staged(
        &self,
        upload: &mut UploadContext<'_>,
        mesh: &Mesh,
        pose: &crate::model_asset::GpuSkinPose,
        fog: f32,
    ) -> Result<(), String> {
        self.update_skin_palette_staged(upload, mesh, pose)?;
        self.update_skin_staged_without_palette(upload, mesh, pose, fog)
    }

    pub fn update_skin_without_palette(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        mesh: &Mesh,
        pose: &crate::model_asset::GpuSkinPose,
        fog: f32,
    ) -> Result<(), String> {
        self.write_skin_params(queue, mesh, pose, fog)?;
        {
            let mut animation_pass = self.begin_animation_compute_pass(encoder);
            self.dispatch_animation(&mut animation_pass, mesh)?;
        }
        {
            let mut pose_pass = self.begin_pose_compute_pass(encoder);
            self.dispatch_pose_hierarchy(&mut pose_pass, mesh)?;
        }
        let mut pass = self.begin_skin_compute_pass(encoder);
        self.dispatch_skin(&mut pass, mesh)
    }

    pub fn update_skin(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        mesh: &Mesh,
        pose: &crate::model_asset::GpuSkinPose,
        fog: f32,
    ) -> Result<(), String> {
        self.update_skin_palette(queue, mesh, pose)?;
        self.update_skin_without_palette(queue, encoder, mesh, pose, fog)
    }

    pub fn set_pipeline<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        pass.set_pipeline(&self.pipeline);
    }
    pub fn draw_bound_slot<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        mesh: &'a Mesh,
        binding: &'a Binding,
        slot: usize,
    ) {
        pass.set_bind_group(0, &binding.bind, &[binding.dynamic_offset(slot)]);
        pass.set_bind_group(1, binding.cluster_lighting.bind_group(), &[]);
        pass.set_vertex_buffer(0, mesh.vertex.slice(..));
        pass.set_index_buffer(mesh.index.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..mesh.count, 0, 0..1);
    }
    pub fn draw_bound_indirect_slot<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        mesh: &'a Mesh,
        binding: &'a Binding,
        draw_args: &'a crate::mem_stats::TrackedGpuBuffer,
        args_offset: u64,
        slot: usize,
    ) {
        pass.set_bind_group(0, &binding.culled_bind, &[binding.dynamic_offset(slot)]);
        pass.set_bind_group(1, binding.cluster_lighting.bind_group(), &[]);
        pass.set_vertex_buffer(0, mesh.vertex.slice(..));
        pass.set_index_buffer(mesh.index.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed_indirect(draw_args, args_offset);
    }
    pub fn draw_bound_instanced_slot<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        mesh: &'a Mesh,
        binding: &'a Binding,
        instances: u32,
        slot: usize,
    ) {
        pass.set_bind_group(0, &binding.bind, &[binding.dynamic_offset(slot)]);
        pass.set_bind_group(1, binding.cluster_lighting.bind_group(), &[]);
        pass.set_vertex_buffer(0, mesh.vertex.slice(..));
        pass.set_index_buffer(mesh.index.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..mesh.count, 0, 0..instances);
    }
    /// Compatibility entry point for direct callers that use the first
    /// (main-view) region of the per-view uniform ring.
    pub fn draw_bound<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        mesh: &'a Mesh,
        binding: &'a Binding,
    ) {
        self.draw_bound_slot(pass, mesh, binding, 0);
    }
    /// Compatibility entry point for instanced draws using main-view constants.
    pub fn draw_bound_instanced<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        mesh: &'a Mesh,
        binding: &'a Binding,
        instances: u32,
    ) {
        self.draw_bound_instanced_slot(pass, mesh, binding, instances, 0);
    }
    /// Record an immutable opaque command stream once for this retained draw.
    ///
    /// The bundle captures only stable pipeline/bind-group/geometry references.
    /// Per-frame vertex and uniform contents remain in their existing GPU buffers,
    /// so queue writes update animation and per-view constants without rebuilding
    /// the command stream. Callers keep alpha meshes out of this bundle because
    /// their insertion order is global across model placements.
    pub fn opaque_bundle(
        &self,
        device: &wgpu::Device,
        meshes: &[(&Mesh, &Binding)],
    ) -> wgpu::RenderBundle {
        self.opaque_bundle_for_slot(device, meshes, 0, 1)
    }
    fn opaque_bundle_for_slot(
        &self,
        device: &wgpu::Device,
        meshes: &[(&Mesh, &Binding)],
        slot: usize,
        instances: u32,
    ) -> wgpu::RenderBundle {
        let color_formats = [Some(self.format)];
        let depth_stencil = self
            .depth_format
            .map(|format| wgpu::RenderBundleDepthStencil {
                format,
                depth_read_only: false,
                stencil_read_only: false,
            });
        let mut encoder =
            device.create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor {
                label: Some("retained opaque model commands for view slot"),
                color_formats: &color_formats,
                depth_stencil,
                sample_count: 1,
                multiview: None,
            });
        encoder.set_pipeline(&self.pipeline);
        for (mesh, binding) in meshes {
            encoder.set_bind_group(0, &binding.bind, &[binding.dynamic_offset(slot)]);
            encoder.set_bind_group(1, binding.cluster_lighting.bind_group(), &[]);
            encoder.set_vertex_buffer(0, mesh.vertex.slice(..));
            encoder.set_index_buffer(mesh.index.slice(..), wgpu::IndexFormat::Uint16);
            encoder.draw_indexed(0..mesh.count, 0, 0..instances);
        }
        encoder.finish(&wgpu::RenderBundleDescriptor {
            label: Some("retained opaque model commands for view slot"),
        })
    }
    pub fn opaque_bundles_parallel(
        &self,
        device: &wgpu::Device,
        meshes: &[(&Mesh, &Binding)],
    ) -> Result<Vec<wgpu::RenderBundle>, String> {
        // Avoid creating worker threads for a tiny command list; the common
        // multi-mesh character/world-model path benefits from parallel copies.
        if meshes.len() < 16 {
            return Ok((0..VIEW_UNIFORM_SLOTS)
                .map(|slot| self.opaque_bundle_for_slot(device, meshes, slot, 1))
                .collect());
        }
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..VIEW_UNIFORM_SLOTS)
                .map(|slot| {
                    scope.spawn(move || self.opaque_bundle_for_slot(device, meshes, slot, 1))
                })
                .collect();
            let mut bundles = Vec::with_capacity(VIEW_UNIFORM_SLOTS);
            for handle in handles {
                bundles.push(
                    handle
                        .join()
                        .map_err(|_| "parallel model render-bundle recording panicked")?,
                );
            }
            Ok(bundles)
        })
    }
    pub fn opaque_instanced_bundles(
        &self,
        device: &wgpu::Device,
        meshes: &[(&Mesh, &Binding)],
        instances: u32,
    ) -> Result<Vec<wgpu::RenderBundle>, String> {
        if instances < 2 {
            return Err("instanced render bundle requires at least two instances".into());
        }
        // These bundles are created only when a retained batch changes size.
        // Recording four small view variants serially avoids spawning another
        // worker set for every model batch during initial scene population.
        Ok((0..VIEW_UNIFORM_SLOTS)
            .map(|slot| self.opaque_bundle_for_slot(device, meshes, slot, instances))
            .collect())
    }

    pub fn draw<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        mesh: &'a Mesh,
        binding: &'a Binding,
    ) {
        self.set_pipeline(pass);
        self.draw_bound(pass, mesh, binding);
    }
}
pub const POSE_WGSL: &str = r#"
struct PoseParams { bone_count: u32, pad0: u32, pad1: u32, pad2: u32, model: mat4x4<f32> };
@group(0) @binding(0) var<storage, read> local: array<mat4x4<f32>>;
@group(0) @binding(1) var<storage, read> parents: array<i32>;
@group(0) @binding(2) var<storage, read> inverse_bind: array<mat4x4<f32>>;
@group(0) @binding(3) var<storage, read_write> palette: array<mat4x4<f32>>;
@group(0) @binding(4) var<uniform> params: PoseParams;
@compute @workgroup_size(64)
fn pose(@builtin(global_invocation_id) id: vec3<u32>) {
    let bone = id.x;
    if (bone > params.bone_count) { return; }
    if (bone == params.bone_count) {
        palette[bone] = params.model;
        return;
    }
    var accumulated = local[bone];
    var parent = parents[bone];
    var depth = 0u;
    loop {
        if (parent < 0 || depth >= params.bone_count) { break; }
        accumulated = local[u32(parent)] * accumulated;
        parent = parents[u32(parent)];
        depth = depth + 1u;
    }
    palette[bone] = (params.model * accumulated) * inverse_bind[bone];
}
"#;

pub const SKIN_WGSL: &str = r#"
fn finite3(value: vec3<f32>) -> bool {
    let maximum = vec3<f32>(3.402823e+38);
    return all(value == value) && all(abs(value) <= maximum);
}
fn finite4(value: vec4<f32>) -> bool {
    let maximum = vec4<f32>(3.402823e+38);
    return all(value == value) && all(abs(value) <= maximum);
}
struct SkinSource { position: vec4<f32>, normal: vec4<f32>, uv: vec4<f32>, joints: vec4<u32>, weights: vec4<f32> };
struct SkinOutput { position: vec4<f32>, normal: vec4<f32>, uv_fog: vec4<f32> };
struct SkinParams { vertex_count: u32, palette_count: u32, bone_count: u32, rigid: u32, fog: f32, rigid_bone: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<storage, read> source: array<SkinSource>;
@group(0) @binding(1) var<storage, read> palette: array<mat4x4<f32>>;
@group(0) @binding(2) var<storage, read_write> output: array<SkinOutput>;
@group(0) @binding(3) var<uniform> params: SkinParams;
@group(0) @binding(4) var<storage, read> remap: array<u32>;
@compute @workgroup_size(64)
fn skin(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if (index >= params.vertex_count) { return; }
    let input = source[index];
    var position = vec3<f32>(0.0);
    var normal = vec3<f32>(0.0);
    var valid = true;
    if (params.rigid != 0u) {
        if (params.rigid_bone > params.bone_count) {
            valid = false;
        } else {
            let matrix = palette[params.rigid_bone];
            position = (matrix * vec4<f32>(input.position.xyz, 1.0)).xyz;
            normal = (matrix * vec4<f32>(input.normal.xyz, 0.0)).xyz;
        }
    } else if (!finite3(input.weights.xyz)) {
        valid = false;
    } else {
        let weights = vec4<f32>(input.weights.xyz, 1.0 - input.weights.x - input.weights.y - input.weights.z);
        if (!finite4(weights)) {
            valid = false;
        } else {
            for (var joint = 0u; joint < 4u; joint = joint + 1u) {
                let palette_index = input.joints[joint];
                if (palette_index >= params.palette_count) {
                    valid = false;
                } else {
                    let bone_index = remap[palette_index];
                    if (bone_index > params.bone_count) {
                        valid = false;
                    } else {
                        let matrix = palette[bone_index];
                        position += (matrix * vec4<f32>(input.position.xyz, 1.0)).xyz * weights[joint];
                        normal += (matrix * vec4<f32>(input.normal.xyz, 0.0)).xyz * weights[joint];
                    }
                }
            }
        }
    }
    if (!finite3(position) || !finite3(normal)) { valid = false; }
    if (!valid) { position = vec3<f32>(0.0); normal = vec3<f32>(0.0); }
    let normal_length = length(normal);
    if (normal_length > 0.0 && normal_length == normal_length && normal_length <= 3.402823e+38) { normal = normal / normal_length; }
    else { normal = vec3<f32>(0.0); }
    output[index].position = vec4<f32>(position, 1.0);
    output[index].normal = vec4<f32>(normal, 0.0);
    output[index].uv_fog = vec4<f32>(input.uv.xy, params.fog, 0.0);
}
"#;

pub const WGSL: &str = r#"
struct Params {
 matrix:mat4x4<f32>,ambient:vec4<f32>,diffuse:vec4<f32>,point_ambient:vec4<f32>,point_diffuse:vec4<f32>,
 direction:vec4<f32>,point_position:vec4<f32>,attenuation:vec4<f32>,eye_direction:vec4<f32>,specular:vec4<f32>,lighting:vec4<f32>,
 fog_color:vec4<f32>,fog_range:vec4<f32>,clip_plane:vec4<f32>,raster:vec4<f32>,alpha:vec4<f32>,
 face_color:vec4<f32>,face_skin:vec4<f32>,lod:vec4<f32>,eye_position:vec4<f32>,water_fog:vec4<f32>
};
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var image:texture_2d_array<f32>;
@group(0) @binding(2) var image_sampler:sampler;
@group(0) @binding(3) var highlight_image:texture_2d_array<f32>;
@group(0) @binding(4) var gloss_image:texture_2d_array<f32>;
struct InstanceData { model:mat4x4<f32>, normal:mat4x4<f32> };
@group(0) @binding(5) var<storage,read> instances:array<InstanceData>;
struct Input {@location(0) position:vec3<f32>,@location(1) normal:vec3<f32>,@location(2) uv:vec2<f32>,@location(3) fog:f32,@builtin(instance_index) instance:u32};
struct Output {@builtin(position) position:vec4<f32>,@location(0) uv:vec2<f32>,@location(1) diffuse:vec4<f32>,@location(2) specular:vec3<f32>,@location(3) fog:f32,@location(4) world:vec3<f32>,@location(5) normal:vec3<f32>};
@vertex fn vs(v:Input)->Output {
 let instance=instances[v.instance];
 let world=(instance.model*vec4<f32>(v.position,1.)).xyz;
 let normal=normalize((instance.normal*vec4<f32>(v.normal,0.)).xyz);
 var o:Output;o.position=p.matrix*vec4<f32>(world,1.);o.world=world;o.normal=normal;o.uv=v.uv;o.fog=clamp(v.fog,0.,1.);o.specular=vec3<f32>(0.);
 if p.lighting.z>0.5 {
  o.diffuse=model_specular_variant_diffuse(world,normal,p.direction.xyz,p.point_position.xyz,p.attenuation.xyz,p.ambient,p.diffuse,p.point_diffuse,p.point_ambient,p.lighting.y);
  o.specular=model_directional_specular(normal,p.direction.xyz,p.eye_direction.xyz,p.lighting.x,p.specular.rgb);
 } else {
  o.diffuse=model_vertex_light_rgba(world,normal,p.direction.xyz,p.point_position.xyz,p.attenuation.xyz,p.ambient,p.diffuse,p.point_diffuse,p.point_ambient,p.lighting.y);
 }
 return o;
}
@fragment fn fs(v:Output,@builtin(front_facing) front:bool)->@location(0) vec4<f32> {
 let m_wp_dx=dpdx(v.world);let m_wp_dy=dpdy(v.world);let m_uv_dx=dpdx(v.uv);let m_uv_dy=dpdy(v.uv);
 if p.raster.x<0.5 && front==(p.raster.y>0.5) {discard;}
 if dot(vec4<f32>(v.world,1.),p.clip_plane)<0. {discard;}
 let t=textureSampleBias(image,image_sampler,v.uv,i32(p.lod.y),p.lod.x);
 let h=textureSampleBias(highlight_image,image_sampler,v.uv,i32(p.lod.z),p.lod.x);
 let g=textureSampleBias(gloss_image,image_sampler,v.uv,i32(p.lod.w),p.lod.x);
 var rgb=t.rgb;
 // Native armor/fashion write v0.a. Other ordinary model shaders use base
 // alpha as opacity too; dedicated shaders below override that calculation.
 var opacity=v.diffuse.a*mix(1.,t.a,p.alpha.x);
 if p.alpha.y>5.5 {
  // Shaders/ps/facerender/mouthrender.txt (ps.1.1):
  // lrp(t1.a, t1*c0, t0*c1) * v0, then lrp(t2.a, t2, r0).
  // The lip gloss replaces post-lighting colour; there is no +v1 term.
  rgb=mix(t.rgb*p.face_skin.rgb,h.rgb*p.face_color.rgb,h.a);
  opacity=v.diffuse.a*t.a;
 } else if p.alpha.y>4.5 {
  // Shaders/ps/facerender/facerender.txt and noserender.txt:
  // t0*c0 (or c1 for nose), then ordinary untinted v0/v1 and t0.a*v0.a.
  rgb=t.rgb*p.face_color.rgb;
  opacity=v.diffuse.a*t.a;
 } else if p.alpha.y>3.5 {
  // Shaders/ps/facerender/eyeballrender.txt (ps.1.1):
  // lrp(t1.a, t1, t0*c0) * v0, then lrp(t2.a, t2, r0)
  // after vertex lighting. EyeBall has no +v1 specular term.
  rgb=mix(t.rgb*p.face_color.rgb,h.rgb,h.a);
  opacity=v.diffuse.a*t.a;
 } else if p.alpha.y>2.5 {
  // Shaders/ps/facerender/eyerender.txt (ps.1.1):
  // lrp(t1.a, t1*c0, t0*c1) * v0, then +v1 and t0.a*v0.a.
  rgb=mix(t.rgb*p.face_skin.rgb,h.rgb*p.face_color.rgb,h.a);
  opacity=v.diffuse.a*t.a;
 } else if p.alpha.y>1.5 {
  // Shaders/ps/bodyrender.txt (ps.1.1):
  // lrp(t0.a, t0*c0, t0) * v0, then +v1 and v0.a.
  // In particular, t0.a is a colour mask, never an opacity multiplier.
  rgb=mix(t.rgb,t.rgb*p.face_color.rgb,t.a);
  opacity=v.diffuse.a;
 } else if p.alpha.y>0.5 {
  // Shaders/ps/facerender/browrender.txt (ps.1.1):
  // lrp(t1.a, t1*c0, t0*c1) * v0, then +v1 and t0.a*v0.a.
  rgb=mix(t.rgb*p.face_skin.rgb,h.rgb*p.face_color.rgb,h.a);
  opacity=v.diffuse.a*t.a;
 }
 let alpha=clamp(opacity,0.,1.);
 let reference=p.raster.w;
 var alpha_pass=true;
 switch u32(p.raster.z) {
  case 1u: {alpha_pass=false;}
  case 2u: {alpha_pass=alpha<reference;}
  case 3u: {alpha_pass=alpha==reference;}
  case 4u: {alpha_pass=alpha<=reference;}
  case 5u: {alpha_pass=alpha>reference;}
  case 6u: {alpha_pass=alpha!=reference;}
  case 7u: {alpha_pass=alpha>=reference;}
  default: {}
 }
 if !alpha_pass {discard;}
 let clustered_diffuse = clustered_point_lighting(0u,v.world,v.normal);
 let lit_base = rgb*(v.diffuse.rgb+clustered_diffuse);
 var encoded=clamp(lit_base+v.specular,vec3<f32>(0.),vec3<f32>(1.));
 if (p.alpha.y>3.5 && p.alpha.y<4.5) || p.alpha.y>5.5 {
  encoded=clamp(mix(lit_base,g.rgb,g.a),vec3<f32>(0.),vec3<f32>(1.));
 } else if p.water_fog.w>0.5 {
  let mp=apbr_unpack(p.water_fog.w);
  let m_lin=pow(max(encoded,vec3<f32>(0.)),vec3<f32>(2.2));
  let a_lin=pow(max(rgb,vec3<f32>(0.)),vec3<f32>(2.2));
  let is_face=p.alpha.y>0.5;
  let m_mode=select(2.,5.,is_face);
  let m_dims=vec2<f32>(textureDimensions(image));
  let mtx=vec2<f32>(1./max(m_dims.x,1.),0.);let mty=vec2<f32>(0.,1./max(m_dims.y,1.));
  let m_layer=i32(p.lod.y);
  let m_dist=length(p.eye_position.xyz-v.world);
  var m_uv=v.uv;
  var m_rgb=t.rgb;
  if !is_face && m_dist<64. {
   let mp_fade=apbr_relief_lod(m_dist).y*apbr_pom_horizon_clamp(v.normal,p.eye_position.xyz-v.world);
   let m_ndv=abs(dot(normalize(v.normal),normalize(p.eye_position.xyz-v.world)));
   let m_steps=apbr_pom_step_count(m_ndv,m_dist,10.,mp.y);
   let mp_vec=apbr_pom_step_uv(v.normal,m_wp_dx,m_wp_dy,m_uv_dx,m_uv_dy,p.eye_position.xyz-v.world,0.038*mp.y*mp_fade,vec2<f32>(0.032));
   if dot(mp_vec,mp_vec)>1e-10 {
    let mlh=1./f32(m_steps);let ms=mp_vec*mlh;
    var cd=0.;var pd=0.;var cuv=v.uv;var puv=v.uv;
    var ch=1.-apbr_height_profile(apbr_luma(t.rgb),0.);var ph=ch;
    for (var mi=0u; mi<10u; mi=mi+1u) {
     if mi>=m_steps || cd>=ch {break;}
     puv=cuv;ph=ch;pd=cd;
     cuv=cuv+ms;cd=cd+mlh;
     ch=1.-apbr_height_profile(apbr_luma(textureSampleLevel(image,image_sampler,cuv,m_layer,0.).rgb),0.);
    }
    let ad=ch-cd;let bd=ph-pd;
    m_uv=mix(cuv,puv,clamp(ad/(ad-bd+1e-5),0.,1.));
    m_rgb=textureSampleLevel(image,image_sampler,m_uv,m_layer,0.).rgb;
   }
  }
  let mtx3=mtx*3.;let mty3=mty*3.;
  let mlp=apbr_height_curve(apbr_luma(m_rgb));
  let ml_xp=apbr_height_curve(apbr_luma(textureSampleLevel(image,image_sampler,m_uv+mtx,m_layer,0.).rgb));
  let ml_xn=apbr_height_curve(apbr_luma(textureSampleLevel(image,image_sampler,m_uv-mtx,m_layer,0.).rgb));
  let ml_yp=apbr_height_curve(apbr_luma(textureSampleLevel(image,image_sampler,m_uv+mty,m_layer,0.).rgb));
  let ml_yn=apbr_height_curve(apbr_luma(textureSampleLevel(image,image_sampler,m_uv-mty,m_layer,0.).rgb));
  let mm_xp=apbr_height_curve(apbr_luma(textureSampleLevel(image,image_sampler,m_uv+mtx3,m_layer,0.).rgb));
  let mm_xn=apbr_height_curve(apbr_luma(textureSampleLevel(image,image_sampler,m_uv-mtx3,m_layer,0.).rgb));
  let mm_yp=apbr_height_curve(apbr_luma(textureSampleLevel(image,image_sampler,m_uv+mty3,m_layer,0.).rgb));
  let mm_yn=apbr_height_curve(apbr_luma(textureSampleLevel(image,image_sampler,m_uv-mty3,m_layer,0.).rgb));
  let m_uvg=vec2<f32>((ml_xp-ml_xn)*0.5,(ml_yp-ml_yn)*0.5)*0.65+vec2<f32>((mm_xp-mm_xn)*0.5,(mm_yp-mm_yn)*0.5)*1.05;
  let m_cav=select(clamp(mlp-(mm_xp+mm_xn+mm_yp+mm_yn)*0.25,-0.5,0.5),0.,is_face);
  let m_edge=length(m_uvg);
  let m_var=(abs(ml_xp-mlp)+abs(ml_xn-mlp)+abs(ml_yp-mlp)+abs(ml_yn-mlp))*0.25;
  let m_bump=select(0.62,0.08,is_face)*mp.y;
  let m_n=apbr_uv_bump_normal(v.normal,m_wp_dx,m_wp_dy,m_uv_dx,m_uv_dy,m_uvg,m_bump,m_dist);
  var m_dsh=select(apbr_dir_self_shadow(m_uvg,m_wp_dx,m_wp_dy,m_uv_dx,m_uv_dy,normalize(-p.direction.xyz),m_dist,mp.y),1.,is_face);
  if !is_face && m_dist<44. {
   let ms_fade=1.-smoothstep(14.,44.,m_dist);
   let ms_ray=apbr_pom_step_uv(v.normal,m_wp_dx,m_wp_dy,m_uv_dx,m_uv_dy,-p.direction.xyz,0.032*mp.y*ms_fade,vec2<f32>(0.024));
   let ms_bh=apbr_height_profile(apbr_luma(m_rgb),0.);
   var ms_occ=0.;
   for (var msi=1u; msi<=4u; msi=msi+1u) {
    let mst=f32(msi)*0.25;
    let msh=apbr_height_profile(apbr_luma(textureSampleLevel(image,image_sampler,m_uv-ms_ray*mst,m_layer,0.).rgb),0.);
    let mdh=max(msh-ms_bh-mst*0.16,0.);let m_soft=mix(2.1,0.95,clamp(mdh*1.6,0.,1.));ms_occ=max(ms_occ,clamp(mdh*m_soft,0.,1.));
   }
   m_dsh=min(m_dsh,1.-ms_occ*0.32*ms_fade);
  }
  let m_spec=select(0.38,0.18,is_face);
  let sun_c=max(p.diffuse.rgb+p.specular.rgb*0.35,vec3<f32>(0.25));
  let dl=clamp(dot(p.diffuse.rgb,vec3<f32>(0.2126,0.7152,0.0722))*1.15,0.12,1.);
  let p_irr=pow(max(clustered_diffuse,vec3<f32>(0.)),vec3<f32>(2.2));
  let pbr_lin=apbr_shade_sculpt(m_lin,a_lin,v.normal,m_n,v.world,p.eye_position.xyz,-p.direction.xyz,sun_c,dl,p.fog_color.rgb,p.ambient.rgb,p_irr,m_mode,m_var,m_edge,mp,p.water_fog.x,p.water_fog.z,0.,m_spec,0.,m_cav,m_dsh);
  encoded=clamp(pow(max(pbr_lin,vec3<f32>(0.)),vec3<f32>(1./2.2)),vec3<f32>(0.),vec3<f32>(1.));
 }
 var fog=v.fog;
 if p.fog_range.z>0.5 {
  let depth=1./max(v.position.w,0.0000001);
  let span=p.fog_range.y-p.fog_range.x;
  if abs(span)<0.001 {fog=select(1.,0.,depth>=p.fog_range.y);}
  else {fog=clamp((p.fog_range.y-depth)/span,0.,1.);}
 }
 // Clipped refraction combines plane-relative table fog with water absorption.
 if p.water_fog.z>0.5 {
  fog*=model_water_transmittance(v.world,p.eye_position.xyz,p.water_fog.x,p.water_fog.y);
 }
 return vec4<f32>(mix(p.fog_color.rgb,encoded,fog),alpha);
}
"#;

#[cfg(test)]
mod instance_data_tests {
    use super::*;

    #[test]
    fn static_instance_culling_packs_counter_with_indirect_arguments() {
        assert!(INSTANCE_CULL_WGSL.contains("struct CullOutput"));
        assert!(INSTANCE_CULL_WGSL.contains("cull_output.visible_count"));
        assert!(INSTANCE_CULL_WGSL.contains("cull_output.draw_args"));
        assert!(!INSTANCE_CULL_WGSL.contains("@binding(5)"));
    }

    #[test]
    fn changed_action_clip_requires_new_gpu_palette_resources() {
        use crate::skeleton_pose::GpuAnimationClip;
        let clip = std::sync::Arc::new(GpuAnimationClip {
            keys: std::sync::Arc::new(Vec::new()),
            tracks: std::sync::Arc::new(Vec::new()),
            content_key: 0,
            action_key: 1,
        });
        let same = std::sync::Arc::new(GpuAnimationClip {
            keys: std::sync::Arc::new(Vec::new()),
            tracks: std::sync::Arc::new(Vec::new()),
            content_key: 0,
            action_key: 7,
        });
        let changed = std::sync::Arc::new(GpuAnimationClip {
            keys: std::sync::Arc::new(Vec::new()),
            tracks: std::sync::Arc::new(Vec::new()),
            content_key: 1,
            action_key: 2,
        });
        assert!(animation_clip_matches(Some(&clip), Some(&same)));
        assert!(!animation_clip_matches(Some(&clip), Some(&changed)));
        assert!(!animation_clip_matches(Some(&clip), None));
        assert!(!animation_clip_matches(None, Some(&clip)));
        assert!(animation_clip_matches(None, None));
    }

    #[test]
    fn identical_clip_content_matches_even_when_each_actor_packed_its_own_arc() {
        use crate::skeleton_pose::{GpuAnimationClip, GpuAnimationKey, GpuAnimationTrack};
        let keys = vec![GpuAnimationKey {
            frame: 0.0,
            padding: [0.0; 3],
            value: [1.0, 2.0, 3.0, 0.0],
        }];
        let tracks = vec![GpuAnimationTrack {
            bone: 2,
            position_offset: 0,
            position_count: 1,
            rotation_offset: 0,
            rotation_count: 1,
            position_fps: 30.0,
            rotation_fps: 30.0,
            padding: 0,
        }];
        let first = std::sync::Arc::new(GpuAnimationClip {
            keys: std::sync::Arc::new(keys.clone()),
            tracks: std::sync::Arc::new(tracks.clone()),
            content_key: 55,
            action_key: 1,
        });
        let same = std::sync::Arc::new(GpuAnimationClip {
            keys: std::sync::Arc::new(keys),
            tracks: std::sync::Arc::new(tracks),
            content_key: 55,
            action_key: 8,
        });
        let collision = std::sync::Arc::new(GpuAnimationClip {
            keys: std::sync::Arc::new(vec![GpuAnimationKey {
                frame: 0.0,
                padding: [0.0; 3],
                value: [4.0, 2.0, 3.0, 0.0],
            }]),
            tracks: same.tracks.clone(),
            content_key: 55,
            action_key: 8,
        });
        assert!(!std::sync::Arc::ptr_eq(&first, &same));
        assert!(animation_clip_matches(Some(&first), Some(&same)));
        assert!(!animation_clip_matches(Some(&first), Some(&collision)));
    }

    #[test]
    fn gpu_animation_pose_shader_parses_and_validates() {
        let module = naga::front::wgsl::parse_str(ANIMATION_POSE_WGSL)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(ANIMATION_POSE_WGSL)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("production GPU animation pose shader must validate");
    }

    #[test]
    fn static_instance_compute_culling_shader_parses_and_validates() {
        let module = naga::front::wgsl::parse_str(INSTANCE_CULL_WGSL)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(INSTANCE_CULL_WGSL)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("static model instance culling WGSL must validate");
    }

    #[test]
    fn gpu_pose_params_validate_the_full_hierarchy_and_model_slot() {
        let pose = crate::model_asset::GpuSkinPose {
            hierarchy: crate::skeleton_pose::GpuPoseHierarchy {
                local: std::sync::Arc::new(vec![glam::Mat4::IDENTITY]),
                parents: std::sync::Arc::new(vec![-1]),
                inverse_bind: std::sync::Arc::new(vec![glam::Mat4::IDENTITY]),
                model: glam::Mat4::from_translation(glam::Vec3::new(2.0, 3.0, 4.0)),
                animation: None,
                animation_seconds: 0.0,
            },
            remap: std::sync::Arc::new(vec![0, 1]),
            rigid_bone: None,
        };
        let params = pose_params(&pose).unwrap();
        assert_eq!(params.bone_count, 1);
        assert_eq!(params.model, pose.hierarchy.model.to_cols_array_2d());
        let mut invalid = pose.clone();
        invalid.hierarchy = crate::skeleton_pose::GpuPoseHierarchy {
            parents: std::sync::Arc::new(vec![1]),
            ..pose.hierarchy.clone()
        };
        assert!(pose_params(&invalid).is_err());

        let empty = crate::model_asset::GpuSkinPose {
            hierarchy: crate::skeleton_pose::GpuPoseHierarchy {
                local: std::sync::Arc::new(Vec::new()),
                parents: std::sync::Arc::new(Vec::new()),
                inverse_bind: std::sync::Arc::new(Vec::new()),
                model: glam::Mat4::IDENTITY,
                animation: None,
                animation_seconds: 0.0,
            },
            remap: std::sync::Arc::new(vec![0]),
            rigid_bone: Some(0),
        };
        assert_eq!(pose_params(&empty).unwrap().bone_count, 0);
    }

    #[test]
    fn instance_data_preserves_world_transform_and_inverse_transpose_normals() {
        let model = glam::Mat4::from_scale_rotation_translation(
            glam::Vec3::new(2.0, 3.0, 4.0),
            glam::Quat::from_rotation_y(0.7),
            glam::Vec3::new(17.0, -2.0, 9.0),
        );
        let instance = InstanceData::from_model(model).unwrap();
        let restored_model = glam::Mat4::from_cols_array_2d(&instance.model);
        let restored_normal = glam::Mat4::from_cols_array_2d(&instance.normal);
        let point = glam::Vec3::new(1.0, 2.0, -3.0);
        let normal = glam::Vec3::new(0.0, 1.0, 0.0);
        assert!(
            (restored_model.transform_point3(point) - model.transform_point3(point)).length()
                < 1.0e-5
        );
        let expected_normal = model.inverse().transpose().transform_vector3(normal);
        assert!((restored_normal.transform_vector3(normal) - expected_normal).length() < 1.0e-5);
    }

    #[test]
    fn relative_instance_transform_reproduces_another_world_placement() {
        let base = glam::Mat4::from_scale_rotation_translation(
            glam::Vec3::new(1.5, 2.0, 0.75),
            glam::Quat::from_rotation_y(0.35),
            glam::Vec3::new(12.0, 0.0, -4.0),
        );
        let target = glam::Mat4::from_scale_rotation_translation(
            glam::Vec3::new(1.5, 2.0, 0.75),
            glam::Quat::from_rotation_y(-0.8),
            glam::Vec3::new(-31.0, 3.0, 18.0),
        );
        let relative = InstanceData::from_model(target * base.inverse()).unwrap();
        let relative = glam::Mat4::from_cols_array_2d(&relative.model);
        let local = glam::Vec3::new(2.0, -1.0, 5.0);
        let base_world = base.transform_point3(local);
        let instanced_world = relative.transform_point3(base_world);
        assert!((instanced_world - target.transform_point3(local)).length() < 1.0e-4);
    }

    #[test]
    fn instance_data_rejects_singular_transforms() {
        let singular = glam::Mat4::from_scale(glam::Vec3::new(1.0, 0.0, 1.0));
        assert!(InstanceData::from_model(singular).is_err());
    }
}

#[cfg(test)]
mod uniform_ring_tests {
    use super::*;

    #[test]
    fn uniform_regions_respect_device_alignment() {
        assert_eq!(aligned_uniform_stride(384, 256), 512);
        assert_eq!(aligned_uniform_stride(256, 256), 256);
        assert_eq!(aligned_uniform_stride(272, 16), 272);
        assert_eq!(aligned_uniform_stride(272, 0), 272);
        let stride = aligned_uniform_stride(std::mem::size_of::<Params>() as u64, 256);
        for slot in 0..VIEW_UNIFORM_SLOTS as u64 {
            assert_eq!((stride * slot) % 256, 0);
        }
    }

    #[test]
    fn production_model_receiver_shader_validates_array_texture_sampling() {
        // Match Receiver::new: clustered lighting is a third required
        // source fragment, not an optional runtime-only shader declaration.
        let source = format!(
            "{}\n{}\n{}\n{}",
            crate::auto_pbr::WGSL,
            crate::model_light::WGSL,
            crate::model_frame_gpu::CLUSTER_LIGHTING_WGSL,
            WGSL
        );
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("production model receiver WGSL must validate with D2Array textures");
    }

    #[test]
    fn production_skin_compute_shader_validates() {
        let validator = || {
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
        };
        let skin_module =
            naga::front::wgsl::parse_str(SKIN_WGSL).expect("production model skinning WGSL parses");
        validator()
            .validate(&skin_module)
            .expect("production model skinning WGSL validates");
        let pose_module =
            naga::front::wgsl::parse_str(POSE_WGSL).expect("production model pose WGSL parses");
        validator()
            .validate(&pose_module)
            .expect("production model pose WGSL validates");
        assert_eq!(std::mem::size_of::<GpuVertex>(), 48);
        assert_eq!(std::mem::size_of::<SkinSourceVertex>(), 80);
        assert_eq!(std::mem::size_of::<SkinParams>(), 32);
        assert_eq!(std::mem::size_of::<PoseParams>(), 80);
    }
}
