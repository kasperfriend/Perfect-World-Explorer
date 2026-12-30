//! Retained ordinary model GPU draw/update ownership. One Draw is a single
//! render-pass instance: reflection/refraction need distinct uniforms so queue
//! writes cannot overwrite constants for a previously encoded pass.
//!
//! Queue routing follows `model_queue`: opaque meshes keep blending disabled,
//! alpha meshes use the model's authored D3D8 blend factors and are submitted
//! through the retail alpha insertion order by `world_models_gpu`. Hidden meshes
//! are not submitted at all.
use bytemuck::Zeroable;
use std::sync::atomic::{AtomicU32, Ordering};
use wgpu::util::DeviceExt;

use crate::{
    model_asset::{ModelAsset, PosedMesh},
    model_draw, model_material, model_queue,
    model_receiver_gpu::{self as raster, Params},
    model_texture_gpu,
};

#[derive(Clone, Copy, PartialEq)]
pub struct Frame {
    pub blend_enabled: bool,
    pub matrix: [[f32; 4]; 4],
    pub lighting: model_material::Lighting,
    pub direction: [f32; 3],
    pub point_position: [f32; 3],
    pub attenuation: [f32; 3],
    pub eye_direction: [f32; 3],
    pub eye_position: [f32; 3],
    pub directional_specular: [f32; 4],
    pub specular_variant: bool,
    /// True when this world frame should use GGX for eligible model materials.
    pub pbr_enabled: bool,
    pub pbr_specular_strength: f32,
    pub pbr_roughness_scale: f32,
    pub pbr_metalness_strength: f32,
    pub vertex_fog: f32,
    pub fog_color: [f32; 4],
    pub fog_range: [f32; 4],
    /// Water plane Y, absorption density, enabled for clipped refraction, reserved.
    pub water_fog: [f32; 4],
    pub clip_plane: [f32; 4],
    pub reverse_front: bool,
    /// Zero disables alpha testing; 1..8 are the source D3DCMPFUNC values.
    pub alpha_compare: u32,
    pub alpha_reference: f32,
    /// LOD bias for the mipmapped object atlas (see
    /// `crate::render_scale::mip_bias`); `0` samples the sharpest mip.
    pub lod_bias: f32,
    /// Fixed per-pass constant ring slot. Add-on draws that update through
    /// `queue.write_buffer` (main, reflection, refraction all before one submit)
    /// must give each pass its own slot: a hash collision would let a later
    /// pass's write overwrite the constants an earlier encoded pass reads.
    pub view_slot: Option<u8>,
}
fn uniform_slot_for_matrix(matrix: [[f32; 4]; 4]) -> usize {
    let mut hash = 0x811c9dc5u32;
    for column in matrix {
        for value in column {
            hash ^= value.to_bits();
            hash = hash.wrapping_mul(0x01000193);
        }
    }
    hash as usize % crate::model_receiver_gpu::VIEW_UNIFORM_SLOTS
}

impl Frame {
    /// A view-projection key selects one aligned ring region and its matching
    /// immutable bundle. Identical views reuse their region; distinct views
    /// record their own dynamic offsets. View updates and submissions remain
    /// ordered in one command encoder, so a modulo collision is safe too.
    fn uniform_slot(self) -> usize {
        match self.view_slot {
            Some(slot) => usize::from(slot) % crate::model_receiver_gpu::VIEW_UNIFORM_SLOTS,
            None => uniform_slot_for_matrix(self.matrix),
        }
    }
    fn params(
        self,
        material: &crate::skin::Material,
        original_color: u32,
        diffuse_alpha_only: bool,
        face_shader: Option<&crate::model_asset::FaceShader>,
    ) -> Result<Params, String> {
        if self.alpha_compare > 8 || !self.vertex_fog.is_finite() {
            return Err("invalid model frame alpha comparison/vertex fog".into());
        }
        let scaled;
        let material = if original_color != u32::MAX {
            let scale = [
                ((original_color >> 16) & 255) as f32 / 255.,
                ((original_color >> 8) & 255) as f32 / 255.,
                (original_color & 255) as f32 / 255.,
                1.,
            ];
            scaled = crate::skin::Material {
                ambient: model_material::scale_rgba(material.ambient, scale),
                diffuse: model_material::scale_rgba(material.diffuse, scale),
                specular: model_material::scale_rgba(material.specular, scale),
                emissive: model_material::scale_rgba(material.emissive, scale),
                ..material.clone()
            };
            &scaled
        } else {
            material
        };
        let c = material.light_constants(self.lighting);
        let vector = |v: [f32; 3]| [v[0], v[1], v[2], 0.];
        let argb = |color: u32| {
            [
                ((color >> 16) & 255) as f32 / 255.,
                ((color >> 8) & 255) as f32 / 255.,
                (color & 255) as f32 / 255.,
                ((color >> 24) & 255) as f32 / 255.,
            ]
        };
        let mut face_mode = 0.;
        let mut face_color = [1.; 4];
        let mut face_skin = [1.; 4];
        match face_shader {
            Some(crate::model_asset::FaceShader::Face { color }) => {
                face_mode = 5.;
                face_color = argb(*color);
            }
            Some(crate::model_asset::FaceShader::Brow {
                color, skin_color, ..
            }) => {
                face_mode = 1.;
                face_color = argb(*color);
                face_skin = argb(*skin_color);
            }
            Some(crate::model_asset::FaceShader::Body { color }) => {
                face_mode = 2.;
                face_color = argb(*color);
            }
            Some(crate::model_asset::FaceShader::Eye {
                color, skin_color, ..
            }) => {
                face_mode = 3.;
                face_color = argb(*color);
                face_skin = argb(*skin_color);
            }
            Some(crate::model_asset::FaceShader::Moustache {
                color, skin_color, ..
            }) => {
                face_mode = 1.;
                face_color = argb(*color);
                face_skin = argb(*skin_color);
            }
            Some(crate::model_asset::FaceShader::Mouth {
                color, skin_color, ..
            }) => {
                face_mode = 6.;
                face_color = argb(*color);
                face_skin = argb(*skin_color);
            }
            Some(crate::model_asset::FaceShader::EyeBall { color, .. }) => {
                face_mode = 4.;
                face_color = argb(*color);
            }
            None => {}
        }
        let p = Params {
            matrix: self.matrix,
            ambient: c.ambient,
            diffuse: c.directional_diffuse,
            point_ambient: c.point_ambient,
            point_diffuse: c.point_diffuse,
            direction: vector(self.direction),
            point_position: vector(self.point_position),
            attenuation: vector(self.attenuation),
            eye_direction: vector(self.eye_direction),
            specular: model_material::bind_specular(material.specular, self.directional_specular),
            lighting: [
                material.power,
                u32::from(self.lighting.point_enabled) as f32,
                u32::from(self.specular_variant) as f32,
                u32::from(self.pbr_enabled) as f32,
            ],
            pbr: [self.pbr_specular_strength,self.pbr_roughness_scale,self.pbr_metalness_strength,0.0],
            fog_color: self.fog_color,
            fog_range: self.fog_range,
            eye_position: vector(self.eye_position),
            water_fog: self.water_fog,
            clip_plane: self.clip_plane,
            raster: [
                u32::from(material.two_sided) as f32,
                u32::from(self.reverse_front) as f32,
                self.alpha_compare as f32,
                self.alpha_reference,
            ],
            alpha: [if diffuse_alpha_only { 0. } else { 1. }, face_mode, 0., 0.],
            face_color,
            face_skin,
            lod: [self.lod_bias, 0., 0., 0.],
        };
        if bytemuck::cast_slice::<Params, f32>(std::slice::from_ref(&p))
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite model frame constants".into());
        }
        Ok(p)
    }
}

/// Authored D3D8 blend factor to the pipeline equivalent. The unrecovered
/// saturate modes never reach here: `model_queue::blend_factor` rejects them.
fn blend_factor(factor: model_queue::Factor) -> wgpu::BlendFactor {
    match factor {
        model_queue::Factor::Zero => wgpu::BlendFactor::Zero,
        model_queue::Factor::One => wgpu::BlendFactor::One,
        model_queue::Factor::SrcColor => wgpu::BlendFactor::Src,
        model_queue::Factor::InvSrcColor => wgpu::BlendFactor::OneMinusSrc,
        model_queue::Factor::SrcAlpha => wgpu::BlendFactor::SrcAlpha,
        model_queue::Factor::InvSrcAlpha => wgpu::BlendFactor::OneMinusSrcAlpha,
        model_queue::Factor::DestAlpha => wgpu::BlendFactor::DstAlpha,
        model_queue::Factor::InvDestAlpha => wgpu::BlendFactor::OneMinusDstAlpha,
        model_queue::Factor::DestColor => wgpu::BlendFactor::Dst,
        model_queue::Factor::InvDestColor => wgpu::BlendFactor::OneMinusDst,
    }
}

struct Mesh {
    key: (usize, usize),
    paths: [String; 2],
    indices: Vec<u16>,
    vertices: usize,
    alpha_texture: bool,
    diffuse_alpha_only: bool,
    face_shader: Option<crate::model_asset::FaceShader>,
    /// Initial (bind-pose) mesh AABB in model space, used by the retail alpha
    /// sort: 0x7a5460 measures the eight transformed initial-box corners.
    bounds: ([f32; 3], [f32; 3]),
    mesh: raster::Mesh,
    binding: raster::Binding,
}
pub struct Draw {
    blend_enabled: bool,
    receiver: std::sync::Arc<raster::Receiver>,
    alpha_receiver: Option<std::sync::Arc<raster::Receiver>>,
    cluster_lighting: std::sync::Arc<raster::ClusterLightingBuffers>,
    alpha_cluster_lighting: Option<std::sync::Arc<raster::ClusterLightingBuffers>>,
    /// Exact cached inputs avoid rebuilding one-model light clusters on static frames.
    cluster_lighting_bounds: std::cell::Cell<Option<[[u32; 3]; 2]>>,
    cluster_lighting_candidates: std::cell::RefCell<Vec<crate::model_frame_gpu::ClusterLight>>,
    cluster_lighting_selected_scratch:
        std::cell::RefCell<Vec<crate::model_frame_gpu::ClusterLight>>,
    /// Indexed by prepared-mesh position; `None` is a hidden queue mesh.
    meshes: Vec<Option<Mesh>>,
    /// Pose index each retained mesh was built from, in the same order as
    /// `meshes`. `prepare` drops hidden and empty meshes, so this is what lets
    /// [`Self::update_posed`] convert vertices without re-running it.
    pose_of: Vec<usize>,
    alpha_meshes: Vec<usize>,
    /// Immutable opaque commands recorded once; mutable GPU buffer contents are
    /// still updated in place for animation and per-view constants.
    opaque_bundles: Vec<wgpu::RenderBundle>,
    /// Per-view bundles for the current opaque instance count; rebuilt only
    /// when batch membership changes, never when instance transforms move.
    opaque_instanced_bundles: Option<Vec<wgpu::RenderBundle>>,
    opaque_instanced_count: u32,
    active_uniform_slot: AtomicU32,
    /// Shared contiguous material/light records, laid out by view then submesh.
    uniform: std::sync::Arc<crate::mem_stats::TrackedGpuBuffer>,
    uniform_mesh_stride: u64,
    uniform_slot_stride: u64,
    uniform_base_offset: u64,
    uniform_upload_size: u64,
    /// Releases the arena range when this retained draw is dropped.
    _frame_model_allocation: FrameModelRecordLease,
    /// Reused CPU bytes for one whole per-view upload.
    uniform_upload_scratch: std::cell::RefCell<Vec<u8>>,
    /// Dynamic instance count; the shared storage buffer is retained by every
    /// mesh binding in this draw and starts with one identity transform.
    instance_count: std::cell::Cell<u32>,
    /// Input/output and culling streams shared by every mesh in an opaque batch.
    instance_buffer: std::sync::Arc<crate::mem_stats::TrackedGpuBuffer>,
    culled_instance_buffer: std::sync::Arc<crate::mem_stats::TrackedGpuBuffer>,
    instance_cull_bounds: crate::mem_stats::TrackedGpuBuffer,
    instance_cull_args: crate::mem_stats::TrackedGpuBuffer,
    instance_cull_mesh_count: u32,
    instance_culling_enabled: std::cell::Cell<bool>,
    /// Last submitted transforms; static instance groups upload only on change.
    instance_cache: std::cell::RefCell<Vec<raster::InstanceData>>,
    instance_cull_bounds_cache: std::cell::RefCell<Vec<[u32; 4]>>,
    /// Reused uniform payloads avoid per-frame allocations on camera turns.
    constant_scratch: std::cell::RefCell<Vec<raster::Params>>,
    /// Exact Frame key per view ring slot; immutable Draw materials need no rebuild on a hit.
    last_frames: std::cell::RefCell<[Option<Frame>; raster::VIEW_UNIFORM_SLOTS]>,
    // Queue writes copy the bytes, so one vertex Vec can serve every submesh/frame.
    scratch_vertices: std::cell::RefCell<Vec<raster::Vertex>>,
    /// Palette identities already uploaded during the current pose update.
    palette_upload_scratch: Vec<(usize, usize)>,
    /// GPU-skinned mesh indices awaiting the frame-wide skinning pass.
    gpu_skin_mesh_scratch: Vec<usize>,
    /// Per-mesh compute constants share one aligned allocation and one upload.
    skin_params_buffer: std::sync::Arc<crate::mem_stats::TrackedGpuBuffer>,
    skin_params_stride: u64,
    skin_params_upload_scratch: std::cell::RefCell<Vec<u8>>,
    /// Original texture handles backing single-layer views and shared array layers.
    /// Keeping them here pins their tracked GPU allocations for this draw's lifetime.
    _source_textures: Vec<std::sync::Arc<model_texture_gpu::TrackedTexture>>,
    /// Shared compatible texture arrays backing the material D2Array views.
    texture_arrays: Vec<std::sync::Arc<crate::model_frame_gpu::ModelTextureArray>>,
    texture_count: usize,
}
/// Pipeline objects are immutable; thousands of placements must not each
/// compile and retain the same opaque/alpha pipelines.
#[derive(Default)]
pub struct ReceiverCache {
    pipelines: ahash::AHashMap<String, std::sync::Arc<raster::Receiver>>,
    frame_model_data: Vec<std::sync::Arc<crate::model_frame_gpu::FrameGlobalModelData>>,
    /// Texture arrays shared by retained draws; source Arcs prevent pointer-key reuse.
    shared_texture_layers: ahash::AHashMap<usize, SharedTextureLayer>,
}
struct SharedTextureLayer {
    source: std::sync::Arc<model_texture_gpu::TrackedTexture>,
    array: std::sync::Arc<crate::model_frame_gpu::ModelTextureArray>,
    view: std::sync::Arc<wgpu::TextureView>,
    layer: u32,
}
struct FrameModelRecordLease {
    arena: std::sync::Arc<crate::model_frame_gpu::FrameGlobalModelData>,
    first: u32,
    count: u32,
}
impl Drop for FrameModelRecordLease {
    fn drop(&mut self) {
        self.arena.release_records(self.first, self.count);
    }
}
impl ReceiverCache {
    fn allocate_frame_model_records(
        &mut self,
        device: &wgpu::Device,
        count: u32,
    ) -> Result<
        (
            std::sync::Arc<crate::model_frame_gpu::FrameGlobalModelData>,
            u32,
            FrameModelRecordLease,
        ),
        String,
    > {
        for arena in &self.frame_model_data {
            if let Ok(first) = arena.allocate_records(count) {
                let arena = std::sync::Arc::clone(arena);
                let lease = FrameModelRecordLease {
                    arena: std::sync::Arc::clone(&arena),
                    first,
                    count: count.max(1),
                };
                return Ok((arena, first, lease));
            }
        }
        let arena = std::sync::Arc::new(crate::model_frame_gpu::FrameGlobalModelData::new(
            device,
            count.max(8192),
            raster::VIEW_UNIFORM_SLOTS as u32,
        )?);
        let first = arena.allocate_records(count)?;
        self.frame_model_data.push(std::sync::Arc::clone(&arena));
        let lease = FrameModelRecordLease {
            arena: std::sync::Arc::clone(&arena),
            first,
            count: count.max(1),
        };
        Ok((arena, first, lease))
    }
    /// Drop pipelines which no live receiving draw owns. Kept draws pin their
    /// shared receivers; re-entering a cold region can recreate its variants.
    pub fn trim_unreferenced(&mut self) {
        self.pipelines
            .retain(|_, receiver| std::sync::Arc::strong_count(receiver) > 1);

        // Every cache entry owns one array Arc; a live Draw owns one additional
        // Arc per distinct array. Drop all layer/source references once no Draw
        // retains that array, keeping region streaming from growing this cache
        // without bound.
        let mut array_entries = ahash::AHashMap::<usize, (usize, usize)>::new();
        for shared in self.shared_texture_layers.values() {
            let identity = std::sync::Arc::as_ptr(&shared.array) as usize;
            let entry = array_entries
                .entry(identity)
                .or_insert_with(|| (std::sync::Arc::strong_count(&shared.array), 0));
            entry.1 += 1;
        }
        self.shared_texture_layers.retain(|_, shared| {
            let identity = std::sync::Arc::as_ptr(&shared.array) as usize;
            let Some((strong_count, entries)) = array_entries.get(&identity) else {
                return false;
            };
            strong_count > entries
        });
    }

    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.pipelines.len()
    }
    fn get(
        &mut self,
        key: String,
        create: impl FnOnce() -> Result<raster::Receiver, String>,
    ) -> Result<std::sync::Arc<raster::Receiver>, String> {
        if let Some(receiver) = self.pipelines.get(&key) {
            return Ok(receiver.clone());
        }
        let receiver = std::sync::Arc::new(create()?);
        self.pipelines.insert(key, receiver.clone());
        Ok(receiver)
    }
}
impl Draw {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        depth: Option<(wgpu::TextureFormat, wgpu::CompareFunction)>,
        depth_write: bool,
        sampler: &wgpu::Sampler,
        asset: &ModelAsset,
        poses: &[PosedMesh],
        frame: Frame,
        mut read: impl FnMut(&str) -> Result<Vec<u8>, String>,
    ) -> Result<Self, String> {
        Self::with_textures(
            device,
            queue,
            format,
            depth,
            depth_write,
            sampler,
            asset,
            poses,
            frame,
            &mut ReceiverCache::default(),
            |path| {
                let bytes = read(path)?;
                let (texture, alpha) = model_texture_gpu::upload_with_alpha(
                    device,
                    queue,
                    &bytes,
                    model_texture_gpu::UploadMode::Auto,
                )?;
                Ok((std::sync::Arc::new(texture), alpha))
            },
        )
    }

    /// Share immutable texture allocations across placements and all water passes.
    #[allow(clippy::too_many_arguments)]
    pub fn with_textures(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        depth: Option<(wgpu::TextureFormat, wgpu::CompareFunction)>,
        depth_write: bool,
        sampler: &wgpu::Sampler,
        asset: &ModelAsset,
        poses: &[PosedMesh],
        frame: Frame,
        receivers: &mut ReceiverCache,
        mut load: impl FnMut(
            &str,
        ) -> Result<
            (std::sync::Arc<model_texture_gpu::TrackedTexture>, bool),
            String,
        >,
    ) -> Result<Self, String> {
        let prepared = model_draw::prepare(asset, poses)?;
        // `prepare` is free to drop meshes, so record which pose each surviving
        // mesh came from while the correspondence is still known.
        let pose_of: Vec<usize> = {
            let mut lookup = ahash::AHashMap::with_capacity(poses.len());
            for (index, pose) in poses.iter().enumerate() {
                lookup.insert((pose.skin, pose.mesh), index);
            }
            prepared
                .iter()
                .map(|m| {
                    lookup
                        .get(&(m.skin, m.mesh))
                        .copied()
                        .ok_or_else(|| "prepared mesh has no retained pose".to_string())
                })
                .collect::<Result<_, _>>()?
        };
        let settings = asset.descriptor.render_settings();
        // Validate every frame/material before allocating or uploading anything.
        let mut params: Vec<_> = prepared
            .iter()
            .map(|m| frame.params(m.material, m.color, m.diffuse_alpha_only, m.face_shader))
            .collect::<Result<_, _>>()?;
        let mut textures: Vec<std::sync::Arc<model_texture_gpu::TrackedTexture>> =
            Vec::with_capacity(prepared.len());
        let mut cache: ahash::AHashMap<[String; 2], (usize, bool)> = ahash::AHashMap::new();
        let mut loaded: Vec<(usize, bool)> = Vec::with_capacity(prepared.len());
        for m in &prepared {
            let (texture, alpha_texture) = if let Some(&index) = cache.get(&m.texture_paths) {
                index
            } else {
                let mut failures = Vec::new();
                let mut result = None;
                if m.texture_paths[0] != crate::model_draw::UNTEXTURED_TEXTURE_PATH {
                    for path in &m.texture_paths {
                        match load(path) {
                            Ok(texture) => {
                                result = Some(texture);
                                break;
                            }
                            Err(error) => failures.push(format!("{path}: {error}")),
                        }
                    }
                }
                let (texture, alpha) = match result {
                    Some(texture) => texture,
                    None => {
                        if !failures.is_empty() {
                            eprintln!(
                                "[ModelDraw] skin {} mesh {} has no readable diffuse texture ({}); drawing geometry with a white fallback",
                                m.skin, m.mesh, failures.join("; ")
                            );
                        }
                        (
                            std::sync::Arc::new(model_texture_gpu::upload_solid_rgba8(
                                device,
                                queue,
                                [255, 255, 255, 255],
                                "model diffuse fallback",
                            )),
                            false,
                        )
                    }
                };
                let index = textures.len();
                textures.push(texture);
                cache.insert(m.texture_paths.clone(), (index, alpha));
                (index, alpha)
            };
            loaded.push((texture, alpha_texture));
        }
        let mut highlight_cache = ahash::AHashMap::<String, usize>::new();
        let mut highlights = Vec::with_capacity(prepared.len());
        for m in &prepared {
            let index = match m.face_shader.and_then(|shader| shader.highlight()) {
                Some(highlight) => {
                    if highlight.is_empty() {
                        return Err("native face shader has an empty highlight texture".into());
                    }
                    if let Some(&index) = highlight_cache.get(highlight) {
                        Some(index)
                    } else {
                        let (texture, _) = match load(highlight) {
                            Ok(texture) => texture,
                            Err(error) => {
                                eprintln!("[ModelDraw] optional face highlight {highlight} unavailable: {error}; using transparent fallback");
                                (
                                    std::sync::Arc::new(model_texture_gpu::upload_solid_rgba8(
                                        device,
                                        queue,
                                        [255, 255, 255, 0],
                                        "model face highlight fallback",
                                    )),
                                    true,
                                )
                            }
                        };
                        let index = textures.len();
                        textures.push(texture);
                        highlight_cache.insert(highlight.to_owned(), index);
                        Some(index)
                    }
                }
                None => None,
            };
            highlights.push(index);
        }
        let mut gloss_cache = ahash::AHashMap::<String, usize>::new();
        let mut glosses = Vec::with_capacity(prepared.len());
        for m in &prepared {
            let index = match m.face_shader.and_then(|shader| shader.gloss()) {
                Some(gloss) => {
                    if let Some(&index) = gloss_cache.get(gloss) {
                        Some(index)
                    } else {
                        let (texture, _) = match load(gloss) {
                            Ok(texture) => texture,
                            Err(error) => {
                                eprintln!("[ModelDraw] optional face gloss {gloss} unavailable: {error}; using transparent fallback");
                                (
                                    std::sync::Arc::new(model_texture_gpu::upload_solid_rgba8(
                                        device,
                                        queue,
                                        [255, 255, 255, 0],
                                        "model face gloss fallback",
                                    )),
                                    true,
                                )
                            }
                        };
                        let index = textures.len();
                        textures.push(texture);
                        gloss_cache.insert(gloss.to_owned(), index);
                        Some(index)
                    }
                }
                None => None,
            };
            glosses.push(index);
        }
        // Reuse array layers retained by ReceiverCache before grouping new
        // textures. Pointer identity is stable because each cache entry keeps
        // the source Arc alive for as long as its array layer is addressable.
        let texture_count = textures.len();
        let mut texture_views: Vec<Option<std::sync::Arc<wgpu::TextureView>>> =
            (0..texture_count).map(|_| None).collect();
        let mut texture_layers = vec![0u32; texture_count];
        let mut texture_arrays: Vec<std::sync::Arc<crate::model_frame_gpu::ModelTextureArray>> =
            Vec::new();
        let mut groups: Vec<((u32, u32, u32, wgpu::TextureFormat), Vec<usize>)> = Vec::new();
        for (index, texture) in textures.iter().enumerate() {
            let identity = std::sync::Arc::as_ptr(texture) as usize;
            if let Some(shared) = receivers.shared_texture_layers.get(&identity) {
                if !std::sync::Arc::ptr_eq(&shared.source, texture) {
                    return Err("shared model texture identity was unexpectedly reused".into());
                }
                texture_views[index] = Some(std::sync::Arc::clone(&shared.view));
                texture_layers[index] = shared.layer;
                if !texture_arrays
                    .iter()
                    .any(|array| std::sync::Arc::ptr_eq(array, &shared.array))
                {
                    texture_arrays.push(std::sync::Arc::clone(&shared.array));
                }
                continue;
            }
            let Some(key) = texture.array_compatibility() else {
                continue;
            };
            if let Some((_, members)) = groups.iter_mut().find(|(candidate, _)| *candidate == key) {
                if !members
                    .iter()
                    .any(|&member| std::sync::Arc::ptr_eq(&textures[member], texture))
                {
                    members.push(index);
                }
            } else {
                groups.push((key, vec![index]));
            }
        }
        let mut array_encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("share compatible model textures across retained draws"),
        });
        let mut copied_any = false;
        let max_layers = device.limits().max_texture_array_layers.max(1) as usize;
        for ((width, height, mip_count, format), members) in groups {
            for chunk in members.chunks(max_layers) {
                if chunk.len() < 2 {
                    continue;
                }
                let mut array = crate::model_frame_gpu::ModelTextureArray::new(
                    device,
                    width,
                    height,
                    mip_count,
                    chunk.len() as u32,
                    format,
                )?;
                let mut inserted = Vec::with_capacity(chunk.len());
                for &index in chunk {
                    let layer = array.push_texture(&mut array_encoder, &textures[index])?;
                    inserted.push((index, layer));
                }
                let array = std::sync::Arc::new(array);
                let view = array.view_arc();
                for (index, layer) in inserted {
                    let identity = std::sync::Arc::as_ptr(&textures[index]) as usize;
                    receivers.shared_texture_layers.insert(
                        identity,
                        SharedTextureLayer {
                            source: std::sync::Arc::clone(&textures[index]),
                            array: std::sync::Arc::clone(&array),
                            view: std::sync::Arc::clone(&view),
                            layer,
                        },
                    );
                    texture_views[index] = Some(std::sync::Arc::clone(&view));
                    texture_layers[index] = layer;
                }
                texture_arrays.push(array);
                copied_any = true;
            }
        }
        if copied_any {
            queue.submit(Some(array_encoder.finish()));
        }
        // Resolve every alias through the cache after grouping: base,
        // highlight and gloss paths can intentionally refer to the same Arc.
        // Anything still ungrouped uses its original one-layer array view.
        for (index, texture) in textures.iter().enumerate() {
            if texture_views[index].is_some() {
                continue;
            }
            let identity = std::sync::Arc::as_ptr(texture) as usize;
            if let Some(shared) = receivers.shared_texture_layers.get(&identity) {
                texture_views[index] = Some(std::sync::Arc::clone(&shared.view));
                texture_layers[index] = shared.layer;
            } else {
                texture_views[index] = Some(std::sync::Arc::new(texture.single_layer_array_view()));
            }
        }
        for index in 0..prepared.len() {
            let base = loaded[index].0;
            let highlight = highlights[index].unwrap_or(base);
            let gloss = glosses[index].unwrap_or(base);
            params[index].lod[1] = texture_layers[base] as f32;
            params[index].lod[2] = texture_layers[highlight] as f32;
            params[index].lod[3] = texture_layers[gloss] as f32;
        }
        // Queue classification uses the recovered 1.4.2 rule. `0x7a5830`
        // reads `invisible`, `transparency` and the authored blend pair from
        // the model instance and the shader/alpha texture flags from the mesh's
        // texture record; the model instance carries a single alpha, so there
        // is no separate per-mesh transparency input to look for. The SKI
        // reader recovers only the alpha flag, so the shader flag stays false
        // instead of being inferred from the alpha channel.
        let model = model_queue::ModelState::new(
            false,
            frame.lighting.transparency,
            settings.source_blend,
            settings.destination_blend,
        )?;
        let mut states = Vec::with_capacity(prepared.len());
        for (_, alpha_texture) in &loaded {
            states.push(model.mesh_state(false, *alpha_texture)?);
        }
        let receiver = receivers.get(
            format!("{format:?}/{depth:?}/{depth_write}/{}", frame.blend_enabled),
            || {
                if frame.blend_enabled {
                    raster::Receiver::new(device, format, depth, depth_write)
                } else {
                    raster::Receiver::new_opaque(device, format, depth, depth_write)
                }
            },
        )?;
        let alpha_receiver = match states
            .iter()
            .find(|state| state.queue == model_queue::Queue::Alpha)
        {
            Some(state) => Some(receivers.get(
                format!(
                    "{format:?}/{depth:?}/alpha/{:?}/{:?}",
                    state.source, state.destination
                ),
                || {
                    raster::Receiver::new_blended(
                        device,
                        format,
                        depth,
                        model_queue::ALPHA_DEPTH_WRITE,
                        blend_factor(state.source),
                        blend_factor(state.destination),
                    )
                },
            )?),
            None => None,
        };
        let cluster_lighting = receiver.create_cluster_lighting(device)?;
        let alpha_cluster_lighting = alpha_receiver
            .as_ref()
            .map(|alpha_receiver| alpha_receiver.create_cluster_lighting(device))
            .transpose()?;
        let mut meshes = Vec::with_capacity(prepared.len());
        let record_count = u32::try_from(prepared.len().max(1))
            .map_err(|_| "too many model meshes for frame-global storage")?;
        let (frame_model_data, first_record, frame_model_allocation) =
            receivers.allocate_frame_model_records(device, record_count)?;
        let uniform_mesh_stride = frame_model_data.record_stride();
        let uniform_slot_stride = frame_model_data.view_stride();
        let uniform_base_offset = first_record as u64 * uniform_mesh_stride;
        let uniform_upload_size = uniform_mesh_stride
            .checked_mul(record_count as u64)
            .ok_or("frame model upload size overflow")?;
        let required_end = uniform_base_offset
            .checked_add(uniform_slot_stride * (raster::VIEW_UNIFORM_SLOTS as u64 - 1))
            .and_then(|offset| offset.checked_add(uniform_upload_size))
            .ok_or("frame model arena range overflow")?;
        if uniform_slot_stride > u32::MAX as u64
            || required_end > frame_model_data.buffer().size()
            || uniform_upload_size > usize::MAX as u64
        {
            return Err("frame-global model arena range exceeds device limits".into());
        }
        let uniform = std::sync::Arc::clone(frame_model_data.buffer());
        let mut uniform_initial = vec![0u8; uniform_upload_size as usize];
        for (mesh_index, params) in params.iter().enumerate() {
            let start = mesh_index * uniform_mesh_stride as usize;
            let bytes = bytemuck::bytes_of(params);
            uniform_initial[start..start + bytes.len()].copy_from_slice(bytes);
        }
        for view_slot in 0..raster::VIEW_UNIFORM_SLOTS {
            queue.write_buffer(
                &uniform,
                uniform_base_offset + view_slot as u64 * uniform_slot_stride,
                &uniform_initial,
            );
        }
        let initial_instances =
            vec![raster::InstanceData::identity(); raster::InstanceData::CAPACITY];
        let instance_buffer = std::sync::Arc::new(crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("retained model instance transforms"),
                contents: bytemuck::cast_slice(&initial_instances),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            }),
            crate::mem_stats::Category::Other,
        ));
        let culled_instance_buffer = std::sync::Arc::new(crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("compacted visible model instance transforms"),
                size: (std::mem::size_of::<raster::InstanceData>() * raster::InstanceData::CAPACITY)
                    as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            crate::mem_stats::Category::Other,
        ));
        let initial_instance_bounds = vec![
            raster::InstanceCullBounds {
                sphere: [0.0, 0.0, 0.0, 0.0],
            };
            raster::InstanceData::CAPACITY
        ];
        let instance_cull_bounds = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("static model instance world-space bounds"),
                contents: bytemuck::cast_slice(&initial_instance_bounds),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            }),
            crate::mem_stats::Category::Other,
        );
        let skin_params_stride = raster::aligned_uniform_stride(
            std::mem::size_of::<raster::SkinParams>() as u64,
            u64::from(device.limits().min_uniform_buffer_offset_alignment),
        );
        let skin_params_bytes = skin_params_stride
            .checked_mul(prepared.len().max(1) as u64)
            .ok_or("model skin parameter arena size overflow")?;
        if skin_params_bytes > device.limits().max_buffer_size
            || skin_params_bytes > usize::MAX as u64
        {
            return Err("model skin parameter arena exceeds device limits".into());
        }
        let skin_params_initial = vec![0u8; skin_params_bytes as usize];
        let skin_params_buffer = std::sync::Arc::new(crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("draw-level GPU skin dispatch parameters"),
                contents: &skin_params_initial,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
            crate::mem_stats::Category::Other,
        ));
        let mut alpha_meshes = Vec::new();
        let mut shared_skin_palettes =
            ahash::AHashMap::<usize, std::sync::Arc<raster::SkinPaletteBuffer>>::new();
        for index in 0..prepared.len() {
            let m = &prepared[index];
            let state = states[index];
            if state.queue == model_queue::Queue::Hidden {
                meshes.push(None);
                continue;
            }
            let (texture, alpha_texture) = loaded[index];
            let bounds = initial_bounds(asset, m.skin, m.mesh)?;
            let view = texture_views[texture]
                .as_ref()
                .ok_or("base model texture view was not prepared")?;
            let highlight = texture_views[highlights[index].unwrap_or(texture)]
                .as_ref()
                .ok_or("highlight model texture view was not prepared")?;
            let gloss = texture_views[glosses[index].unwrap_or(texture)]
                .as_ref()
                .ok_or("gloss model texture view was not prepared")?;
            let alpha = state.queue == model_queue::Queue::Alpha;
            let retained_mesh = if let Some(gpu_skin) = m.gpu_skin.as_ref() {
                let source = asset
                    .skins
                    .get(m.skin)
                    .and_then(|skin| skin.data.meshes.get(m.mesh))
                    .ok_or("GPU-skinned draw lost its source SKI mesh")?;
                let palette_key = std::sync::Arc::as_ptr(&gpu_skin.remap) as usize;
                let palette = if let Some(palette) = shared_skin_palettes.get(&palette_key) {
                    std::sync::Arc::clone(palette)
                } else {
                    let palette = receiver.create_skin_palette(device, gpu_skin)?;
                    shared_skin_palettes.insert(palette_key, std::sync::Arc::clone(&palette));
                    palette
                };
                receiver.new_skinned_mesh_with_shared_params(
                    device,
                    source,
                    m.indices.as_ref(),
                    gpu_skin,
                    palette,
                    std::sync::Arc::clone(&skin_params_buffer),
                    index as u64 * skin_params_stride,
                )?
            } else {
                let vertices = vertices(m, frame.vertex_fog);
                raster::Mesh::new(device, &vertices, m.indices.as_ref())?
            };
            let mesh_uniform_base_offset = uniform_base_offset + index as u64 * uniform_mesh_stride;
            let binding = match &alpha_receiver {
                Some(alpha_receiver) if alpha => alpha_receiver.binding_in_arena_with_clusters(
                    device,
                    &view,
                    &highlight,
                    &gloss,
                    sampler,
                    &params[index],
                    &instance_buffer,
                    &culled_instance_buffer,
                    &uniform,
                    mesh_uniform_base_offset,
                    uniform_slot_stride as u32,
                    std::sync::Arc::clone(
                        alpha_cluster_lighting
                            .as_ref()
                            .ok_or("alpha model receiver has no clustered-light binding")?,
                    ),
                ),
                _ => receiver.binding_in_arena_with_clusters(
                    device,
                    &view,
                    &highlight,
                    &gloss,
                    sampler,
                    &params[index],
                    &instance_buffer,
                    &culled_instance_buffer,
                    &uniform,
                    mesh_uniform_base_offset,
                    uniform_slot_stride as u32,
                    std::sync::Arc::clone(&cluster_lighting),
                ),
            }?;
            if alpha {
                alpha_meshes.push(index);
            }
            meshes.push(Some(Mesh {
                key: (m.skin, m.mesh),
                paths: m.texture_paths.clone(),
                indices: m.indices.to_vec(),
                vertices: m.vertex_count,
                alpha_texture,
                diffuse_alpha_only: asset.diffuse_alpha_meshes.contains(&(m.skin, m.mesh)),
                face_shader: m.face_shader.cloned(),
                bounds,
                mesh: retained_mesh,
                binding,
            }));
        }
        let opaque_meshes: Vec<_> = meshes
            .iter()
            .enumerate()
            .filter_map(|(index, mesh)| {
                if alpha_meshes.binary_search(&index).is_ok() {
                    None
                } else {
                    mesh.as_ref().map(|mesh| (&mesh.mesh, &mesh.binding))
                }
            })
            .collect();
        let mut instance_draw_args: Vec<raster::DrawIndexedArgs> = meshes
            .iter()
            .enumerate()
            .filter_map(|(index, mesh)| {
                if alpha_meshes.binary_search(&index).is_ok() {
                    return None;
                }
                mesh.as_ref().map(|mesh| raster::DrawIndexedArgs {
                    index_count: mesh.indices.len() as u32,
                    instance_count: 0,
                    first_index: 0,
                    base_vertex: 0,
                    first_instance: 0,
                })
            })
            .collect();
        let instance_cull_mesh_count = instance_draw_args.len() as u32;
        if instance_draw_args.is_empty() {
            instance_draw_args.push(raster::DrawIndexedArgs {
                index_count: 0,
                instance_count: 0,
                first_index: 0,
                base_vertex: 0,
                first_instance: 0,
            });
        }
        let mut instance_cull_output = Vec::with_capacity(
            std::mem::size_of::<u32>() + std::mem::size_of_val(instance_draw_args.as_slice()),
        );
        instance_cull_output.extend_from_slice(bytemuck::bytes_of(&0u32));
        instance_cull_output.extend_from_slice(bytemuck::cast_slice(&instance_draw_args));
        let instance_cull_args = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("static model cull counter and indirect draw arguments"),
                contents: &instance_cull_output,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST,
            }),
            crate::mem_stats::Category::Other,
        );
        let opaque_bundles = if opaque_meshes.is_empty() {
            Vec::new()
        } else {
            receiver.opaque_bundles_parallel(device, &opaque_meshes)?
        };
        Ok(Self {
            blend_enabled: frame.blend_enabled,
            receiver,
            alpha_receiver,
            cluster_lighting,
            alpha_cluster_lighting,
            cluster_lighting_bounds: std::cell::Cell::new(None),
            cluster_lighting_candidates: std::cell::RefCell::new(Vec::with_capacity(16)),
            cluster_lighting_selected_scratch: std::cell::RefCell::new(Vec::with_capacity(
                crate::model_frame_gpu::MAX_CLUSTER_LIGHTS,
            )),
            meshes,
            pose_of,
            alpha_meshes,
            opaque_bundles,
            opaque_instanced_bundles: None,
            opaque_instanced_count: 1,
            active_uniform_slot: AtomicU32::new(frame.uniform_slot() as u32),
            uniform,
            uniform_mesh_stride,
            uniform_slot_stride,
            uniform_base_offset,
            uniform_upload_size,
            _frame_model_allocation: frame_model_allocation,
            uniform_upload_scratch: std::cell::RefCell::new(vec![0; uniform_upload_size as usize]),
            instance_count: std::cell::Cell::new(1),
            instance_buffer,
            culled_instance_buffer,
            instance_cull_bounds,
            instance_cull_args,
            instance_cull_mesh_count,
            instance_culling_enabled: std::cell::Cell::new(false),
            instance_cache: std::cell::RefCell::new(Vec::with_capacity(
                raster::InstanceData::CAPACITY,
            )),
            instance_cull_bounds_cache: std::cell::RefCell::new(Vec::with_capacity(
                raster::InstanceData::CAPACITY,
            )),
            constant_scratch: std::cell::RefCell::new(Vec::with_capacity(prepared.len())),
            last_frames: std::cell::RefCell::new([None; raster::VIEW_UNIFORM_SLOTS]),
            scratch_vertices: std::cell::RefCell::new(Vec::with_capacity(
                prepared
                    .iter()
                    .map(|mesh| mesh.vertex_count)
                    .max()
                    .unwrap_or(0),
            )),
            palette_upload_scratch: Vec::with_capacity(shared_skin_palettes.len()),
            gpu_skin_mesh_scratch: Vec::with_capacity(prepared.len()),
            skin_params_buffer,
            skin_params_stride,
            skin_params_upload_scratch: std::cell::RefCell::new(vec![
                0;
                skin_params_stride as usize
                    * prepared.len().max(1)
            ]),
            _source_textures: textures,
            texture_arrays,
            texture_count,
        })
    }
    /// Check whether any retained SKI palette needs a different action clip.
    /// The draw can be recreated from the current pose while reusing its
    /// receiver pipelines, texture cache and shared material arrays.
    pub fn requires_rebuild_for_pose_animations(
        &self,
        poses: &[PosedMesh],
    ) -> Result<bool, String> {
        for (index, mesh) in self.meshes.iter().enumerate() {
            let Some(mesh) = mesh else {
                continue;
            };
            let pose = poses
                .get(self.pose_of[index])
                .ok_or("model pose does not cover every retained mesh")?;
            match (&pose.gpu_skin, mesh.mesh.is_gpu_skinned()) {
                (Some(gpu_skin), true) => {
                    if !self.receiver.animation_clip_matches(&mesh.mesh, gpu_skin)? {
                        return Ok(true);
                    }
                }
                (None, false) => {}
                _ => return Err("model pose skin mode changed; rebuild retained draw".into()),
            }
        }
        Ok(false)
    }

    /// Update the single world-space light cluster for this retained model.
    /// Candidate selection is supplied by the scene grid; the shared builder
    /// performs bounds rejection, stable nearest-light ordering and overflow
    /// capping before the fixed-capacity GPU buffers are updated.
    pub fn update_clustered_lighting(
        &self,
        queue: &wgpu::Queue,
        bounds: crate::model_frame_gpu::ClusterBounds,
        candidates: &[crate::model_frame_gpu::ClusterLight],
    ) -> Result<(), String> {
        // Bounds and candidates are compared exactly (including float bit
        // patterns), so a cache hit cannot hide a light-selection change.
        let bounds_key = [bounds.min.map(f32::to_bits), bounds.max.map(f32::to_bits)];
        if self.cluster_lighting_bounds.get() == Some(bounds_key) {
            let cached = self.cluster_lighting_candidates.borrow();
            if cached.is_empty() && candidates.is_empty() {
                return Ok(());
            }
            let same_candidates = cached.len() == candidates.len()
                && cached
                    .iter()
                    .zip(candidates)
                    .all(|(left, right)| bytemuck::bytes_of(left) == bytemuck::bytes_of(right));
            if same_candidates {
                return Ok(());
            }
        }

        let (_headers, indices) = crate::model_frame_gpu::ClusteredLightData::build(
            &[bounds],
            candidates,
            crate::model_frame_gpu::MAX_CLUSTER_LIGHTS,
        )?;
        let mut selected = self.cluster_lighting_selected_scratch.borrow_mut();
        selected.clear();
        selected.reserve(indices.len());
        for &index in &indices {
            selected.push(
                candidates
                    .get(index as usize)
                    .copied()
                    .ok_or("cluster builder returned an invalid light index")?,
            );
        }
        self.cluster_lighting.update(queue, &selected)?;
        if let Some(alpha) = self.alpha_cluster_lighting.as_ref() {
            alpha.update(queue, &selected)?;
        }

        let mut cached = self.cluster_lighting_candidates.borrow_mut();
        cached.clear();
        cached.extend_from_slice(candidates);
        self.cluster_lighting_bounds.set(Some(bounds_key));
        Ok(())
    }

    fn write_skin_params_batch_staged(
        &self,
        upload: &mut raster::UploadContext<'_>,
        poses: &[PosedMesh],
        fog: f32,
    ) -> Result<(), String> {
        let mut scratch = self.skin_params_upload_scratch.borrow_mut();
        if scratch.len() != self.skin_params_stride as usize * self.meshes.len() {
            return Err("model skin params do not match retained mesh topology".into());
        }
        scratch.fill(0);
        let params_size = std::mem::size_of::<raster::SkinParams>();
        for (index, mesh) in self.meshes.iter().enumerate() {
            let Some(mesh) = mesh else {
                continue;
            };
            let pose = poses
                .get(self.pose_of[index])
                .ok_or("model pose does not cover every retained mesh")?;
            let Some(gpu_skin) = &pose.gpu_skin else {
                continue;
            };
            let params = raster::skin_dispatch_params(&mesh.mesh, gpu_skin, fog)?;
            let start = index * self.skin_params_stride as usize;
            scratch[start..start + params_size].copy_from_slice(bytemuck::bytes_of(&params));
        }
        upload.write(&self.skin_params_buffer, &scratch)
    }

    fn write_skin_params_batch(
        &self,
        queue: &wgpu::Queue,
        poses: &[PosedMesh],
        fog: f32,
    ) -> Result<(), String> {
        let mut scratch = self.skin_params_upload_scratch.borrow_mut();
        if scratch.len() != self.skin_params_stride as usize * self.meshes.len() {
            return Err("model skin params do not match retained mesh topology".into());
        }
        scratch.fill(0);
        let params_size = std::mem::size_of::<raster::SkinParams>();
        for (index, mesh) in self.meshes.iter().enumerate() {
            let Some(mesh) = mesh else {
                continue;
            };
            let pose = poses
                .get(self.pose_of[index])
                .ok_or("model pose does not cover every retained mesh")?;
            let Some(gpu_skin) = &pose.gpu_skin else {
                continue;
            };
            let params = raster::skin_dispatch_params(&mesh.mesh, gpu_skin, fog)?;
            let start = index * self.skin_params_stride as usize;
            scratch[start..start + params_size].copy_from_slice(bytemuck::bytes_of(&params));
        }
        queue.write_buffer(&self.skin_params_buffer, 0, &scratch);
        Ok(())
    }

    fn fill_uniform_scratch(
        &self,
        scratch: &mut [u8],
        params: &[raster::Params],
    ) -> Result<(), String> {
        if params.len() != self.meshes.len() || scratch.len() != self.uniform_upload_size as usize {
            return Err("model uniform payload does not match retained mesh topology".into());
        }
        scratch.fill(0);
        let params_size = std::mem::size_of::<raster::Params>();
        for (index, (mesh, params)) in self.meshes.iter().zip(params).enumerate() {
            if mesh.is_none() {
                continue;
            }
            let start = index * self.uniform_mesh_stride as usize;
            scratch[start..start + params_size].copy_from_slice(bytemuck::bytes_of(params));
        }
        Ok(())
    }

    fn write_uniforms(
        &self,
        queue: &wgpu::Queue,
        slot: usize,
        params: &[raster::Params],
    ) -> Result<(), String> {
        let slot = slot % raster::VIEW_UNIFORM_SLOTS;
        let mut scratch = self.uniform_upload_scratch.borrow_mut();
        self.fill_uniform_scratch(&mut scratch, params)?;
        queue.write_buffer(
            &self.uniform,
            self.uniform_base_offset + slot as u64 * self.uniform_slot_stride,
            &scratch,
        );
        Ok(())
    }

    fn write_uniforms_staged(
        &self,
        upload: &mut raster::UploadContext<'_>,
        slot: usize,
        params: &[raster::Params],
    ) -> Result<(), String> {
        let slot = slot % raster::VIEW_UNIFORM_SLOTS;
        let mut scratch = self.uniform_upload_scratch.borrow_mut();
        self.fill_uniform_scratch(&mut scratch, params)?;
        upload.write_at(
            &self.uniform,
            self.uniform_base_offset + slot as u64 * self.uniform_slot_stride,
            &scratch,
        )
    }

    /// All validation precedes queue writes: an invalid last mesh must not
    /// leave earlier meshes displaying half of a new animation frame.
    pub fn update(
        &self,
        queue: &wgpu::Queue,
        asset: &ModelAsset,
        poses: &[PosedMesh],
        frame: Frame,
    ) -> Result<(), String> {
        if frame.blend_enabled != self.blend_enabled {
            return Err("model pass blending changed; rebuild its pipeline".into());
        }
        let slot = frame.uniform_slot();
        self.active_uniform_slot
            .store(slot as u32, Ordering::Relaxed);
        let prepared = model_draw::prepare(asset, poses)?;
        if prepared.len() != self.meshes.len() {
            return Err("model draw mesh count changed".into());
        }
        if prepared.iter().any(|mesh| mesh.gpu_skin.is_some()) {
            return Err("GPU-skinned model updates require the staged command-encoder path".into());
        }
        // Validate every mesh and material before the first queue write.
        // Keep only the compact uniform payloads; vertex conversion below uses
        // one retained scratch allocation instead of one Vec per submesh.
        let mut constants = self.constant_scratch.borrow_mut();
        constants.clear();
        for (index, m) in prepared.iter().enumerate() {
            constants.push(frame.params(
                m.material,
                m.color,
                m.diffuse_alpha_only,
                m.face_shader,
            )?);
            if let Some(gpu) = &self.meshes[index] {
                if (m.skin, m.mesh) != gpu.key
                    || m.texture_paths != gpu.paths
                    || m.face_shader != gpu.face_shader.as_ref()
                    || m.indices.as_ref() != gpu.indices.as_slice()
                    || m.vertex_count != gpu.vertices
                    || m.gpu_skin.is_some() != gpu.mesh.is_gpu_skinned()
                {
                    return Err("model draw topology/texture assignment changed".into());
                }
            }
        }

        let mut scratch = self.scratch_vertices.borrow_mut();
        for (index, prepared_mesh) in prepared.iter().enumerate() {
            if let Some(gpu) = &self.meshes[index] {
                scratch.clear();
                scratch.extend(prepared_mesh.vertices.iter().map(|vertex| raster::Vertex {
                    position: vertex.position,
                    normal: vertex.normal,
                    uv: vertex.uv,
                    fog: frame.vertex_fog,
                }));
                gpu.mesh.update(queue, &scratch)?;
            }
        }
        self.write_uniforms(queue, slot, &constants)?;
        self.last_frames.borrow_mut()[slot] = Some(frame);
        Ok(())
    }
    /// Upload a pose whose topology has not changed since this draw was built.
    ///
    /// [`Self::update`] runs `model_draw::prepare` on every call: it re-validates
    /// every index buffer, re-checks every weighted vertex and re-derives the
    /// material, texture assignment and face shader. That answer cannot change
    /// for a rig that is already retained, and a crowd pays for it every frame.
    /// This path keeps the retained topology, converts the posed vertices
    /// straight into the receiver's vertex layout and refreshes the per-pass
    /// constants. A pose that no longer matches the retained mesh is an explicit
    /// error, never a silently different draw.
    pub fn update_posed(
        &mut self,
        queue: &wgpu::Queue,
        asset: &ModelAsset,
        poses: &[PosedMesh],
        frame: Frame,
    ) -> Result<(), String> {
        if frame.blend_enabled != self.blend_enabled {
            return Err("model pass blending changed; rebuild its pipeline".into());
        }
        let slot = frame.uniform_slot();
        self.active_uniform_slot
            .store(slot as u32, Ordering::Relaxed);
        let original = asset.descriptor.render_settings().original_color;

        // Validate every retained pose and cache all material parameters before
        // the first GPU write. Constant scratch is reused across camera turns.
        let mut constants = self.constant_scratch.borrow_mut();
        constants.clear();
        for (index, gpu) in self.meshes.iter().enumerate() {
            let Some(gpu) = gpu else {
                constants.push(raster::Params::zeroed());
                continue;
            };
            let pose = self
                .pose_of
                .get(index)
                .and_then(|&pose| poses.get(pose))
                .ok_or("model pose does not cover every retained mesh")?;
            if pose.gpu_skin.is_some() || gpu.mesh.is_gpu_skinned() {
                return Err(
                    "GPU-skinned model updates require the staged command-encoder path".into(),
                );
            }
            if (pose.skin, pose.mesh) != gpu.key || pose.vertices.len() != gpu.vertices {
                return Err("model pose no longer matches the retained draw".into());
            }
            let skin = asset.skins.get(pose.skin).ok_or("missing retained skin")?;
            let source = skin
                .data
                .meshes
                .get(pose.mesh)
                .ok_or("missing retained mesh")?;
            let material = usize::try_from(source.material)
                .ok()
                .and_then(|i| skin.data.materials.get(i))
                .ok_or("missing retained material")?;
            let color = if gpu.face_shader.is_some() {
                u32::MAX
            } else {
                asset.mesh_color(pose.skin, pose.mesh, original)
            };
            constants.push(frame.params(
                material,
                color,
                gpu.diffuse_alpha_only,
                gpu.face_shader.as_ref(),
            )?);
        }

        // The reusable staging belt copies each converted mesh into the
        // view encoder; one vertex scratch Vec serves every submesh.
        let scratch = self.scratch_vertices.get_mut();
        for (index, gpu) in self.meshes.iter().enumerate() {
            let Some(gpu) = gpu else {
                continue;
            };
            let pose = &poses[self.pose_of[index]];
            let source = &asset.skins[pose.skin].data.meshes[pose.mesh];
            scratch.clear();
            scratch.extend(
                source
                    .vertices
                    .iter()
                    .zip(&pose.vertices)
                    .map(|(source, posed)| raster::Vertex {
                        position: posed.position,
                        normal: posed.normal,
                        uv: source.uv,
                        fog: frame.vertex_fog,
                    }),
            );
            gpu.mesh.update(queue, scratch)?;
        }
        self.write_uniforms(queue, slot, &constants)?;
        self.last_frames.borrow_mut()[slot] = Some(frame);
        Ok(())
    }
    /// World-owned immutable topology: pass changes only require constants,
    /// not another prepare/copy/upload of the exact same posed vertices.
    pub fn update_constants(
        &self,
        queue: &wgpu::Queue,
        asset: &ModelAsset,
        frame: Frame,
    ) -> Result<(), String> {
        if frame.blend_enabled != self.blend_enabled {
            return Err("model pass blending changed; rebuild its pipeline".into());
        }
        let slot = frame.uniform_slot();
        self.active_uniform_slot
            .store(slot as u32, Ordering::Relaxed);
        if self.last_frames.borrow()[slot] == Some(frame) {
            return Ok(());
        }
        let original = asset.descriptor.render_settings().original_color;
        let mut constant_scratch = self.constant_scratch.borrow_mut();
        constant_scratch.clear();
        for mesh in &self.meshes {
            let Some(mesh) = mesh else {
                constant_scratch.push(raster::Params::zeroed());
                continue;
            };
            let skin = asset.skins.get(mesh.key.0).ok_or("missing retained skin")?;
            let source = skin
                .data
                .meshes
                .get(mesh.key.1)
                .ok_or("missing retained mesh")?;
            let material = usize::try_from(source.material)
                .ok()
                .and_then(|i| skin.data.materials.get(i))
                .ok_or("missing retained material")?;
            let color = if mesh.face_shader.is_some() {
                u32::MAX
            } else {
                asset.mesh_color(mesh.key.0, mesh.key.1, original)
            };
            // Validate and retain the exact uniform payload before any writes,
            // so a bad final mesh cannot leave a partially updated model.
            constant_scratch.push(frame.params(
                material,
                color,
                mesh.diffuse_alpha_only,
                mesh.face_shader.as_ref(),
            )?);
        }
        self.write_uniforms(queue, slot, &constant_scratch)?;
        self.last_frames.borrow_mut()[slot] = Some(frame);
        Ok(())
    }

    pub fn update_posed_staged(
        &mut self,
        upload: &mut raster::UploadContext<'_>,
        asset: &ModelAsset,
        poses: &[PosedMesh],
        frame: Frame,
    ) -> Result<(), String> {
        self.prepare_posed_staged(upload, asset, poses, frame)?;
        self.dispatch_pending_gpu_skin(upload.encoder_mut())
    }

    /// Prepare all per-draw uploads but leave compute dispatches queued for the
    /// world-level batch. This lets every model share one pass per skinning stage.
    pub(crate) fn prepare_posed_staged(
        &mut self,
        upload: &mut raster::UploadContext<'_>,
        asset: &ModelAsset,
        poses: &[PosedMesh],
        frame: Frame,
    ) -> Result<f64, String> {
        if frame.blend_enabled != self.blend_enabled {
            return Err("model pass blending changed; rebuild its pipeline".into());
        }
        let slot = frame.uniform_slot();
        self.active_uniform_slot
            .store(slot as u32, Ordering::Relaxed);
        let constants_dirty = self.last_frames.borrow()[slot] != Some(frame);
        let original = asset.descriptor.render_settings().original_color;

        // Validate every pose before the first upload. Camera/material constants
        // are rebuilt only when this view's exact Frame key has changed.
        let mut constants = self.constant_scratch.borrow_mut();
        constants.clear();
        self.palette_upload_scratch.clear();
        self.gpu_skin_mesh_scratch.clear();
        for (index, gpu) in self.meshes.iter().enumerate() {
            let Some(gpu) = gpu else {
                if constants_dirty {
                    constants.push(raster::Params::zeroed());
                }
                continue;
            };
            let pose = self
                .pose_of
                .get(index)
                .and_then(|&pose| poses.get(pose))
                .ok_or("model pose does not cover every retained mesh")?;
            if (pose.skin, pose.mesh) != gpu.key
                || pose.gpu_skin.is_some() != gpu.mesh.is_gpu_skinned()
                || pose.gpu_skin.is_none() && pose.vertices.len() != gpu.vertices
            {
                return Err("model pose no longer matches the retained draw".into());
            }
            if constants_dirty {
                let skin = asset.skins.get(pose.skin).ok_or("missing retained skin")?;
                let source = skin
                    .data
                    .meshes
                    .get(pose.mesh)
                    .ok_or("missing retained mesh")?;
                let material = usize::try_from(source.material)
                    .ok()
                    .and_then(|i| skin.data.materials.get(i))
                    .ok_or("missing retained material")?;
                let color = if gpu.face_shader.is_some() {
                    u32::MAX
                } else {
                    asset.mesh_color(pose.skin, pose.mesh, original)
                };
                constants.push(frame.params(
                    material,
                    color,
                    gpu.diffuse_alpha_only,
                    gpu.face_shader.as_ref(),
                )?);
            }
        }

        // Validation and material-constant construction above are model prep.
        // Measure vertex/palette/uniform staging work independently.
        let staged_upload_started = std::time::Instant::now();
        if constants_dirty {
            self.write_uniforms_staged(upload, slot, &constants)?;
        }

        // All model uploads share the caller's StagingBelt. Palette and skin
        // parameters stay per resource, but no per-model queue.write_buffer is
        // needed on the production path.
        let scratch = self.scratch_vertices.get_mut();
        let uploaded_palettes = &mut self.palette_upload_scratch;
        let mut has_gpu_skin = false;
        for (index, gpu) in self.meshes.iter().enumerate() {
            let Some(gpu) = gpu else {
                continue;
            };
            let pose = &poses[self.pose_of[index]];
            if let Some(gpu_skin) = &pose.gpu_skin {
                let palette_key = std::sync::Arc::as_ptr(&gpu_skin.remap) as usize;
                if !uploaded_palettes.iter().any(|(key, _)| *key == palette_key) {
                    self.receiver
                        .update_skin_palette_staged(upload, &gpu.mesh, gpu_skin)?;
                    uploaded_palettes.push((palette_key, index));
                }
                self.gpu_skin_mesh_scratch.push(index);
                has_gpu_skin = true;
            } else {
                let source = &asset.skins[pose.skin].data.meshes[pose.mesh];
                scratch.clear();
                scratch.extend(source.vertices.iter().zip(&pose.vertices).map(
                    |(source, posed)| raster::Vertex {
                        position: posed.position,
                        normal: posed.normal,
                        uv: source.uv,
                        fog: frame.vertex_fog,
                    },
                ));
                gpu.mesh.update_staged(upload, scratch)?;
            }
        }
        if has_gpu_skin {
            self.write_skin_params_batch_staged(upload, poses, frame.vertex_fog)?;
        }
        self.last_frames.borrow_mut()[slot] = Some(frame);
        Ok(staged_upload_started.elapsed().as_secs_f64() * 1000.0)
    }

    pub(crate) fn has_pending_gpu_skin(&self) -> bool {
        !self.gpu_skin_mesh_scratch.is_empty()
    }

    pub(crate) fn skin_receiver_id(&self) -> usize {
        std::sync::Arc::as_ptr(&self.receiver) as usize
    }

    pub(crate) fn begin_animation_batch<'a>(
        &'a self,
        encoder: &'a mut wgpu::CommandEncoder,
    ) -> wgpu::ComputePass<'a> {
        self.receiver.begin_animation_compute_pass(encoder)
    }

    pub(crate) fn dispatch_animation_batch<'a>(
        &'a self,
        pass: &mut wgpu::ComputePass<'a>,
    ) -> Result<(), String> {
        for &(_, index) in &self.palette_upload_scratch {
            let gpu = self.meshes[index]
                .as_ref()
                .ok_or("GPU animation batch lost its retained mesh")?;
            self.receiver.dispatch_animation(pass, &gpu.mesh)?;
        }
        Ok(())
    }

    pub(crate) fn begin_pose_batch<'a>(
        &'a self,
        encoder: &'a mut wgpu::CommandEncoder,
    ) -> wgpu::ComputePass<'a> {
        self.receiver.begin_pose_compute_pass(encoder)
    }

    pub(crate) fn dispatch_pose_batch<'a>(
        &'a self,
        pass: &mut wgpu::ComputePass<'a>,
    ) -> Result<(), String> {
        for &(_, index) in &self.palette_upload_scratch {
            let gpu = self.meshes[index]
                .as_ref()
                .ok_or("GPU hierarchy batch lost its retained mesh")?;
            self.receiver.dispatch_pose_hierarchy(pass, &gpu.mesh)?;
        }
        Ok(())
    }

    pub(crate) fn begin_skin_batch<'a>(
        &'a self,
        encoder: &'a mut wgpu::CommandEncoder,
    ) -> wgpu::ComputePass<'a> {
        self.receiver.begin_skin_compute_pass(encoder)
    }

    pub(crate) fn dispatch_skin_batch<'a>(
        &'a self,
        pass: &mut wgpu::ComputePass<'a>,
    ) -> Result<(), String> {
        for &index in &self.gpu_skin_mesh_scratch {
            let gpu = self.meshes[index]
                .as_ref()
                .ok_or("GPU skin batch lost its retained mesh")?;
            self.receiver.dispatch_skin(pass, &gpu.mesh)?;
        }
        Ok(())
    }

    pub(crate) fn clear_pending_gpu_skin(&mut self) {
        self.palette_upload_scratch.clear();
        self.gpu_skin_mesh_scratch.clear();
    }

    pub(crate) fn dispatch_pending_gpu_skin(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<(), String> {
        if !self.has_pending_gpu_skin() {
            self.clear_pending_gpu_skin();
            return Ok(());
        }
        {
            let mut pass = self.begin_animation_batch(encoder);
            self.dispatch_animation_batch(&mut pass)?;
        }
        {
            let mut pass = self.begin_pose_batch(encoder);
            self.dispatch_pose_batch(&mut pass)?;
        }
        {
            let mut pass = self.begin_skin_batch(encoder);
            self.dispatch_skin_batch(&mut pass)?;
        }
        self.clear_pending_gpu_skin();
        Ok(())
    }

    pub fn update_posed_gpu(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        asset: &ModelAsset,
        poses: &[PosedMesh],
        frame: Frame,
    ) -> Result<(), String> {
        if frame.blend_enabled != self.blend_enabled {
            return Err("model pass blending changed; rebuild its pipeline".into());
        }
        let slot = frame.uniform_slot();
        self.active_uniform_slot
            .store(slot as u32, Ordering::Relaxed);
        let constants_dirty = self.last_frames.borrow()[slot] != Some(frame);
        let original = asset.descriptor.render_settings().original_color;

        // Validate every retained pose and cache all material parameters before
        // the first GPU write. Constant scratch is reused across camera turns.
        let mut constants = self.constant_scratch.borrow_mut();
        constants.clear();
        for (index, gpu) in self.meshes.iter().enumerate() {
            let Some(gpu) = gpu else {
                if constants_dirty {
                    constants.push(raster::Params::zeroed());
                }
                continue;
            };
            let pose = self
                .pose_of
                .get(index)
                .and_then(|&pose| poses.get(pose))
                .ok_or("model pose does not cover every retained mesh")?;
            if (pose.skin, pose.mesh) != gpu.key
                || pose.gpu_skin.is_some() != gpu.mesh.is_gpu_skinned()
                || pose.gpu_skin.is_none() && pose.vertices.len() != gpu.vertices
            {
                return Err("model pose no longer matches the retained draw".into());
            }
            if constants_dirty {
                let skin = asset.skins.get(pose.skin).ok_or("missing retained skin")?;
                let source = skin
                    .data
                    .meshes
                    .get(pose.mesh)
                    .ok_or("missing retained mesh")?;
                let material = usize::try_from(source.material)
                    .ok()
                    .and_then(|i| skin.data.materials.get(i))
                    .ok_or("missing retained material")?;
                let color = if gpu.face_shader.is_some() {
                    u32::MAX
                } else {
                    asset.mesh_color(pose.skin, pose.mesh, original)
                };
                constants.push(frame.params(
                    material,
                    color,
                    gpu.diffuse_alpha_only,
                    gpu.face_shader.as_ref(),
                )?);
            }
        }

        // Queue writes copy their bytes before returning, so one vertex staging
        // Vec can serve every mesh without allocating a Vec per submesh.
        let scratch = self.scratch_vertices.get_mut();
        let uploaded_palettes = &mut self.palette_upload_scratch;
        uploaded_palettes.clear();
        let mut has_gpu_skin = false;
        for (index, gpu) in self.meshes.iter().enumerate() {
            let Some(gpu) = gpu else {
                continue;
            };
            let pose = &poses[self.pose_of[index]];
            if let Some(gpu_skin) = &pose.gpu_skin {
                let palette_key = std::sync::Arc::as_ptr(&gpu_skin.remap) as usize;
                if !uploaded_palettes.iter().any(|(key, _)| *key == palette_key) {
                    self.receiver
                        .update_skin_palette(queue, &gpu.mesh, gpu_skin)?;
                    uploaded_palettes.push((palette_key, index));
                }
                has_gpu_skin = true;
            } else {
                let source = &asset.skins[pose.skin].data.meshes[pose.mesh];
                scratch.clear();
                scratch.extend(source.vertices.iter().zip(&pose.vertices).map(
                    |(source, posed)| raster::Vertex {
                        position: posed.position,
                        normal: posed.normal,
                        uv: source.uv,
                        fog: frame.vertex_fog,
                    },
                ));
                gpu.mesh.update(queue, scratch)?;
            }
        }
        if constants_dirty {
            self.write_uniforms(queue, slot, &constants)?;
        }
        if has_gpu_skin {
            self.write_skin_params_batch(queue, poses, frame.vertex_fog)?;
        }
        if has_gpu_skin {
            let mut animation_pass = self.receiver.begin_animation_compute_pass(encoder);
            for &(_, index) in self.palette_upload_scratch.iter() {
                let gpu = self.meshes[index]
                    .as_ref()
                    .ok_or("GPU animation batch lost its retained mesh")?;
                self.receiver
                    .dispatch_animation(&mut animation_pass, &gpu.mesh)?;
            }
        }
        if has_gpu_skin {
            let mut pose_pass = self.receiver.begin_pose_compute_pass(encoder);
            for &(_, index) in self.palette_upload_scratch.iter() {
                let gpu = self.meshes[index]
                    .as_ref()
                    .ok_or("GPU hierarchy batch lost its retained mesh")?;
                self.receiver
                    .dispatch_pose_hierarchy(&mut pose_pass, &gpu.mesh)?;
            }
        }
        if has_gpu_skin {
            let mut pass = self.receiver.begin_skin_compute_pass(encoder);
            for (index, gpu) in self.meshes.iter().enumerate() {
                let Some(gpu) = gpu else {
                    continue;
                };
                let pose = &poses[self.pose_of[index]];
                if pose.gpu_skin.is_some() {
                    self.receiver.dispatch_skin(&mut pass, &gpu.mesh)?;
                }
            }
        }
        self.last_frames.borrow_mut()[slot] = Some(frame);
        Ok(())
    }
    pub fn update_constants_staged(
        &self,
        upload: &mut raster::UploadContext<'_>,
        asset: &ModelAsset,
        frame: Frame,
    ) -> Result<(), String> {
        if frame.blend_enabled != self.blend_enabled {
            return Err("model pass blending changed; rebuild its pipeline".into());
        }
        let slot = frame.uniform_slot();
        self.active_uniform_slot
            .store(slot as u32, Ordering::Relaxed);
        if self.last_frames.borrow()[slot] == Some(frame) {
            return Ok(());
        }
        let original = asset.descriptor.render_settings().original_color;
        let mut constant_scratch = self.constant_scratch.borrow_mut();
        constant_scratch.clear();
        for mesh in &self.meshes {
            let Some(mesh) = mesh else {
                constant_scratch.push(raster::Params::zeroed());
                continue;
            };
            let skin = asset.skins.get(mesh.key.0).ok_or("missing retained skin")?;
            let source = skin
                .data
                .meshes
                .get(mesh.key.1)
                .ok_or("missing retained mesh")?;
            let material = usize::try_from(source.material)
                .ok()
                .and_then(|i| skin.data.materials.get(i))
                .ok_or("missing retained material")?;
            let color = if mesh.face_shader.is_some() {
                u32::MAX
            } else {
                asset.mesh_color(mesh.key.0, mesh.key.1, original)
            };
            // Validate and retain the exact uniform payload before any writes,
            // so a bad final mesh cannot leave a partially updated model.
            constant_scratch.push(frame.params(
                material,
                color,
                mesh.diffuse_alpha_only,
                mesh.face_shader.as_ref(),
            )?);
        }
        self.write_uniforms_staged(upload, slot, &constant_scratch)?;
        self.last_frames.borrow_mut()[slot] = Some(frame);
        Ok(())
    }

    pub fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        self.draw_filtered(pass, |_| true);
    }
    /// Keep all poses and bindings intact while changing only mesh submission.
    /// Used by native first-person visibility, which must not violate the
    /// renderer's complete-retained-mesh validation contract.
    pub fn draw_filtered<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        mut visible: impl FnMut((usize, usize)) -> bool,
    ) {
        let slot = self.active_uniform_slot.load(Ordering::Relaxed) as usize;
        self.receiver.set_pipeline(pass);
        for (index, mesh) in self.meshes.iter().enumerate() {
            let Some(mesh) = mesh else {
                continue;
            };
            if self.alpha_meshes.binary_search(&index).is_ok() || !visible(mesh.key) {
                continue;
            }
            self.receiver
                .draw_bound_slot(pass, &mesh.mesh, &mesh.binding, slot);
        }
        if let Some(receiver) = &self.alpha_receiver {
            let mut pipeline_set = false;
            for &index in &self.alpha_meshes {
                let Some(mesh) = self.meshes.get(index).and_then(Option::as_ref) else {
                    continue;
                };
                if !visible(mesh.key) {
                    continue;
                }
                if !pipeline_set {
                    receiver.set_pipeline(pass);
                    pipeline_set = true;
                }
                receiver.draw_bound_slot(pass, &mesh.mesh, &mesh.binding, slot);
            }
        }
    }
    /// Non-alpha queue only. `World` submits the alpha list afterwards so the
    /// retail insertion order spans models, not just one model's meshes.
    pub fn supports_instancing(&self) -> bool {
        !self.blend_enabled
            && self.alpha_meshes.is_empty()
            && self.meshes.iter().any(Option::is_some)
    }
    pub fn set_instances(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        instances: &[raster::InstanceData],
    ) -> Result<(), String> {
        self.instance_culling_enabled.set(false);
        if !self.supports_instancing() {
            return Err("model draw is not eligible for opaque instancing".into());
        }
        if instances.len() < 2 || instances.len() > raster::InstanceData::CAPACITY {
            return Err("opaque model instance batch size is outside the supported range".into());
        }
        let binding = self
            .meshes
            .iter()
            .flatten()
            .next()
            .ok_or("instanced model has no retained mesh")?;
        let mut cached = self.instance_cache.borrow_mut();
        if cached.as_slice() != instances {
            binding.binding.update_instances(queue, instances)?;
            cached.clear();
            cached.extend_from_slice(instances);
        }
        let count = instances.len() as u32;
        if self.opaque_instanced_count != count {
            let opaque_meshes: Vec<_> = self
                .meshes
                .iter()
                .enumerate()
                .filter_map(|(index, mesh)| {
                    if self.alpha_meshes.binary_search(&index).is_ok() {
                        return None;
                    }
                    mesh.as_ref().map(|mesh| (&mesh.mesh, &mesh.binding))
                })
                .collect();
            let bundles = self
                .receiver
                .opaque_instanced_bundles(device, &opaque_meshes, count)?;
            self.opaque_instanced_bundles = Some(bundles);
            self.opaque_instanced_count = count;
        }
        self.instance_count.set(count);
        Ok(())
    }
    pub fn set_instances_staged(
        &self,
        upload: &mut raster::UploadContext<'_>,
        instances: &[raster::InstanceData],
    ) -> Result<(), String> {
        self.instance_culling_enabled.set(false);
        if !self.supports_instancing() {
            return Err("model draw is not eligible for opaque instancing".into());
        }
        if instances.len() < 2 || instances.len() > raster::InstanceData::CAPACITY {
            return Err("opaque model instance batch size is outside the supported range".into());
        }
        let binding = self
            .meshes
            .iter()
            .flatten()
            .next()
            .ok_or("instanced model has no retained mesh")?;
        let mut cached = self.instance_cache.borrow_mut();
        if cached.as_slice() != instances {
            binding.binding.update_instances_staged(upload, instances)?;
            cached.clear();
            cached.extend_from_slice(instances);
        }
        self.instance_count.set(instances.len() as u32);
        Ok(())
    }
    pub fn reset_instance_count(&self) {
        self.instance_count.set(1);
        self.instance_culling_enabled.set(false);
    }

    /// Prepare compute visibility and indirect arguments for a batch whose
    /// members all have conservative world-space sphere bounds.
    pub fn prepare_instance_culling(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frustum: &[[f32; 4]; 6],
        bounds: &[raster::InstanceCullBounds],
    ) -> Result<(), String> {
        let instance_count = self.instance_count.get() as usize;
        if instance_count < 2
            || instance_count > raster::InstanceData::CAPACITY
            || bounds.len() != instance_count
            || self.instance_cull_mesh_count == 0
            || bounds.iter().any(|bound| {
                bound.sphere.iter().any(|value| !value.is_finite()) || bound.sphere[3] < 0.0
            })
        {
            return Err("static model instance culling bounds are incomplete or invalid".into());
        }
        let mut cached_bounds = self.instance_cull_bounds_cache.borrow_mut();
        let bounds_unchanged = cached_bounds.len() == bounds.len()
            && cached_bounds
                .iter()
                .zip(bounds)
                .all(|(cached, next)| *cached == next.sphere.map(f32::to_bits));
        if !bounds_unchanged {
            queue.write_buffer(&self.instance_cull_bounds, 0, bytemuck::cast_slice(bounds));
            cached_bounds.clear();
            cached_bounds.extend(bounds.iter().map(|next| next.sphere.map(f32::to_bits)));
        }
        drop(cached_bounds);
        let params = raster::InstanceCullParams {
            planes: *frustum,
            counts: [instance_count as u32, self.instance_cull_mesh_count, 0, 0],
        };
        self.receiver.dispatch_instance_culling(
            device,
            encoder,
            &self.instance_buffer,
            &self.instance_cull_bounds,
            &self.culled_instance_buffer,
            &self.instance_cull_args,
            &params,
        );
        self.instance_culling_enabled.set(true);
        Ok(())
    }
    pub fn instance_count(&self) -> u32 {
        self.instance_count.get()
    }
    pub fn opaque_receiver_key(&self) -> usize {
        std::sync::Arc::as_ptr(&self.receiver) as usize
    }
    pub fn draw_opaque<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        self.draw_opaque_with_pipeline(pass, true);
    }
    pub fn draw_opaque_instanced<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        let count = self.instance_count.get();
        if count <= 1 {
            self.draw_opaque(pass);
            return;
        }
        let slot = self.active_uniform_slot.load(Ordering::Relaxed) as usize;
        if self.instance_culling_enabled.get() {
            self.receiver.set_pipeline(pass);
            let mut args_index = std::mem::size_of::<u32>() as u64;
            for (index, mesh) in self.meshes.iter().enumerate() {
                let Some(mesh) = mesh else { continue };
                if self.alpha_meshes.binary_search(&index).is_ok() {
                    continue;
                }
                self.receiver.draw_bound_indirect_slot(
                    pass,
                    &mesh.mesh,
                    &mesh.binding,
                    &self.instance_cull_args,
                    args_index,
                    slot,
                );
                args_index += std::mem::size_of::<raster::DrawIndexedArgs>() as u64;
            }
            return;
        }
        if self.opaque_instanced_count == count {
            if let Some(bundle) = self
                .opaque_instanced_bundles
                .as_ref()
                .and_then(|bundles| bundles.get(slot))
            {
                pass.execute_bundles(std::iter::once(bundle));
                return;
            }
        }
        self.receiver.set_pipeline(pass);
        for (index, mesh) in self.meshes.iter().enumerate() {
            let Some(mesh) = mesh else { continue };
            if self.alpha_meshes.binary_search(&index).is_ok() {
                continue;
            }
            self.receiver
                .draw_bound_instanced_slot(pass, &mesh.mesh, &mesh.binding, count, slot);
        }
    }
    pub fn draw_opaque_with_pipeline<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        set_pipeline: bool,
    ) {
        // The bundle includes its own pipeline and retains the same mesh order
        // as the old loop. set_pipeline is relevant only to the fallback path
        // for empty draws; opaque bundles are self-contained.
        let slot = self.active_uniform_slot.load(Ordering::Relaxed) as usize;
        if let Some(bundle) = self.opaque_bundles.get(slot) {
            pass.execute_bundles(std::iter::once(bundle));
            return;
        }
        if set_pipeline {
            self.receiver.set_pipeline(pass);
        }
        for (index, mesh) in self.meshes.iter().enumerate() {
            let Some(mesh) = mesh else {
                continue;
            };
            if self.alpha_meshes.binary_search(&index).is_ok() {
                continue;
            }
            self.receiver
                .draw_bound_slot(pass, &mesh.mesh, &mesh.binding, slot);
        }
    }
    pub fn alpha_receiver_key(&self) -> Option<usize> {
        self.alpha_receiver
            .as_ref()
            .map(|receiver| std::sync::Arc::as_ptr(receiver) as usize)
    }
    pub fn draw_alpha_mesh<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, index: usize) {
        self.draw_alpha_mesh_with_pipeline(pass, index, true);
    }
    pub fn draw_alpha_mesh_with_pipeline<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        index: usize,
        set_pipeline: bool,
    ) {
        let (Some(receiver), Some(mesh)) = (
            &self.alpha_receiver,
            self.meshes.get(index).and_then(Option::as_ref),
        ) else {
            return;
        };
        let slot = self.active_uniform_slot.load(Ordering::Relaxed) as usize;
        if set_pipeline {
            receiver.set_pipeline(pass);
        }
        receiver.draw_bound_slot(pass, &mesh.mesh, &mesh.binding, slot);
    }
    pub fn alpha_meshes(&self) -> &[usize] {
        &self.alpha_meshes
    }
    pub fn mesh_bounds(&self, index: usize) -> Option<([f32; 3], [f32; 3])> {
        self.meshes
            .get(index)
            .and_then(|m| m.as_ref())
            .map(|m| m.bounds)
    }
    pub fn alpha_texture(&self, mesh: usize) -> Option<bool> {
        self.meshes
            .get(mesh)
            .and_then(|m| m.as_ref())
            .map(|m| m.alpha_texture)
    }
    pub fn mesh_count(&self) -> usize {
        self.meshes.len()
    }
    pub fn texture_count(&self) -> usize {
        self.texture_count
    }
}
fn initial_bounds(
    asset: &ModelAsset,
    skin: usize,
    mesh: usize,
) -> Result<([f32; 3], [f32; 3]), String> {
    let vertices = &asset
        .skins
        .get(skin)
        .and_then(|s| s.data.meshes.get(mesh))
        .ok_or("alpha bounds mesh index out of range")?
        .vertices;
    if vertices.is_empty() {
        return Err("alpha bounds mesh has no vertices".into());
    }
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for v in vertices {
        for (axis, value) in v.position.iter().enumerate() {
            min[axis] = min[axis].min(*value);
            max[axis] = max[axis].max(*value);
        }
    }
    if min.iter().chain(max.iter()).any(|v| !v.is_finite()) {
        return Err("nonfinite initial mesh bounds".into());
    }
    Ok((min, max))
}
fn vertices(m: &model_draw::PreparedMesh<'_>, fog: f32) -> Vec<raster::Vertex> {
    m.vertices
        .iter()
        .map(|v| raster::Vertex {
            position: v.position,
            normal: v.normal,
            uv: v.uv,
            fog,
        })
        .collect()
}

#[cfg(test)]
mod view_uniform_tests {
    use super::*;

    #[test]
    fn view_matrix_selects_a_stable_in_range_ring_slot() {
        let matrix =
            glam::Mat4::from_translation(glam::Vec3::new(13.0, -2.0, 5.0)).to_cols_array_2d();
        let slot = uniform_slot_for_matrix(matrix);
        assert!(slot < crate::model_receiver_gpu::VIEW_UNIFORM_SLOTS);
        assert_eq!(slot, uniform_slot_for_matrix(matrix));
    }

    #[test]
    fn view_uniform_slot_is_bounded_for_zero_and_identity_matrices() {
        for matrix in [
            glam::Mat4::ZERO.to_cols_array_2d(),
            glam::Mat4::IDENTITY.to_cols_array_2d(),
        ] {
            assert!(
                uniform_slot_for_matrix(matrix) < crate::model_receiver_gpu::VIEW_UNIFORM_SLOTS
            );
        }
    }
}
