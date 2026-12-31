//! GPU terrain: original material layers and masks, plus a persistent world LOD mesh.
use crate::{gpu::Vertex, Terrain};
use bytemuck::{Pod, Zeroable};
use std::borrow::Cow;
use wgpu::util::DeviceExt;
const MASK_PAGE: usize = 4096;
const TEX: usize = 512;
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Area {
    start: u32,
    count: u32,
    _pad: [u32; 2],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Layer {
    tex: u32,
    axis: u32,
    mask: u32,
    _pad: u32,
    uv: [f32; 2],
    _pad2: [f32; 2],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Settings {
    params: [f32; 4],
    areas: [u32; 4],
    light: [u32; 4],
}
/// Per-mask byte-stream layout. Bit depths 0/1/4 use a lossless palette;
/// depth 8 stores the original mask samples verbatim.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaskInfoGpu {
    offset: u32,
    row_stride: u32,
    bits: u32,
    palette_offset: u32,
}
#[derive(Clone, Debug)]
struct MaskEncoding {
    bits: u32,
    palette: Vec<u8>,
    row_stride: usize,
}

/// Device-lifetime cache of terrain texture arrays. Reuse is exact on
/// format, dimensions, layer count and mip count; an entry is handed out only
/// after the previous renderer has released its final strong reference.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct TerrainTextureArrayKey {
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    layers: u32,
    mip_levels: u32,
}

struct TerrainTextureArrayEntry {
    key: TerrainTextureArrayKey,
    texture: std::sync::Arc<crate::mem_stats::TrackedGpuTexture>,
    bytes: u64,
}

#[derive(Default)]
struct TerrainTextureArrayPoolState {
    entries: std::collections::VecDeque<TerrainTextureArrayEntry>,
    bytes: u64,
}

/// Bounded free-list shared by every map renderer on one wgpu device.
#[derive(Default)]
pub struct TerrainTextureArrayPool {
    state: std::sync::Mutex<TerrainTextureArrayPoolState>,
}

impl TerrainTextureArrayPool {
    const MAX_BYTES: u64 = 384 * 1024 * 1024;

    fn take(
        &self,
        key: TerrainTextureArrayKey,
    ) -> Option<std::sync::Arc<crate::mem_stats::TrackedGpuTexture>> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let index = state.entries.iter().position(|entry| {
            entry.key == key && std::sync::Arc::strong_count(&entry.texture) == 1
        })?;
        let entry = state.entries.remove(index)?;
        state.bytes = state.bytes.saturating_sub(entry.bytes);
        Some(entry.texture)
    }

    fn recycle(
        &self,
        key: TerrainTextureArrayKey,
        texture: std::sync::Arc<crate::mem_stats::TrackedGpuTexture>,
    ) {
        let bytes = crate::mem_stats::texture_allocation_bytes(
            key.format,
            key.width,
            key.height,
            key.layers,
            key.mip_levels,
            1,
        );
        if bytes == 0 || bytes > Self::MAX_BYTES {
            return;
        }
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while state.bytes.saturating_add(bytes) > Self::MAX_BYTES {
            let Some(index) = state
                .entries
                .iter()
                .position(|entry| std::sync::Arc::strong_count(&entry.texture) == 1)
            else {
                return;
            };
            if let Some(oldest) = state.entries.remove(index) {
                state.bytes = state.bytes.saturating_sub(oldest.bytes);
            }
        }
        state.bytes = state.bytes.saturating_add(bytes);
        state.entries.push_back(TerrainTextureArrayEntry {
            key,
            texture,
            bytes,
        });
    }

    #[cfg(test)]
    fn retained_bytes(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .bytes
    }
}

fn terrain_texture_array(
    device: &wgpu::Device,
    pool: &TerrainTextureArrayPool,
    label: &'static str,
    key: TerrainTextureArrayKey,
) -> std::sync::Arc<crate::mem_stats::TrackedGpuTexture> {
    if let Some(texture) = pool.take(key) {
        return texture;
    }
    std::sync::Arc::new(crate::mem_stats::TrackedGpuTexture::estimated(
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: key.width,
                height: key.height,
                depth_or_array_layers: key.layers,
            },
            mip_level_count: key.mip_levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: key.format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        }),
        crate::mem_stats::Category::Other,
    ))
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TerrainCullSpan {
    min: [f32; 4],
    max: [f32; 4],
    // index_count, first_index, base_vertex bits, reserved
    draw: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TerrainCullUniform {
    matrix: [[f32; 4]; 4],
    // span count and reserved words
    params: [u32; 4],
}

const TERRAIN_CULL_SHADER: &str = r#"
struct Span {
    min: vec4<f32>,
    max: vec4<f32>,
    draw: vec4<u32>,
};
struct Draw {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};
struct View {
    matrix: mat4x4<f32>,
    params: vec4<u32>,
};
struct Counter { value: atomic<u32> };
@group(0) @binding(0) var<storage, read> spans: array<Span>;
@group(0) @binding(1) var<uniform> view: View;
@group(0) @binding(2) var<storage, read_write> draws: array<Draw>;
@group(0) @binding(3) var<storage, read_write> counter: Counter;

fn plane_visible(plane: vec4<f32>, minimum: vec3<f32>, maximum: vec3<f32>) -> bool {
    let positive = select(minimum, maximum, plane.xyz >= vec3<f32>(0.0));
    return dot(plane.xyz, positive) + plane.w >= 0.0;
}

fn aabb_visible(minimum: vec3<f32>, maximum: vec3<f32>) -> bool {
    let r0 = vec4<f32>(view.matrix[0].x, view.matrix[1].x, view.matrix[2].x, view.matrix[3].x);
    let r1 = vec4<f32>(view.matrix[0].y, view.matrix[1].y, view.matrix[2].y, view.matrix[3].y);
    let r2 = vec4<f32>(view.matrix[0].z, view.matrix[1].z, view.matrix[2].z, view.matrix[3].z);
    let r3 = vec4<f32>(view.matrix[0].w, view.matrix[1].w, view.matrix[2].w, view.matrix[3].w);

    // Keep the six plane tests explicit. WGSL/Naga 0.19 rejects dynamic
    // indexing of this local value array even though every element is known.
    return plane_visible(r3 + r0, minimum, maximum)
        && plane_visible(r3 - r0, minimum, maximum)
        && plane_visible(r3 + r1, minimum, maximum)
        && plane_visible(r3 - r1, minimum, maximum)
        && plane_visible(r2, minimum, maximum)
        && plane_visible(r3 - r2, minimum, maximum);
}

@compute @workgroup_size(64)
fn clear(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x == 0u {
        atomicStore(&counter.value, 0u);
    }
    if id.x < view.params.x {
        draws[id.x] = Draw(0u, 0u, 0u, 0, 0u);
    }
}

@compute @workgroup_size(64)
fn cull(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= view.params.x {
        return;
    }
    let span = spans[id.x];
    if span.draw.x == 0u || !aabb_visible(span.min.xyz, span.max.xyz) {
        return;
    }
    let draw_index = atomicAdd(&counter.value, 1u);
    if draw_index < view.params.x {
        draws[draw_index] = Draw(
            span.draw.x,
            1u,
            span.draw.y,
            bitcast<i32>(span.draw.z),
            0u
        );
    }
}
"#;

/// Immutable device-lifetime terrain layouts, pipelines and texture-array pool.
pub struct TerrainGpuShared {
    layout: std::sync::Arc<wgpu::BindGroupLayout>,
    grass_light_layout: std::sync::Arc<wgpu::BindGroupLayout>,
    pipeline: std::sync::Arc<wgpu::RenderPipeline>,
    far_pipeline: std::sync::Arc<wgpu::RenderPipeline>,
    sampler: std::sync::Arc<wgpu::Sampler>,
    mask_sampler: std::sync::Arc<wgpu::Sampler>,
    texture_array_pool: std::sync::Arc<TerrainTextureArrayPool>,
    cull_layout: std::sync::Arc<wgpu::BindGroupLayout>,
    cull_clear_pipeline: std::sync::Arc<wgpu::ComputePipeline>,
    cull_pipeline: std::sync::Arc<wgpu::ComputePipeline>,
}

pub struct TerrainGpu {
    pipeline: std::sync::Arc<wgpu::RenderPipeline>,
    far_pipeline: std::sync::Arc<wgpu::RenderPipeline>,
    shared: std::sync::Arc<TerrainGpuShared>,
    bind: wgpu::BindGroup,
    reflect_bind: wgpu::BindGroup,
    far: Option<FarGpu>,
    near_arena: TerrainBlockArena,
    resources: MaterialBindings,
    tex_map: Vec<u32>,
    mask_bytes: usize,
    pub grass_light_layout: std::sync::Arc<wgpu::BindGroupLayout>,
    pub grass_light_bind: wgpu::BindGroup,
    /// One indirect record per visible run, for the near and the far mesh. The
    /// runs change every view, so they are rewritten in `prepare_runs` and then
    /// drawn as a single call each.
    near_args: crate::mem_stats::TrackedGpuBuffer,
    far_args: crate::mem_stats::TrackedGpuBuffer,
    stager: std::sync::Arc<std::sync::Mutex<crate::terrain_upload::TextureStager>>,
    _availability: crate::mem_stats::TrackedGpuBuffer,
    near_capacity: u32,
    far_capacity: u32,
    near_records: u32,
    far_records: u32,
    multi_draw: bool,
    gpu_culled_near: bool,
    gpu_culled_far: bool,
    near_cull_spans: crate::mem_stats::TrackedGpuBuffer,
    near_cull_uniform: crate::mem_stats::TrackedGpuBuffer,
    near_cull_staging: crate::mem_stats::TrackedGpuBuffer,
    near_cull_stage_slot: usize,
    last_near_cull_matrix: Option<[[f32; 4]; 4]>,
    near_cull_counter: crate::mem_stats::TrackedGpuBuffer,
    near_cull_capacity: u32,
    near_cull_span_count: u32,
    near_cull_bind: Option<wgpu::BindGroup>,
    far_cull_spans: crate::mem_stats::TrackedGpuBuffer,
    far_cull_uniform: crate::mem_stats::TrackedGpuBuffer,
    far_cull_staging: crate::mem_stats::TrackedGpuBuffer,
    far_cull_stage_slot: usize,
    last_far_cull_matrix: Option<[[f32; 4]; 4]>,
    far_cull_counter: crate::mem_stats::TrackedGpuBuffer,
    far_cull_capacity: u32,
    far_cull_span_count: u32,
    far_cull_bind: Option<wgpu::BindGroup>,
    far_cull_scratch: Vec<TerrainCullSpan>,
    cull_span_scratch: Vec<TerrainCullSpan>,
    scratch_records: Vec<crate::indirect_args::DrawIndexedArgs>,
    last_near_runs: Vec<(u32, u32)>,
    last_far_runs: Vec<(u32, u32)>,
}
/// Owned worker result; dropped immediately after upload, never retained as a CPU mirror.
pub struct TerrainUpload {
    pub materials: crate::material::Materials,
    pub far: Option<FarMesh>,
}
pub type FarMesh = (
    Vec<FarVertex>,
    Vec<u32>,
    Vec<crate::terrain_residency::Span>,
);

/// Fixed-size per-block geometry slots. A camera-window crossing keeps every
/// unchanged block in its existing slot; only entering/remeshed blocks upload.
/// Indices stay block-local. Each indirect command supplies the slot's base
/// vertex, so unchanged blocks retain their exact geometry without rewriting
/// indices to world-arena addresses.
const TERRAIN_BLOCK_VERTEX_CAPACITY: usize =
    (crate::terrain_lod::CELLS + 1) * (crate::terrain_lod::CELLS + 1);
const TERRAIN_BLOCK_INDEX_CAPACITY: usize =
    crate::terrain_lod::CELLS * crate::terrain_lod::CELLS * 6;
const TERRAIN_ARENA_INITIAL_SLOTS: usize = 128;
const TERRAIN_ARENA_MAX_SLOTS: usize = 625;

struct TerrainArenaEntry {
    slot: usize,
    fingerprint: u64,
}

struct TerrainBlockArena {
    vertex: crate::mem_stats::TrackedGpuBuffer,
    index: crate::mem_stats::TrackedGpuBuffer,
    capacity: usize,
    free_slots: Vec<usize>,
    resident: ahash::AHashMap<(usize, usize), TerrainArenaEntry>,
}

impl TerrainBlockArena {
    fn new(device: &wgpu::Device, capacity: usize) -> Self {
        let capacity = capacity.clamp(1, TERRAIN_ARENA_MAX_SLOTS);
        let vertex = Self::vertex_buffer(device, capacity);
        let index = Self::index_buffer(device, capacity);
        Self {
            vertex,
            index,
            capacity,
            free_slots: (0..capacity).rev().collect(),
            resident: ahash::AHashMap::new(),
        }
    }

    fn vertex_buffer(device: &wgpu::Device, slots: usize) -> crate::mem_stats::TrackedGpuBuffer {
        crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("persistent terrain block vertex arena"),
                size: (slots * TERRAIN_BLOCK_VERTEX_CAPACITY * std::mem::size_of::<Vertex>())
                    as u64,
                usage: wgpu::BufferUsages::VERTEX
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            crate::mem_stats::Category::Other,
        )
    }

    fn index_buffer(device: &wgpu::Device, slots: usize) -> crate::mem_stats::TrackedGpuBuffer {
        crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("persistent terrain block index arena"),
                size: (slots * TERRAIN_BLOCK_INDEX_CAPACITY * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::INDEX
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            crate::mem_stats::Category::Other,
        )
    }

    fn grow(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        required: usize,
    ) -> Result<(), String> {
        if required <= self.capacity {
            return Ok(());
        }
        if required > TERRAIN_ARENA_MAX_SLOTS {
            return Err(format!(
                "terrain window requires {required} GPU block slots; maximum is {TERRAIN_ARENA_MAX_SLOTS}"
            ));
        }
        let doubled = self.capacity.saturating_mul(2).max(1);
        let new_capacity = doubled.max(required).min(TERRAIN_ARENA_MAX_SLOTS);
        let vertex = Self::vertex_buffer(device, new_capacity);
        let index = Self::index_buffer(device, new_capacity);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("grow persistent terrain block arena"),
        });
        encoder.copy_buffer_to_buffer(&self.vertex, 0, &vertex, 0, self.vertex.size());
        encoder.copy_buffer_to_buffer(&self.index, 0, &index, 0, self.index.size());
        queue.submit(Some(encoder.finish()));
        self.vertex = vertex;
        self.index = index;
        self.free_slots.extend((self.capacity..new_capacity).rev());
        self.capacity = new_capacity;
        Ok(())
    }

    fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        blocks: &[crate::terrain_residency::BlockSnapshot],
    ) -> Result<(usize, usize, Vec<crate::terrain_residency::Span>), String> {
        let live: ahash::AHashSet<_> = blocks.iter().map(|block| block.block).collect();
        let removed: Vec<_> = self
            .resident
            .keys()
            .filter(|key| !live.contains(key))
            .copied()
            .collect();
        for key in removed {
            if let Some(entry) = self.resident.remove(&key) {
                self.free_slots.push(entry.slot);
            }
        }

        self.grow(device, queue, live.len())?;
        let mut kept = 0usize;
        let mut uploaded = 0usize;
        let mut spans = Vec::with_capacity(blocks.len());

        for block in blocks {
            let vertex_count = block.vertices.len();
            let index_count = block.indices.len();
            if vertex_count > TERRAIN_BLOCK_VERTEX_CAPACITY
                || index_count > TERRAIN_BLOCK_INDEX_CAPACITY
            {
                return Err(format!(
                    "terrain block {:?} exceeds its fixed GPU slot ({} vertices, {} indices)",
                    block.block, vertex_count, index_count
                ));
            }
            // The maximum local index was validated from this immutable block
            // once at insertion; do not walk every index on unchanged updates.
            if block.max_index as usize >= vertex_count {
                return Err(format!(
                    "terrain block {:?} contains an out-of-range local index",
                    block.block
                ));
            }

            let existing = self
                .resident
                .get(&block.block)
                .map(|entry| (entry.slot, entry.fingerprint));
            let slot = match existing {
                Some((slot, previous)) if previous == block.fingerprint => {
                    kept += 1;
                    slot
                }
                Some((slot, _)) => slot,
                None => self
                    .free_slots
                    .pop()
                    .ok_or("terrain block arena slot allocator exhausted")?,
            };

            let needs_upload = existing.map_or(true, |(_, previous)| previous != block.fingerprint);
            if needs_upload {
                let vertex_slot = slot * TERRAIN_BLOCK_VERTEX_CAPACITY;
                let index_slot = slot * TERRAIN_BLOCK_INDEX_CAPACITY;
                if !block.vertices.is_empty() {
                    queue.write_buffer(
                        &self.vertex,
                        (vertex_slot * std::mem::size_of::<Vertex>()) as u64,
                        bytemuck::cast_slice(block.vertices.as_ref()),
                    );
                }
                if !block.indices.is_empty() {
                    // Preserve the block's local index values. The draw command
                    // adds vertex_slot through DrawIndexedIndirectArgs::base_vertex.
                    queue.write_buffer(
                        &self.index,
                        (index_slot * std::mem::size_of::<u32>()) as u64,
                        bytemuck::cast_slice(block.indices.as_ref()),
                    );
                }
                self.resident.insert(
                    block.block,
                    TerrainArenaEntry {
                        slot,
                        fingerprint: block.fingerprint,
                    },
                );
                uploaded += 1;
            }

            spans.push(crate::terrain_residency::Span {
                block: block.block,
                start: (slot * TERRAIN_BLOCK_INDEX_CAPACITY) as u32,
                count: index_count as u32,
                vertex_start: (slot * TERRAIN_BLOCK_VERTEX_CAPACITY) as u32,
                vertex_count: vertex_count as u32,
                bounds: block.bounds,
            });
        }
        Ok((kept, uploaded, spans))
    }
    fn mesh(&self) -> (&wgpu::Buffer, &wgpu::Buffer, u32) {
        (
            &self.vertex,
            &self.index,
            (self.capacity * TERRAIN_BLOCK_INDEX_CAPACITY) as u32,
        )
    }
}

fn gpu_terrain_culling_requested() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("PWE_GPU_TERRAIN_CULLING")
            .map(|value| value != "0")
            .unwrap_or(true)
    })
}

fn terrain_cull_spans(spans: &[crate::terrain_residency::Span]) -> Vec<TerrainCullSpan> {
    spans
        .iter()
        .map(|span| TerrainCullSpan {
            min: [span.bounds[0], span.bounds[1], span.bounds[2], 0.0],
            max: [span.bounds[3], span.bounds[4], span.bounds[5], 0.0],
            draw: [span.count, span.start, span.vertex_start, 0],
        })
        .collect()
}

struct FarGpu {
    vertex: crate::mem_stats::TrackedGpuBuffer,
    index: crate::mem_stats::TrackedGpuBuffer,
    count: u32,
    spans: Vec<crate::terrain_residency::Span>,
}
impl FarGpu {
    fn upload(device: &wgpu::Device, mesh: &FarMesh) -> Self {
        Self {
            vertex: crate::mem_stats::TrackedGpuBuffer::new(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("full-world terrain LOD vertices"),
                    contents: bytemuck::cast_slice(&mesh.0),
                    usage: wgpu::BufferUsages::VERTEX,
                }),
                crate::mem_stats::Category::Other,
            ),
            index: crate::mem_stats::TrackedGpuBuffer::new(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("full-world terrain LOD indices"),
                    contents: bytemuck::cast_slice(&mesh.1),
                    usage: wgpu::BufferUsages::INDEX,
                }),
                crate::mem_stats::Category::Other,
            ),
            count: mesh.1.len() as u32,
            spans: mesh.2.clone(),
        }
    }
}
// Only immutable shared textures/settings survive a mask-window transition.
// Old bind groups are replaced, so they cannot pin the old whole-world atlas.
struct MaterialBindings {
    layout: std::sync::Arc<wgpu::BindGroupLayout>,
    settings: crate::mem_stats::TrackedGpuBuffer,
    _textures: Vec<std::sync::Arc<crate::mem_stats::TrackedGpuTexture>>,
    tv: wgpu::TextureView,
    small_view: wgpu::TextureView,
    full_view: wgpu::TextureView,
    native_views: Vec<wgpu::TextureView>,
    light_view: wgpu::TextureView,
    sampler: std::sync::Arc<wgpu::Sampler>,
    mask_sampler: std::sync::Arc<wgpu::Sampler>,
}
struct MaskResources {
    texture: crate::mem_stats::TrackedGpuTexture,
    bytes: usize,
    mv: wgpu::TextureView,
    area_buffer: crate::mem_stats::TrackedGpuBuffer,
    layer_buffer: crate::mem_stats::TrackedGpuBuffer,
    info_buffer: crate::mem_stats::TrackedGpuBuffer,
    palette_buffer: crate::mem_stats::TrackedGpuBuffer,
}
impl MaterialBindings {
    fn bind(
        &self,
        device: &wgpu::Device,
        camera: &wgpu::Buffer,
        masks: &MaskResources,
    ) -> wgpu::BindGroup {
        let Self {
            layout,
            settings,
            tv,
            small_view,
            full_view,
            native_views,
            light_view,
            sampler,
            mask_sampler,
            _textures: _,
        } = self;
        let MaskResources {
            mv,
            area_buffer,
            layer_buffer,
            info_buffer,
            palette_buffer,
            ..
        } = masks;
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("resident terrain material bindings"),
            layout,
            entries: &[
                entry(0, camera.as_entire_binding()),
                entry(1, settings.as_entire_binding()),
                entry(2, wgpu::BindingResource::TextureView(tv)),
                entry(8, wgpu::BindingResource::TextureView(small_view)),
                entry(9, wgpu::BindingResource::TextureView(full_view)),
                entry(10, wgpu::BindingResource::TextureView(light_view)),
                entry(11, wgpu::BindingResource::TextureView(&native_views[0])),
                entry(12, wgpu::BindingResource::TextureView(&native_views[1])),
                entry(13, wgpu::BindingResource::TextureView(&native_views[2])),
                entry(14, wgpu::BindingResource::TextureView(&native_views[3])),
                entry(15, wgpu::BindingResource::TextureView(&native_views[4])),
                entry(16, wgpu::BindingResource::TextureView(&native_views[5])),
                entry(3, wgpu::BindingResource::Sampler(sampler)),
                entry(4, wgpu::BindingResource::TextureView(mv)),
                entry(5, wgpu::BindingResource::Sampler(mask_sampler)),
                entry(6, area_buffer.as_entire_binding()),
                entry(7, layer_buffer.as_entire_binding()),
                entry(17, info_buffer.as_entire_binding()),
                entry(18, palette_buffer.as_entire_binding()),
            ],
        })
    }
}
pub(crate) const SHADER: &str = r#"
struct Camera { matrix:mat4x4<f32>, direction:vec4<f32>, clip:vec4<f32>, bounds:vec4<f32>, tree_bounds:vec4<f32>, sun:vec4<f32>, light:vec4<f32>, region_ambient:vec4<f32>, region_diffuse:vec4<f32>, region_direction:vec4<f32>, grass_eye:vec4<f32>, grass_wind:vec4<f32>, grass_history:array<vec4<f32>,80>, fog_range:vec4<f32>, fog_color:vec4<f32>, lod:vec4<f32>, pbr_pt_pos:vec4<f32>, pbr_pt_col:vec4<f32> };
struct Settings { params:vec4<f32>, areas:vec4<u32>, light:vec4<u32> };
struct Area { start:u32,count:u32,pad:vec2<u32> };
struct Layer { tex:u32,axis:u32,mask:u32,pad:u32,uv:vec2<f32>,pad2:vec2<f32> };
struct MaskInfo { offset:u32,row_stride:u32,bits:u32,palette_offset:u32 };
@group(0) @binding(0) var<uniform> camera:Camera;
@group(0) @binding(1) var<uniform> settings:Settings;
@group(0) @binding(2) var terrain:texture_2d_array<f32>;
@group(0) @binding(3) var terrain_sampler:sampler;
@group(0) @binding(8) var terrain_small:texture_2d_array<f32>;
@group(0) @binding(9) var terrain_full:texture_2d_array<f32>;
@group(0) @binding(11) var terrain_bc0:texture_2d_array<f32>;
@group(0) @binding(12) var terrain_bc1:texture_2d_array<f32>;
@group(0) @binding(13) var terrain_bc2:texture_2d_array<f32>;
@group(0) @binding(14) var terrain_bc3:texture_2d_array<f32>;
@group(0) @binding(15) var terrain_bc4:texture_2d_array<f32>;
@group(0) @binding(16) var terrain_bc5:texture_2d_array<f32>;
@group(0) @binding(10) var lightmaps:texture_2d_array<f32>;
@group(0) @binding(4) var masks:texture_2d_array<f32>;
@group(0) @binding(5) var mask_sampler:sampler;
@group(0) @binding(6) var<storage,read> area_data:array<Area>;
@group(0) @binding(7) var<storage,read> layers:array<Layer>;
@group(0) @binding(17) var<storage,read> mask_info:array<MaskInfo>;
@group(0) @binding(18) var<storage,read> mask_palette:array<u32>;
struct In {@location(0) pos:vec3<f32>,@location(1) normal:vec3<f32>,@location(2) uv:vec2<f32>,@location(3) color:vec4<f32>,@location(4) kind:f32};
struct FarIn {@location(0) pos:vec3<f32>, @location(1) normal:vec4<f32>};
struct Out {@builtin(position) pos:vec4<f32>,@location(0) world:vec3<f32>,@location(1) normal:vec3<f32>,@location(2) @interpolate(flat) distant:f32,@location(3) refraction:vec2<f32>};
// terrain_refract_vs: project above-plane vertices down, but use the original
// vertex for UV generation and eye direction. oD0 is independent depth darkness.
fn terrain_vertex(world_in:vec3<f32>,normal:vec3<f32>,distant:f32)->Out {
 var world=world_in;
 if camera.lod.z>0.5 && distant<0.5 && camera.clip.y>=0. {
  let tv_p=apbr_unpack(camera.lod.z);
  let tv_dist=length(camera.grass_eye.xyz-world_in);
  let tv_fade=1.-smoothstep(12.,42.,tv_dist);
  if tv_fade>0.001 && tv_p.y>0.001 {
   let tv_n=apbr_safe_norm(normal,vec3<f32>(0.,1.,0.));
   let tv_slope=smoothstep(0.10,0.48,1.-abs(tv_n.y));
   let wp=world_in.xz*0.42;
   let disp=(sin(wp.x*1.3+sin(wp.y*0.9))+cos(wp.y*1.7-cos(wp.x*1.1)))*0.5;
   world=world_in+tv_n*(disp*0.095*tv_p.y*tv_fade*(0.28+0.72*tv_slope));
  }
 }
 var o:Out;var projected=world;o.refraction=vec2<f32>(1.);
 if camera.clip.y<0. {
  projected.y=min(world.y,camera.clip.x);let depth=camera.clip.x-projected.y;
  let delta=camera.grass_eye.xyz-world;
  var f=select(1.,0.,depth>0.);
  if abs(delta.y)>0.000001 {f=exp2(-0.075*depth*length(delta)/delta.y);}
  o.refraction=vec2<f32>(f,exp2(-0.15*depth));
 }
 o.pos=camera.matrix*vec4<f32>(projected,1.);o.world=world;o.normal=normal;o.distant=distant;return o;
}
@vertex fn vs(i:In)->Out {return terrain_vertex(i.pos,i.normal,i.kind);}
@vertex fn vs_far(i:FarIn)->Out {return terrain_vertex(i.pos,i.normal.xyz,1.);}
// Approximate the original fixed-function/PS 1.1 arithmetic in encoded RGB.
// D3D8 filters authored texture bytes in encoded space. The texture arrays
// use UNORM views; return linear RGB to the viewer's sRGB render target.
fn to_linear(c:vec3<f32>)->vec3<f32>{return select(c/12.92,pow((max(c,vec3<f32>(0.))+0.055)/1.055,vec3<f32>(2.4)),c>vec3<f32>(0.04045));}

// The mask atlas is a linear byte stream spread across 4096x4096 R8 array
// layers. Sampling is decoded manually so packed 1/4-bit masks retain the
// same bilinear interpolation as the former R8Unorm hardware sample.
fn mask_byte(index:u32)->u32 {
 let dimensions=textureDimensions(masks);
 let plane=dimensions.x*dimensions.y;
 let page=index/plane;
 let within=index%plane;
 let xy=vec2<i32>(i32(within%dimensions.x),i32(within/dimensions.x));
 return u32(round(textureLoad(masks,xy,i32(page),0).r*255.0));
}
fn mask_texel(mask:u32,x:u32,y:u32)->f32 {
 let info=mask_info[mask];
 if info.bits==0u {
  return f32(mask_palette[info.palette_offset]&255u)/255.0;
 }
 var sample_value=0u;
 if info.bits==1u {
  let packed=mask_byte(info.offset+y*info.row_stride+x/8u);
  let palette_index=(packed>>(x&7u))&1u;
  let palette_word=mask_palette[info.palette_offset+palette_index/4u];
  sample_value=(palette_word>>((palette_index&3u)*8u))&255u;
 } else if info.bits==4u {
  let packed=mask_byte(info.offset+y*info.row_stride+x/2u);
  let palette_index=(packed>>((x&1u)*4u))&15u;
  let palette_word=mask_palette[info.palette_offset+palette_index/4u];
  sample_value=(palette_word>>((palette_index&3u)*8u))&255u;
 } else {
  sample_value=mask_byte(info.offset+y*info.row_stride+x);
 }
 return f32(sample_value)/255.0;
}
fn sample_mask(mask:u32,coordinate:vec2<f32>)->f32 {
 let side=settings.areas.y;
 let side_f=f32(side);
 let local=clamp(fract(coordinate)*side_f,vec2<f32>(0.5),vec2<f32>(side_f-0.5));
 let pixel=local-vec2<f32>(0.5);
 let p0=vec2<u32>(floor(pixel));
 let p1=min(p0+vec2<u32>(1u),vec2<u32>(side-1u));
 let weight=fract(pixel);
 let a=mask_texel(mask,p0.x,p0.y);
 let b=mask_texel(mask,p1.x,p0.y);
 let c=mask_texel(mask,p0.x,p1.y);
 let d=mask_texel(mask,p1.x,p1.y);
 return mix(mix(a,b,weight.x),mix(c,d,weight.x),weight.y);
}
fn fog_view_depth(world:vec3<f32>)->f32 {
 // Re-evaluate clip-space W from the perspective-correct world position.
 // This is the camera-space forward depth, independent of fragment builtin W.
 return max((camera.matrix*vec4<f32>(world,1.)).w,0.);
}
fn fog_factor(view_z:f32)->f32 {
 if camera.fog_range.z<0.5 {return 0.;}
 let span=camera.fog_range.y-camera.fog_range.x;
 return select(clamp((view_z-camera.fog_range.x)/select(span,0.001,abs(span)<0.001),0.,1.),select(0.,1.,view_z>=camera.fog_range.y),abs(span)<0.001);
}
fn fogged(linear:vec3<f32>,world:vec3<f32>)->vec3<f32> {
 let f=fog_factor(fog_view_depth(world));
 let c=max(linear,vec3<f32>(0.));let encoded=select(c*12.92,1.055*pow(c,vec3<f32>(1./2.4))-0.055,c>vec3<f32>(0.0031308));
 let v=mix(encoded,camera.fog_color.rgb,f);
 return select(v/12.92,pow((max(v,vec3<f32>(0.))+0.055)/1.055,vec3<f32>(2.4)),v>vec3<f32>(0.04045));
}
fn terrain_pass_fog(linear:vec3<f32>,world:vec3<f32>,transmittance:f32)->vec3<f32> {
 if camera.clip.y>=0. || camera.fog_range.z<0.5 {return fogged(linear,world);}
 let c=max(linear,vec3<f32>(0.));let encoded=select(c*12.92,1.055*pow(c,vec3<f32>(1./2.4))-0.055,c>vec3<f32>(0.0031308));
 let v=mix(camera.fog_color.rgb,encoded,clamp(transmittance,0.,1.));return to_linear(v);
}
@fragment fn fs(i:Out)->@location(0) vec4<f32> {
 if camera.clip.y>0. && i.world.y<camera.clip.x {discard;}
 if i.distant>0.5 && i.world.x>=camera.bounds.x && i.world.x<camera.bounds.y && i.world.z>=camera.bounds.z && i.world.z<camera.bounds.w {discard;}

 let gx=clamp(i.world.x/settings.params.z+settings.params.x*0.5,0.,settings.params.x-1.);
 let gy=clamp(settings.params.y*0.5-i.world.z/settings.params.z,0.,settings.params.y-1.);
 let coord=vec2<f32>(gx,gy)/settings.params.w;
 let wx=dpdx(i.world);let wy=dpdy(i.world);
 let ax=u32(floor(coord.x));let ay=u32(floor(coord.y));let a=area_data[ay*settings.areas.x+ax];
 // `camera.sun.w >= 0` is the viewer switch for "the authored day/night pair is
 // bound" (the client's `t2_3layer_batch_14` path). The blend factor is a
 // separate quantity and arrives in `camera.fog_range.w`, which
 // `gpu.rs` fills from `camera.terrain_day_night`; that is the one place the
 // viewer's stand-in for the native `ps c3.a` (`env+0x198`, a lane of the light
 // matrix `0x7b4b00` writes) is produced. Register row: "terrain day/night
 // factor".
 let lightmapped=camera.sun.w>=0.;
 var color=vec3<f32>(0.);
 var baked=vec3<f32>(1.);
 var layer_rough=0.86;
 var layer_relief=0.35;
 if lightmapped {let id=ay*settings.areas.x+ax;let slot=id%settings.light.z;let page=id/settings.light.z;let side=f32(settings.light.x);let xy=vec2<f32>(f32(slot%settings.light.y),f32(slot/settings.light.y))*side;let loc=clamp(fract(coord)*side,vec2<f32>(0.5),vec2<f32>(side-0.5));let lmuv=(xy+loc)/vec2<f32>(textureDimensions(lightmaps));let day=textureSampleLevel(lightmaps,mask_sampler,lmuv,i32(page),0.).rgb;let night=textureSampleLevel(lightmaps,mask_sampler,lmuv,i32(page+settings.light.w),0.).rgb;
  // t2_3layer_batch_14: `lrp_sat r5, c3.a, r5, r4` with t4 = day (r4), t5 = night
  // (r5): factor 0 selects the day map and 1 the night map, then `mul_x2` doubles
  // the encoded result into the 8-bit target.
  let factor=clamp(camera.fog_range.w,0.,1.);
  baked=mix(day,night,factor)*2.;}
 let t_tri=apbr_triplanar_weights(i.normal);let t_steep=smoothstep(0.28,0.58,1.-abs(normalize(i.normal).y));var t_seam_occ=1.0;
 for(var k=0u;k<a.count;k=k+1u){let l=layers[a.start+k];var v=vec2<f32>(i.world.x,-i.world.z);if l.axis==0u {v=vec2<f32>(i.world.z,-i.world.y);}else if l.axis==2u {v=vec2<f32>(i.world.x,-i.world.y);}
 if camera.lod.z>0.5 && t_steep>0.01 {let v_tri=select(vec2<f32>(i.world.x,-i.world.y),vec2<f32>(i.world.z,-i.world.y),t_tri.x>t_tri.z);v=mix(v,v_tri,t_steep);} if camera.lod.z>0.5 {let h_uv=v*l.uv;let safe_uv=select(vec2<f32>(1e-4),l.uv,abs(l.uv)>vec2<f32>(1e-4));v+=apbr_hex_cell_offset(h_uv,0.035)/safe_uv;}
 var dx=vec2<f32>(wx.x,-wx.z);var dy=vec2<f32>(wy.x,-wy.z);
 if l.axis==0u {dx=vec2<f32>(wx.z,-wx.y);dy=vec2<f32>(wy.z,-wy.y);}else if l.axis==2u {dx=vec2<f32>(wx.x,-wx.y);dy=vec2<f32>(wy.x,-wy.y);}
 dx*=l.uv*camera.lod.y;dy*=l.uv*camera.lod.y;let kind=l.tex>>28u;let index=i32(l.tex & 0x0fffffffu);
 // Pass the true screen-space gradient, not a scalar max-footprint LOD.
 // The sampler can then preserve detail along the minor axis at grazing angles.
 var tex:vec3<f32>;
 if kind==3u {tex=textureSampleGrad(terrain_bc0,terrain_sampler,v*l.uv,index,dx,dy).rgb;}
 else if kind==4u {tex=textureSampleGrad(terrain_bc1,terrain_sampler,v*l.uv,index,dx,dy).rgb;}
 else if kind==5u {tex=textureSampleGrad(terrain_bc2,terrain_sampler,v*l.uv,index,dx,dy).rgb;}
 else if kind==6u {tex=textureSampleGrad(terrain_bc3,terrain_sampler,v*l.uv,index,dx,dy).rgb;}
 else if kind==7u {tex=textureSampleGrad(terrain_bc4,terrain_sampler,v*l.uv,index,dx,dy).rgb;}
 else if kind==8u {tex=textureSampleGrad(terrain_bc5,terrain_sampler,v*l.uv,index,dx,dy).rgb;}
 else if kind==2u {tex=textureSampleGrad(terrain_full,terrain_sampler,v*l.uv,index,dx,dy).rgb;}
 else if kind==1u {tex=textureSampleGrad(terrain,terrain_sampler,v*l.uv,index,dx,dy).rgb;}
 else {tex=textureSampleGrad(terrain_small,terrain_sampler,v*l.uv,index,dx,dy).rgb;}
 if camera.lod.z>0.5 && t_steep>0.01 {
  let v_flat=vec2<f32>(i.world.x,-i.world.z)*l.uv;
  let dx_f=vec2<f32>(wx.x,-wx.z)*l.uv*camera.lod.y;
  let dy_f=vec2<f32>(wy.x,-wy.z)*l.uv*camera.lod.y;
  var tex_f=tex;
  if kind==3u {tex_f=textureSampleGrad(terrain_bc0,terrain_sampler,v_flat,index,dx_f,dy_f).rgb;}
  else if kind==4u {tex_f=textureSampleGrad(terrain_bc1,terrain_sampler,v_flat,index,dx_f,dy_f).rgb;}
  else if kind==5u {tex_f=textureSampleGrad(terrain_bc2,terrain_sampler,v_flat,index,dx_f,dy_f).rgb;}
  else if kind==6u {tex_f=textureSampleGrad(terrain_bc3,terrain_sampler,v_flat,index,dx_f,dy_f).rgb;}
  else if kind==7u {tex_f=textureSampleGrad(terrain_bc4,terrain_sampler,v_flat,index,dx_f,dy_f).rgb;}
  else if kind==8u {tex_f=textureSampleGrad(terrain_bc5,terrain_sampler,v_flat,index,dx_f,dy_f).rgb;}
  else if kind==2u {tex_f=textureSampleGrad(terrain_full,terrain_sampler,v_flat,index,dx_f,dy_f).rgb;}
  else if kind==1u {tex_f=textureSampleGrad(terrain,terrain_sampler,v_flat,index,dx_f,dy_f).rgb;}
  else {tex_f=textureSampleGrad(terrain_small,terrain_sampler,v_flat,index,dx_f,dy_f).rgb;}
  tex=mix(tex_f,tex,t_steep);
 }
 var alpha=1.;if k>0u {alpha=sample_mask(l.mask,coord);}
 if !lightmapped {tex=to_linear(tex);}
 let l_lin=select(to_linear(clamp(tex,vec3<f32>(0.),vec3<f32>(1.))),tex,!lightmapped);
 let l_green=smoothstep(0.01,0.14,l_lin.g-max(l_lin.r,l_lin.b)*0.92);
 let l_luma=apbr_luma(l_lin);
 let h_blend=apbr_height_blend(apbr_luma(color),l_luma,alpha);let h_curb=smoothstep(0.08,0.92,h_blend);let h_alpha=select(alpha,mix(h_blend,h_curb,clamp(abs(l_luma-apbr_luma(color))*2.2,0.,0.65)),k>0u && camera.lod.z>0.5);if k>0u && camera.lod.z>0.5 {let seam_edge=4.*h_alpha*(1.-h_alpha);let h_diff=clamp(l_luma-apbr_luma(color),0.,0.6);t_seam_occ=min(t_seam_occ,1.-seam_edge*h_diff*0.42);}
 let l_r=mix(mix(0.95,0.74,smoothstep(0.06,0.45,l_luma)),0.92,l_green);
 let l_rel=mix(0.95,0.40,l_green);
 layer_rough=mix(layer_rough,l_r,h_alpha);
 layer_relief=mix(layer_relief,l_rel,h_alpha);
 color=mix(color,tex,h_alpha);}
 // t2_3layer_batch_14 composite: `mul r0, r0, v0` with v0 = c0.x = 1.0 and
 // `mul_x2 r0, r0, r5`. There is no ambient term, no normal term and no scene
 // light: the lightmap is the only lighting, so terrain is never lit twice.
 let t_albedo_lin=select(color,to_linear(clamp(color,vec3<f32>(0.),vec3<f32>(1.))),lightmapped);
 let t_luma_dx=dpdx(apbr_luma(t_albedo_lin));
 let t_luma_dy=dpdy(apbr_luma(t_albedo_lin));
 let t_water_act=select(0.,1.,abs(camera.clip.y)>0.01 || camera.clip.x!=0.);
 if lightmapped {var t_lin=to_linear(clamp(color*baked*i.refraction.y,vec3<f32>(0.),vec3<f32>(1.)));if camera.lod.z>0.5 {apbr_frag_x=i.pos.x;apbr_pt_pos=camera.pbr_pt_pos;apbr_pt_col=camera.pbr_pt_col;var tp=apbr_unpack(camera.lod.z);if camera.fog_color.w>0.001 {tp.y=camera.fog_color.w;}let slope=1.-abs(normalize(i.normal).y);let t_edge=clamp(length(vec2<f32>(t_luma_dx,t_luma_dy))*2.5,0.,0.45);let t_cav=clamp((apbr_luma(t_albedo_lin)-0.28)*0.65,-0.35,0.22);let t_dist=length(camera.grass_eye.xyz-i.world);let t_sun=normalize(camera.sun.xyz);let t_dsh=1.-clamp(-dot(vec2<f32>(t_luma_dx,t_luma_dy),vec2<f32>(dot(wx,t_sun),dot(wy,t_sun)))*2.4*tp.y*(1.-smoothstep(18.,110.,t_dist)),0.,0.30);let t_lod=apbr_relief_lod(t_dist);let t_base_n=apbr_triplanar_macro_normal(i.normal,i.world,t_dist,tp.y*0.95);let t_n=apbr_bump_from_derivs(t_base_n,wx,wy,t_luma_dx,t_luma_dy,(layer_relief*1.45+slope*1.15)*tp.y*t_lod.z,t_dist);t_lin=apbr_shade_sculpt(t_lin,t_albedo_lin,i.normal,t_n,i.world,camera.grass_eye.xyz,camera.sun.xyz,camera.light.zww,camera.direction.w,camera.fog_color.rgb,camera.region_ambient.rgb,vec3<f32>(0.),1.,t_edge*0.35,t_edge,tp,camera.clip.x,t_water_act,layer_rough,0.14,0.,t_cav,t_dsh*t_seam_occ);}return vec4<f32>(terrain_pass_fog(t_lin,i.world,i.refraction.x),1.);}
 // Viewer-only fallback for a session with no authored pair (the client's
 // fixed-function paths, which this lane has not integrated). Registered gap.
 let light=camera.light.x+camera.light.y*max(dot(normalize(i.normal),normalize(camera.sun.xyz)),0.);
 var tf_lin=color*light*camera.light.zww;if camera.lod.z>0.5 {apbr_frag_x=i.pos.x;apbr_pt_pos=camera.pbr_pt_pos;apbr_pt_col=camera.pbr_pt_col;var tp=apbr_unpack(camera.lod.z);if camera.fog_color.w>0.001 {tp.y=camera.fog_color.w;}let slope=1.-abs(normalize(i.normal).y);let t_edge=clamp(length(vec2<f32>(t_luma_dx,t_luma_dy))*2.5,0.,0.45);let t_cav=clamp((apbr_luma(t_albedo_lin)-0.28)*0.65,-0.35,0.22);let t_dist=length(camera.grass_eye.xyz-i.world);let t_sun=normalize(camera.sun.xyz);let t_dsh=1.-clamp(-dot(vec2<f32>(t_luma_dx,t_luma_dy),vec2<f32>(dot(wx,t_sun),dot(wy,t_sun)))*2.4*tp.y*(1.-smoothstep(18.,110.,t_dist)),0.,0.30);let t_lod=apbr_relief_lod(t_dist);let t_base_n=apbr_triplanar_macro_normal(i.normal,i.world,t_dist,tp.y*0.95);let t_n=apbr_bump_from_derivs(t_base_n,wx,wy,t_luma_dx,t_luma_dy,(layer_relief*1.45+slope*1.15)*tp.y*t_lod.z,t_dist);tf_lin=apbr_shade_sculpt(tf_lin,t_albedo_lin,i.normal,t_n,i.world,camera.grass_eye.xyz,camera.sun.xyz,camera.light.zww,camera.direction.w,camera.fog_color.rgb,camera.region_ambient.rgb,vec3<f32>(0.),1.,t_edge*0.35,t_edge,tp,camera.clip.x,t_water_act,layer_rough,0.14,0.,t_cav,t_dsh*t_seam_occ);}
 return vec4<f32>(terrain_pass_fog(tf_lin,i.world,i.refraction.x),1.);
}
"#;
impl TerrainGpu {
    /// Clone the map-independent layouts/pipelines for the next map renderer.
    pub fn shared_pipelines(&self) -> std::sync::Arc<TerrainGpuShared> {
        std::sync::Arc::clone(&self.shared)
    }

    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        t: &Terrain,
        upload: &TerrainUpload,
        normal: &wgpu::Buffer,
        reflection: &wgpu::Buffer,
        stager_shared: std::sync::Arc<std::sync::Mutex<crate::terrain_upload::TextureStager>>,
        shared_pipelines: Option<std::sync::Arc<TerrainGpuShared>>,
    ) -> Result<Self, String> {
        let texture_array_pool = shared_pipelines
            .as_ref()
            .map(|shared| std::sync::Arc::clone(&shared.texture_array_pool))
            .unwrap_or_default();
        let m = &upload.materials;
        let mut stager = stager_shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if m.textures.is_empty() {
            return Err("terrain has no textures".into());
        }
        let masks_count = m
            .areas
            .iter()
            .map(|a| a.layers.len().saturating_sub(1))
            .sum::<usize>();
        // Native client masks are 256². A smaller diagnostic setting is useful
        // on software renderers with severely limited memory.
        let mask_side = if std::env::var_os("PW_SMALL_MASK_ATLAS").is_some() {
            128
        } else {
            256
        };
        let per_row = MASK_PAGE / mask_side;
        let per_page = per_row * per_row;
        // Keep authored BC1 blocks intact and convert DXT3 colour blocks to
        // BC1 exactly (terrain never samples DXT3 alpha). No RGB recompression,
        // mip regeneration, or downscaling; unusual shapes/formats use fallback.
        let native_groups: Vec<Option<usize>> = m
            .textures
            .iter()
            .map(|img| {
                crate::terrain_upload::native_group(
                    &img.source,
                    device
                        .features()
                        .contains(wgpu::Features::TEXTURE_COMPRESSION_BC),
                )
            })
            .collect();
        let mut native_counts = [0usize; 6];
        for group in native_groups.iter().flatten() {
            native_counts[*group] += 1;
        }
        let converted_dxt3 = m
            .textures
            .iter()
            .enumerate()
            .filter(|(index, image)| {
                native_groups[*index].is_some_and(|group| group < 3)
                    && matches!(
                        crate::terrain_sampling::parse_terrain_dds(&image.source)
                            .map(|info| info.format),
                        Ok(crate::terrain_sampling::DxtFormat::Dxt3)
                    )
            })
            .count();
        eprintln!(
            "Terrain native BC upload: {} textures; {} decoded fallback textures; {} exact DXT3-to-BC1 RGB conversions (authored resolution/mips retained)",
            native_counts.iter().sum::<usize>(),
            m.textures.len() - native_counts.iter().sum::<usize>(),
            converted_dxt3
        );
        let native_textures: Vec<_> = (0..6)
            .map(|group| {
                let side = if native_counts[group] == 0 {
                    4
                } else {
                    256u32 << (group % 3)
                };
                let format = if device
                    .features()
                    .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
                {
                    if group < 3 {
                        wgpu::TextureFormat::Bc1RgbaUnorm
                    } else {
                        wgpu::TextureFormat::Bc2RgbaUnorm
                    }
                } else {
                    wgpu::TextureFormat::Rgba8Unorm
                };
                terrain_texture_array(
                    device,
                    &texture_array_pool,
                    "authored compressed terrain",
                    TerrainTextureArrayKey {
                        format,
                        width: side,
                        height: side,
                        layers: native_counts[group].max(1) as u32,
                        mip_levels: side.ilog2() + 1,
                    },
                )
            })
            .collect();
        // Avoid upscaling every 256px source into a 512px array: preserve
        // client resolutions in two arrays and save substantial GPU memory.
        let count_small = m
            .textures
            .iter()
            .enumerate()
            .filter(|(i, t)| native_groups[*i].is_none() && t.w <= 256 && t.h <= 256)
            .count();
        // Fit one authored level into a square array slot.
        //
        // The archive census (P2.07) found only 256/512/1024 squares plus a single
        // 256x512 source, and every slot is at least as large as its level, so this
        // only ever enlarges. Nearest-neighbour keeps authored texel centres, which
        // is what the device's bilinear filter then interpolates; it is chosen over
        // a resampling filter so no new detail is invented and no authored texel is
        // averaged away. An off-square source keeps its aspect by mapping through
        // its own dimensions, exactly as the previous code did.
        let fit_level = |lvl: &crate::dxt::Level, slot: usize| -> Vec<u8> {
            let mut out = vec![0u8; slot * slot * 4];
            let (lw, lh) = (lvl.width as usize, lvl.height as usize);
            for y in 0..slot {
                let sy = y * lh / slot;
                for x in 0..slot {
                    let sx = x * lw / slot;
                    let si = (sy * lw + sx) * 4;
                    let di = (y * slot + x) * 4;
                    out[di..di + 4].copy_from_slice(&lvl.rgba[si..si + 4]);
                }
            }
            out
        };
        // Box-reduce a level only when the source has no authored level for that
        // slot (a single-level source, the `generates_mips` case).
        let box_half = |src: &[u8], next: usize| -> Vec<u8> {
            let side = next * 2;
            let mut out = vec![0u8; next * next * 4];
            for y in 0..next {
                for x in 0..next {
                    for k in 0..4 {
                        let a = src[((2 * y) * side + 2 * x) * 4 + k] as u32;
                        let b = src[((2 * y) * side + 2 * x + 1) * 4 + k] as u32;
                        let c = src[((2 * y + 1) * side + 2 * x) * 4 + k] as u32;
                        let d = src[((2 * y + 1) * side + 2 * x + 1) * 4 + k] as u32;
                        out[(y * next + x) * 4 + k] = ((a + b + c + d + 2) / 4) as u8;
                    }
                }
            }
            out
        };
        let count_large = m
            .textures
            .iter()
            .enumerate()
            .filter(|(i, t)| {
                native_groups[*i].is_none() && (t.w > 256 || t.h > 256) && t.w <= 512 && t.h <= 512
            })
            .count();
        let count_full =
            m.textures.len() - native_counts.iter().sum::<usize>() - count_small - count_large;
        if native_counts
            .iter()
            .copied()
            .chain([count_small, count_large, count_full])
            .any(|count| count > device.limits().max_texture_array_layers as usize)
        {
            return Err("GPU terrain texture array layer limit exceeded".into());
        }
        let create_array = |side: usize, count: usize| {
            let side = if count == 0 { 4 } else { side };
            terrain_texture_array(
                device,
                &texture_array_pool,
                "original terrain texture array",
                TerrainTextureArrayKey {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    width: side as u32,
                    height: side as u32,
                    layers: count.max(1) as u32,
                    mip_levels: side.ilog2() + 1,
                },
            )
        };
        let small_tex = create_array(256, count_small);
        let tex = create_array(TEX, count_large);
        let full_tex = create_array(1024, count_full);
        let mut tex_map = Vec::with_capacity(m.textures.len());
        let mut small_n = 0u32;
        let mut large_n = 0u32;
        let mut full_n = 0u32;
        let mut native_n = [0u32; 6];
        for (image_number, img) in m.textures.iter().enumerate() {
            if let Some(group) = native_groups[image_number] {
                let index = native_n[group];
                native_n[group] += 1;
                tex_map.push(index | ((group as u32 + 3) << 28));
                crate::terrain_upload::upload(
                    device,
                    queue,
                    &mut stager,
                    &native_textures[group],
                    &img.source,
                    index,
                )?;
                continue;
            }
            let (image, base_side, index, kind) = if img.w > 512 || img.h > 512 {
                let i = full_n;
                full_n += 1;
                (&full_tex, 1024, i, 2u32)
            } else if img.w > 256 || img.h > 256 {
                let i = large_n;
                large_n += 1;
                (&tex, TEX, i, 1u32)
            } else {
                let i = small_n;
                small_n += 1;
                (&small_tex, 256, i, 0u32)
            };
            tex_map.push(index | (kind << 28));
            // Copy the authored chain level by level. Level 0 is fitted into the
            // array slot; every later level is taken straight from the file, so the
            // client's authored reductions survive. The client uploads what the DDS
            // carries (`0x7f7ef1`) and only generates a chain when the source has a
            // single level, which is the `generates_mips` case below.
            let decoded = img.decode()?;
            let mut level: Cow<'_, [u8]> = if decoded[0].width as usize == base_side
                && decoded[0].height as usize == base_side
            {
                Cow::Borrowed(&decoded[0].rgba)
            } else {
                Cow::Owned(fit_level(&decoded[0], base_side))
            };
            let mut side = base_side;
            for mip in 0..=base_side.ilog2() {
                stager.write(
                    device,
                    queue,
                    image,
                    &level,
                    side * 4,
                    side,
                    mip,
                    wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: index,
                    },
                    wgpu::Extent3d {
                        width: side as u32,
                        height: side as u32,
                        depth_or_array_layers: 1,
                    },
                )?;
                if side <= 1 {
                    break;
                }
                let next = side / 2;
                level = match decoded.get(mip as usize + 1) {
                    // Authored level: use it as-is when it matches the slot size.
                    Some(authored)
                        if authored.width as usize == next && authored.height as usize == next =>
                    {
                        Cow::Borrowed(&authored.rgba)
                    }
                    Some(authored) => {
                        // Authored but non-square or smaller than the slot requests:
                        // fit it rather than silently box-filter it, and keep the
                        // authored reduction where the size already matches.
                        Cow::Owned(fit_level(authored, next))
                    }
                    None => Cow::Owned(box_half(&level, next)),
                };
                side = next;
            }
        }
        let masks = upload_masks(device, queue, &mut stager, m, &tex_map)?;
        let (lighttex, light_side, light_per_row, light_per_page, light_pages, availability) =
            load_lightmaps(device, queue, &mut stager, t, m, mask_side)?;
        stager.finish(device, queue);
        drop(stager);
        let settings = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("terrain world settings"),
                contents: bytemuck::bytes_of(&Settings {
                    params: [
                        m.width as f32,
                        m.height as f32,
                        m.spacing,
                        m.mask_grid as f32,
                    ],
                    areas: [
                        m.areas_x as u32,
                        mask_side as u32,
                        per_row as u32,
                        per_page as u32,
                    ],
                    light: [
                        light_side as u32,
                        light_per_row as u32,
                        light_per_page as u32,
                        light_pages as u32,
                    ],
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            }),
            crate::mem_stats::Category::Other,
        );
        let tv = tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            usage: None,
            ..Default::default()
        });
        let small_view = small_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            usage: None,
            ..Default::default()
        });
        let full_view = full_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            usage: None,
            ..Default::default()
        });
        let native_views: Vec<_> = native_textures
            .iter()
            .map(|t| {
                t.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2Array),
                    usage: None,
                    ..Default::default()
                })
            })
            .collect();
        let light_view = lighttex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            usage: None,
            ..Default::default()
        });
        // These are repeating colour-layer UVs, not mask-stage coordinates.
        // Mirroring the colour lookup invents a conspicuous 2x2 reflected
        // pattern in rock/grass detail. Keep authored mips but wrap the colour
        // sources, matching the CPU sampler and the colour-layer shader lane.
        let sampler = shared_pipelines
            .as_ref()
            .map(|shared| std::sync::Arc::clone(&shared.sampler))
            .unwrap_or_else(|| std::sync::Arc::new(crate::terrain_upload::color_sampler(device)));
        // The mask/lightmap atlas is a packed page grid, not a tiled texture:
        // the fragment shader already clamps each tile's local UV to half a
        // Terrain masks now decode their packed R8 byte stream and perform the
        // same clamp-to-edge bilinear interpolation in WGSL. This sampler stays
        // for authored terrain lightmaps, which retain the original atlas path.
        let mask_sampler = shared_pipelines
            .as_ref()
            .map(|shared| std::sync::Arc::clone(&shared.mask_sampler))
            .unwrap_or_else(|| {
                std::sync::Arc::new(device.create_sampler(&wgpu::SamplerDescriptor {
                    address_mode_u: wgpu::AddressMode::ClampToEdge,
                    address_mode_v: wgpu::AddressMode::ClampToEdge,
                    mag_filter: wgpu::FilterMode::Linear,
                    min_filter: wgpu::FilterMode::Linear,
                    mipmap_filter: wgpu::MipmapFilterMode::Nearest,
                    anisotropy_clamp: 1,
                    ..Default::default()
                }))
            });
        // Share the exact terrain day/night lightmap texture with grass.  The
        // client's grassrender.txt modulates grass by these two maps, not a
        // separate procedural directional light.
        let grass_light_layout = shared_pipelines
            .as_ref()
            .map(|shared| std::sync::Arc::clone(&shared.grass_light_layout))
            .unwrap_or_else(|| {
                std::sync::Arc::new(device.create_bind_group_layout(
                    &wgpu::BindGroupLayoutDescriptor {
                        label: Some("grass terrain lightmap layout"),
                        entries: &[
                            buf(
                                0,
                                wgpu::ShaderStages::FRAGMENT,
                                wgpu::BufferBindingType::Uniform,
                            ),
                            texture(1),
                            sam(2),
                            buf(
                                3,
                                wgpu::ShaderStages::FRAGMENT,
                                wgpu::BufferBindingType::Storage { read_only: true },
                            ),
                        ],
                    },
                ))
            });
        let availability = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("authored terrain lightmap availability for grass"),
                contents: bytemuck::cast_slice(&availability),
                usage: wgpu::BufferUsages::STORAGE,
            }),
            crate::mem_stats::Category::Other,
        );
        let grass_light_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("grass terrain day/night lightmaps"),
            layout: &grass_light_layout,
            entries: &[
                entry(0, settings.as_entire_binding()),
                entry(1, wgpu::BindingResource::TextureView(&light_view)),
                entry(2, wgpu::BindingResource::Sampler(&mask_sampler)),
                entry(3, availability.as_entire_binding()),
            ],
        });
        let layout = shared_pipelines
            .as_ref()
            .map(|shared| std::sync::Arc::clone(&shared.layout))
            .unwrap_or_else(|| {
                std::sync::Arc::new(device.create_bind_group_layout(
                    &wgpu::BindGroupLayoutDescriptor {
                        label: Some("terrain material layout"),
                        entries: &[
                            buf(
                                0,
                                wgpu::ShaderStages::VERTEX_FRAGMENT,
                                wgpu::BufferBindingType::Uniform,
                            ),
                            buf(
                                1,
                                wgpu::ShaderStages::FRAGMENT,
                                wgpu::BufferBindingType::Uniform,
                            ),
                            texture(2),
                            texture(8),
                            texture(9),
                            texture(10),
                            texture(11),
                            texture(12),
                            texture(13),
                            texture(14),
                            texture(15),
                            texture(16),
                            sam(3),
                            texture(4),
                            sam(5),
                            buf(
                                6,
                                wgpu::ShaderStages::FRAGMENT,
                                wgpu::BufferBindingType::Storage { read_only: true },
                            ),
                            buf(
                                7,
                                wgpu::ShaderStages::FRAGMENT,
                                wgpu::BufferBindingType::Storage { read_only: true },
                            ),
                            buf(
                                17,
                                wgpu::ShaderStages::FRAGMENT,
                                wgpu::BufferBindingType::Storage { read_only: true },
                            ),
                            buf(
                                18,
                                wgpu::ShaderStages::FRAGMENT,
                                wgpu::BufferBindingType::Storage { read_only: true },
                            ),
                        ],
                    },
                ))
            });
        let lighttex = std::sync::Arc::new(lighttex);
        let mut tracked_textures = native_textures;
        tracked_textures.push(small_tex);
        tracked_textures.push(tex);
        tracked_textures.push(full_tex);
        tracked_textures.push(lighttex);
        let resources = MaterialBindings {
            layout,
            settings,
            _textures: tracked_textures,
            tv,
            small_view,
            full_view,
            native_views,
            light_view,
            sampler: std::sync::Arc::clone(&sampler),
            mask_sampler: std::sync::Arc::clone(&mask_sampler),
        };
        let normal_bind = resources.bind(device, normal, &masks);
        let reflect_bind = resources.bind(device, reflection, &masks);
        let shared = if let Some(shared) = shared_pipelines {
            shared
        } else {
            let shader_src = crate::auto_pbr::compose(SHADER);
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("layered terrain GPU shader"),
                source: wgpu::ShaderSource::Wgsl(shader_src.into()),
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("terrain pipeline"),
                bind_group_layouts: &[Some(&resources.layout)],
                immediate_size: 0,
            });
            // Variant selection and pass state come from the recovered native
            // switch (`src/terrain_shading.rs`, 0x7c1450) instead of being restated
            // here. `Caps::default()` is the stock 1.4.2 state: a device with a pixel
            // pipeline and neither terrain-env mode flag set, i.e. `Variant::Batch3Layer`.
            let variant =
                crate::terrain_shading::select(crate::terrain_shading::Caps::default())
                    .map_err(|e| format!("terrain variant {e:?} is unreachable in the client"))?;
            debug_assert_eq!(variant, crate::terrain_shading::Variant::Batch3Layer);
            let state = crate::terrain_shading::pass_state(variant);
            // 0x7cd789 pushes D3DCULL_NONE (1); the state type keeps the restored
            // value explicit so the mapping cannot drift silently.
            debug_assert!(matches!(state.cull, crate::terrain_shading::Cull::None));
            // Both the near and the far pipeline are built from this one state
            // record, so the far path cannot drift back to a restated guess. The
            // match is exhaustive over `Cull` on purpose: adding a second native
            // cull mode has to fail to compile here instead of silently keeping no
            // culling.
            let cull_mode = match state.cull {
                crate::terrain_shading::Cull::None => None,
            };
            let primitive_state = || wgpu::PrimitiveState {
                cull_mode,
                ..Default::default()
            };
            let colour_targets = || {
                [Some(wgpu::ColorTargetState {
                    format,
                    // ALPHABLENDENABLE is never called for terrain (0x77a290 has no
                    // caller in 0x7c1400-0x7d3fff), so terrain is opaque.
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })]
            };
            let depth_state = || wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(state.z_write),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            };
            let targets = colour_targets();
            const ATTR: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x2,3=>Float32x4,4=>Float32];
            let pipeline_cache = crate::modules::raywatcher::pipeline_cache(device);
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("layered terrain"),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs"),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<Vertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &ATTR,
                    })],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs"),
                    targets: &targets,
                    compilation_options: Default::default(),
                }),
                primitive: primitive_state(),
                depth_stencil: Some(depth_state()),
                multisample: Default::default(),
                multiview_mask: None,
                cache: pipeline_cache.as_ref(),
            });
            const FAR_ATTR: [wgpu::VertexAttribute; 2] =
                wgpu::vertex_attr_array![0=>Float32x3,1=>Snorm8x4];
            let far_targets = colour_targets();
            let far_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("layered terrain"),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_far"),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<FarVertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &FAR_ATTR,
                    })],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs"),
                    targets: &far_targets,
                    compilation_options: Default::default(),
                }),
                primitive: primitive_state(),
                depth_stencil: Some(depth_state()),
                multisample: Default::default(),
                multiview_mask: None,
                cache: pipeline_cache.as_ref(),
            });

            let cull_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("terrain block GPU culling shader"),
                source: wgpu::ShaderSource::Wgsl(TERRAIN_CULL_SHADER.into()),
            });
            let cull_layout = std::sync::Arc::new(device.create_bind_group_layout(
                &wgpu::BindGroupLayoutDescriptor {
                    label: Some("terrain block GPU culling bindings"),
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
                                ty: wgpu::BufferBindingType::Uniform,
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
                    ],
                },
            ));
            let cull_pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("terrain block GPU culling pipeline layout"),
                    bind_group_layouts: &[Some(&cull_layout)],
                    immediate_size: 0,
                });
            let cull_clear_pipeline = std::sync::Arc::new(device.create_compute_pipeline(
                &wgpu::ComputePipelineDescriptor {
                    label: Some("clear terrain indirect command buffer"),
                    layout: Some(&cull_pipeline_layout),
                    module: &cull_shader,
                    entry_point: Some("clear"),
                    compilation_options: Default::default(),
                    cache: pipeline_cache.as_ref(),
                },
            ));
            let cull_pipeline = std::sync::Arc::new(device.create_compute_pipeline(
                &wgpu::ComputePipelineDescriptor {
                    label: Some("compact visible terrain block commands"),
                    layout: Some(&cull_pipeline_layout),
                    module: &cull_shader,
                    entry_point: Some("cull"),
                    compilation_options: Default::default(),
                    cache: pipeline_cache.as_ref(),
                },
            ));
            crate::modules::raywatcher::save_pipeline_cache(pipeline_cache.as_ref());
            std::sync::Arc::new(TerrainGpuShared {
                layout: std::sync::Arc::clone(&resources.layout),
                grass_light_layout: std::sync::Arc::clone(&grass_light_layout),
                pipeline: std::sync::Arc::new(pipeline),
                far_pipeline: std::sync::Arc::new(far_pipeline),
                sampler: std::sync::Arc::clone(&sampler),
                mask_sampler: std::sync::Arc::clone(&mask_sampler),
                texture_array_pool: std::sync::Arc::clone(&texture_array_pool),
                cull_layout,
                cull_clear_pipeline,
                cull_pipeline,
            })
        };
        let pipeline = std::sync::Arc::clone(&shared.pipeline);
        let far_pipeline = std::sync::Arc::clone(&shared.far_pipeline);
        let far = upload.far.as_ref().map(|mesh| FarGpu::upload(device, mesh));
        eprintln!(
            "Terrain residency: {} masks, {:.2} mask GPU MiB (packed pixels + descriptors + palettes), {} far indices",
            masks_count,
            masks.bytes as f64 / (1024.0 * 1024.0),
            far.as_ref().map_or(0, |mesh| mesh.count)
        );
        // Start with room for a typical view's runs; `prepare_runs` grows them.
        let run_args = |label| {
            crate::mem_stats::TrackedGpuBuffer::new(
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: 256 * crate::indirect_args::DRAW_ARGS,
                    usage: wgpu::BufferUsages::INDIRECT
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }),
                crate::mem_stats::Category::Other,
            )
        };
        let cull_span_buffer = || {
            crate::mem_stats::TrackedGpuBuffer::new(
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("terrain culling span bounds"),
                    size: 256 * std::mem::size_of::<TerrainCullSpan>() as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                crate::mem_stats::Category::Other,
            )
        };
        let cull_uniform = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("terrain culling view matrix"),
                size: std::mem::size_of::<TerrainCullUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            crate::mem_stats::Category::Other,
        );
        let cull_counter = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("terrain culling compacted command counter"),
                size: std::mem::size_of::<u32>() as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            crate::mem_stats::Category::Other,
        );
        let cull_uniform_stride =
            (std::mem::size_of::<TerrainCullUniform>() as u64).next_multiple_of(256);
        let near_cull_staging = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("near terrain culling uniform staging ring"),
                size: cull_uniform_stride * 16,
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            crate::mem_stats::Category::Other,
        );
        let far_cull_staging = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("far terrain culling uniform staging ring"),
                size: cull_uniform_stride * 16,
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            crate::mem_stats::Category::Other,
        );
        let far_cull_spans = cull_span_buffer();
        let far_cull_uniform = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("far terrain culling view matrix"),
                size: std::mem::size_of::<TerrainCullUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            crate::mem_stats::Category::Other,
        );
        let far_cull_counter = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("far terrain culling compacted command counter"),
                size: std::mem::size_of::<u32>() as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            crate::mem_stats::Category::Other,
        );
        let mut terrain_gpu = Self {
            pipeline,
            far_pipeline,
            shared,
            bind: normal_bind,
            reflect_bind,
            far,
            near_arena: TerrainBlockArena::new(device, TERRAIN_ARENA_INITIAL_SLOTS),
            resources,
            tex_map,
            mask_bytes: masks.bytes,
            grass_light_layout,
            grass_light_bind,
            near_args: run_args("terrain near run args"),
            far_args: run_args("terrain far run args"),
            stager: stager_shared,
            _availability: availability,
            near_capacity: 256,
            far_capacity: 256,
            near_records: 0,
            far_records: 0,
            multi_draw: crate::indirect_args::multi_draw(device),
            gpu_culled_near: false,
            gpu_culled_far: false,
            near_cull_spans: cull_span_buffer(),
            near_cull_uniform: cull_uniform,
            near_cull_staging,
            near_cull_stage_slot: 0,
            last_near_cull_matrix: None,
            near_cull_counter: cull_counter,
            near_cull_capacity: 256,
            near_cull_span_count: 0,
            near_cull_bind: None,
            far_cull_spans,
            far_cull_uniform,
            far_cull_staging,
            far_cull_stage_slot: 0,
            last_far_cull_matrix: None,
            far_cull_counter,
            far_cull_capacity: 256,
            far_cull_span_count: 0,
            far_cull_bind: None,
            far_cull_scratch: Vec::with_capacity(256),
            cull_span_scratch: Vec::with_capacity(256),
            scratch_records: Vec::new(),
            last_near_runs: Vec::new(),
            last_far_runs: Vec::new(),
        };
        Ok(terrain_gpu)
    }
    /// Refresh stable GPU slots for the resident terrain blocks. Blocks whose
    /// geometry fingerprint is unchanged retain their slot and upload no bytes.
    pub fn update_block_arena(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        blocks: &[crate::terrain_residency::BlockSnapshot],
    ) -> Result<(usize, usize, Vec<crate::terrain_residency::Span>), String> {
        let result = self.near_arena.update(device, queue, blocks);
        result
    }

    /// Upload immutable per-block culling bounds when terrain residency changes.
    /// The camera matrix is the only per-view input; span bounds and draw slots
    /// remain unchanged between mesh updates.
    pub fn update_cull_spans(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        spans: &[crate::terrain_residency::Span],
    ) {
        let count = spans.len();
        if count > self.near_capacity as usize {
            self.near_capacity = (count as u32).next_power_of_two();
            self.near_args = crate::mem_stats::TrackedGpuBuffer::new(
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("terrain near run args"),
                    size: self.near_capacity as u64 * crate::indirect_args::DRAW_ARGS,
                    usage: wgpu::BufferUsages::INDIRECT
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }),
                crate::mem_stats::Category::Other,
            );
        }
        if count > self.near_cull_capacity as usize {
            self.near_cull_capacity = (count as u32).next_power_of_two();
            self.near_cull_spans = crate::mem_stats::TrackedGpuBuffer::new(
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("terrain culling span bounds"),
                    size: self.near_cull_capacity as u64
                        * std::mem::size_of::<TerrainCullSpan>() as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                crate::mem_stats::Category::Other,
            );
        }

        self.cull_span_scratch = terrain_cull_spans(spans);
        if !self.cull_span_scratch.is_empty() {
            queue.write_buffer(
                &self.near_cull_spans,
                0,
                bytemuck::cast_slice(&self.cull_span_scratch),
            );
            self.near_cull_bind = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("terrain GPU culling resources"),
                layout: &self.shared.cull_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.near_cull_spans.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.near_cull_uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.near_args.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.near_cull_counter.as_entire_binding(),
                    },
                ],
            }));
        } else {
            self.near_cull_bind = None;
        }
        self.near_cull_span_count = count as u32;
        self.last_near_cull_matrix = None;

        // The far mesh's patches share one vertex/index buffer, so their
        // indirect records use base_vertex=0. Cache their bounds and binding
        // once per residency update just like the near block arena.
        let far_spans = self
            .far
            .as_ref()
            .map_or(&[][..], |far| far.spans.as_slice());
        let far_count = far_spans.len();
        if far_count > self.far_capacity as usize {
            self.far_capacity = (far_count as u32).next_power_of_two();
            self.far_args = crate::mem_stats::TrackedGpuBuffer::new(
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("terrain far run args"),
                    size: self.far_capacity as u64 * crate::indirect_args::DRAW_ARGS,
                    usage: wgpu::BufferUsages::INDIRECT
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }),
                crate::mem_stats::Category::Other,
            );
        }
        if far_count > self.far_cull_capacity as usize {
            self.far_cull_capacity = (far_count as u32).next_power_of_two();
            self.far_cull_spans = crate::mem_stats::TrackedGpuBuffer::new(
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("far terrain culling span bounds"),
                    size: self.far_cull_capacity as u64
                        * std::mem::size_of::<TerrainCullSpan>() as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                crate::mem_stats::Category::Other,
            );
        }
        self.far_cull_scratch = terrain_cull_spans(far_spans);
        if !self.far_cull_scratch.is_empty() {
            queue.write_buffer(
                &self.far_cull_spans,
                0,
                bytemuck::cast_slice(&self.far_cull_scratch),
            );
            self.far_cull_bind = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("far terrain GPU culling resources"),
                layout: &self.shared.cull_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.far_cull_spans.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.far_cull_uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.far_args.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.far_cull_counter.as_entire_binding(),
                    },
                ],
            }));
        } else {
            self.far_cull_bind = None;
        }
        self.far_cull_span_count = far_count as u32;
        self.last_far_cull_matrix = None;
    }

    /// Whether this adapter and the persisted environment switch select the
    /// GPU near-terrain culler. The process environment is read only once.
    pub fn gpu_culling_enabled(&self) -> bool {
        self.multi_draw && gpu_terrain_culling_requested()
    }

    /// Buffers used by the terrain shader and the water-edge pass.
    pub fn near_mesh(&self) -> (&wgpu::Buffer, &wgpu::Buffer, u32) {
        self.near_arena.mesh()
    }

    pub fn residency_label(&self) -> String {
        let far_bytes = self
            .far
            .as_ref()
            .map_or(0, |far| far.vertex.size() + far.index.size());
        format!(
            "Terrain: {}; blend masks {:.1} MiB; far geometry {:.1} MiB",
            if self.far.is_none() {
                "native cutoff"
            } else {
                "full extent"
            },
            self.mask_bytes as f64 / 1048576.,
            far_bytes as f64 / 1048576.
        )
    }
    /// Number of spans the far-mesh visibility pass would inspect.
    /// Used to avoid spawning worker threads when either cull is trivial.
    pub fn far_span_count(&self) -> usize {
        self.far.as_ref().map_or(0, |far| far.spans.len())
    }

    /// The far mesh's visible runs into a caller-owned buffer: the draw path
    /// asks for this once per view on every frame.
    pub fn visible_far_runs_into(&self, matrix: glam::Mat4, out: &mut Vec<(u32, u32)>) {
        match &self.far {
            Some(far) => crate::terrain_residency::visible_runs_into(&far.spans, matrix, out),
            None => out.clear(),
        }
    }
    pub fn visible_far_runs_rect_into(
        &self,
        matrix: glam::Mat4,
        rect: [f32; 4],
        out: &mut Vec<(u32, u32)>,
    ) {
        match &self.far {
            Some(far) => {
                crate::terrain_residency::visible_runs_rect_into(&far.spans, matrix, rect, out)
            }
            None => out.clear(),
        }
    }
    pub fn edge_mesh(&self) -> Option<(&wgpu::Buffer, &wgpu::Buffer, u32)> {
        self.far
            .as_ref()
            .map(|far| (&*far.vertex, &*far.index, far.count))
    }
    pub fn update_residency(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        normal: &wgpu::Buffer,
        reflection: &wgpu::Buffer,
        upload: &TerrainUpload,
    ) -> Result<(), String> {
        let mut stager = self
            .stager
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let masks = upload_masks(device, queue, &mut stager, &upload.materials, &self.tex_map)?;
        stager.finish(device, queue);
        self.mask_bytes = masks.bytes;
        self.bind = self.resources.bind(device, normal, &masks);
        self.reflect_bind = self.resources.bind(device, reflection, &masks);
        self.far = upload.far.as_ref().map(|mesh| FarGpu::upload(device, mesh));
        self.last_near_runs.clear();
        self.last_far_runs.clear();
        drop(stager);
        Ok(())
    }
    /// `runs` is the per-view visibility result (`block+0x74`): `None` draws the
    /// whole window mesh, `Some` submits only the ranges the view kept.
    /// Upload one indirect record per visible run for this view.
    ///
    /// The run list is what the block walk produces every frame; turning it into
    /// records costs a few hundred bytes of upload and lets the whole terrain go
    /// out as one call per mesh instead of one call per run. Called before the
    /// passes; `draw` falls back to the per-run loop if it was not called with
    /// the same list.
    pub fn prepare_runs(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        runs: Option<&[(u32, u32)]>,
        far_runs: Option<&[(u32, u32)]>,
    ) {
        if let Some(runs) = runs {
            self.gpu_culled_near = false;
            self.last_near_cull_matrix = None;
            self.near_records = runs.len() as u32;
            if self.last_near_runs.as_slice() != runs {
                self.last_near_runs.clear();
                self.last_near_runs.extend_from_slice(runs);
                self.near_records = Self::upload_runs(
                    device,
                    queue,
                    &mut self.near_args,
                    &mut self.near_capacity,
                    &mut self.scratch_records,
                    "terrain near run args",
                    runs,
                    Some(TERRAIN_BLOCK_VERTEX_CAPACITY),
                );
            }
        } else {
            self.last_near_runs.clear();
            self.near_records = 0;
            self.gpu_culled_near = false;
        }
        if let Some(far_runs) = far_runs {
            self.gpu_culled_far = false;
            self.last_far_cull_matrix = None;
            if self.last_far_runs.as_slice() != far_runs {
                self.last_far_runs.clear();
                self.last_far_runs.extend_from_slice(far_runs);
                self.far_records = Self::upload_runs(
                    device,
                    queue,
                    &mut self.far_args,
                    &mut self.far_capacity,
                    &mut self.scratch_records,
                    "terrain far run args",
                    far_runs,
                    None,
                );
            }
        } else {
            self.last_far_runs.clear();
            self.far_records = 0;
            self.gpu_culled_far = false;
        }
    }
    fn upload_runs(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        buffer: &mut crate::mem_stats::TrackedGpuBuffer,
        capacity: &mut u32,
        scratch: &mut Vec<crate::indirect_args::DrawIndexedArgs>,
        label: &str,
        runs: &[(u32, u32)],
        base_vertex_stride: Option<usize>,
    ) -> u32 {
        if runs.is_empty() {
            return 0;
        }
        let records = runs.len() as u32;
        if records > *capacity {
            *capacity = records.next_power_of_two();
            *buffer = crate::mem_stats::TrackedGpuBuffer::new(
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(label),
                    size: *capacity as u64 * crate::indirect_args::DRAW_ARGS,
                    usage: wgpu::BufferUsages::INDIRECT
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }),
                crate::mem_stats::Category::Other,
            );
        }
        scratch.clear();
        scratch.extend(runs.iter().map(|&(start, count)| {
            let mut command = crate::indirect_args::record(start..start + count, 0..1);
            if let Some(stride) = base_vertex_stride {
                command.base_vertex = terrain_base_vertex(start, stride);
            }
            command
        }));
        queue.write_buffer(buffer, 0, bytemuck::cast_slice(scratch));
        records
    }
    /// GPU frustum culling for the near block arena. The two compute passes
    /// first clear the fixed command list and then atomically compact visible
    /// block commands. A fixed-size multi-draw is safe because unused commands
    /// remain zero-index draws; adapters without multi-draw keep the CPU path.
    pub fn prepare_gpu_culled_near(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        spans: &[crate::terrain_residency::Span],
        matrix: glam::Mat4,
    ) -> bool {
        let enabled = self.gpu_culling_enabled();
        if !enabled {
            self.gpu_culled_near = false;
            return false;
        }
        if spans.is_empty() {
            self.near_records = 0;
            self.gpu_culled_near = true;
            return true;
        }

        let count = self.near_cull_span_count as usize;
        debug_assert_eq!(
            spans.len(),
            count,
            "terrain cull spans must be refreshed with each residency update"
        );
        if count == 0 {
            self.near_records = 0;
            self.gpu_culled_near = true;
            return true;
        }
        let matrix_arr = matrix.to_cols_array_2d();
        if self.gpu_culled_near && self.last_near_cull_matrix == Some(matrix_arr) {
            return true;
        }
        let uniform = TerrainCullUniform {
            matrix: matrix_arr,
            params: [count as u32, 0, 0, 0],
        };
        let uniform_size = std::mem::size_of::<TerrainCullUniform>() as u64;
        let uniform_stride = uniform_size.next_multiple_of(256);
        let stage_offset = (self.near_cull_stage_slot % 16) as u64 * uniform_stride;
        self.near_cull_stage_slot = self.near_cull_stage_slot.wrapping_add(1);
        queue.write_buffer(
            &self.near_cull_staging,
            stage_offset,
            bytemuck::bytes_of(&uniform),
        );
        encoder.copy_buffer_to_buffer(
            &self.near_cull_staging,
            stage_offset,
            &self.near_cull_uniform,
            0,
            uniform_size,
        );

        let Some(bind) = self.near_cull_bind.as_ref() else {
            self.gpu_culled_near = false;
            return false;
        };
        let workgroups = count.div_ceil(64) as u32;
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("clear terrain indirect commands"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.shared.cull_clear_pipeline);
            pass.set_bind_group(0, Some(bind), &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("compact visible terrain blocks"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.shared.cull_pipeline);
            pass.set_bind_group(0, Some(bind), &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        self.near_records = count as u32;
        self.gpu_culled_near = true;
        self.last_near_cull_matrix = Some(matrix_arr);
        true
    }

    /// GPU frustum culling for the far-world patches. The same conservative
    /// AABB plane test as the near-block path writes one indirect record per
    /// visible patch; no far-span traversal or draw-record packing runs on CPU.
    pub fn prepare_gpu_culled_far(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        matrix: glam::Mat4,
    ) -> bool {
        if !self.gpu_culling_enabled() {
            self.gpu_culled_far = false;
            return false;
        }
        let count = self.far_cull_span_count as usize;
        if count == 0 {
            self.far_records = 0;
            self.gpu_culled_far = true;
            return true;
        }
        let matrix_arr = matrix.to_cols_array_2d();
        if self.gpu_culled_far && self.last_far_cull_matrix == Some(matrix_arr) {
            return true;
        }
        let uniform = TerrainCullUniform {
            matrix: matrix_arr,
            params: [count as u32, 0, 0, 0],
        };
        let uniform_size = std::mem::size_of::<TerrainCullUniform>() as u64;
        let uniform_stride = uniform_size.next_multiple_of(256);
        let stage_offset = (self.far_cull_stage_slot % 16) as u64 * uniform_stride;
        self.far_cull_stage_slot = self.far_cull_stage_slot.wrapping_add(1);
        queue.write_buffer(
            &self.far_cull_staging,
            stage_offset,
            bytemuck::bytes_of(&uniform),
        );
        encoder.copy_buffer_to_buffer(
            &self.far_cull_staging,
            stage_offset,
            &self.far_cull_uniform,
            0,
            uniform_size,
        );
        let Some(bind) = self.far_cull_bind.as_ref() else {
            self.gpu_culled_far = false;
            return false;
        };
        let workgroups = count.div_ceil(64) as u32;
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("clear far terrain indirect commands"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.shared.cull_clear_pipeline);
            pass.set_bind_group(0, Some(bind), &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("compact visible far terrain patches"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.shared.cull_pipeline);
            pass.set_bind_group(0, Some(bind), &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        self.far_records = count as u32;
        self.gpu_culled_far = true;
        self.last_far_cull_matrix = Some(matrix_arr);
        true
    }

    pub fn draw<'a>(
        &'a self,
        p: &mut wgpu::RenderPass<'a>,
        reflected: bool,
        runs: Option<&[(u32, u32)]>,
        far_runs: Option<&[(u32, u32)]>,
    ) {
        let mut draw_calls = 0u64;
        let bind = if reflected {
            &self.reflect_bind
        } else {
            &self.bind
        };
        if let Some(far) = &self.far {
            let has_gpu_draws = self.gpu_culled_far && self.far_records > 0;
            let has_cpu_draws =
                !self.gpu_culled_far && (far_runs.is_none() || self.far_records > 0);
            if has_gpu_draws || has_cpu_draws {
                p.set_pipeline(&self.far_pipeline);
                p.set_bind_group(0, Some(bind), &[]);
                p.set_vertex_buffer(0, far.vertex.slice(..));
                p.set_index_buffer(far.index.slice(..), wgpu::IndexFormat::Uint32);
                if self.gpu_culled_far {
                    draw_calls += 1;
                    p.multi_draw_indexed_indirect(&self.far_args, 0, self.far_records);
                } else {
                    match far_runs {
                        Some(runs) => {
                            if can_multi_draw(self.multi_draw, self.far_records, runs) {
                                draw_calls += 1;
                                p.multi_draw_indexed_indirect(&self.far_args, 0, self.far_records);
                            } else {
                                for &(start, count) in runs {
                                    draw_calls += 1;
                                    p.draw_indexed(start..start + count, 0, 0..1);
                                }
                            }
                        }
                        None => {
                            draw_calls += 1;
                            p.draw_indexed(0..far.count, 0, 0..1);
                        }
                    }
                }
            }
        }
        if (runs.is_none() && !self.near_arena.resident.is_empty()) || self.near_records > 0 {
            p.set_pipeline(&self.pipeline);
            p.set_bind_group(0, Some(bind), &[]);
            p.set_vertex_buffer(0, self.near_arena.vertex.slice(..));
            p.set_index_buffer(self.near_arena.index.slice(..), wgpu::IndexFormat::Uint32);
            match runs {
                Some(runs) => {
                    if self.gpu_culled_near && self.multi_draw {
                        draw_calls += 1;
                        p.multi_draw_indexed_indirect(&self.near_args, 0, self.near_records);
                    } else if can_multi_draw(self.multi_draw, self.near_records, runs) {
                        draw_calls += 1;
                        p.multi_draw_indexed_indirect(&self.near_args, 0, self.near_records);
                    } else {
                        for &(start, count) in runs {
                            let base_vertex =
                                terrain_base_vertex(start, TERRAIN_BLOCK_VERTEX_CAPACITY);
                            draw_calls += 1;
                            p.draw_indexed(start..start + count, base_vertex, 0..1);
                        }
                    }
                }
                // Arena-backed draws always provide explicit per-block runs.
                None => {}
            }
        }
        crate::perf_timing::terrain_draw_calls(draw_calls);
    }
}

impl Drop for TerrainGpu {
    fn drop(&mut self) {
        for texture in self.resources._textures.drain(..) {
            let size = texture.size();
            let key = TerrainTextureArrayKey {
                format: texture.format(),
                width: size.width,
                height: size.height,
                layers: size.depth_or_array_layers,
                mip_levels: texture.mip_level_count(),
            };
            self.shared.texture_array_pool.recycle(key, texture);
        }
    }
}
fn terrain_base_vertex(index_start: u32, vertex_stride: usize) -> i32 {
    let slot = index_start as usize / TERRAIN_BLOCK_INDEX_CAPACITY;
    (slot * vertex_stride) as i32
}

/// Base vertex for an index range in the persistent near-terrain block arena.
/// Near water-edge rendering must use the same slot offset as the terrain pass.
pub(crate) fn near_terrain_base_vertex(index_start: u32) -> i32 {
    terrain_base_vertex(index_start, TERRAIN_BLOCK_VERTEX_CAPACITY)
}

#[cfg(test)]
mod terrain_base_vertex_tests {
    use super::*;

    #[test]
    fn each_fixed_index_slot_selects_its_matching_vertex_slot() {
        assert_eq!(terrain_base_vertex(0, TERRAIN_BLOCK_VERTEX_CAPACITY), 0);
        assert_eq!(
            terrain_base_vertex(
                TERRAIN_BLOCK_INDEX_CAPACITY as u32,
                TERRAIN_BLOCK_VERTEX_CAPACITY
            ),
            TERRAIN_BLOCK_VERTEX_CAPACITY as i32
        );
        assert_eq!(
            terrain_base_vertex(
                (3 * TERRAIN_BLOCK_INDEX_CAPACITY) as u32,
                TERRAIN_BLOCK_VERTEX_CAPACITY
            ),
            (3 * TERRAIN_BLOCK_VERTEX_CAPACITY) as i32
        );
        assert_eq!(near_terrain_base_vertex(0), 0);
        assert_eq!(
            near_terrain_base_vertex(TERRAIN_BLOCK_INDEX_CAPACITY as u32),
            TERRAIN_BLOCK_VERTEX_CAPACITY as i32
        );
        assert_eq!(
            near_terrain_base_vertex((3 * TERRAIN_BLOCK_INDEX_CAPACITY) as u32),
            (3 * TERRAIN_BLOCK_VERTEX_CAPACITY) as i32
        );
    }
}

/// The single-call path is only taken for the exact list that was uploaded;
/// anything else uses the per-run loop, so a caller that forgets
/// `prepare_runs` still draws exactly what it asked for.
fn can_multi_draw(multi_draw: bool, records: u32, runs: &[(u32, u32)]) -> bool {
    multi_draw && records > 0 && records as usize == runs.len()
}
/// One record per run: the same index range and a single instance, which is
/// what `draw_indexed(start..start + count, 0, 0..1)` asks for.
#[allow(dead_code)]
fn run_records(runs: &[(u32, u32)]) -> Vec<crate::indirect_args::DrawIndexedArgs> {
    runs.iter()
        .map(|&(start, count)| crate::indirect_args::record(start..start + count, 0..1))
        .collect()
}

/// Resample using the old nearest-neighbour rule before measuring distinct
/// values. Packing therefore describes exactly the bytes the prior R8 atlas
/// would have uploaded, rather than the higher-resolution archive payload.
fn resample_mask(
    decoded: &[u8],
    source_side: usize,
    target_side: usize,
) -> Result<Vec<u8>, String> {
    if source_side == 0
        || target_side == 0
        || decoded.len()
            != source_side
                .checked_mul(source_side)
                .ok_or("mask source size overflow")?
    {
        return Err("invalid decoded terrain mask dimensions".into());
    }
    let mut values = vec![0u8; target_side * target_side];
    for y in 0..target_side {
        let sy = y * source_side / target_side;
        for x in 0..target_side {
            let sx = x * source_side / target_side;
            values[y * target_side + x] = decoded[sy * source_side + sx];
        }
    }
    Ok(values)
}

fn inspect_mask(values: &[u8], side: usize) -> MaskEncoding {
    let mut seen = [false; 256];
    for &value in values {
        seen[value as usize] = true;
    }
    let palette = seen
        .iter()
        .enumerate()
        .filter_map(|(value, &present)| present.then_some(value as u8))
        .collect::<Vec<_>>();
    let bits = match palette.len() {
        0 | 1 => 0,
        2 => 1,
        3..=16 => 4,
        _ => 8,
    };
    MaskEncoding {
        bits,
        palette: if bits == 8 { Vec::new() } else { palette },
        row_stride: (side * bits as usize).div_ceil(8),
    }
}

fn pack_mask(values: &[u8], side: usize, encoding: &MaskEncoding) -> Result<Vec<u8>, String> {
    if values.len() != side * side {
        return Err("terrain mask pack input size mismatch".into());
    }
    let mut packed = vec![0u8; encoding.row_stride * side];
    match encoding.bits {
        0 => {}
        8 => packed.copy_from_slice(values),
        bits @ (1 | 4) => {
            let mut lookup = [u8::MAX; 256];
            for (index, &value) in encoding.palette.iter().enumerate() {
                lookup[value as usize] = index as u8;
            }
            for y in 0..side {
                for x in 0..side {
                    let value = values[y * side + x];
                    let index = lookup[value as usize];
                    if index == u8::MAX {
                        return Err("terrain mask palette changed between survey and pack".into());
                    }
                    let bit = x * bits as usize;
                    packed[y * encoding.row_stride + bit / 8] |= index << (bit % 8);
                }
            }
        }
        _ => return Err("unsupported terrain mask bit depth".into()),
    }
    Ok(packed)
}

fn upload_masks(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    stager: &mut crate::terrain_upload::TextureStager,
    m: &crate::material::Materials,
    tex_map: &[u32],
) -> Result<MaskResources, String> {
    let masks_count = m
        .areas
        .iter()
        .map(|a| a.layers.len().saturating_sub(1))
        .sum::<usize>();
    let mask_side: usize = if std::env::var_os("PW_SMALL_MASK_ATLAS").is_some() {
        128
    } else {
        256
    };

    // Pass one is the complete, actual terrain-mask corpus survey. A single-
    // value mask costs only its palette entry, binary masks use 1bpp, masks
    // with <=16 values use 4bpp, and all remaining masks retain exact R8 bytes.
    struct SurveyMask {
        gpu: MaskInfoGpu,
        encoding: MaskEncoding,
    }
    let mut survey = Vec::with_capacity(masks_count);
    let mut palettes = Vec::<u32>::new();
    let mut total_bytes = 0usize;
    let mut constant_count = 0usize;
    let mut binary_count = 0usize;
    let mut palette4_count = 0usize;
    let mut raw8_count = 0usize;
    let raw_bytes_per_mask = mask_side
        .checked_mul(mask_side)
        .ok_or("terrain mask byte count overflow")?;
    let mut raw_bytes = 0usize;

    for area in &m.areas {
        for layer in area.layers.iter().skip(1) {
            let decoded = layer.mask.decode(layer.mask_size)?;
            let values = resample_mask(&decoded, layer.mask_size, mask_side)?;
            let encoding = inspect_mask(&values, mask_side);
            let offset = u32::try_from(total_bytes)
                .map_err(|_| "terrain packed mask stream exceeds 4 GiB")?;
            let palette_offset =
                u32::try_from(palettes.len()).map_err(|_| "terrain mask palette is too large")?;
            for chunk in encoding.palette.chunks(4) {
                let mut bytes = [0u8; 4];
                bytes[..chunk.len()].copy_from_slice(chunk);
                palettes.push(u32::from_le_bytes(bytes));
            }
            let mask_bytes = encoding
                .row_stride
                .checked_mul(mask_side)
                .ok_or("packed terrain mask size overflow")?;
            total_bytes = total_bytes
                .checked_add(mask_bytes)
                .ok_or("terrain packed mask stream size overflow")?;
            raw_bytes = raw_bytes
                .checked_add(raw_bytes_per_mask)
                .ok_or("terrain raw mask size overflow")?;
            match encoding.bits {
                0 => constant_count += 1,
                1 => binary_count += 1,
                4 => palette4_count += 1,
                8 => raw8_count += 1,
                _ => unreachable!(),
            }
            survey.push(SurveyMask {
                gpu: MaskInfoGpu {
                    offset,
                    row_stride: encoding.row_stride as u32,
                    bits: encoding.bits,
                    palette_offset,
                },
                encoding,
            });
        }
    }
    if survey.len() != masks_count {
        return Err("terrain mask survey count changed during traversal".into());
    }
    // The WGSL byte-address calculation is u32; reject a corpus whose final
    // byte could wrap even when each individual mask start still fits.
    if total_bytes > u32::MAX as usize {
        return Err(
            "losslessly packed terrain masks exceed the shader's 32-bit byte address space".into(),
        );
    }
    if palettes.len() > u32::MAX as usize {
        return Err("terrain mask palette exceeds the shader's 32-bit entry address space".into());
    }
    let page_bytes = MASK_PAGE * MASK_PAGE;
    let empty = total_bytes == 0;
    let pages = if empty {
        1
    } else {
        total_bytes.div_ceil(page_bytes)
    };
    if pages > device.limits().max_texture_array_layers as usize {
        return Err(format!(
            "losslessly packed terrain masks need {pages} texture-array layers, adapter limit is {}",
            device.limits().max_texture_array_layers
        ));
    }
    let (atlas_width, atlas_height, allocated_bytes) = if empty {
        (4usize, 4usize, 16usize)
    } else {
        (
            MASK_PAGE,
            MASK_PAGE,
            pages
                .checked_mul(page_bytes)
                .ok_or("terrain mask atlas size overflow")?,
        )
    };
    eprintln!(
        "[MEM] terrain mask corpus: {masks_count} masks; constant={constant_count}, 1bpp={binary_count}, 4bpp={palette4_count}, raw8={raw8_count}; source={:.2} MiB, packed={:.2} MiB, palettes={:.2} MiB, R8 texture allocation={:.2} MiB",
        raw_bytes as f64 / (1024.0 * 1024.0),
        total_bytes as f64 / (1024.0 * 1024.0),
        palettes.len() as f64 * 4.0 / (1024.0 * 1024.0),
        allocated_bytes as f64 / (1024.0 * 1024.0),
    );

    let masktex = crate::mem_stats::TrackedGpuTexture::estimated(
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("losslessly packed terrain masks"),
            size: wgpu::Extent3d {
                width: atlas_width as u32,
                height: atlas_height as u32,
                depth_or_array_layers: pages as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | if cfg!(test) {
                    wgpu::TextureUsages::COPY_SRC
                } else {
                    wgpu::TextureUsages::empty()
                },
            view_formats: &[],
        }),
        crate::mem_stats::Category::Other,
    );

    // Pass two re-decodes one mask at a time and streams the packed byte stream
    // through one 16 MiB page buffer. It never builds a second full-world mask
    // staging allocation on the CPU.
    let mut page = vec![0u8; page_bytes];
    let mut page_fill = 0usize;
    let mut page_id = 0usize;
    let mut stream_offset = 0usize;
    let mut survey_id = 0usize;
    let mut flush_page = |page: &[u8], id: usize| {
        stager.write(
            device,
            queue,
            &masktex,
            page,
            MASK_PAGE,
            MASK_PAGE,
            0,
            wgpu::Origin3d {
                x: 0,
                y: 0,
                z: id as u32,
            },
            wgpu::Extent3d {
                width: MASK_PAGE as u32,
                height: MASK_PAGE as u32,
                depth_or_array_layers: 1,
            },
        )
    };

    let mut areas = Vec::new();
    let mut layers = Vec::new();
    for area in &m.areas {
        areas.push(Area {
            start: layers.len() as u32,
            count: area.layers.len() as u32,
            _pad: [0; 2],
        });
        for (layer_index, layer) in area.layers.iter().enumerate() {
            let mask_id = if layer_index == 0 {
                u32::MAX
            } else {
                let surveyed = survey
                    .get(survey_id)
                    .ok_or("terrain mask survey index out of range")?;
                if surveyed.gpu.offset as usize != stream_offset {
                    return Err("terrain mask stream offset differs from survey".into());
                }
                let decoded = layer.mask.decode(layer.mask_size)?;
                let values = resample_mask(&decoded, layer.mask_size, mask_side)?;
                let packed = pack_mask(&values, mask_side, &surveyed.encoding)?;
                let expected = surveyed.encoding.row_stride * mask_side;
                if packed.len() != expected {
                    return Err("terrain packed mask differs from surveyed row layout".into());
                }
                let mut src = 0usize;
                while src < packed.len() {
                    let count = (page_bytes - page_fill).min(packed.len() - src);
                    page[page_fill..page_fill + count].copy_from_slice(&packed[src..src + count]);
                    page_fill += count;
                    src += count;
                    stream_offset += count;
                    if page_fill == page_bytes {
                        flush_page(&page, page_id)?;
                        page_id += 1;
                        page.fill(0);
                        page_fill = 0;
                    }
                }
                let id = survey_id as u32;
                survey_id += 1;
                id
            };
            layers.push(Layer {
                tex: tex_map[layer.texture],
                axis: layer.axis as u32,
                mask: mask_id,
                _pad: 0,
                uv: [layer.u, layer.v],
                _pad2: [0.; 2],
            });
        }
    }
    if stream_offset != total_bytes || survey_id != masks_count {
        return Err("terrain packed-mask stream did not consume the surveyed corpus".into());
    }
    if page_fill != 0 {
        flush_page(&page, page_id)?;
        page_id += 1;
    }
    if page_id != if empty { 0 } else { pages } {
        return Err("terrain packed-mask upload page count mismatch".into());
    }

    let area_buffer = crate::mem_stats::TrackedGpuBuffer::new(
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("terrain areas"),
            contents: bytemuck::cast_slice(&areas),
            usage: wgpu::BufferUsages::STORAGE
                | if cfg!(test) {
                    wgpu::BufferUsages::COPY_SRC
                } else {
                    wgpu::BufferUsages::empty()
                },
        }),
        crate::mem_stats::Category::Other,
    );
    // Storage bindings cannot be zero-sized. A zero-mask window never samples
    // this sentinel; real masks retain their global sequential IDs.
    if layers.is_empty() {
        layers.push(Layer::zeroed());
    }
    let layer_buffer = crate::mem_stats::TrackedGpuBuffer::new(
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("terrain layers"),
            contents: bytemuck::cast_slice(&layers),
            usage: wgpu::BufferUsages::STORAGE
                | if cfg!(test) {
                    wgpu::BufferUsages::COPY_SRC
                } else {
                    wgpu::BufferUsages::empty()
                },
        }),
        crate::mem_stats::Category::Other,
    );
    let mut info_data: Vec<_> = survey.iter().map(|mask| mask.gpu).collect();
    if info_data.is_empty() {
        info_data.push(MaskInfoGpu::zeroed());
    }
    let info_buffer = crate::mem_stats::TrackedGpuBuffer::new(
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("terrain mask packing descriptors"),
            contents: bytemuck::cast_slice(&info_data),
            usage: wgpu::BufferUsages::STORAGE
                | if cfg!(test) {
                    wgpu::BufferUsages::COPY_SRC
                } else {
                    wgpu::BufferUsages::empty()
                },
        }),
        crate::mem_stats::Category::Other,
    );
    if palettes.is_empty() {
        palettes.push(0);
    }
    let palette_buffer = crate::mem_stats::TrackedGpuBuffer::new(
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("terrain mask palettes"),
            contents: bytemuck::cast_slice(&palettes),
            usage: wgpu::BufferUsages::STORAGE
                | if cfg!(test) {
                    wgpu::BufferUsages::COPY_SRC
                } else {
                    wgpu::BufferUsages::empty()
                },
        }),
        crate::mem_stats::Category::Other,
    );
    let mv = masktex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        usage: None,
        ..Default::default()
    });
    let metadata_bytes = info_data.len() * std::mem::size_of::<MaskInfoGpu>()
        + palettes.len() * std::mem::size_of::<u32>();
    Ok(MaskResources {
        texture: masktex,
        // Include descriptors and palettes: this is the complete GPU mask
        // footprint, not merely the R8 texture allocation.
        bytes: allocated_bytes + metadata_bytes,
        mv,
        area_buffer,
        layer_buffer,
        info_buffer,
        palette_buffer,
    })
}

fn buf(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BufferBindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
fn texture(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2Array,
            multisampled: false,
        },
        count: None,
    }
}
fn sam(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}
fn entry(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource }
}
// T2LM v2: 16 independent DDS lightmaps per 512-grid subterrain.
// t2lm/t2lm1 are day/night color maps with independently indexed DDS records.
fn load_lightmaps(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    stager: &mut crate::terrain_upload::TextureStager,
    t: &Terrain,
    m: &crate::material::Materials,
    side: usize,
) -> Result<
    (
        crate::mem_stats::TrackedGpuTexture,
        usize,
        usize,
        usize,
        usize,
        Vec<u32>,
    ),
    String,
> {
    if std::env::var_os("PW_TEST_NO_LIGHTMAPS").is_some() {
        let per_row = 16usize;
        let per_page = 256usize;
        let pages = ((m.areas.len() + per_page - 1) / per_page).max(1);
        let texture = crate::mem_stats::TrackedGpuTexture::estimated(
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("diagnostic neutral lightmaps"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: (pages * 2) as u32,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            }),
            crate::mem_stats::Category::Other,
        );
        return Ok((
            texture,
            256,
            per_row,
            per_page,
            pages,
            vec![0; m.areas.len().max(1)],
        ));
    }
    let bc = device
        .features()
        .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
    // The atlas slot is as large as the tiles the world actually ships. Both
    // 128 and 256 ship (`terrain_lightmaps::tile_side`), and the header of the
    // first map states which -- so read it instead of pinning 256, which
    // refused every 128-tile world and mis-sized the atlas for it.
    let native = {
        let base = t.element.join("maps/world");
        let mut found = None;
        for name in &t.subterrain_names {
            for ext in ["t2lm", "t2lm1"] {
                if let Some(edge) =
                    crate::terrain_lightmaps::side_of(&base.join(format!("{name}.{ext}")))?
                {
                    found = Some(edge);
                    break;
                }
            }
            if found.is_some() {
                break;
            }
        }
        found
    };
    // `bc` uploads the records verbatim, so the slot must equal the authored
    // edge. The RGBA path scales to whatever diagnostic `side` was configured,
    // which must still cover the authored edge or the copy would clip.
    let side = match (bc, native) {
        (true, Some(edge)) => edge,
        (false, Some(edge)) => side.max(edge),
        _ => side,
    };
    let per_row = 4096 / side;
    let per_page = per_row * per_row;
    let pages = ((m.areas.len() + per_page - 1) / per_page).max(1);
    if 2 * pages > device.limits().max_texture_array_layers as usize {
        return Err("terrain lightmap page limit exceeded".into());
    }
    // Client DDS payloads are DXT1: use native BC1 rather than quadrupling
    // memory by decoding the 2,816 images to RGBA on compatible GPUs.
    let format = if bc {
        wgpu::TextureFormat::Bc1RgbaUnorm
    } else {
        wgpu::TextureFormat::Rgba8Unorm
    };
    let texture = crate::mem_stats::TrackedGpuTexture::estimated(
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("client terrain day/night lightmaps"),
            size: wgpu::Extent3d {
                width: 4096,
                height: 4096,
                depth_or_array_layers: (2 * pages) as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        }),
        crate::mem_stats::Category::Other,
    );
    // Upload each original tile directly into its atlas slot. Building a full
    // CPU copy of all atlas pages duplicates hundreds of MiB during startup.
    // Queue uploads are flushed in bounded groups below; the GPU atlas layout
    // and shader sampling remain exactly the same.
    let layout =
        crate::terrain_lightmaps::Layout::new(m.areas_x, m.areas.len(), t.subterrain_names.len())?;
    // Per-area binding state. A missing day record leaves an area unbound
    // (client `ApplyLightMap` returns without binding), which is not the same
    // as the day/night fallback the night slot uses.
    let mut availability = vec![crate::terrain_lightmaps::Availability::Unbound; m.areas.len()];
    let mut unbound = Vec::new();
    for (si, name) in t.subterrain_names.iter().enumerate() {
        let base = t.element.join("maps/world");
        let pair = match crate::terrain_lightmaps::Pair::read_optional(
            &base.join(format!("{name}.t2lm")),
            &base.join(format!("{name}.t2lm1")),
        )? {
            Some(pair) => pair,
            None => {
                for j in 0..crate::terrain_lightmaps::TILES {
                    unbound.push(layout.area(si, j).unwrap());
                }
                continue;
            }
        };
        for (which, ext) in ["t2lm", "t2lm1"].iter().enumerate() {
            let path = t.element.join("maps/world").join(format!("{name}.{ext}"));
            let tiles = crate::terrain_lightmaps::Tiles::parse(pair.bytes(which == 1))
                .map_err(|e| format!("lightmap {}: {e}", path.display()))?;
            for j in 0..crate::terrain_lightmaps::TILES {
                let raw = tiles.tile(j).unwrap();
                let id = layout.area(si, j).unwrap();
                availability[id] = pair.availability();
                let slot = id % per_page;
                let page = id / per_page + which * pages;
                let x = (slot % per_row) * side;
                let y = (slot / per_row) * side;
                let mut write_tile = |data: &[u8], bytes_per_row: u32, rows_per_image: u32| {
                    stager.write(
                        device,
                        queue,
                        &texture,
                        data,
                        bytes_per_row as usize,
                        rows_per_image as usize,
                        0,
                        wgpu::Origin3d {
                            x: x as u32,
                            y: y as u32,
                            z: page as u32,
                        },
                        wgpu::Extent3d {
                            width: side as u32,
                            height: side as u32,
                            depth_or_array_layers: 1,
                        },
                    )
                };
                let dds = crate::model_dds::Dds::parse(raw)
                    .map_err(|e| format!("lightmap {}: {e}", path.display()))?;
                // One mip, DXT1, square, and the edge the T2LM header declared.
                // The header and the DDS are two independent statements of the
                // same fact; requiring them to agree catches a file that was
                // repacked at one size but retiled at another.
                let edge = tiles.side();
                // `Mip` holds `u32`; the tile edge is a `usize` because it also
                // sizes CPU buffers.
                let edge_u32 = edge as u32;
                if dds.format != crate::model_dds::Format::Dxt1
                    || dds.mips.len() != 1
                    || dds.mips[0].width != edge_u32
                    || dds.mips[0].height != edge_u32
                {
                    return Err(format!(
                        "Unsupported lightmap DDS in {}: expected one {}x{} DXT1 mip, got {}x{}",
                        path.display(),
                        edge,
                        edge,
                        dds.mips[0].width,
                        dds.mips[0].height
                    ));
                }
                // Both upload backends must accept exactly the same records.
                if bc {
                    write_tile(dds.mips[0].bytes, (side / 4 * 8) as u32, (side / 4) as u32)?;
                } else {
                    let img = image::load_from_memory_with_format(raw, image::ImageFormat::Dds)
                        .map_err(|e| format!("lightmap {}: {e}", path.display()))?
                        .to_rgba8();
                    if img.width() as usize != edge || img.height() as usize != edge {
                        return Err(format!(
                            "unexpected lightmap dimensions: expected {edge}x{edge}, got {}x{}",
                            img.width(),
                            img.height()
                        ));
                    }
                    // Scale only when the slot and the authored edge differ --
                    // with 128 and 256 both shipping, comparing against the
                    // literal 256 resized the 256 case as well.
                    let img = if img.width() as usize == side {
                        img
                    } else {
                        image::imageops::resize(
                            &img,
                            side as u32,
                            side as u32,
                            image::imageops::FilterType::Triangle,
                        )
                    };
                    write_tile(img.as_raw(), (side * 4) as u32, side as u32)?;
                }
            }
        }
    }
    // An unbound area still owns an atlas slot, so fill it with a neutral tile
    // rather than the texture's zero-initialised contents. The shader keeps
    // sampling the slot; 0.5 grey reproduces "no lightmap bound" instead of
    // black terrain. Grass never reads these slots (availability is 0).
    if !unbound.is_empty() {
        let neutral = neutral_tile(side, bc);
        for &id in &unbound {
            for which in 0..2usize {
                let slot = id % per_page;
                let page = id / per_page + which * pages;
                stager.write(
                    device,
                    queue,
                    &texture,
                    &neutral,
                    if bc { side / 4 * 8 } else { side * 4 },
                    if bc { side / 4 } else { side },
                    0,
                    wgpu::Origin3d {
                        x: ((slot % per_row) * side) as u32,
                        y: ((slot / per_row) * side) as u32,
                        z: page as u32,
                    },
                    wgpu::Extent3d {
                        width: side as u32,
                        height: side as u32,
                        depth_or_array_layers: 1,
                    },
                )?;
            }
        }
    }
    eprintln!(
        "Loaded {} terrain lightmap areas ({} with authored night maps, {} day-only, {} unbound) at {}px ({})",
        m.areas.len(),
        availability.iter().filter(|a| a.bits() == 3).count(),
        availability.iter().filter(|a| a.bits() == 1).count(),
        unbound.len(),
        side,
        if bc { "native BC1" } else { "RGBA" }
    );
    let availability: Vec<u32> = availability.iter().map(|a| a.bits()).collect();
    Ok((texture, side, per_row, per_page, pages, availability))
}

/// Neutral stand-in for an area the client would leave unbound. BC1 blocks
/// select colour0 (`RGB565(0.5,0.5,0.5)`) with every index bit clear.
fn neutral_tile(side: usize, bc: bool) -> Vec<u8> {
    if bc {
        let mut block = [0u8; 8];
        block[..2].copy_from_slice(&0x8410u16.to_le_bytes());
        block.repeat((side / 4) * (side / 4))
    } else {
        [128, 128, 128, 255].repeat(side * side)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct FarVertex {
    pos: [f32; 3],
    normal: [i8; 4],
}
pub fn world_mesh(
    t: &Terrain,
    step: usize,
) -> Result<
    (
        Vec<FarVertex>,
        Vec<u32>,
        Vec<crate::terrain_residency::Span>,
    ),
    String,
> {
    let xs = grid_axis(t.width, step);
    let ys = grid_axis(t.height, step);
    let mut v = Vec::with_capacity(xs.len() * ys.len());
    let mut terrain_reader = t.heights.reader();
    for &y in &ys {
        for &x in &xs {
            let at = y * t.width + x;
            let (height, n) = terrain_reader.cell(at)?;
            v.push(FarVertex {
                pos: [
                    (x as f32 - t.width as f32 * 0.5) * t.grid_spacing,
                    height,
                    (t.height as f32 * 0.5 - y as f32) * t.grid_spacing,
                ],
                normal: [n[0], n[1], n[2], 0],
            });
        }
    }
    let (indices, spans) = far_indices(&v, xs.len(), ys.len());
    Ok((v, indices, spans))
}

fn far_indices(
    vertices: &[FarVertex],
    cols: usize,
    rows: usize,
) -> (Vec<u32>, Vec<crate::terrain_residency::Span>) {
    let mut indices = Vec::with_capacity((cols - 1) * (rows - 1) * 6);
    // Preserve every original triangle, but group index ranges into bounded
    // patches so the main view never transforms the entire off-screen world.
    let mut spans = Vec::new();
    for py in (0..rows - 1).step_by(32) {
        for px in (0..cols - 1).step_by(32) {
            let end_x = (px + 32).min(cols - 1);
            let end_y = (py + 32).min(rows - 1);
            let start = indices.len() as u32;
            let mut low = [f32::INFINITY; 3];
            let mut high = [f32::NEG_INFINITY; 3];
            for y in py..=end_y {
                for x in px..=end_x {
                    for axis in 0..3 {
                        let value = vertices[y * cols + x].pos[axis];
                        low[axis] = low[axis].min(value);
                        high[axis] = high[axis].max(value);
                    }
                    if x < end_x && y < end_y {
                        let a = (y * cols + x) as u32;
                        let b = a + 1;
                        let c = a + cols as u32;
                        indices.extend_from_slice(&[a, b, c, b, c + 1, c]);
                    }
                }
            }
            spans.push(crate::terrain_residency::Span {
                block: (px, py),
                start,
                count: indices.len() as u32 - start,
                vertex_start: 0,
                vertex_count: 0,
                bounds: [low[0], low[1], low[2], high[0], high[1], high[2]],
            });
        }
    }
    (indices, spans)
}

fn grid_axis(size: usize, step: usize) -> Vec<usize> {
    assert!(size > 0 && step > 0);
    let mut values: Vec<_> = (0..size).step_by(step).collect();
    if values.last().copied() != Some(size - 1) {
        values.push(size - 1);
    }
    values
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terrain_block_culling_shader_parses_and_validates_as_wgsl() {
        let module = naga::front::wgsl::parse_str(TERRAIN_CULL_SHADER)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(TERRAIN_CULL_SHADER)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("terrain block culling WGSL must validate");
    }

    #[test]
    fn terrain_texture_array_pool_reuses_only_exact_unshared_arrays() {
        let instance = wgpu::Instance::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("skipping GPU-backed terrain test: no headless adapter is available");
            return;
        };
        let Ok((device, _queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("terrain texture array pool test"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            }))
        else {
            eprintln!("skipping GPU-backed terrain test: adapter could not create a device");
            return;
        };

        let pool = TerrainTextureArrayPool::default();
        let key = TerrainTextureArrayKey {
            format: wgpu::TextureFormat::Rgba8Unorm,
            width: 8,
            height: 8,
            layers: 2,
            mip_levels: 4,
        };
        let texture = terrain_texture_array(&device, &pool, "terrain array pool test", key);
        let identity = std::sync::Arc::as_ptr(&texture);
        let expected_bytes = crate::mem_stats::texture_allocation_bytes(
            key.format,
            key.width,
            key.height,
            key.layers,
            key.mip_levels,
            1,
        );
        pool.recycle(key, std::sync::Arc::clone(&texture));
        assert!(pool.take(key).is_none(), "a live array must not be aliased");
        assert_eq!(pool.retained_bytes(), expected_bytes);
        drop(texture);

        let different = TerrainTextureArrayKey { width: 16, ..key };
        assert!(
            pool.take(different).is_none(),
            "array reuse must match every descriptor field"
        );
        let reused = pool
            .take(key)
            .expect("matching released array should be reused");
        assert_eq!(std::sync::Arc::as_ptr(&reused), identity);
        assert_eq!(pool.retained_bytes(), 0);
    }

    #[test]
    fn cached_terrain_cull_spans_preserve_bounds_and_draw_slots() {
        let spans = [
            crate::terrain_residency::Span {
                block: (4, 7),
                start: 128,
                count: 96,
                vertex_start: 256,
                vertex_count: 64,
                bounds: [-10.0, -2.0, 1.0, 10.0, 8.0, 21.0],
            },
            crate::terrain_residency::Span {
                block: (5, 7),
                start: 224,
                count: 0,
                vertex_start: 320,
                vertex_count: 0,
                bounds: [10.0, 0.0, 1.0, 30.0, 4.0, 21.0],
            },
        ];
        let packed = terrain_cull_spans(&spans);
        assert_eq!(packed.len(), 2);
        assert_eq!(packed[0].min, [-10.0, -2.0, 1.0, 0.0]);
        assert_eq!(packed[0].max, [10.0, 8.0, 21.0, 0.0]);
        assert_eq!(packed[0].draw, [96, 128, 256, 0]);
        assert_eq!(packed[1].draw, [0, 224, 320, 0]);
    }

    #[test]
    fn gpu_block_culling_matches_cpu_visibility_and_base_vertices() {
        let instance = wgpu::Instance::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("skipping GPU-backed terrain test: no headless adapter is available");
            return;
        };
        let Ok((device, queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("terrain culling parity test"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            }))
        else {
            eprintln!("skipping GPU-backed terrain test: adapter could not create a device");
            return;
        };

        let spans = [
            crate::terrain_residency::Span {
                block: (0, 0),
                start: 0,
                count: 6,
                vertex_start: 0,
                vertex_count: 4,
                bounds: [-0.5, -0.5, 0.0, 0.5, 0.5, 0.5],
            },
            crate::terrain_residency::Span {
                block: (1, 0),
                start: TERRAIN_BLOCK_INDEX_CAPACITY as u32,
                count: 6,
                vertex_start: TERRAIN_BLOCK_VERTEX_CAPACITY as u32,
                vertex_count: 4,
                bounds: [2.0, -0.5, 0.0, 3.0, 0.5, 0.5],
            },
            crate::terrain_residency::Span {
                block: (2, 0),
                start: (2 * TERRAIN_BLOCK_INDEX_CAPACITY) as u32,
                count: 3,
                vertex_start: (2 * TERRAIN_BLOCK_VERTEX_CAPACITY) as u32,
                vertex_count: 3,
                bounds: [-0.2, -0.2, 0.2, 0.2, 0.2, 0.6],
            },
            crate::terrain_residency::Span {
                block: (3, 0),
                start: (3 * TERRAIN_BLOCK_INDEX_CAPACITY) as u32,
                count: 6,
                vertex_start: (3 * TERRAIN_BLOCK_VERTEX_CAPACITY) as u32,
                vertex_count: 4,
                bounds: [0.0, 0.0, 2.0, 1.0, 1.0, 3.0],
            },
        ];
        let matrix = glam::Mat4::IDENTITY;
        let mut cpu_runs = Vec::new();
        crate::terrain_residency::visible_block_runs_into(&spans, matrix, &mut cpu_runs);
        assert_eq!(cpu_runs.len(), 2);

        let gpu_spans = terrain_cull_spans(&spans);
        let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("culling parity spans"),
            contents: bytemuck::cast_slice(&gpu_spans),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let uniform_data = TerrainCullUniform {
            matrix: matrix.to_cols_array_2d(),
            params: [spans.len() as u32, 0, 0, 0],
        };
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("culling parity matrix"),
            contents: bytemuck::bytes_of(&uniform_data),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let args_size = spans.len() as u64 * crate::indirect_args::DRAW_ARGS;
        let args = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("culling parity output"),
            size: args_size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let counter = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("culling parity counter"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("terrain culling parity shader"),
            source: wgpu::ShaderSource::Wgsl(TERRAIN_CULL_SHADER.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("terrain culling parity layout"),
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
                        ty: wgpu::BufferBindingType::Uniform,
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
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("terrain culling parity pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline_cache = crate::modules::raywatcher::pipeline_cache(&device);
        let clear = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("terrain culling parity clear"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("clear"),
            compilation_options: Default::default(),
            cache: pipeline_cache.as_ref(),
        });
        let cull = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("terrain culling parity compact"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cull"),
            compilation_options: Default::default(),
            cache: pipeline_cache.as_ref(),
        });
        crate::modules::raywatcher::save_pipeline_cache(pipeline_cache.as_ref());
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("terrain culling parity resources"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: args.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: counter.as_entire_binding(),
                },
            ],
        });

        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("terrain culling parity readback"),
            size: args_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("terrain culling parity encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("clear culling parity commands"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&clear);
            pass.set_bind_group(0, Some(&bind), &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("compact culling parity commands"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&cull);
            pass.set_bind_group(0, Some(&bind), &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&args, 0, &readback, 0, args_size);
        queue.submit(Some(encoder.finish()));

        let (tx, rx) = std::sync::mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .unwrap();
        rx.recv().unwrap().unwrap();
        let bytes = readback
            .slice(..)
            .get_mapped_range()
            .expect("mapped buffer range")
            .to_vec();
        readback.unmap();
        let gpu_records: &[crate::indirect_args::DrawIndexedArgs] = bytemuck::cast_slice(&bytes);
        let mut actual: Vec<_> = gpu_records
            .iter()
            .filter(|record| record.index_count != 0)
            .map(|record| (record.first_index, record.index_count, record.base_vertex))
            .collect();
        let mut expected: Vec<_> = cpu_runs
            .iter()
            .map(|&(start, count)| {
                let slot = start as usize / TERRAIN_BLOCK_INDEX_CAPACITY;
                (start, count, (slot * TERRAIN_BLOCK_VERTEX_CAPACITY) as i32)
            })
            .collect();
        actual.sort_unstable();
        expected.sort_unstable();
        assert_eq!(actual, expected);
    }

    #[test]
    fn run_records_draw_what_the_per_run_loop_draws() {
        // The block walk hands over contiguous index ranges; each record has to
        // reproduce one `draw_indexed(start..start + count, 0, 0..1)`.
        let runs = [(0u32, 96u32), (96, 96), (384, 48)];
        let records = run_records(&runs);
        assert_eq!(records.len(), runs.len());
        for (record, &(start, count)) in records.iter().zip(runs.iter()) {
            assert_eq!(record.index_count, count);
            assert_eq!(record.first_index, start);
            assert_eq!(record.instance_count, 1);
            assert_eq!(record.first_instance, 0);
            assert_eq!(record.base_vertex, 0);
        }
    }

    #[test]
    fn the_single_call_path_only_runs_for_the_list_it_was_given() {
        let runs = [(0u32, 96u32), (96, 96)];
        assert!(can_multi_draw(true, 2, &runs));
        // A stale list (different length) or an empty one must use the loop.
        assert!(!can_multi_draw(true, 1, &runs));
        assert!(!can_multi_draw(true, 3, &runs));
        assert!(!can_multi_draw(true, 0, &[]));
        // Adapters without `MULTI_DRAW_INDIRECT` always use the loop.
        assert!(!can_multi_draw(false, 2, &runs));
    }
    #[test]
    fn far_patches_preserve_every_triangle_and_bound_all_their_vertices() {
        let (cols, rows) = (70, 50);
        let vertices: Vec<_> = (0..rows)
            .flat_map(|y| {
                (0..cols).map(move |x| FarVertex {
                    pos: [x as f32, ((x * 7 + y * 11) % 31) as f32, y as f32],
                    normal: [0, 127, 0, 0],
                })
            })
            .collect();
        let (indices, spans) = far_indices(&vertices, cols, rows);
        let mut expected = std::collections::BTreeSet::new();
        for y in 0..rows - 1 {
            for x in 0..cols - 1 {
                let a = (y * cols + x) as u32;
                let c = a + cols as u32;
                expected.insert([a, a + 1, c]);
                expected.insert([a + 1, c + 1, c]);
            }
        }
        let actual: std::collections::BTreeSet<_> = indices
            .chunks_exact(3)
            .map(|t| [t[0], t[1], t[2]])
            .collect();
        assert_eq!(actual, expected);
        assert_eq!(indices.len(), expected.len() * 3, "no duplicate triangles");
        assert_eq!(
            spans.iter().map(|s| s.count as usize).sum::<usize>(),
            indices.len()
        );
        for span in spans {
            for &index in &indices[span.start as usize..(span.start + span.count) as usize] {
                let p = vertices[index as usize].pos;
                for axis in 0..3 {
                    assert!(p[axis] >= span.bounds[axis] && p[axis] <= span.bounds[axis + 3]);
                }
            }
        }
    }

    #[test]
    fn packed_mask_encodings_round_trip_constant_binary_palette_and_raw_data() {
        let side = 32usize;
        let fixtures = [
            vec![173u8; side * side],
            (0..side * side)
                .map(|i| if (i + i / side) % 3 == 0 { 37 } else { 211 })
                .collect(),
            (0..side * side)
                .map(|i| ((i * 7 + i / side) % 16) as u8 * 13)
                .collect(),
            (0..side * side).map(|i| (i % 17) as u8).collect(),
        ];
        let expected_bits = [0u32, 1, 4, 8];
        for (values, bits) in fixtures.iter().zip(expected_bits) {
            let encoding = inspect_mask(values, side);
            assert_eq!(encoding.bits, bits);
            let packed = pack_mask(values, side, &encoding).unwrap();
            assert_eq!(packed.len(), encoding.row_stride * side);
            for y in 0..side {
                for x in 0..side {
                    let actual = match encoding.bits {
                        0 => encoding.palette[0],
                        1 => {
                            let byte = packed[y * encoding.row_stride + x / 8];
                            encoding.palette[((byte >> (x % 8)) & 1) as usize]
                        }
                        4 => {
                            let byte = packed[y * encoding.row_stride + x / 2];
                            let index = ((byte >> ((x % 2) * 4)) & 15) as usize;
                            encoding.palette[index]
                        }
                        8 => packed[y * encoding.row_stride + x],
                        _ => unreachable!(),
                    };
                    assert_eq!(actual, values[y * side + x], "at ({x},{y})");
                }
            }
        }
    }

    #[test]
    fn packed_mask_size_is_never_larger_than_r8_for_supported_modes() {
        let side = 256usize;
        for unique in [1usize, 2, 16, 17, 256] {
            let values: Vec<u8> = (0..side * side)
                .map(|index| ((index * 31 + index / side) % unique) as u8)
                .collect();
            let encoding = inspect_mask(&values, side);
            let packed = pack_mask(&values, side, &encoding).unwrap();
            assert!(packed.len() <= values.len());
            assert_eq!(packed.len(), encoding.row_stride * side);
        }
    }

    #[test]
    fn neutral_tiles_match_the_atlas_block_layout() {
        let rgba = super::neutral_tile(256, false);
        assert_eq!(rgba.len(), 256 * 256 * 4);
        assert!(rgba.chunks(4).all(|p| p == [128, 128, 128, 255]));
        let bc1 = super::neutral_tile(256, true);
        assert_eq!(bc1.len(), 256 * 256 / 2);
        // Every 8-byte block selects colour0 = RGB565(0.5,0.5,0.5).
        assert!(bc1.chunks(8).all(|b| b == [0x10, 0x84, 0, 0, 0, 0, 0, 0]));
        assert_eq!(super::neutral_tile(16, true).len(), 16 * 16 / 2);
    }
    #[test]
    fn lod_grid_covers_exact_edges_without_duplicates() {
        assert_eq!(grid_axis(17, 8), vec![0, 8, 16]);
        assert_eq!(grid_axis(18, 8), vec![0, 8, 16, 17]);
        assert_eq!(grid_axis(1, 8), vec![0]);
    }
    #[test]
    #[ignore = "requires a headless GPU; run explicitly after software Vulkan setup"]
    fn cutoff_gpu_residency_repacking() {
        assert!(
            std::env::var_os("PW_SMALL_MASK_ATLAS").is_none(),
            "test native masks, not diagnostic downsampling"
        );
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
            .expect("headless adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("cutoff residency test"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .unwrap();
        let validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut stager = crate::terrain_upload::TextureStager::new(&device);
        let mut m = crate::material::cutoff_mask_fixture();
        let full = upload_masks(&device, &queue, &mut stager, &m, &[0]).unwrap();
        stager.flush(&device, &queue);
        // All 400 synthetic masks are single-value planes: they need no R8
        // pixel storage, only one descriptor and one packed palette word each.
        assert_eq!(full.bytes, 16 + 400 * 16 + 400 * 4);
        drop(full);
        let near = m.take_window(Some([2, 3, 5, 6]));
        let compact = upload_masks(&device, &queue, &mut stager, &near, &[0]).unwrap();
        stager.flush(&device, &queue);
        assert_eq!(compact.bytes, 16 + 9 * 16 + 9 * 4);
        // Read actual GPU records: cold global IDs must be empty, not aliased
        // to a neighbouring area; retained layers must use compact mask slots.
        fn read_buffer(
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            source: &wgpu::Buffer,
        ) -> Vec<u8> {
            let out = crate::mem_stats::TrackedGpuBuffer::new(
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: source.size(),
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                crate::mem_stats::Category::Other,
            );
            let mut e = device.create_command_encoder(&Default::default());
            e.copy_buffer_to_buffer(source, 0, &out, 0, source.size());
            queue.submit(Some(e.finish()));
            mapped(device, &out)
        }
        fn mapped(device: &wgpu::Device, out: &wgpu::Buffer) -> Vec<u8> {
            let (tx, rx) = std::sync::mpsc::channel();
            out.slice(..)
                .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .unwrap();
            rx.recv().unwrap().unwrap();
            let bytes = out
                .slice(..)
                .get_mapped_range()
                .expect("mapped buffer range")
                .to_vec();
            out.unmap();
            bytes
        }
        let areas = read_buffer(&device, &queue, &compact.area_buffer);
        let layers = read_buffer(&device, &queue, &compact.layer_buffer);
        let infos = read_buffer(&device, &queue, &compact.info_buffer);
        let palettes = read_buffer(&device, &queue, &compact.palette_buffer);
        let mut slot = 0usize;
        for id in 0..400 {
            let a: Area = bytemuck::pod_read_unaligned(&areas[id * 16..id * 16 + 16]);
            if (2..5).contains(&(id % 20)) && (3..6).contains(&(id / 20)) {
                assert_eq!(a.count, 2);
                let base = a.start as usize * std::mem::size_of::<Layer>();
                let layer: Layer = bytemuck::pod_read_unaligned(&layers[base + 32..base + 64]);
                assert_eq!(layer.mask, slot as u32);
                assert_eq!(layer.tex, 0);
                assert_eq!(layer.axis, 1);
                assert_eq!(layer.uv, [1., 1.]);
                let info_base = slot * std::mem::size_of::<MaskInfoGpu>();
                let info: MaskInfoGpu =
                    bytemuck::pod_read_unaligned(&infos[info_base..info_base + 16]);
                assert_eq!(
                    info.bits, 0,
                    "constant mask should not allocate pixel bytes"
                );
                let palette_base = info.palette_offset as usize * 4;
                let packed = u32::from_le_bytes(
                    palettes[palette_base..palette_base + 4].try_into().unwrap(),
                );
                assert_eq!(packed & 255, id as u32 & 255);
                slot += 1;
            } else {
                assert_eq!(a.count, 0);
            }
        }
        assert_eq!(slot, 9);
        drop(compact);
        // A camera beyond the map has no layers but still needs a valid binding.
        let mut fixture = crate::material::cutoff_mask_fixture();
        let empty = fixture.take_window(Some([0, 0, 0, 0]));
        let empty_gpu = upload_masks(&device, &queue, &mut stager, &empty, &[0]).unwrap();
        stager.flush(&device, &queue);
        assert!(empty_gpu.layer_buffer.size() >= std::mem::size_of::<Layer>() as u64);
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .unwrap();
        assert!(pollster::block_on(validation_scope.pop()).is_none());
    }
}

#[cfg(test)]
mod fog_shader_contract_tests {
    #[test]
    fn terrain_fog_uses_camera_matrix_world_depth_without_a_visual_overlay() {
        let src = include_str!("terrain_gpu.rs");
        assert!(src.contains("return max((camera.matrix*vec4<f32>(world,1.)).w,0.);"));
        assert!(src.contains("fog_view_depth(i.world)"));
        let debug_gate = ["camera.lod.z", ">0.5"].concat();
        assert!(!src.contains(&debug_gate));
        assert!(
            src.contains("fn terrain_pass_fog(linear:vec3<f32>,world:vec3<f32>,transmittance:f32)")
        );
    }
}
