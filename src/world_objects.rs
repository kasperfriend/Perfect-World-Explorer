//! Incremental whole-world BMD preload. Native-size texture atlases are shared
//! globally across geometry chunks, rather than duplicated at every page turn.
use crate::{
    gpu::Vertex,
    objects::Objects,
    scene::Ornament,
    scenery_visibility::{allows_with_context, Pass, RenderContext, Visibility},
};
use ahash::AHashMap as HashMap;
use glam::Vec3;
use std::{
    // Use aHash for faster internal atlas, tile, and mesh-reuse lookups.
    // Callers sort before deterministic output.
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::SyncSender,
        Arc,
    },
};
pub(crate) const SIDE: usize = 4096;
const DEFAULT_MAX_VERTICES: usize = 2_000_000;
const MAX_PAGE_VERTICES: usize = 8_000_000;

fn log_page_bc_summary(bc1_pages: usize, bc3_pages: usize) {
    eprintln!(
        "[MEM] world_page_bc bc1_pages={} bc3_pages={} would_be_bc1_if_fractional_alpha_thresholded={}",
        bc1_pages,
        bc3_pages,
        bc1_pages.saturating_add(bc3_pages),
    );
}

fn page_vertex_limit() -> usize {
    std::env::var("PW_WORLD_PAGE_VERTICES")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .map(|value| value.clamp(1_000_000, MAX_PAGE_VERTICES))
        .unwrap_or(DEFAULT_MAX_VERTICES)
}

/// Stable-enough, opt-in census signature for exact local mesh vertex/index
/// payload reuse. This does not change rendering or merge geometry; it measures
/// the byte-identical inputs an instance-buffer implementation could share.
fn mesh_geometry_signature(mesh: &crate::bmd::Mesh) -> u64 {
    use std::hash::Hasher;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    hasher.write_u64(mesh.vertices.len() as u64);
    hasher.write_u64(mesh.indices.len() as u64);
    for vertex in &mesh.vertices {
        for value in vertex
            .position
            .iter()
            .chain(vertex.uv.iter())
            .chain(vertex.normal.iter())
        {
            hasher.write_u32(value.to_bits());
        }
        hasher.write_u32(vertex.diffuse);
        hasher.write_u32(vertex.day_diffuse);
        hasher.write_u32(vertex.night_diffuse);
    }
    for &index in &mesh.indices {
        hasher.write_u32(index);
    }
    hasher.finish()
}

fn model_geometry_signature(meshes: &[u64]) -> u64 {
    use std::hash::Hasher;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    hasher.write_u64(meshes.len() as u64);
    for &mesh in meshes {
        hasher.write_u64(mesh);
    }
    hasher.finish()
}

/// One ornament's index range inside a page. The two EC-BSD flags decide
/// whether this range is submitted in reflection/refraction; the main and map
/// passes always submit it. `start`/`end` are indices into `Page::indices`.
#[derive(Clone, Debug)]
pub struct PlacementRange {
    pub start: u32,
    pub end: u32,
    pub export_id: u32,
    /// Original model/mesh encounter order, independent of storage chunking.
    pub order: u64,
    pub visibility: Visibility,
}

/// The part of a page the command builder reads. Kept separate from `GpuPage`
/// so the fold below is testable without a device.
pub struct PageSpans<'a> {
    pub count: u32,
    pub placements: &'a [PlacementRange],
}

/// Fold the frozen submission order into the minimum set of draws for `view`.
///
/// Placements inside a page are stored back to back, so two consecutive order
/// entries that belong to the same page usually *touch*
/// (`last.end == next.start`). Drawing them as one span draws exactly the same
/// indices in exactly the same order — but as one draw call instead of one per
/// placement, which is what the pass used to issue: a whole-world load is
/// thousands of placements over a few hundred pages, per view.
///
/// A span is only ever extended across a placement that touches it, so a
/// placement the view hides can never be swallowed by a neighbour: it is
/// skipped and leaves a gap the merge rule refuses to cross.
pub fn fold_commands(pages: &[PageSpans], order: &[(usize, usize)], view: Pass) -> Vec<DrawCmd> {
    let (cmds, _) = fold_commands_counted(pages, order, view);
    cmds
}

/// Same as [`fold_commands`], returning named counters for every skipped or
/// merged placement.
pub fn fold_commands_counted(
    pages: &[PageSpans],
    order: &[(usize, usize)],
    view: Pass,
) -> (Vec<DrawCmd>, PlacementCounters) {
    let mut counters = PlacementCounters {
        placements_in_map: order.len(),
        selected: order.len(),
        ..Default::default()
    };
    let mut cmds: Vec<DrawCmd> = Vec::with_capacity(order.len());
    for &(page, range) in order {
        let p = &pages[page];
        let (start, end) = if range == usize::MAX {
            (0, p.count)
        } else {
            let r = &p.placements[range];
            if !allows_with_context(view, r.visibility, RenderContext::default()) {
                counters.hidden_by_view += 1;
                continue;
            }
            (r.start, r.end)
        };
        counters.drawn += 1;
        if let Some(last) = cmds.last_mut() {
            if last.page == page && last.end == start {
                last.end = end;
                counters.merged_contiguous += 1;
                continue;
            }
        }
        cmds.push(DrawCmd { page, start, end });
    }
    (cmds, counters)
}

/// Fold one page's placements into the spans a view draws, in order.
///
/// The builder stores placements back to back, so the visible ones usually
/// touch and collapse into a single span: the same indices in the same order,
/// one draw instead of one per placement. A hidden placement is skipped and its
/// indices stay out of the spans, because a span is only extended across a
/// neighbour that touches it.
fn fold_page_spans_counted(placements: &[PlacementRange], view: Pass) -> (Vec<(u32, u32)>, usize) {
    let mut spans: Vec<(u32, u32)> = Vec::with_capacity(placements.len());
    let mut hidden_by_view = 0usize;
    for r in placements {
        if !allows_with_context(view, r.visibility, RenderContext::default()) {
            hidden_by_view += 1;
            continue;
        }
        match spans.last_mut() {
            Some(last) if last.1 == r.start => last.1 = r.end,
            _ => spans.push((r.start, r.end)),
        }
    }
    (spans, hidden_by_view)
}

fn fold_page_spans(placements: &[PlacementRange], view: Pass) -> Vec<(u32, u32)> {
    fold_page_spans_counted(placements, view).0
}

fn page_draw_args(spans: &[(u32, u32)]) -> Vec<crate::indirect_args::DrawIndexedArgs> {
    spans
        .iter()
        .map(|&(start, end)| crate::indirect_args::record(start..end, 0..1))
        .collect()
}

/// One opaque scenery draw: a page and a contiguous span of its index buffer.
///
/// Several `PlacementRange`s can fold into one command (see
/// `GpuPage::draw_commands`), which is what keeps the whole-world pass at one
/// draw per page run instead of one per placed object.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DrawCmd {
    pub page: usize,
    pub start: u32,
    pub end: u32,
}

/// Command lists kept for the whole-world pages: main, reflection, refraction.
pub const WORLD_VIEWS: usize = 3;
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PlacementBounds {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub has_sdr: bool,
}
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct WorldDrawCmd {
    pub page: usize,
    pub start: u32,
    pub end: u32,
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub has_sdr: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct WorldDrawChunk {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub has_sdr: bool,
    pub start: usize,
    pub end: usize,
}

/// Consecutive whole-world commands that share one GPU page binding. Bounds
/// conservatively contain every command in the group, and order remains authored.
#[derive(Clone, Copy, Debug)]
struct WorldDrawGroup {
    page: usize,
    first_cmd: usize,
    count: u32,
    min: [f32; 3],
    max: [f32; 3],
    has_sdr: bool,
}

const WORLD_VISIBLE_CACHE_LIMIT: usize = 8;
const PAGE_VISIBLE_CACHE_LIMIT: usize = 12;

/// Quantize view planes and grow them slightly so a cache entry remains
/// conservative while the camera moves within its world-space cell.
fn cached_culling_frustum(planes: [[f32; 4]; 6]) -> [[f32; 4]; 6] {
    const NORMAL_STEP: f32 = 1.0 / 16_384.0;
    const DISTANCE_STEP: f32 = 2.0;
    const GUARD_BAND: f32 = 6.0;
    let mut cached = planes;
    for plane in &mut cached {
        let [x, y, z, distance] = *plane;
        let length = (x * x + y * y + z * z).sqrt();
        if !length.is_finite() || length <= 1.0e-6 {
            *plane = [0.0; 4];
            continue;
        }
        let normal = [x / length, y / length, z / length];
        let quantized = [
            (normal[0] / NORMAL_STEP).round() * NORMAL_STEP,
            (normal[1] / NORMAL_STEP).round() * NORMAL_STEP,
            (normal[2] / NORMAL_STEP).round() * NORMAL_STEP,
        ];
        let quantized_length = (quantized[0] * quantized[0]
            + quantized[1] * quantized[1]
            + quantized[2] * quantized[2])
            .sqrt();
        if !quantized_length.is_finite() || quantized_length <= 1.0e-6 {
            *plane = [0.0; 4];
            continue;
        }
        let coarse_distance = (distance / length / DISTANCE_STEP).round() * DISTANCE_STEP;
        *plane = [
            quantized[0] / quantized_length,
            quantized[1] / quantized_length,
            quantized[2] / quantized_length,
            coarse_distance + GUARD_BAND,
        ];
    }
    cached
}

#[derive(Clone, Debug)]
struct WorldIndirectPage {
    page: usize,
    args: std::sync::Arc<wgpu::Buffer>,
    count: u32,
}
#[derive(Debug)]
struct WorldVisibleRuns {
    frustum: [[f32; 4]; 6],
    sdr_only: bool,
    runs: Vec<(usize, u32, u32)>,
    indirect: Vec<WorldIndirectPage>,
    /// Shared opaque draws for the two uniform/bind-group variants. Entries
    /// with an identical run signature can reuse the same recorded commands
    /// across nearby frusta instead of recording again on every cache miss.
    bundles: [Option<std::sync::Arc<wgpu::RenderBundle>>; 2],
    /// Consecutive preparations with an unchanged visible-run sequence.
    stable_frames: u8,
}

#[derive(Debug)]
struct PageVisibleRuns {
    frustum: [[f32; 4]; 6],
    view: Pass,
    sdr_only: bool,
    runs: Vec<(u32, u32)>,
    indirect: Option<std::sync::Arc<wgpu::Buffer>>,
    /// False is the primary camera bind group; true is the reflected one.
    /// Identical visible runs share one bundle across frusta and view labels.
    bundles: [Option<std::sync::Arc<wgpu::RenderBundle>>; 2],
    /// Consecutive preparations with an unchanged visible-run sequence.
    stable_frames: u8,
}

/// A bundle is only worth recording after the same ordered draw list has been
/// selected in three consecutive preparations for that view/pipeline variant.
fn next_stable_visibility<T: PartialEq>(
    previous_runs: &[T],
    current_runs: &[T],
    previous_frames: u8,
) -> u8 {
    if previous_runs == current_runs {
        previous_frames.saturating_add(1).min(3)
    } else {
        1
    }
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct WorldCullInput {
    min: [f32; 4],
    max: [f32; 4],
    draw: [u32; 4],
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct WorldCullParams {
    planes: [[f32; 4]; 6],
    view_projection: [[f32; 4]; 4],
    hiz_info: [u32; 4],
    counts: [u32; 4],
}

/// Fixed-slot GPU culling for static world scenery. One output argument record
/// is retained for every authored command, so the GPU can reject commands
/// without a CPU readback or an atomic compaction pass. Consecutive records for
/// one page are submitted as one multi-draw call, preserving authored order.
struct WorldCullBindingSlot {
    params: wgpu::Buffer,
    outputs: wgpu::Buffer,
    bind_group: Option<wgpu::BindGroup>,
    hiz_view_id: u64,
}

struct WorldGpuCull {
    pipeline: wgpu::ComputePipeline,
    // Retained because the bind groups reference the immutable input data.
    _input: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
    output_sizes: [u64; 2],
    _dummy_hiz_texture: wgpu::Texture,
    dummy_hiz_view: wgpu::TextureView,
    /// Each view slot and SDR variant owns isolated parameters and indirect outputs.
    slots: Vec<[Option<WorldCullBindingSlot>; 2]>,
    active_slot: [usize; 2],
    prepared: [bool; 2],
}

const WORLD_CULL_SHADER: &str = r#"
struct CullInput {
    min: vec4<f32>,
    max: vec4<f32>,
    draw: vec4<u32>,
};
struct CullParams {
    planes: array<vec4<f32>, 6>,
    view_projection: mat4x4<f32>,
    hiz_info: vec4<u32>,
    counts: vec4<u32>,
};
struct DrawIndexedArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};
@group(0) @binding(0) var<storage, read> commands: array<CullInput>;
@group(0) @binding(1) var<uniform> params: CullParams;
@group(0) @binding(2) var<storage, read_write> output: array<DrawIndexedArgs>;
@group(0) @binding(3) var depth_pyramid: texture_2d<f32>;

fn finite_f32(value: f32) -> bool {
    return value >= -3.0e38 && value <= 3.0e38;
}

// Reversed-Z conservative occlusion. Any near-plane crossing, invalid clip,
// empty/off-screen rectangle or clear-depth hole retains the draw.
fn occluded(aabb_min: vec3<f32>, aabb_max: vec3<f32>) -> bool {
    if params.hiz_info.w == 0u || params.hiz_info.z == 0u {
        return false;
    }
    var pixel_min = vec2<f32>(1.0e20, 1.0e20);
    var pixel_max = vec2<f32>(-1.0e20, -1.0e20);
    var nearest_depth = 0.0;
    for (var corner = 0u; corner < 8u; corner += 1u) {
        let use_max = vec3<bool>(
            (corner & 1u) != 0u,
            (corner & 2u) != 0u,
            (corner & 4u) != 0u
        );
        let point = select(aabb_min, aabb_max, use_max);
        let clip = params.view_projection * vec4<f32>(point, 1.0);
        if !finite_f32(clip.w) || clip.w <= 0.001 {
            return false;
        }
        let ndc = clip.xyz / clip.w;
        if !finite_f32(ndc.x) || !finite_f32(ndc.y) || !finite_f32(ndc.z)
            || ndc.x < -2.0 || ndc.x > 2.0 || ndc.y < -2.0 || ndc.y > 2.0
            || ndc.z < 0.0 || ndc.z >= 1.0 {
            return false;
        }
        let pixel = vec2<f32>(
            (ndc.x * 0.5 + 0.5) * f32(params.hiz_info.x),
            (0.5 - ndc.y * 0.5) * f32(params.hiz_info.y)
        );
        if !finite_f32(pixel.x) || !finite_f32(pixel.y) {
            return false;
        }
        pixel_min = min(pixel_min, pixel);
        pixel_max = max(pixel_max, pixel);
        nearest_depth = max(nearest_depth, ndc.z);
    }
    if pixel_max.x < 0.0 || pixel_max.y < 0.0
        || pixel_min.x >= f32(params.hiz_info.x)
        || pixel_min.y >= f32(params.hiz_info.y) {
        return false;
    }
    if params.counts.z != 0u && params.counts.w != 0u
        && (pixel_max.x - pixel_min.x) < 1.0
        && (pixel_max.y - pixel_min.y) < 1.0 {
        return true;
    }
    let min_pixel = vec2<i32>(
        i32(max(0.0, floor(pixel_min.x) - 2.0)),
        i32(max(0.0, floor(pixel_min.y) - 2.0))
    );
    let max_pixel = vec2<i32>(
        i32(min(f32(params.hiz_info.x - 1u), ceil(pixel_max.x) + 2.0)),
        i32(min(f32(params.hiz_info.y - 1u), ceil(pixel_max.y) + 2.0))
    );
    var selected_mip = params.hiz_info.z - 1u;
    for (var mip = 0u; mip < params.hiz_info.z; mip += 1u) {
        let shift = mip;
        let x0 = u32(min_pixel.x) >> shift;
        let y0 = u32(min_pixel.y) >> shift;
        let x1 = u32(max_pixel.x) >> shift;
        let y1 = u32(max_pixel.y) >> shift;
        if x1 - x0 < 2u && y1 - y0 < 2u {
            selected_mip = mip;
            break;
        }
    }
    let mip_size = textureDimensions(depth_pyramid, i32(selected_mip));
    let shift = selected_mip;
    let x0 = min(u32(min_pixel.x) >> shift, mip_size.x - 1u);
    let y0 = min(u32(min_pixel.y) >> shift, mip_size.y - 1u);
    let x1 = min(u32(max_pixel.x) >> shift, mip_size.x - 1u);
    let y1 = min(u32(max_pixel.y) >> shift, mip_size.y - 1u);
    let threshold = nearest_depth + 0.002;
    if !finite_f32(threshold) || threshold >= 1.0 {
        return false;
    }
    for (var y = y0; y <= y1; y += 1u) {
        for (var x = x0; x <= x1; x += 1u) {
            let depth = textureLoad(depth_pyramid, vec2<i32>(i32(x), i32(y)), i32(selected_mip)).r;
            if !finite_f32(depth) || depth <= 0.0 || depth <= threshold {
                return false;
            }
        }
    }
    return true;
}

// Conservative screen-space sub-pixel footprint culling. Keeps any object
// whose projected AABB spans at least 1 pixel in either axis or crosses the
// near plane / invalid clip bounds.
fn subpixel_culled(aabb_min: vec3<f32>, aabb_max: vec3<f32>, viewport_w: u32, viewport_h: u32) -> bool {
    var pixel_min = vec2<f32>(1.0e20, 1.0e20);
    var pixel_max = vec2<f32>(-1.0e20, -1.0e20);
    let vw = f32(viewport_w);
    let vh = f32(viewport_h);
    for (var corner = 0u; corner < 8u; corner += 1u) {
        let use_max = vec3<bool>(
            (corner & 1u) != 0u,
            (corner & 2u) != 0u,
            (corner & 4u) != 0u
        );
        let point = select(aabb_min, aabb_max, use_max);
        let clip = params.view_projection * vec4<f32>(point, 1.0);
        if !finite_f32(clip.w) || clip.w <= 0.001 {
            return false;
        }
        let ndc = clip.xyz / clip.w;
        if !finite_f32(ndc.x) || !finite_f32(ndc.y) || !finite_f32(ndc.z)
            || ndc.x < -2.0 || ndc.x > 2.0 || ndc.y < -2.0 || ndc.y > 2.0
            || ndc.z < 0.0 || ndc.z >= 1.0 {
            return false;
        }
        let pixel = vec2<f32>(
            (ndc.x * 0.5 + 0.5) * vw,
            (0.5 - ndc.y * 0.5) * vh
        );
        if !finite_f32(pixel.x) || !finite_f32(pixel.y) {
            return false;
        }
        pixel_min = min(pixel_min, pixel);
        pixel_max = max(pixel_max, pixel);
    }
    if pixel_max.x < 0.0 || pixel_max.y < 0.0
        || pixel_min.x >= vw || pixel_min.y >= vh {
        return false;
    }
    let span = pixel_max - pixel_min;
    return span.x < 1.0 && span.y < 1.0;
}

@compute @workgroup_size(64)
fn cull(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if (index >= params.counts.x) {
        return;
    }
    let command = commands[index];
    var visible = !(params.counts.y != 0u && command.draw.z == 0u);
    if visible {
        for (var plane_index = 0u; plane_index < 6u; plane_index += 1u) {
            let plane = params.planes[plane_index];
            let support = select(command.min.xyz, command.max.xyz, plane.xyz >= vec3<f32>(0.0));
            if (dot(plane.xyz, support) + plane.w < 0.0) {
                visible = false;
                break;
            }
        }
    }
    if visible && params.counts.z != 0u && params.counts.w != 0u {
        if subpixel_culled(command.min.xyz, command.max.xyz, params.counts.z, params.counts.w) {
            visible = false;
        }
    }
    if visible && params.hiz_info.w != 0u && params.hiz_info.z != 0u {
        if occluded(command.min.xyz, command.max.xyz) {
            visible = false;
        }
    }
    let index_count = select(0u, command.draw.y - command.draw.x, visible);
    let instance_count = select(0u, 1u, visible);
    output[index] = DrawIndexedArgs(index_count, instance_count, command.draw.x, 0, 0u);
}
"#;

impl WorldGpuCull {
    fn new(device: &wgpu::Device, commands: &[WorldDrawCmd]) -> Option<Self> {
        use wgpu::util::DeviceExt;
        if commands.is_empty() {
            return None;
        }
        let input_data: Vec<_> = commands
            .iter()
            .map(|command| WorldCullInput {
                min: [command.min[0], command.min[1], command.min[2], 0.0],
                max: [command.max[0], command.max[1], command.max[2], 0.0],
                draw: [command.start, command.end, u32::from(command.has_sdr), 0],
            })
            .collect();
        let input_bytes = bytemuck::cast_slice(&input_data);
        let input_size = input_bytes.len() as u64;
        let output_size = commands.len() as u64 * crate::indirect_args::DRAW_ARGS;
        let limits = device.limits();
        if input_size > limits.max_storage_buffer_binding_size as u64
            || output_size > limits.max_storage_buffer_binding_size as u64
            || input_size > limits.max_buffer_size
            || output_size > limits.max_buffer_size
        {
            return None;
        }

        let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("immutable world scenery cull inputs"),
            contents: input_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let any_sdr = commands.iter().any(|cmd| cmd.has_sdr);
        let sdr_output_size = if any_sdr {
            output_size
        } else {
            std::mem::size_of::<crate::indirect_args::DrawIndexedArgs>() as u64
        };
        let output_sizes = [output_size, sdr_output_size];
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("world scenery compute frustum culling"),
            source: wgpu::ShaderSource::Wgsl(WORLD_CULL_SHADER.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("world scenery compute culling layout"),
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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("world scenery compute culling pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("world scenery compute frustum culling"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cull"),
            compilation_options: Default::default(),
            cache: None,
        });
        let dummy_hiz_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("world scenery disabled Hi-Z fallback"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let dummy_hiz_view = dummy_hiz_texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("world scenery disabled Hi-Z view"),
            format: Some(wgpu::TextureFormat::R32Float),
            dimension: Some(wgpu::TextureViewDimension::D2),
            aspect: wgpu::TextureAspect::All,
            base_mip_level: 0,
            mip_level_count: Some(1),
            base_array_layer: 0,
            array_layer_count: Some(1),
            usage: None,
        });
        Some(Self {
            pipeline,
            _input: input,
            layout,
            output_sizes,
            _dummy_hiz_texture: dummy_hiz_texture,
            dummy_hiz_view,
            slots: Vec::new(),
            active_slot: [0, 0],
            prepared: [false, false],
        })
    }

    fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frustum: [[f32; 4]; 6],
        sdr_only: bool,
        count: usize,
        cull_slot: usize,
        hiz: Option<(&crate::hiz::Pyramid, [[f32; 4]; 4])>,
        subpixel: Option<([[f32; 4]; 4], u32, u32)>,
    ) {
        let variant = usize::from(sdr_only);
        self.prepared[variant] = false;
        let (viewport_w, viewport_h) = subpixel.map_or((0, 0), |(_, vw, vh)| (vw, vh));
        let (view_projection, hiz_info, hiz_view, hiz_view_id) =
            if let Some((pyramid, matrix)) = hiz {
                let (width, height) = pyramid.extent();
                (
                    matrix,
                    [width, height, pyramid.levels().len() as u32, 1],
                    pyramid.view(),
                    pyramid.view_id(),
                )
            } else if let Some((matrix, _, _)) = subpixel {
                (matrix, [1, 1, 1, 0], &self.dummy_hiz_view, 0)
            } else {
                (
                    glam::Mat4::IDENTITY.to_cols_array_2d(),
                    [1, 1, 1, 0],
                    &self.dummy_hiz_view,
                    0,
                )
            };
        let params = WorldCullParams {
            planes: frustum,
            view_projection,
            hiz_info,
            counts: [count as u32, u32::from(sdr_only), viewport_w, viewport_h],
        };

        if self.slots.len() <= cull_slot {
            self.slots
                .resize_with(cull_slot + 1, || std::array::from_fn(|_| None));
        }
        if self.slots[cull_slot][variant].is_none() {
            let outputs = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(if variant == 0 {
                    "world scenery indirect commands"
                } else {
                    "world scenery SDR indirect commands"
                }),
                size: self.output_sizes[variant],
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
                mapped_at_creation: false,
            });
            self.slots[cull_slot][variant] = Some(WorldCullBindingSlot {
                params: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("persistent world scenery culling parameters"),
                    size: std::mem::size_of::<WorldCullParams>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                outputs,
                bind_group: None,
                hiz_view_id: u64::MAX,
            });
        }
        self.active_slot[variant] = cull_slot;
        let binding_slot = self.slots[cull_slot][variant]
            .as_mut()
            .expect("world culling slot was just initialized");
        if binding_slot.hiz_view_id != hiz_view_id {
            binding_slot.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cached world scenery culling view resources"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self._input.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: binding_slot.params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: binding_slot.outputs.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(hiz_view),
                    },
                ],
            }));
            binding_slot.hiz_view_id = hiz_view_id;
        }
        queue.write_buffer(&binding_slot.params, 0, bytemuck::bytes_of(&params));
        let bind = binding_slot
            .bind_group
            .as_ref()
            .expect("world culling bind group was just initialized");
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("compute-cull static world scenery placements"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind, &[]);
        pass.dispatch_workgroups((count as u32).div_ceil(64), 1, 1);
        drop(pass);
        self.prepared[variant] = true;
    }
}

fn selected_visible_runs_into(
    count: u32,
    placements: &[PlacementRange],
    bounds: &[PlacementBounds],
    page_min: [f32; 3],
    page_max: [f32; 3],
    page_has_sdr: bool,
    view: Pass,
    frustum: &[[f32; 4]; 6],
    sdr_only: bool,
    runs: &mut Vec<(u32, u32)>,
) {
    runs.clear();
    if count == 0 || (sdr_only && !page_has_sdr) || !aabb_in_frustum(frustum, page_min, page_max) {
        return;
    }
    if placements.is_empty() {
        runs.push((0, count));
        return;
    }

    let mut cursor: Option<(u32, u32)> = None;
    for (range, bound) in placements.iter().zip(bounds) {
        if (sdr_only && !bound.has_sdr)
            || !allows_with_context(view, range.visibility, RenderContext::default())
            || !aabb_in_frustum(frustum, bound.min, bound.max)
        {
            continue;
        }
        let start = range.start.min(count);
        let end = range.end.min(count);
        if start >= end {
            continue;
        }
        match &mut cursor {
            Some((_, previous_end)) if *previous_end == start => *previous_end = end,
            Some((previous_start, previous_end)) => {
                runs.push((*previous_start, *previous_end));
                cursor = Some((start, end));
            }
            None => cursor = Some((start, end)),
        }
    }
    if let Some(run) = cursor {
        runs.push(run);
    }
}

fn selected_visible_runs(
    count: u32,
    placements: &[PlacementRange],
    bounds: &[PlacementBounds],
    page_min: [f32; 3],
    page_max: [f32; 3],
    page_has_sdr: bool,
    view: Pass,
    frustum: &[[f32; 4]; 6],
    sdr_only: bool,
) -> Vec<(u32, u32)> {
    let mut runs = Vec::new();
    selected_visible_runs_into(
        count,
        placements,
        bounds,
        page_min,
        page_max,
        page_has_sdr,
        view,
        frustum,
        sdr_only,
        &mut runs,
    );
    runs
}

fn world_visible_runs_into(
    list: &WorldDrawList,
    frustum: &[[f32; 4]; 6],
    sdr_only: bool,
    runs: &mut Vec<(usize, u32, u32)>,
) {
    runs.clear();
    let mut pending: Option<(usize, u32, u32)> = None;
    for chunk in &list.chunks {
        if (sdr_only && !chunk.has_sdr) || !aabb_in_frustum(frustum, chunk.min, chunk.max) {
            continue;
        }
        for command in &list.cmds[chunk.start..chunk.end] {
            if (sdr_only && !command.has_sdr) || !aabb_in_frustum(frustum, command.min, command.max)
            {
                continue;
            }
            match pending {
                Some((page, start, end)) if page == command.page && end == command.start => {
                    pending = Some((page, start, command.end));
                }
                Some(run) => {
                    runs.push(run);
                    pending = Some((command.page, command.start, command.end));
                }
                None => pending = Some((command.page, command.start, command.end)),
            }
        }
    }
    if let Some(run) = pending {
        runs.push(run);
    }
}

fn world_visible_runs(
    list: &WorldDrawList,
    frustum: &[[f32; 4]; 6],
    sdr_only: bool,
) -> Vec<(usize, u32, u32)> {
    let mut runs = Vec::new();
    world_visible_runs_into(list, frustum, sdr_only, &mut runs);
    runs
}

#[derive(Default)]
pub struct WorldDrawList {
    pub cmds: Vec<WorldDrawCmd>,
    pub chunks: Vec<WorldDrawChunk>,
    groups: Vec<WorldDrawGroup>,
    /// True when any command in this view can contribute to the SDR curtain pass.
    pub any_sdr: bool,
    /// GPU frustum culling of static scenery; initialized on the first capable view.
    gpu_cull: Option<WorldGpuCull>,
    /// CPU fallback visibility for adapters without multi-draw indirect support.
    visible_cache: std::collections::VecDeque<WorldVisibleRuns>,
}

/// These bundles target the same single-colour, Depth32Float opaque pass used by
/// the scenery pipelines. Scissor state remains owned by the render pass and is
/// therefore still valid for water's restricted secondary views.
fn scenery_bundle_encoder<'a>(
    device: &'a wgpu::Device,
    format: wgpu::TextureFormat,
    label: &str,
) -> wgpu::RenderBundleEncoder<'a> {
    let color_formats = [Some(format)];
    device.create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor {
        label: Some(label),
        color_formats: &color_formats,
        depth_stencil: Some(wgpu::RenderBundleDepthStencil {
            format: wgpu::TextureFormat::Depth32Float,
            depth_read_only: false,
            stencil_read_only: false,
        }),
        sample_count: 1,
        multiview: None,
    })
}

pub fn frustum_planes_from_matrix(m: [f32; 16]) -> [[f32; 4]; 6] {
    let r0 = [m[0], m[4], m[8], m[12]];
    let r1 = [m[1], m[5], m[9], m[13]];
    let r2 = [m[2], m[6], m[10], m[14]];
    let r3 = [m[3], m[7], m[11], m[15]];
    [
        [r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3]],
        [r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3]],
        [r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3]],
        [r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3]],
        r2,
        [r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3]],
    ]
}

pub fn aabb_in_frustum(planes: &[[f32; 4]; 6], min: [f32; 3], max: [f32; 3]) -> bool {
    if min[0] > max[0] {
        return false;
    }
    for p in planes {
        let px = if p[0] >= 0.0 { max[0] } else { min[0] };
        let py = if p[1] >= 0.0 { max[1] } else { min[1] };
        let pz = if p[2] >= 0.0 { max[2] } else { min[2] };
        if p[0] * px + p[1] * py + p[2] * pz + p[3] < 0.0 {
            return false;
        }
    }
    true
}

#[inline]
fn aabb_min_dist_sq(origin: [f32; 3], min: [f32; 3], max: [f32; 3]) -> f32 {
    let dx = (min[0] - origin[0]).max(0.0).max(origin[0] - max[0]);
    let dy = (min[1] - origin[1]).max(0.0).max(origin[1] - max[1]);
    let dz = (min[2] - origin[2]).max(0.0).max(origin[2] - max[2]);
    dx * dx + dy * dy + dz * dz
}

pub struct Page {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub atlas: Vec<u8>,
    /// Half-resolution derived PBR material atlas (RG normal XY, B height, A rough).
    pub pbr_atlas: Vec<u8>,
    pub pbr_mips: Vec<Vec<u8>>,
    /// Optional BC1/BC3 copy for the GPU; RGBA remains for exact RT extraction.
    pub compressed_atlas: Option<crate::scenery_bc::CompressedAtlas>,
    /// Earlier emitted page whose immutable atlas this geometry reuses.
    pub shared_atlas: Option<usize>,
    pub processed: usize,
    pub used_height: usize,
    pub mips: Vec<Vec<u8>>,
    pub placements: Vec<PlacementRange>,
    /// Bounds are prepared by the loader worker rather than on the UI thread.
    pub bounds: Vec<PlacementBounds>,
    pub page_min: [f32; 3],
    pub page_max: [f32; 3],
    pub page_has_sdr: bool,
    /// Optional Raywatcher triangles pre-extracted off the render thread.
    pub rt_triangles: Option<(Arc<[RtMeshTriangle]>, RtPageDiag)>,
    /// Optional pre-narrowed u16 index buffer built off the render thread.
    pub narrow_indices: Option<Vec<u16>>,
}
impl Page {
    /// Encode all atlas levels off the render thread. RGBA remains owned until
    /// CPU ray-tracing albedo extraction has consumed the original pixels.
    /// Extract Raywatcher triangles off the render thread when this page owns
    /// its RGBA atlas (shared-atlas pages still extract lazily from the owner).
    /// Pre-narrow u32 indices to u16 off the render thread when every vertex
    /// fits in 16 bits, turning GPU upload into a straight buffer copy.
    pub fn prepare_narrow_indices(&mut self) {
        if self.narrow_indices.is_some()
            || page_index_format(self.vertices.len()) != wgpu::IndexFormat::Uint16
        {
            return;
        }
        self.narrow_indices = Some(self.indices.iter().map(|&index| index as u16).collect());
    }

    pub fn prepare_rt_triangles(&mut self) {
        if self.rt_triangles.is_some() || self.shared_atlas.is_some() || self.atlas.is_empty() {
            return;
        }
        let atlas_h = self.atlas.len() / (SIDE * 4);
        let (tris, diag) = extract_rt_triangles(
            &self.vertices,
            &self.indices,
            &self.atlas,
            SIDE,
            atlas_h,
            false,
        );
        self.rt_triangles = Some((tris.into(), diag));
    }

    pub fn prepare_compressed_atlas(&mut self) -> Result<(), String> {
        if self.compressed_atlas.is_some() {
            return Ok(());
        }
        if self.shared_atlas.is_some() || self.atlas.is_empty() {
            self.compressed_atlas = None;
            return Ok(());
        }
        if self.mips.len() != 7 {
            return Err(format!(
                "scenery page has {} lower mips, expected 7",
                self.mips.len()
            ));
        }
        let mut levels = Vec::with_capacity(8);
        levels.push((SIDE as u32, self.used_height as u32, self.atlas.as_slice()));
        let (mut width, mut height) = (SIDE as u32, self.used_height as u32);
        for mip in &self.mips {
            width = (width / 2).max(1);
            height = (height / 2).max(1);
            levels.push((width, height, mip.as_slice()));
        }
        self.compressed_atlas = Some(crate::scenery_bc::encode_levels(&levels)?);
        Ok(())
    }
    pub fn finish(mut self) -> Self {
        // Save unused rows in the last page. Keep all seven mip reductions valid.
        let height = self.used_height.max(crate::texture_atlas::UNIT).min(SIDE);
        let factor = SIDE as f32 / height as f32;
        for v in &mut self.vertices {
            v.uv[1] *= factor;
            v.color[1] *= factor;
            v.color[3] *= factor;
        }
        // The streamer grows the atlas as textures are packed instead of
        // zero-filling all 4096 rows up front, so make the final buffer exactly
        // the extent the upload reads: `GpuPage::upload` copies `SIDE × height`
        // texels and a short buffer would be an out-of-range upload. Shared-atlas
        // pages own no pixels at all and keep the empty vector they assert on.
        let extent = SIDE * height * 4;
        if !self.atlas.is_empty() {
            if self.atlas.len() < extent {
                self.atlas.resize(extent, 0);
            }
            self.atlas.truncate(extent);
        }
        self.atlas.shrink_to_fit();
        let pbr_height = (height / 2).max(1);
        let pbr_extent = PBR_SIDE * pbr_height * 4;
        if !self.pbr_atlas.is_empty() {
            if self.pbr_atlas.len() < pbr_extent {
                let fill = self.pbr_atlas.len() / 4;
                self.pbr_atlas.resize(pbr_extent, 0);
                // Neutral defaults for untouched slots (flat normal, mid height).
                for px in self.pbr_atlas[fill * 4..].chunks_exact_mut(4) {
                    px.copy_from_slice(&[128, 128, 128, 230]);
                }
            }
            self.pbr_atlas.truncate(pbr_extent);
            self.pbr_mips = generate_pbr_mips(&self.pbr_atlas, pbr_height);
        }
        self.pbr_atlas.shrink_to_fit();
        self.used_height = height;
        self.vertices.shrink_to_fit();
        self.indices.shrink_to_fit();
        self.placements.shrink_to_fit();
        self.bounds = Vec::with_capacity(self.placements.len());
        self.page_min = [f32::INFINITY; 3];
        self.page_max = [f32::NEG_INFINITY; 3];
        self.page_has_sdr = false;
        for placement in &self.placements {
            let mut min = [f32::INFINITY; 3];
            let mut max = [f32::NEG_INFINITY; 3];
            let mut has_sdr = false;
            let start = (placement.start as usize).min(self.indices.len());
            let end = (placement.end as usize).min(self.indices.len());
            if start < end {
                for &index in &self.indices[start..end] {
                    if let Some(vertex) = self.vertices.get(index as usize) {
                        for axis in 0..3 {
                            min[axis] = min[axis].min(vertex.pos[axis]);
                            max[axis] = max[axis].max(vertex.pos[axis]);
                        }
                        has_sdr |= (vertex.kind > 2.01 && vertex.kind < 2.03)
                            || (vertex.kind > 2.11 && vertex.kind < 2.13);
                    }
                }
            }
            if min[0] <= max[0] {
                for axis in 0..3 {
                    self.page_min[axis] = self.page_min[axis].min(min[axis]);
                    self.page_max[axis] = self.page_max[axis].max(max[axis]);
                }
            }
            self.page_has_sdr |= has_sdr;
            self.bounds.push(PlacementBounds { min, max, has_sdr });
        }
        if self.shared_atlas.is_some() {
            assert!(self.atlas.is_empty() && self.mips.is_empty());
            assert!(self.pbr_atlas.is_empty() && self.pbr_mips.is_empty());
            return self;
        }
        // Mip generation is done by the background scene worker, not the UI thread.
        let (mut w, mut h) = (SIDE, height);
        for level in 1..8 {
            let source = if level == 1 {
                &self.atlas
            } else {
                &self.mips[level - 2]
            };
            let (nw, nh) = (w / 2, h / 2);
            let mut out = vec![0u8; nw * nh * 4];
            // Small reductions stay on this worker rather than starting a new
            // scoped team at every mip level and every page.
            let threads = if !serial_mip_gen_active() && nw * nh * 4 >= 2 * 1024 * 1024 {
                // Keep per-page row teams bounded when running on a single thread;
                // suppressed automatically inside the parallel page finalizer pool.
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
                    .min(4)
            } else {
                1
            };
            if threads > 1 {
                let chunk_rows = nh.div_ceil(threads);
                std::thread::scope(|s| {
                    for (chunk_idx, out_chunk) in out.chunks_mut(chunk_rows * nw * 4).enumerate() {
                        let y_start = chunk_idx * chunk_rows;
                        let rows = out_chunk.len() / (nw * 4);
                        s.spawn(move || {
                            for dy in 0..rows {
                                let y = y_start + dy;
                                let row0 = 2 * y * w * 4;
                                let row1 = row0 + w * 4;
                                let dst_row = dy * nw * 4;
                                for x in 0..nw {
                                    let x0 = x * 8;
                                    let dst = dst_row + x * 4;
                                    let r0 = row0 + x0;
                                    let r1 = row1 + x0;
                                    out_chunk[dst] = ((source[r0] as u32
                                        + source[r0 + 4] as u32
                                        + source[r1] as u32
                                        + source[r1 + 4] as u32
                                        + 2)
                                        >> 2)
                                        as u8;
                                    out_chunk[dst + 1] = ((source[r0 + 1] as u32
                                        + source[r0 + 5] as u32
                                        + source[r1 + 1] as u32
                                        + source[r1 + 5] as u32
                                        + 2)
                                        >> 2)
                                        as u8;
                                    out_chunk[dst + 2] = ((source[r0 + 2] as u32
                                        + source[r0 + 6] as u32
                                        + source[r1 + 2] as u32
                                        + source[r1 + 6] as u32
                                        + 2)
                                        >> 2)
                                        as u8;
                                    out_chunk[dst + 3] = ((source[r0 + 3] as u32
                                        + source[r0 + 7] as u32
                                        + source[r1 + 3] as u32
                                        + source[r1 + 7] as u32
                                        + 2)
                                        >> 2)
                                        as u8;
                                }
                            }
                        });
                    }
                });
            } else {
                for y in 0..nh {
                    for x in 0..nw {
                        let a = (2 * y * w + 2 * x) * 4;
                        let b = a + w * 4;
                        let dst = (y * nw + x) * 4;
                        out[dst] = ((source[a] as u32
                            + source[a + 4] as u32
                            + source[b] as u32
                            + source[b + 4] as u32
                            + 2)
                            >> 2) as u8;
                        out[dst + 1] = ((source[a + 1] as u32
                            + source[a + 5] as u32
                            + source[b + 1] as u32
                            + source[b + 5] as u32
                            + 2)
                            >> 2) as u8;
                        out[dst + 2] = ((source[a + 2] as u32
                            + source[a + 6] as u32
                            + source[b + 2] as u32
                            + source[b + 6] as u32
                            + 2)
                            >> 2) as u8;
                        out[dst + 3] = ((source[a + 3] as u32
                            + source[a + 7] as u32
                            + source[b + 3] as u32
                            + source[b + 7] as u32
                            + 2)
                            >> 2) as u8;
                    }
                }
            }
            self.mips.push(out);
            w = nw;
            h = nh;
        }
        self
    }
}
/// Measured residency and resolution outcome of one whole-world preload
/// (P3.08: measured numbers, not estimates).
/// Named counters for whole-world scenery placement loading and drawing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlacementCounters {
    pub placements_in_map: usize,
    pub selected: usize,
    pub drawn: usize,
    pub names_not_resolved: usize,
    pub versions_refused: Vec<(String, usize)>,
    pub archives_not_indexed: Vec<(String, String)>,
    pub lossy_gbk_names: usize,
    pub hidden_by_view: usize,
    pub merged_contiguous: usize,
    pub culled_by_sdr: usize,
    pub culled_by_frustum: usize,
    pub empty_span: usize,
    pub empty_page: usize,
    pub full_page_cmd: usize,
}

impl PlacementCounters {
    /// Format a status line reporting placements, selection, draws, unresolved
    /// names, refused versions (with version numbers), and unindexed archives
    /// (with archive names).
    pub fn status_line(&self) -> String {
        let versions = if self.versions_refused.is_empty() {
            "none".to_string()
        } else {
            self.versions_refused
                .iter()
                .map(|(ver, count)| format!("{ver} ({count})"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let archives = if self.archives_not_indexed.is_empty() {
            "none".to_string()
        } else {
            self.archives_not_indexed
                .iter()
                .map(|(name, reason)| format!("{name}: {reason}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        format!(
            "placements in map: {}, selected: {}, drawn: {}, names not resolved: {}, versions refused: {}, archives not indexed: {}, lossy gbk names: {}",
            self.placements_in_map,
            self.selected,
            self.drawn,
            self.names_not_resolved,
            versions,
            archives,
            self.lossy_gbk_names,
        )
    }
}

/// Extract refused version identifiers from error messages and count them.
pub fn extract_refused_versions(messages: &[String]) -> Vec<(String, usize)> {
    let mut counts: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for msg in messages {
        let lower = msg.to_ascii_lowercase();
        if !lower.contains("version") {
            continue;
        }
        let mut prev = "";
        for token in msg.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
            if token.is_empty() {
                continue;
            }
            if (token.starts_with("0x") || token.starts_with("0X"))
                && !prev.eq_ignore_ascii_case("client")
            {
                *counts.entry(token.to_ascii_lowercase()).or_insert(0) += 1;
            }
            prev = token;
        }
    }
    counts.into_iter().collect()
}

#[derive(Clone, Debug)]
pub struct DoneStats {
    pub residency: crate::objects::ResidencyStats,
    pub resolver: crate::texture_resolution::ResolverStats,
    /// Register rows recorded for references that resolved nowhere or were
    /// rejected by name (.sdr. shader registry, decode failures, missing).
    pub unresolved_rows: usize,
    /// Distinct BMD assets that could not be opened or parsed. Placements
    /// using them produce no geometry and are reported, not fatal.
    pub unavailable_models: Vec<String>,
    /// A few direct lookup/parse causes, so an all-empty world can be
    /// diagnosed without relying on the process log.
    pub unavailable_examples: Vec<String>,
    /// Pages emitted by this preload.
    pub pages: usize,
    pub atlas_pages: usize,
    pub atlas_bytes: usize,
    /// Sum of BC payload bytes for unique scenery atlas pages.
    pub atlas_compressed_bytes: usize,
    /// Uncompressed payload for pages whose BC encode failed.
    pub atlas_fallback_bytes: usize,
    pub atlas_bc1_pages: usize,
    pub atlas_bc3_pages: usize,
    /// Indicates this build restored completed pages from disk.
    pub cache_hit: bool,
    /// Named counters for placements, selection, draws, unresolved names,
    /// refused versions, and unindexed archives.
    pub counters: PlacementCounters,
}

impl DoneStats {
    pub fn status_line(&self) -> String {
        self.counters.status_line()
    }
}
pub enum Message {
    Page(Page),
    /// A cache page failed validation; discard prior cache pages and use the
    /// cold-build pages that follow.
    CacheInvalid,
    Done {
        processed: usize,
        skipped: usize,
        stats: DoneStats,
        world_draw_cmds: [WorldDrawList; WORLD_VIEWS],
    },
    Error(String),
}
fn basis(a: [f32; 3]) -> Vec3 {
    let v = Vec3::from_array(a);
    if v.length_squared() < 1e-8 {
        Vec3::Y
    } else {
        v.normalize()
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum TextureKey {
    Content(u64),
    Missing,
}
struct Builder {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    atlas: Vec<u8>,
    pbr_atlas: Vec<u8>,
    shared_atlas: Option<usize>,
    slots: HashMap<TextureKey, crate::texture_atlas::Slot>,
    encoded_tiles: HashMap<(usize, usize, [u8; 32]), crate::texture_atlas::Slot>,
    deduplicated_tiles: usize,
    deduplicated_tile_bytes: usize,
    packing: crate::texture_atlas::Atlas,
    used_height: usize,
    placements: Vec<PlacementRange>,
}
impl Builder {
    fn new() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            // Grow only to occupied rows; a mostly-empty page needn't zero 64 MiB.
            atlas: Vec::new(),
            pbr_atlas: Vec::new(),
            shared_atlas: None,
            slots: HashMap::new(),
            encoded_tiles: HashMap::new(),
            deduplicated_tiles: 0,
            deduplicated_tile_bytes: 0,
            packing: crate::texture_atlas::Atlas::new(),
            used_height: 0,
            placements: Vec::new(),
        }
    }
    fn shared(source: usize, height: usize) -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            atlas: Vec::new(),
            pbr_atlas: Vec::new(),
            shared_atlas: Some(source),
            slots: HashMap::new(),
            encoded_tiles: HashMap::new(),
            deduplicated_tiles: 0,
            deduplicated_tile_bytes: 0,
            packing: crate::texture_atlas::Atlas::new(),
            used_height: height,
            placements: Vec::new(),
        }
    }
    fn page(self, processed: usize) -> Page {
        Page {
            vertices: self.vertices,
            indices: self.indices,
            atlas: self.atlas,
            pbr_atlas: self.pbr_atlas,
            pbr_mips: Vec::new(),
            compressed_atlas: None,
            shared_atlas: self.shared_atlas,
            processed,
            used_height: self.used_height,
            mips: Vec::new(),
            placements: self.placements,
            bounds: Vec::new(),
            page_min: [f32::INFINITY; 3],
            page_max: [f32::NEG_INFINITY; 3],
            page_has_sdr: false,
            rt_triangles: None,
            narrow_indices: None,
        }
        .finish()
    }
}
#[derive(Clone, Copy)]
struct SharedSlot {
    source: usize,
    height: usize,
    slot: crate::texture_atlas::Slot,
}
fn remember_atlas(page: &Builder, source: usize, slots: &mut HashMap<TextureKey, SharedSlot>) {
    assert!(page.shared_atlas.is_none());
    let height = page.used_height.clamp(crate::texture_atlas::UNIT, SIDE);
    for (key, &slot) in &page.slots {
        // Atlas content, slot coordinates and mip chain are immutable after
        // emission. Later chunks reuse them without resampling/re-encoding.
        slots.insert(
            key.clone(),
            SharedSlot {
                source,
                height,
                slot,
            },
        );
    }
}
#[derive(Default)]
struct AtlasTileDedupStats {
    duplicate_tiles: usize,
    rgba_mip_bytes_saved: usize,
}

fn log_atlas_tile_dedup(stats: &AtlasTileDedupStats, cache_hit: bool) {
    eprintln!(
        "[MEM] scenery atlas tile dedup: duplicate_tiles={} rgba_mip_bytes_saved={} cache_hit={}",
        stats.duplicate_tiles, stats.rgba_mip_bytes_saved, cache_hit
    );
}

fn cached_source_tile_hash(
    key: TextureKey,
    rgba: &[u8],
    width: u32,
    height: u32,
) -> Result<[u8; 32], String> {
    if !matches!(key, TextureKey::Content(_)) {
        return crate::scenery_bc::source_tile_hash(rgba, width, height);
    }
    thread_local! {
        static CACHE: std::cell::RefCell<HashMap<(TextureKey, u32, u32), [u8; 32]>> =
            std::cell::RefCell::new(HashMap::new());
    }
    if let Some(hit) = CACHE.with(|c| c.borrow().get(&(key, width, height)).copied()) {
        return Ok(hit);
    }
    let digest = crate::scenery_bc::source_tile_hash(rgba, width, height)?;
    CACHE.with(|c| {
        let mut map = c.borrow_mut();
        if map.len() >= 16_384 {
            map.clear();
        }
        map.insert((key, width, height), digest);
    });
    Ok(digest)
}

fn atlas_tile_mip_bytes(width: usize, height: usize) -> usize {
    (0..8)
        .map(|level| (width >> level).max(1) * (height >> level).max(1) * 4)
        .sum()
}

fn atlas_mip_bytes(height: usize) -> usize {
    let height = height.clamp(crate::texture_atlas::UNIT, SIDE);
    (0..8)
        .map(|level| (SIDE >> level) * (height >> level) * 4)
        .sum()
}
/// Half-resolution PBR material atlas: RG = tangent normal XY, B = height,
/// A = roughness. Same normalized slot layout as the albedo atlas.
pub const PBR_SIDE: usize = SIDE / 2;

fn generate_pbr_mips(atlas: &[u8], height: usize) -> Vec<Vec<u8>> {
    let mut mips = Vec::with_capacity(7);
    let (mut w, mut h) = (PBR_SIDE, height.max(1));
    let mut prev: Vec<u8> = atlas.to_vec();
    for _ in 1..8 {
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let mut out = vec![0u8; nw * nh * 4];
        if w >= 2 && h >= 2 {
            for y in 0..nh {
                let y0 = (y * 2).min(h - 1);
                let y1 = (y * 2 + 1).min(h - 1);
                for x in 0..nw {
                    let x0 = (x * 2).min(w - 1);
                    let x1 = (x * 2 + 1).min(w - 1);
                    let a = (y0 * w + x0) * 4;
                    let b = (y0 * w + x1) * 4;
                    let c = (y1 * w + x0) * 4;
                    let d = (y1 * w + x1) * 4;
                    let o = (y * nw + x) * 4;
                    for k in 0..4 {
                        out[o + k] = ((prev[a + k] as u32
                            + prev[b + k] as u32
                            + prev[c + k] as u32
                            + prev[d + k] as u32
                            + 2)
                            / 4) as u8;
                    }
                }
            }
        }
        mips.push(out.clone());
        prev = out;
        w = nw;
        h = nh;
    }
    mips
}
/// Allocates (or reuses) the atlas slot for one texture inside a page and
/// blits native-resolution pixels. The slot key is the texture's CONTENT
/// key (Objects::texture_key), not the reference name: distinct names with
/// identical pixels share one slot, which measurably reduces slot count and
/// page turns. When the page is full and already holds geometry, a fresh
/// page replaces it in place and the finished page is returned for sending.
fn allocate_slot(
    page: &mut Builder,
    key: TextureKey,
    tex: &crate::objects::Texture,
) -> Result<(crate::texture_atlas::Slot, Option<Builder>), String> {
    allocate_slot_impl(page, key, tex, None)
}

fn allocate_slot_impl(
    page: &mut Builder,
    key: TextureKey,
    tex: &crate::objects::Texture,
    mut dedup_stats: Option<&mut AtlasTileDedupStats>,
) -> Result<(crate::texture_atlas::Slot, Option<Builder>), String> {
    if let Some(&slot) = page.slots.get(&key) {
        if let Some(stats) = dedup_stats.as_deref_mut() {
            stats.duplicate_tiles += 1;
            stats.rgba_mip_bytes_saved = stats
                .rgba_mip_bytes_saved
                .saturating_add(atlas_tile_mip_bytes(slot.w, slot.h));
        }
        return Ok((slot, None));
    }
    // Below 512px a later mip's BC block could straddle the slot edge. Large
    // tiles use an aligned grid so the whole compressed mip chain can be shared.
    let source_hash = if tex.width >= 512
        && tex.height >= 512
        && tex.width <= SIDE
        && tex.height <= SIDE
        && tex.width.is_power_of_two()
        && tex.height.is_power_of_two()
        && tex.rgba.len() == tex.width * tex.height * 4
    {
        Some(cached_source_tile_hash(
            key,
            &tex.rgba,
            tex.width as u32,
            tex.height as u32,
        )?)
    } else {
        None
    };
    if let Some(source) = source_hash {
        let encoded_key = (tex.width, tex.height, source);
        if let Some(&slot) = page.encoded_tiles.get(&encoded_key) {
            page.slots.insert(key, slot);
            page.deduplicated_tiles += 1;
            page.deduplicated_tile_bytes = page
                .deduplicated_tile_bytes
                .saturating_add(slot.w * slot.h * 4);
            if let Some(stats) = dedup_stats.as_deref_mut() {
                stats.duplicate_tiles += 1;
                stats.rgba_mip_bytes_saved = stats
                    .rgba_mip_bytes_saved
                    .saturating_add(atlas_tile_mip_bytes(slot.w, slot.h));
            }
            return Ok((slot, None));
        }
    }
    let mut allocate = |target: &mut Builder| {
        if source_hash.is_some() {
            target
                .packing
                .allocate_aligned(tex.width, tex.height, 0, false, 512)
                .or_else(|| target.packing.allocate(tex.width, tex.height, 0, false))
        } else {
            target.packing.allocate(tex.width, tex.height, 0, false)
        }
    };
    let mut slot = allocate(page);
    let mut turned = None;
    if slot.is_none() && !page.indices.is_empty() {
        turned = Some(std::mem::replace(page, Builder::new()));
        slot = allocate(page);
    }
    let slot = slot.ok_or("scenery texture exceeds atlas capacity")?;
    if let Some(source) = source_hash {
        if slot.x % 512 == 0 && slot.y % 512 == 0 && slot.w % 512 == 0 && slot.h % 512 == 0 {
            page.encoded_tiles
                .insert((tex.width, tex.height, source), slot);
        }
    }
    let required = (slot.y + slot.h) * SIDE * 4;
    if page.atlas.len() < required {
        page.atlas.resize(required, 0);
    }
    if tex.width == slot.w && tex.height == slot.h {
        for py in 0..slot.h {
            let src = py * tex.width * 4;
            let dst = ((slot.y + py) * SIDE + slot.x) * 4;
            page.atlas[dst..dst + slot.w * 4].copy_from_slice(&tex.rgba[src..src + slot.w * 4]);
        }
    } else {
        for py in 0..slot.h {
            let sy = (((2 * py + 1) * tex.height) / (2 * slot.h)).min(tex.height - 1);
            for px in 0..slot.w {
                let sx = (((2 * px + 1) * tex.width) / (2 * slot.w)).min(tex.width - 1);
                let src = (sy * tex.width + sx) * 4;
                let dst = ((slot.y + py) * SIDE + slot.x + px) * 4;
                page.atlas[dst..dst + 4].copy_from_slice(&tex.rgba[src..src + 4]);
            }
        }
    }
    page.used_height = page.used_height.max(slot.y + slot.h);
    // Derive the half-resolution PBR material map (normal XY, height, rough).
    let pslot_x = slot.x / 2;
    let pslot_y = slot.y / 2;
    let pw = (slot.w / 2).max(1);
    let ph = (slot.h / 2).max(1);
    let pbr_required = (pslot_y + ph) * PBR_SIDE * 4;
    if page.pbr_atlas.len() < pbr_required {
        page.pbr_atlas.resize(pbr_required, 0);
    }
    let content_hash = match key {
        TextureKey::Content(h) => h,
        _ => crate::pbr_material::texture_content_hash(tex.width, tex.height, &tex.rgba),
    };
    let pbr = crate::pbr_material::derive_pbr_map_shared(
        &tex.rgba,
        tex.width,
        tex.height,
        content_hash,
        pw,
        ph,
    );
    for py in 0..ph {
        let src = py * pw * 4;
        let dst = ((pslot_y + py) * PBR_SIDE + pslot_x) * 4;
        if dst + pw * 4 <= page.pbr_atlas.len() && src + pw * 4 <= pbr.len() {
            page.pbr_atlas[dst..dst + pw * 4].copy_from_slice(&pbr[src..src + pw * 4]);
        }
    }
    page.slots.insert(key, slot);
    Ok((slot, turned))
}

fn emit_page(
    tx: &SyncSender<Message>,
    cache: &mut Option<crate::world_page_cache::Writer>,
    metadata: &mut Vec<WorldPageMeta>,
    atlas_compressed_bytes: &mut usize,
    atlas_fallback_bytes: &mut usize,
    atlas_bc1_pages: &mut usize,
    atlas_bc3_pages: &mut usize,
    mut page: Page,
    encoded_record: Option<Vec<u8>>,
) -> bool {
    if page.compressed_atlas.is_none() {
        if let Err(error) = page.prepare_compressed_atlas() {
            eprintln!("Whole-world atlas BC compression unavailable; using RGBA8: {error}");
        }
    }
    if page.rt_triangles.is_none() {
        page.prepare_rt_triangles();
    }
    if let Some(compressed) = &page.compressed_atlas {
        *atlas_compressed_bytes += compressed.total_bytes;
        match compressed.format {
            crate::scenery_bc::AtlasFormat::Bc1 => *atlas_bc1_pages += 1,
            crate::scenery_bc::AtlasFormat::Bc3 => *atlas_bc3_pages += 1,
        }
    } else if !page.atlas.is_empty() {
        *atlas_fallback_bytes += atlas_mip_bytes(page.used_height);
    }
    let write_error = cache.as_mut().and_then(|writer| match encoded_record {
        Some(bytes) => writer.write_encoded_record(&bytes).err(),
        None => writer.write_page(&page).err(),
    });
    if let Some(error) = write_error {
        eprintln!("Whole-world cache write disabled: {error}");
        *cache = None;
    }
    // Move placements/bounds out without cloning; whole-world GPU pages only
    // need their buffers once draw/cull commands are frozen from this metadata.
    metadata.push(WorldPageMeta::take_from_page(&mut page));
    if tx.send(Message::Page(page)).is_err() {
        eprintln!("[WorldObjects] page receiver disconnected; cancelling world build");
        false
    } else {
        true
    }
}

fn send_message(tx: &SyncSender<Message>, message: Message, context: &str) -> bool {
    if tx.send(message).is_err() {
        eprintln!("[WorldObjects] {context} receiver disconnected; cancelling world build");
        false
    } else {
        true
    }
}

std::thread_local! {
    static SERIAL_MIP_GEN_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn serial_mip_gen_active() -> bool {
    SERIAL_MIP_GEN_DEPTH.with(|d| d.get() > 0)
}

fn with_serial_mip_gen<T>(f: impl FnOnce() -> T) -> T {
    SERIAL_MIP_GEN_DEPTH.with(|d| d.set(d.get() + 1));
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            SERIAL_MIP_GEN_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        }
    }
    let _reset = Reset;
    f()
}

pub fn build<O: Into<Arc<[Ornament]>>>(
    element: PathBuf,
    ornaments: O,
    tx: SyncSender<Message>,
    cancel: Arc<AtomicBool>,
) {
    let result = run(element, ornaments.into(), &tx, &cancel);
    if let Err(error) = result {
        if tx.send(Message::Error(error)).is_err() {
            eprintln!("[WorldObjects] error receiver disconnected; worker is shutting down");
        }
    }
}
fn run(
    element: PathBuf,
    ornaments: Arc<[Ornament]>,
    tx: &SyncSender<Message>,
    cancel: &AtomicBool,
) -> Result<(), String> {
    // Sort compact indices instead of cloning/reordering every Ornament on
    // each enable. This preserves the source array shared by the renderer and
    // keeps the draw-order key tied to the original placement index.
    let mut order: Vec<usize> = (0..ornaments.len()).collect();
    if std::env::var_os("PW_WORLD_KEEP_ORDER_TEST").is_none() {
        order.sort_by(|&a, &b| ornaments[a].path.cmp(&ornaments[b].path));
    }
    let vertex_limit = page_vertex_limit();
    let cache_key = crate::world_page_cache::identity(&element, &ornaments, &order, vertex_limit);
    // Shared counters serve both warm-cache and freshly built pages.
    let mut atlas_compressed_bytes = 0usize;
    let mut atlas_fallback_bytes = 0usize;
    let mut atlas_bc1_pages = 0usize;
    let mut atlas_bc3_pages = 0usize;
    if let Some(key) = cache_key {
        if let Some(mut reader) = crate::world_page_cache::Reader::open(&key) {
            let mut metadata = Vec::with_capacity(reader.page_count());
            let mut valid = true;
            if reader.page_count() == 0 && !ornaments.is_empty() {
                eprintln!("Whole-world cache rejected: 0 cached pages for non-empty map");
                reader.invalidate();
                if !send_message(tx, Message::CacheInvalid, "cache invalidation") {
                    return Ok(());
                }
                valid = false;
            }
            let total_pages = reader.page_count();
            let prep_workers = std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, 16))
                .unwrap_or(1);
            let mut receiver_closed = false;
            let mut invalid_reason: Option<String> = None;
            let stream_outcome = reader.for_each_page_streaming(prep_workers, |index, mut page| {
                if page.shared_atlas.is_some_and(|source| source >= index) {
                    invalid_reason =
                        Some(format!("forward/shared atlas reference at page {index}"));
                    return false;
                }
                metadata.push(WorldPageMeta::take_from_page(&mut page));
                if let Some(compressed) = &page.compressed_atlas {
                    atlas_compressed_bytes += compressed.total_bytes;
                    match compressed.format {
                        crate::scenery_bc::AtlasFormat::Bc1 => atlas_bc1_pages += 1,
                        crate::scenery_bc::AtlasFormat::Bc3 => atlas_bc3_pages += 1,
                    }
                } else if !page.atlas.is_empty() {
                    atlas_fallback_bytes += atlas_mip_bytes(page.used_height);
                }
                if !send_message(tx, Message::Page(page), "cached page upload") {
                    receiver_closed = true;
                    return false;
                }
                true
            });
            match stream_outcome {
                Some(Ok(())) => {
                    if receiver_closed {
                        return Ok(());
                    }
                    if let Some(reason) = invalid_reason {
                        eprintln!("Whole-world cache rejected: {reason}");
                        reader.invalidate();
                        if !send_message(tx, Message::CacheInvalid, "cache invalidation") {
                            return Ok(());
                        }
                        valid = false;
                    }
                }
                Some(Err(error)) => {
                    eprintln!("Whole-world cache rejected during streaming read: {error}");
                    reader.invalidate();
                    if !send_message(tx, Message::CacheInvalid, "cache invalidation") {
                        return Ok(());
                    }
                    valid = false;
                }
                None => {
                    for index in 0..total_pages {
                        match reader.read_page(index) {
                            Ok(mut page) => {
                                if page.shared_atlas.is_some_and(|source| source >= index) {
                                    eprintln!("Whole-world cache rejected: forward/shared atlas reference at page {index}");
                                    reader.invalidate();
                                    if !send_message(
                                        tx,
                                        Message::CacheInvalid,
                                        "cache invalidation",
                                    ) {
                                        return Ok(());
                                    }
                                    valid = false;
                                    break;
                                }
                                if page.compressed_atlas.is_none() && !page.atlas.is_empty() {
                                    if let Err(error) = page.prepare_compressed_atlas() {
                                        eprintln!("Cached whole-world atlas BC compression unavailable; using RGBA8: {error}");
                                    }
                                }
                                if page.rt_triangles.is_none() && !page.atlas.is_empty() {
                                    page.prepare_rt_triangles();
                                }
                                page.prepare_narrow_indices();
                                metadata.push(WorldPageMeta::take_from_page(&mut page));
                                if let Some(compressed) = &page.compressed_atlas {
                                    atlas_compressed_bytes += compressed.total_bytes;
                                    match compressed.format {
                                        crate::scenery_bc::AtlasFormat::Bc1 => atlas_bc1_pages += 1,
                                        crate::scenery_bc::AtlasFormat::Bc3 => atlas_bc3_pages += 1,
                                    }
                                } else if !page.atlas.is_empty() {
                                    atlas_fallback_bytes += atlas_mip_bytes(page.used_height);
                                }
                                if !send_message(tx, Message::Page(page), "cached page upload") {
                                    return Ok(());
                                }
                            }
                            Err(error) => {
                                eprintln!("Whole-world cache rejected at page {index}: {error}");
                                reader.invalidate();
                                if !send_message(tx, Message::CacheInvalid, "cache invalidation") {
                                    return Ok(());
                                }
                                valid = false;
                                break;
                            }
                        }
                    }
                }
            }
            if valid {
                if let Err(error) = reader.complete() {
                    eprintln!("Whole-world cache rejected after last page: {error}");
                    reader.invalidate();
                    if !send_message(tx, Message::CacheInvalid, "cache invalidation") {
                        return Ok(());
                    }
                    valid = false;
                }
            }
            if valid {
                // A cache hit reuses an already-packed result; no new packer
                // deduplication pass ran during this particular world load.
                log_atlas_tile_dedup(&AtlasTileDedupStats::default(), true);
                log_page_bc_summary(atlas_bc1_pages, atlas_bc3_pages);
                let world_draw_cmds = world_culled_commands_from_meta(&metadata);
                if !send_message(
                    tx,
                    Message::Done {
                        processed: reader.processed,
                        skipped: reader.skipped,
                        stats: DoneStats {
                            residency: Default::default(),
                            resolver: Default::default(),
                            unresolved_rows: 0,
                            unavailable_models: Vec::new(),
                            unavailable_examples: Vec::new(),
                            pages: reader.page_count(),
                            atlas_pages: reader.atlas_pages,
                            atlas_bytes: reader.atlas_bytes,
                            atlas_compressed_bytes,
                            atlas_fallback_bytes,
                            atlas_bc1_pages,
                            atlas_bc3_pages,
                            cache_hit: true,
                            counters: PlacementCounters {
                                placements_in_map: ornaments.len(),
                                selected: reader.processed,
                                drawn: reader.processed,
                                ..Default::default()
                            },
                        },
                        world_draw_cmds,
                    },
                    "completion",
                ) {
                    return Ok(());
                }
                return Ok(());
            }
        }
    }
    let mut cache = cache_key.and_then(|key| match crate::world_page_cache::Writer::new(key) {
        Ok(writer) => Some(writer),
        Err(error) => {
            eprintln!("Whole-world cache unavailable: {error}");
            None
        }
    });
    let mut objects = Objects::open(&element, Arc::clone(&ornaments))?;
    let first = std::env::var("PW_WORLD_TEST_START")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0)
        .min(objects.ornaments.len());
    let count = std::env::var("PW_WORLD_TEST_LIMIT")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(objects.ornaments.len());
    let limit = first.saturating_add(count).min(objects.ornaments.len());
    let max_vertices = vertex_limit;
    let mut page = Builder::new();
    let mut world_metadata = Vec::new();
    let mut tile_dedup_stats = AtlasTileDedupStats::default();
    let mut shared_slots: HashMap<TextureKey, SharedSlot> = HashMap::new();
    let mut shared_geometry = HashMap::<usize, Builder>::new();
    let mut skipped = 0usize;
    let mut names_not_resolved = 0usize;
    let mut drawn_placements = 0usize;
    let mut lossy_gbk_names = 0usize;
    let mut refused_mesh_messages: Vec<String> = Vec::new();
    // Hashing full BMD vertex/index payloads is intentionally opt-in: enable
    // PW_WORLD_GEOMETRY_SURVEY=1 for a one-run, data-backed instancing estimate.
    let geometry_survey = std::env::var_os("PW_WORLD_GEOMETRY_SURVEY").is_some();
    let mut mesh_reuse: HashMap<u64, (usize, usize, usize)> = HashMap::new();
    let mut model_reuse: HashMap<u64, usize> = HashMap::new();
    let mut pages = 0usize;
    let mut atlas_pages = 0usize;
    let mut atlas_bytes = 0usize;
    let fallback = crate::objects::Texture {
        width: 1,
        height: 1,
        rgba: vec![160, 160, 160, 255],
    };
    let batch_size = if crate::objects::unbounded_textures() {
        256
    } else {
        128
    };
    // Ordered parallel finalizer pool: moves mip generation (Builder::page),
    // BC1/BC3 compression, and RT triangle extraction completely off the main
    // PCK-read/atlas-pack thread while strictly preserving page emission order
    // for shared_atlas indices.
    let finalizer_workers = std::thread::available_parallelism()
        .map(|n| n.get().saturating_sub(1).clamp(1, 16))
        .unwrap_or(1);
    let (job_tx, job_rx) = std::sync::mpsc::sync_channel::<(usize, Builder, usize)>(
        finalizer_workers.saturating_mul(2),
    );
    let job_rx = std::sync::Arc::new(std::sync::Mutex::new(job_rx));
    let cache_enabled = cache.is_some();
    // Bound output channel to `finalizer_workers` to cap peak memory held in
    // the emitter's reorder BTreeMap when a slow page stalls `next_seq`.
    let (done_tx, done_rx) =
        std::sync::mpsc::sync_channel::<(usize, Page, Option<Vec<u8>>)>(finalizer_workers);
    let pipeline_result: Result<_, String> = std::thread::scope(|scope| {
        let mut worker_handles = Vec::with_capacity(finalizer_workers);
        for _ in 0..finalizer_workers {
            let rx = std::sync::Arc::clone(&job_rx);
            let out_tx = done_tx.clone();
            worker_handles.push(scope.spawn(move || loop {
                let job = match rx.lock() {
                    Ok(guard) => guard.recv(),
                    Err(_) => break,
                };
                let Ok((seq, builder, processed)) = job else {
                    break;
                };
                let (mut page, bc_result) = with_serial_mip_gen(|| {
                    let mut page = builder.page(processed);
                    let bc_result =
                        crate::scenery_bc::with_serial_encode(|| page.prepare_compressed_atlas());
                    (page, bc_result)
                });
                if let Err(error) = bc_result {
                    eprintln!("Whole-world atlas BC compression unavailable; using RGBA8: {error}");
                }
                page.prepare_rt_triangles();
                page.prepare_narrow_indices();
                // Move Zstd compression + SHA-256 record framing onto the parallel
                // worker pool so the ordered emitter thread only writes bytes.
                let encoded = if cache_enabled {
                    match crate::world_page_cache::encode_page_record(&page) {
                        Ok(bytes) => Some(bytes),
                        Err(error) => {
                            eprintln!("Whole-world cache pre-encode failed: {error}");
                            None
                        }
                    }
                } else {
                    None
                };
                if out_tx.send((seq, page, encoded)).is_err() {
                    break;
                }
            }));
        }
        drop(done_tx);
        let emitter = scope.spawn(move || {
            let mut cache = cache;
            let mut world_metadata = world_metadata;
            let mut atlas_compressed_bytes = atlas_compressed_bytes;
            let mut atlas_fallback_bytes = atlas_fallback_bytes;
            let mut atlas_bc1_pages = atlas_bc1_pages;
            let mut atlas_bc3_pages = atlas_bc3_pages;
            let mut pending: std::collections::BTreeMap<usize, (Page, Option<Vec<u8>>)> =
                std::collections::BTreeMap::new();
            let mut next_seq = 0usize;
            let mut ok = true;
            for (seq, page, encoded) in done_rx {
                pending.insert(seq, (page, encoded));
                while let Some((ready_page, ready_encoded)) = pending.remove(&next_seq) {
                    next_seq += 1;
                    if !emit_page(
                        tx,
                        &mut cache,
                        &mut world_metadata,
                        &mut atlas_compressed_bytes,
                        &mut atlas_fallback_bytes,
                        &mut atlas_bc1_pages,
                        &mut atlas_bc3_pages,
                        ready_page,
                        ready_encoded,
                    ) {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
            }
            (
                cache,
                world_metadata,
                atlas_compressed_bytes,
                atlas_fallback_bytes,
                atlas_bc1_pages,
                atlas_bc3_pages,
                ok,
            )
        });
        let mut next_job_seq = 0usize;
        let mut enqueue = |builder: Builder, processed: usize| -> bool {
            let seq = next_job_seq;
            next_job_seq += 1;
            job_tx.send((seq, builder, processed)).is_ok()
        };
        let mut build_cancelled = false;
        let mut build_err: Option<String> = None;
        for start in (first..limit).step_by(batch_size) {
            if cancel.load(Ordering::Relaxed) {
                build_cancelled = true;
                break;
            }
            let end = (start + batch_size).min(limit);
            let ids = &order[start..end];
            if end < limit {
                let next_end = (end + batch_size).min(limit);
                objects.queue_prefetch_bmd_batch(&order[end..next_end]);
            }
            if let Err(err) = objects.load_ids(ids) {
                build_err = Some(err);
                break;
            }
            for &id in ids {
                if cancel.load(Ordering::Relaxed) {
                    build_cancelled = true;
                    break;
                }
                let Some(model) = objects.get(id) else {
                    names_not_resolved += 1;
                    continue;
                };
                let mut model_emitted_mesh = false;
                // EC-BSD record +36 low bytes, recovered at 0x489f0b/0x489f12.
                // Keep the flags with every index range so a hidden placement is
                // never submitted just because its page is resident.
                let visibility = Visibility::from_extra(objects.ornaments[id].extra);
                let mut model_mesh_signatures = Vec::new();
                let z = basis(model.direction);
                let y = basis(model.up);
                let x = y.cross(z).normalize_or_zero();
                for (mesh_index, mesh) in model.meshes.iter().enumerate() {
                    if mesh.texture_lossy_gbk || mesh.name_lossy_gbk {
                        lossy_gbk_names += 1;
                    }
                    if crate::bmd::colour_log_enabled() {
                        crate::diag!(
                            SceneOrnaments,
                            "{}",
                            mesh.colour_log_line(&objects.ornaments[id].path, mesh_index)
                        );
                    }
                    // Stage, culling and alpha state come from the single recovered
                    // table, not from per-asset guesses.
                    let mut kind = match crate::bmd_baked::classify(
                        mesh.version,
                        !mesh.texture.trim().is_empty(),
                        mesh.material.as_ref().is_some_and(|m| m.two_sided),
                    ) {
                        Ok(state) => state.kind,
                        Err(e) => {
                            // Refuse this mesh by version and keep loading the rest
                            // of the world's buildings instead of aborting the
                            // entire preload on a single v2/v3 mesh.
                            refused_mesh_messages
                                .push(format!("unsupported baked mesh {}: {e}", mesh.name));
                            continue;
                        }
                    };
                    model_emitted_mesh = true;
                    if geometry_survey {
                        let signature = mesh_geometry_signature(mesh);
                        let entry = mesh_reuse.entry(signature).or_insert((
                            0,
                            mesh.vertices.len(),
                            mesh.indices.len(),
                        ));
                        entry.0 += 1;
                        model_mesh_signatures.push(signature);
                    }
                    if crate::objects::SdrUvAnim::from_texture_path(&mesh.texture)
                        .is_some_and(|a| a.tc_scroll[1] < 0.0)
                    {
                        kind += 0.02;
                    }
                    // Content-keyed slot sharing (P3.08 cross-name dedup):
                    // references with identical pixels collapse onto one atlas
                    // slot regardless of how many names point at them.
                    let key = objects
                        .texture_key(&mesh.texture)
                        .map(TextureKey::Content)
                        .unwrap_or(TextureKey::Missing);
                    let tex = if let Some(t) = objects.texture(&mesh.texture) {
                        t
                    } else {
                        skipped += 1;
                        &fallback
                    };
                    if page.vertices.len() + mesh.vertices.len() > max_vertices
                        && !page.indices.is_empty()
                    {
                        let finished = std::mem::replace(&mut page, Builder::new());
                        atlas_pages += 1;
                        atlas_bytes += atlas_mip_bytes(finished.used_height);
                        remember_atlas(&finished, pages, &mut shared_slots);
                        pages += 1;
                        if !enqueue(finished, id) {
                            build_cancelled = true;
                            break;
                        }
                    }
                    let (page, slot) = if let Some(shared) = shared_slots.get(&key).copied() {
                        // The atlas pixels already live on the earlier source page;
                        // this placement adds geometry but no second atlas tile.
                        tile_dedup_stats.duplicate_tiles += 1;
                        tile_dedup_stats.rgba_mip_bytes_saved = tile_dedup_stats
                            .rgba_mip_bytes_saved
                            .saturating_add(atlas_tile_mip_bytes(shared.slot.w, shared.slot.h));
                        let target = shared_geometry
                            .entry(shared.source)
                            .or_insert_with(|| Builder::shared(shared.source, shared.height));
                        if target.vertices.len() + mesh.vertices.len() > max_vertices
                            && !target.indices.is_empty()
                        {
                            let ready = std::mem::replace(
                                target,
                                Builder::shared(shared.source, shared.height),
                            );
                            pages += 1;
                            if !enqueue(ready, id) {
                                build_cancelled = true;
                                break;
                            }
                        }
                        (target, shared.slot)
                    } else {
                        let (slot, turned) = match allocate_slot_impl(
                            &mut page,
                            key,
                            tex,
                            Some(&mut tile_dedup_stats),
                        ) {
                            Ok(value) => value,
                            Err(err) => {
                                build_err = Some(err);
                                break;
                            }
                        };
                        if let Some(finished) = turned {
                            atlas_pages += 1;
                            atlas_bytes += atlas_mip_bytes(finished.used_height);
                            remember_atlas(&finished, pages, &mut shared_slots);
                            pages += 1;
                            if !enqueue(finished, id) {
                                build_cancelled = true;
                                break;
                            }
                        }
                        (&mut page, slot)
                    };
                    let base = page.vertices.len() as u32;
                    let range_start = page.indices.len() as u32;
                    let ox = slot.x as f32 / SIDE as f32;
                    let oy = slot.y as f32 / SIDE as f32;
                    let sx = slot.w as f32 / SIDE as f32;
                    let sy = slot.h as f32 / SIDE as f32;
                    for v in &mesh.vertices {
                        let pos = Vec3::from_array(model.position)
                            + x * (v.position[0] * model.scale[0])
                            + y * (v.position[1] * model.scale[1])
                            + z * (v.position[2] * model.scale[2]);
                        let normal = (x * v.normal[0] + y * v.normal[1] + z * v.normal[2])
                            .normalize_or_zero();
                        page.vertices.push(Vertex {
                            pos: pos.to_array(),
                            normal: normal.to_array(),
                            uv: [ox + v.uv[0] * sx, oy + v.uv[1] * sy],
                            color: [ox, oy, sx, sy],
                            kind,
                            diffuse: v.day_diffuse,
                            night_diffuse: v.night_diffuse,
                        });
                    }
                    page.indices
                        .extend(mesh.indices.iter().map(|&n| base + n as u32));
                    let range_end = page.indices.len() as u32;
                    if range_end > range_start {
                        page.placements.push(PlacementRange {
                            start: range_start,
                            end: range_end,
                            export_id: objects.ornaments[id].export_id,
                            order: ((id as u64) << 32) | mesh_index as u64,
                            visibility,
                        });
                    }
                }
                if model_emitted_mesh {
                    drawn_placements += 1;
                    if geometry_survey {
                        *model_reuse
                            .entry(model_geometry_signature(&model_mesh_signatures))
                            .or_insert(0) += 1;
                    }
                }
            }
            if build_cancelled || build_err.is_some() {
                break;
            }
            // A batch holds at most 32 placements' reused-atlas geometry; unlike
            // keeping every atlas builder alive this never retains world pixels.
            let mut ready: Vec<_> = shared_geometry.drain().collect();
            ready.sort_by_key(|(source, _)| *source);
            for (_, builder) in ready {
                if !builder.indices.is_empty() {
                    pages += 1;
                    if !enqueue(builder, end) {
                        build_cancelled = true;
                        break;
                    }
                }
            }
            if build_cancelled {
                break;
            }
        }
        if !build_cancelled && build_err.is_none() && !page.indices.is_empty() {
            atlas_pages += 1;
            atlas_bytes += atlas_mip_bytes(page.used_height);
            pages += 1;
            if !enqueue(page, limit) {
                build_cancelled = true;
            }
        }
        drop(job_tx);
        for handle in worker_handles {
            if handle.join().is_err() {
                build_err.get_or_insert_with(|| "world page finalizer worker panicked".into());
            }
        }
        let (
            cache,
            world_metadata,
            atlas_compressed_bytes,
            atlas_fallback_bytes,
            atlas_bc1_pages,
            atlas_bc3_pages,
            ok,
        ) = emitter.join().expect("world page emitter thread");
        if let Some(err) = build_err {
            return Err(err);
        }
        Ok((
            cache,
            world_metadata,
            atlas_compressed_bytes,
            atlas_fallback_bytes,
            atlas_bc1_pages,
            atlas_bc3_pages,
            !build_cancelled && ok,
        ))
    });
    let (
        mut cache,
        world_metadata,
        atlas_compressed_bytes,
        atlas_fallback_bytes,
        atlas_bc1_pages,
        atlas_bc3_pages,
        pipeline_ok,
    ) = pipeline_result?;
    if !pipeline_ok {
        return Ok(());
    }
    log_atlas_tile_dedup(&tile_dedup_stats, false);
    log_page_bc_summary(atlas_bc1_pages, atlas_bc3_pages);
    if geometry_survey {
        let mesh_uses: usize = mesh_reuse.values().map(|entry| entry.0).sum();
        let repeated_meshes = mesh_reuse.values().filter(|entry| entry.0 > 1).count();
        let mesh_reuses: usize = mesh_reuse
            .values()
            .map(|entry| entry.0.saturating_sub(1))
            .sum();
        let duplicate_vertex_bytes: usize = mesh_reuse
            .values()
            .map(|entry| {
                entry
                    .0
                    .saturating_sub(1)
                    .saturating_mul(entry.1)
                    .saturating_mul(std::mem::size_of::<Vertex>())
            })
            .sum();
        let duplicate_index_bytes: usize = mesh_reuse
            .values()
            .map(|entry| {
                entry
                    .0
                    .saturating_sub(1)
                    .saturating_mul(entry.2)
                    .saturating_mul(4)
            })
            .sum();
        let model_uses: usize = model_reuse.values().sum();
        let repeated_models = model_reuse.values().filter(|&&count| count > 1).count();
        let model_reuses: usize = model_reuse
            .values()
            .map(|count| count.saturating_sub(1))
            .sum();
        eprintln!(
            "[MEM] whole-world geometry survey: meshes={mesh_uses}, unique mesh payloads={}, repeated payloads={repeated_meshes}, reusable mesh instances={mesh_reuses}, duplicate vertex bytes={:.2} MiB, duplicate index bytes={:.2} MiB; models={model_uses}, unique model signatures={}, repeated model signatures={repeated_models}, reusable model placements={model_reuses}",
            mesh_reuse.len(),
            duplicate_vertex_bytes as f64 / (1024.0 * 1024.0),
            duplicate_index_bytes as f64 / (1024.0 * 1024.0),
            model_reuse.len(),
        );
    }
    let world_draw_cmds = world_culled_commands_from_meta(&world_metadata);
    if pages > 0 {
        if let Some(writer) = cache.take() {
            if let Err(error) = writer.finish(limit, skipped, atlas_pages, atlas_bytes) {
                eprintln!("Whole-world cache publish failed: {error}");
            }
        }
    }
    if !send_message(
        tx,
        Message::Done {
            processed: limit,
            skipped,
            stats: DoneStats {
                residency: objects.residency(),
                resolver: objects.resolver_stats(),
                unresolved_rows: objects.unresolved().len(),
                unavailable_models: objects.unavailable_models(),
                unavailable_examples: objects.unavailable_examples().to_vec(),
                pages,
                atlas_pages,
                atlas_bytes,
                atlas_compressed_bytes,
                atlas_fallback_bytes,
                atlas_bc1_pages,
                atlas_bc3_pages,
                cache_hit: false,
                counters: PlacementCounters {
                    placements_in_map: objects.ornaments.len(),
                    selected: limit.saturating_sub(first),
                    drawn: drawn_placements,
                    names_not_resolved,
                    versions_refused: {
                        let mut all_msgs = objects.unavailable_examples().to_vec();
                        all_msgs.extend(refused_mesh_messages);
                        extract_refused_versions(&all_msgs)
                    },
                    archives_not_indexed: objects.unindexed_archives(),
                    lossy_gbk_names,
                    ..Default::default()
                },
            },
            world_draw_cmds,
        },
        "completion",
    ) {
        return Ok(());
    }
    Ok(())
}
/// Compact world-space triangle extracted from a `Page` for Raywatcher's
/// near-camera real-mesh ray tracing (preserving actual geometry normals and
/// baked diffuse albedo).
#[derive(Clone, Copy, Debug)]
pub struct RtMeshTriangle {
    pub a: [f32; 3],
    pub b: [f32; 3],
    pub c: [f32; 3],
    pub normal: [f32; 3],
    pub albedo: [f32; 3],
    /// Material opacity in `[0, 1]` derived from the game's vertex alpha byte
    /// and blend/cutout draw band (solid = 1.0, alpha-blended leaf/banner cards
    /// and cutout foliage < 1.0).
    pub opacity: f32,
    /// Real 7x7 (49-bit) texture-sampled alpha cutout mask (`0` = opaque/unmasked).
    pub alpha_mask: u64,
}

fn retain_rt_triangle(
    out: &mut Vec<RtMeshTriangle>,
    replaceable_translucent: &mut Vec<usize>,
    next_replaceable: &mut usize,
    triangle: RtMeshTriangle,
    capacity: usize,
) {
    let solid =
        triangle.alpha_mask == 0 && triangle.opacity.is_finite() && triangle.opacity >= 0.99;
    if out.len() < capacity {
        let slot = out.len();
        out.push(triangle);
        if !solid {
            replaceable_translucent.push(slot);
        }
    } else if solid && *next_replaceable < replaceable_translucent.len() {
        let slot = replaceable_translucent[*next_replaceable];
        *next_replaceable += 1;
        out[slot] = triangle;
    }
}

/// Hard per-page cap on retained CPU triangles so whole-world preloads across
/// hundreds of pages stay within a few megabytes of RAM while near-camera
/// buildings and props retain real mesh silhouettes for shadows & reflections.
const MAX_RT_TRIS_PER_PAGE: usize = 262_144;

#[inline]
fn srgb_to_linear_u8(v: u8) -> f32 {
    static LUT: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    let table = LUT.get_or_init(|| {
        std::array::from_fn(|i| {
            let s = i as f32 / 255.0;
            if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            }
        })
    });
    table[v as usize]
}

fn sample_atlas_rgba(
    atlas: &[u8],
    atlas_w: usize,
    atlas_h: usize,
    v_color: [f32; 4],
    kind: f32,
    uv: [f32; 2],
) -> Option<([f32; 3], f32)> {
    if atlas.is_empty() || atlas_w == 0 || atlas_h == 0 || kind <= 1.5 {
        return None;
    }
    let scale_u = v_color[2];
    // `Page::finish` scales `v.color[3]` by `SIDE / used_height` for all trimmed pages;
    // always prefer `v_color[3]` when populated so `kind >= 2.5` never samples the wrong V row.
    let scale_v = if v_color[3] > 1e-5 {
        v_color[3]
    } else {
        v_color[2]
    };
    if scale_u <= 1e-5 || scale_v <= 1e-5 {
        return None;
    }
    let lu = ((uv[0] - v_color[0]) / scale_u).rem_euclid(1.0) * scale_u;
    let lv = ((uv[1] - v_color[1]) / scale_v).rem_euclid(1.0) * scale_v;
    let au = (v_color[0] + lu).clamp(0.0, 0.9999);
    let av = (v_color[1] + lv).clamp(0.0, 0.9999);
    let x = ((au * atlas_w as f32) as usize).min(atlas_w - 1);
    let y = ((av * atlas_h as f32) as usize).min(atlas_h - 1);
    let idx = (y * atlas_w + x) * 4;
    if idx + 3 >= atlas.len() {
        return None;
    }
    let r = srgb_to_linear_u8(atlas[idx]);
    let g = srgb_to_linear_u8(atlas[idx + 1]);
    let b = srgb_to_linear_u8(atlas[idx + 2]);
    let a = atlas[idx + 3] as f32 / 255.0;
    Some(([r, g, b], a))
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RtPageDiag {
    pub used_thumb_atlas: bool,
    pub total_tris: usize,
    pub opaque_tris: usize,
    pub masked_tris: usize,
    pub semi_unmasked_tris: usize,
    pub dropped_transparent_tris: usize,
    pub degenerate_tris: usize,
    pub untextured_tris: usize,
}

fn extract_rt_triangles(
    vertices: &[Vertex],
    indices: &[u32],
    atlas: &[u8],
    atlas_w: usize,
    atlas_h: usize,
    used_thumb_atlas: bool,
) -> (Vec<RtMeshTriangle>, RtPageDiag) {
    let mut diag = RtPageDiag {
        used_thumb_atlas,
        ..Default::default()
    };
    let tri_count = indices.len() / 3;
    if tri_count == 0 {
        return (Vec::new(), diag);
    }
    // Never stride individual triangles (step > 1 deletes every 2nd triangle of quads!).
    // Keep a bounded per-page result, but do not let early alpha-cutout foliage
    // consume every slot before opaque building triangles later in the index stream.
    let mut out = Vec::with_capacity(tri_count.min(MAX_RT_TRIS_PER_PAGE));
    let mut replaceable_translucent = Vec::new();
    let mut next_replaceable = 0usize;
    let mut t = 0usize;
    while t < tri_count {
        if out.len() >= MAX_RT_TRIS_PER_PAGE && next_replaceable >= replaceable_translucent.len() {
            // The bounded set is now entirely opaque; no later triangle can
            // improve it, so stop without scanning the rest of a huge page.
            break;
        }
        let i0 = indices[t * 3] as usize;
        let i1 = indices[t * 3 + 1] as usize;
        let i2 = indices[t * 3 + 2] as usize;
        if let (Some(v0), Some(v1), Some(v2)) =
            (vertices.get(i0), vertices.get(i1), vertices.get(i2))
        {
            let a = v0.pos;
            let b = v1.pos;
            let c = v2.pos;
            let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let nx = e1[1] * e2[2] - e1[2] * e2[1];
            let ny = e1[2] * e2[0] - e1[0] * e2[2];
            let nz = e1[0] * e2[1] - e1[1] * e2[0];
            let len2 = nx * nx + ny * ny + nz * nz;
            if len2 > 1e-8 {
                let inv = len2.sqrt().recip();
                let geo_n = [nx * inv, ny * inv, nz * inv];
                // Preserve smooth artist-authored BMD vertex normals instead of
                // flat geometric triangle normals so curved roofs, pillars, and
                // trunks reflect smoothly without triangle faceting.
                let sx = v0.normal[0] + v1.normal[0] + v2.normal[0];
                let sy = v0.normal[1] + v1.normal[1] + v2.normal[1];
                let sz = v0.normal[2] + v1.normal[2] + v2.normal[2];
                let slen2 = sx * sx + sy * sy + sz * sz;
                let smooth_n = if slen2 > 1e-4 && sx.is_finite() && sy.is_finite() && sz.is_finite()
                {
                    let sinv = slen2.sqrt().recip();
                    let mut n = [sx * sinv, sy * sinv, sz * sinv];
                    if n[0] * geo_n[0] + n[1] * geo_n[1] + n[2] * geo_n[2] < 0.0 {
                        n = [-n[0], -n[1], -n[2]];
                    }
                    n
                } else {
                    geo_n
                };
                // Average baked vertex diffuse RGB (0xAARRGGBB) into linear albedo.
                let decode = |d: u32| -> [f32; 3] {
                    [
                        srgb_to_linear_u8(((d >> 16) & 0xff) as u8),
                        srgb_to_linear_u8(((d >> 8) & 0xff) as u8),
                        srgb_to_linear_u8((d & 0xff) as u8),
                    ]
                };
                let kind = v0.kind;
                let is_sdr_blend = (kind > 2.01 && kind < 2.03) || (kind > 2.11 && kind < 2.13);
                // Sample real RGBA8 texture atlas at 7 triangle points (centroid + 3 corners
                // + 3 mid-edges). Checking the 3 corners catches leaf cards whose opaque
                // cluster covers the interior while transparent margins live near corners.
                let uv_c = [
                    (v0.uv[0] + v1.uv[0] + v2.uv[0]) / 3.0,
                    (v0.uv[1] + v1.uv[1] + v2.uv[1]) / 3.0,
                ];
                let mut tex_rgb = [0.0f32; 3];
                let mut tex_rgb_w = 0.0f32;
                let mut tex_alpha_sum = 0.0f32;
                let mut tex_alpha_min = 1.0f32;
                let mut tex_samples = 0u32;
                for uv in [
                    uv_c,
                    v0.uv,
                    v1.uv,
                    v2.uv,
                    [(uv_c[0] + v0.uv[0]) * 0.5, (uv_c[1] + v0.uv[1]) * 0.5],
                    [(uv_c[0] + v1.uv[0]) * 0.5, (uv_c[1] + v1.uv[1]) * 0.5],
                    [(uv_c[0] + v2.uv[0]) * 0.5, (uv_c[1] + v2.uv[1]) * 0.5],
                ] {
                    if let Some((rgb, a)) =
                        sample_atlas_rgba(atlas, atlas_w, atlas_h, v0.color, kind, uv)
                    {
                        tex_samples += 1;
                        tex_alpha_sum += a;
                        if a < tex_alpha_min {
                            tex_alpha_min = a;
                        }
                        if a >= 0.20 {
                            tex_rgb[0] += rgb[0] * a;
                            tex_rgb[1] += rgb[1] * a;
                            tex_rgb[2] += rgb[2] * a;
                            tex_rgb_w += a;
                        }
                    }
                }
                let tex_alpha = if tex_samples > 0 {
                    Some(tex_alpha_sum / tex_samples as f32)
                } else {
                    diag.untextured_tris += 1;
                    None
                };
                // For any BMD triangle whose texture is not solidly opaque (`ta < 0.96`
                // or any corner/edge sample below 0.95), sample the exact 7x7 (49-bit)
                // texture alpha cutout mask so leaf cards never degrade to solid quads.
                let mut alpha_mask = 0u64;
                let mut mask_albedo = None;
                let mut mask_opacity = None;
                if let Some(ta) = tex_alpha {
                    if ta < 0.99 || tex_alpha_min < 0.98 {
                        let mut m_bits = 0u64;
                        let mut m_rgb = [0.0f32; 3];
                        let mut m_w = 0.0f32;
                        let mut m_hits = 0u32;
                        let mut m_max_a = 0.0f32;
                        for iy in 0..7u32 {
                            let tv = (iy as f32 + 0.5) / 7.0;
                            for ix in 0..7u32 {
                                let sv = (ix as f32 + 0.5) / 7.0;
                                let bx = sv;
                                let by = tv * (1.0 - sv);
                                let bw = 1.0 - bx - by;
                                let su = [
                                    v0.uv[0] * bw + v1.uv[0] * bx + v2.uv[0] * by,
                                    v0.uv[1] * bw + v1.uv[1] * bx + v2.uv[1] * by,
                                ];
                                if let Some((c, a)) =
                                    sample_atlas_rgba(atlas, atlas_w, atlas_h, v0.color, kind, su)
                                {
                                    if a > m_max_a {
                                        m_max_a = a;
                                    }
                                    if a >= 0.48 {
                                        m_bits |= 1u64 << (iy * 7 + ix);
                                        m_hits += 1;
                                        m_rgb[0] += c[0] * a;
                                        m_rgb[1] += c[1] * a;
                                        m_rgb[2] += c[2] * a;
                                        m_w += a;
                                    }
                                }
                            }
                        }
                        if m_hits == 0 && (!is_sdr_blend || m_max_a < 0.12) {
                            // Raster alpha-test (`tex.a < 0.5`) discards 100% of this triangle;
                            // drop it instead of emitting an unmasked speckled quad.
                            diag.dropped_transparent_tris += 1;
                            t += 1;
                            continue;
                        }
                        if m_hits > 0 && m_hits < 49 {
                            alpha_mask = m_bits;
                            mask_opacity =
                                Some((0.45 + 0.48 * (m_hits as f32 / 49.0)).clamp(0.45, 0.92));
                            if m_w > 1e-4 {
                                mask_albedo = Some([
                                    (m_rgb[0] / m_w).clamp(0.06, 0.95),
                                    (m_rgb[1] / m_w).clamp(0.06, 0.95),
                                    (m_rgb[2] / m_w).clamp(0.06, 0.95),
                                ]);
                            }
                        } else if m_hits == 49 && !is_sdr_blend {
                            // All 49 samples pass alpha-test: solid opaque leaf interior.
                            mask_opacity = Some(1.0);
                        }
                    }
                }
                let albedo = mask_albedo.unwrap_or_else(|| {
                    if tex_rgb_w > 1e-4 {
                        [
                            (tex_rgb[0] / tex_rgb_w).clamp(0.06, 0.95),
                            (tex_rgb[1] / tex_rgb_w).clamp(0.06, 0.95),
                            (tex_rgb[2] / tex_rgb_w).clamp(0.06, 0.95),
                        ]
                    } else {
                        let has_rgb = ((v0.diffuse | v1.diffuse | v2.diffuse) & 0x00ff_ffff) != 0;
                        if has_rgb {
                            let c0 = decode(v0.diffuse);
                            let c1 = decode(v1.diffuse);
                            let c2 = decode(v2.diffuse);
                            [
                                ((c0[0] + c1[0] + c2[0]) / 3.0).clamp(0.12, 0.92),
                                ((c0[1] + c1[1] + c2[1]) / 3.0).clamp(0.12, 0.92),
                                ((c0[2] + c1[2] + c2[2]) / 3.0).clamp(0.12, 0.92),
                            ]
                        } else {
                            [0.42, 0.40, 0.37]
                        }
                    }
                });
                let a0 = ((v0.diffuse >> 24) & 0xff) as f32 / 255.0;
                let a1 = ((v1.diffuse >> 24) & 0xff) as f32 / 255.0;
                let a2 = ((v2.diffuse >> 24) & 0xff) as f32 / 255.0;
                let v_alpha = ((a0 + a1 + a2) / 3.0).clamp(0.0, 1.0);
                let opacity = if let Some(mo) = mask_opacity {
                    mo
                } else if let Some(ta) = tex_alpha {
                    if ta < 0.92 {
                        (ta * 0.80).clamp(0.28, 0.86)
                    } else if is_sdr_blend {
                        if v_alpha > 0.01 {
                            (v_alpha * 0.65).clamp(0.25, 0.85)
                        } else {
                            0.55
                        }
                    } else {
                        1.0
                    }
                } else if is_sdr_blend {
                    if v_alpha > 0.01 {
                        (v_alpha * 0.65).clamp(0.25, 0.85)
                    } else {
                        0.55
                    }
                } else if kind > 3.5 {
                    if v_alpha > 0.01 {
                        (v_alpha * 0.75).clamp(0.35, 0.90)
                    } else {
                        0.65
                    }
                } else {
                    1.0
                };
                diag.total_tris += 1;
                if alpha_mask != 0 {
                    diag.masked_tris += 1;
                } else if opacity >= 0.99 {
                    diag.opaque_tris += 1;
                } else {
                    diag.semi_unmasked_tris += 1;
                }
                let triangle = RtMeshTriangle {
                    a,
                    b,
                    c,
                    normal: smooth_n,
                    albedo,
                    opacity,
                    alpha_mask,
                };
                retain_rt_triangle(
                    &mut out,
                    &mut replaceable_translucent,
                    &mut next_replaceable,
                    triangle,
                    MAX_RT_TRIS_PER_PAGE,
                );
            } else {
                diag.degenerate_tris += 1;
            }
        }
        t += 1;
    }
    (out, diag)
}

/// Compact downsampled RGBA8 atlas thumbnail (`(width, height, rgba)`) kept on
/// `GpuPage` and shared via `Arc` across `shared_atlas` pages so deduplicated
/// scenery still extracts true textured RGB albedo and alpha cutouts for RT.
type AtlasThumb = Arc<(usize, usize, Vec<u8>)>;

fn page_index_format(vertex_count: usize) -> wgpu::IndexFormat {
    if vertex_count <= u16::MAX as usize + 1 {
        wgpu::IndexFormat::Uint16
    } else {
        wgpu::IndexFormat::Uint32
    }
}

/// A detached local-scene atlas texture that can be filled by a later page.
pub struct ReusableAtlas {
    texture: Arc<wgpu::Texture>,
    format: wgpu::TextureFormat,
    height: u32,
    allocation: Arc<crate::mem_stats::Allocation>,
}

/// Free-list for local scenery atlas textures. Reuse is exact-size and bounded
/// so camera flythroughs avoid repeated texture creation without retaining an
/// unbounded history of every atlas ever encountered.
#[derive(Default)]
pub struct AtlasPagePool {
    available: std::collections::VecDeque<ReusableAtlas>,
    bytes: u64,
}

impl AtlasPagePool {
    const MAX_BYTES: u64 = 128 * 1024 * 1024;

    pub fn take(&mut self, format: wgpu::TextureFormat, height: u32) -> Option<ReusableAtlas> {
        let index = self
            .available
            .iter()
            .position(|entry| entry.format == format && entry.height == height)?;
        let entry = self.available.remove(index)?;
        self.bytes = self.bytes.saturating_sub(entry.allocation.bytes());
        Some(entry)
    }

    pub fn recycle(&mut self, page: GpuPage) {
        let Some(entry) = page.into_reusable_atlas() else {
            return;
        };
        let bytes = entry.allocation.bytes();
        if bytes > Self::MAX_BYTES {
            return;
        }
        while self.bytes.saturating_add(bytes) > Self::MAX_BYTES {
            let Some(oldest) = self.available.pop_front() else {
                break;
            };
            self.bytes = self.bytes.saturating_sub(oldest.allocation.bytes());
        }
        self.bytes = self.bytes.saturating_add(bytes);
        self.available.push_back(entry);
    }
}

pub struct GpuPage {
    vertex: wgpu::Buffer,
    index: wgpu::Buffer,
    index_format: wgpu::IndexFormat,
    index_bytes_saved: u64,
    count: u32,
    normal: Arc<wgpu::BindGroup>,
    reflected: Arc<wgpu::BindGroup>,
    atlas_texture: Arc<wgpu::Texture>,
    pbr_texture: Arc<wgpu::Texture>,
    _pbr_allocation: std::sync::Arc<crate::mem_stats::Allocation>,
    atlas_thumb: AtlasThumb,
    atlas_allocation: std::sync::Arc<crate::mem_stats::Allocation>,
    _vertex_allocation: crate::mem_stats::Allocation,
    _index_allocation: crate::mem_stats::Allocation,
    atlas_format: wgpu::TextureFormat,
    placements: Vec<PlacementRange>,
    /// Per-view contiguous ranges folded once at upload. These are the same
    /// index ranges draw_selected used to rebuild and allocate every frame.
    draw_spans: [Vec<(u32, u32)>; 3],
    /// Immutable GPU command lists batch all visible spans of each view into one call.
    draw_args: [Option<wgpu::Buffer>; 3],
    /// Pages with no placement records are explicit diagnostic full-page draws.
    full_draw: bool,
    bounds: Vec<PlacementBounds>,
    page_min: [f32; 3],
    page_max: [f32; 3],
    page_has_sdr: bool,
    rt_triangles: Arc<[RtMeshTriangle]>,
    rt_diag: RtPageDiag,
    /// Static placement bounds are re-tested only when this page's view changes.
    /// Separate cached visibility for ordinary and SDR-only replays.
    visible_cache: std::collections::VecDeque<PageVisibleRuns>,
}
#[derive(Clone)]
struct WorldPageMeta {
    count: u32,
    placements: Vec<PlacementRange>,
    bounds: Vec<PlacementBounds>,
    page_min: [f32; 3],
    page_max: [f32; 3],
    page_has_sdr: bool,
}
impl WorldPageMeta {
    fn take_from_page(page: &mut Page) -> Self {
        Self {
            count: page.indices.len() as u32,
            placements: std::mem::take(&mut page.placements),
            bounds: std::mem::take(&mut page.bounds),
            page_min: page.page_min,
            page_max: page.page_max,
            page_has_sdr: page.page_has_sdr,
        }
    }
    fn from_gpu(page: &GpuPage) -> Self {
        Self {
            count: page.count,
            placements: page.placements.clone(),
            bounds: page.bounds.clone(),
            page_min: page.page_min,
            page_max: page.page_max,
            page_has_sdr: page.page_has_sdr,
        }
    }
}

/// Optional host-registered GPU compute BC1/BC3 uploader backed by
/// `src/scenery_bc_gpu.rs`. Registered by `src/gpu.rs` so standalone check
/// binaries compiling `world_objects.rs` need no extra shader modules.
pub type GpuBcUploadFn = fn(
    &wgpu::Device,
    &wgpu::Queue,
    &[(u32, u32, &[u8])],
    bool,
    &wgpu::Texture,
) -> Result<(), String>;
static GPU_BC_UPLOADER: std::sync::OnceLock<GpuBcUploadFn> = std::sync::OnceLock::new();
pub fn set_gpu_bc_uploader(f: GpuBcUploadFn) {
    let _ = GPU_BC_UPLOADER.set(f);
}

impl GpuPage {
    fn into_reusable_atlas(self) -> Option<ReusableAtlas> {
        let Self {
            normal,
            reflected,
            atlas_texture,
            atlas_format,
            atlas_allocation,
            ..
        } = self;
        if Arc::strong_count(&atlas_texture) != 1
            || Arc::strong_count(&normal) != 1
            || Arc::strong_count(&reflected) != 1
        {
            return None;
        }
        // Bind groups hold the old view. Drop them before returning the texture
        // to the pool; queue order keeps already-submitted draws ahead of reuse.
        drop(normal);
        drop(reflected);
        let height = atlas_texture.size().height;
        Some(ReusableAtlas {
            texture: atlas_texture,
            format: atlas_format,
            height,
            allocation: atlas_allocation,
        })
    }

    pub fn release_cpu_ranges(&mut self) {
        self.placements.clear();
        self.placements.shrink_to_fit();
        self.bounds.clear();
        self.bounds.shrink_to_fit();
    }

    /// Call after all pages using this shared atlas completed RT extraction.
    /// The thumbnail is shared with Arc, so the final owner releases the pixels.
    pub fn release_cpu_sources(&mut self) {
        let bytes = if Arc::strong_count(&self.atlas_thumb) == 1 {
            self.atlas_thumb.2.capacity()
        } else {
            0
        };
        self.atlas_thumb = Arc::new((0, 0, Vec::new()));
        if bytes > 0 {
            eprintln!(
                "[MEM] scenery RT atlas thumbnail released {:.2} MiB",
                bytes as f64 / (1024.0 * 1024.0)
            );
        }
    }

    pub fn upload(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        normal: &wgpu::Buffer,
        reflected: &wgpu::Buffer,
        page: Page,
    ) -> Self {
        Self::upload_with_pool(
            device, queue, layout, sampler, normal, reflected, page, None,
        )
    }

    /// Upload a new local page, reusing an exact-size detached atlas texture
    /// when the bounded local page pool has one available.
    pub fn upload_reusing(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        normal: &wgpu::Buffer,
        reflected: &wgpu::Buffer,
        page: Page,
        pool: &mut AtlasPagePool,
    ) -> Self {
        Self::upload_with_pool(
            device,
            queue,
            layout,
            sampler,
            normal,
            reflected,
            page,
            Some(pool),
        )
    }

    fn upload_with_pool(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        normal: &wgpu::Buffer,
        reflected: &wgpu::Buffer,
        mut page: Page,
        mut pool: Option<&mut AtlasPagePool>,
    ) -> Self {
        assert!(
            page.shared_atlas.is_none(),
            "shared atlas requires upload_world"
        );
        let compressed = page.compressed_atlas.as_ref().filter(|_| {
            device
                .features()
                .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
        });
        let can_gpu_bc = compressed.is_none()
            && GPU_BC_UPLOADER.get().is_some()
            && device
                .features()
                .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
            && page.used_height >= 4
            && page.mips.len() == 7
            && page.atlas.len() >= SIDE * page.used_height * 4;
        let gpu_bc_has_alpha = if can_gpu_bc {
            page.atlas[3..SIDE * page.used_height * 4]
                .iter()
                .step_by(4)
                .any(|&a| a < 250)
        } else {
            false
        };
        let atlas_format = match compressed.map(|atlas| atlas.format) {
            Some(crate::scenery_bc::AtlasFormat::Bc1) => wgpu::TextureFormat::Bc1RgbaUnorm,
            Some(crate::scenery_bc::AtlasFormat::Bc3) => wgpu::TextureFormat::Bc3RgbaUnorm,
            None if can_gpu_bc && gpu_bc_has_alpha => wgpu::TextureFormat::Bc3RgbaUnorm,
            None if can_gpu_bc => wgpu::TextureFormat::Bc1RgbaUnorm,
            None => wgpu::TextureFormat::Rgba8Unorm,
        };
        let reused = pool
            .as_deref_mut()
            .and_then(|pool| pool.take(atlas_format, page.used_height as u32));
        let (image, reused_allocation) = match reused {
            Some(entry) => (entry.texture, Some(entry.allocation)),
            None => (
                Arc::new(device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(if compressed.is_some() {
                        "local scenery atlas (native BC)"
                    } else {
                        "local scenery atlas (RGBA fallback)"
                    }),
                    size: wgpu::Extent3d {
                        width: SIDE as u32,
                        height: page.used_height as u32,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 8,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: atlas_format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                })),
                None,
            ),
        };
        if let Some(compressed) = compressed {
            let block_bytes = compressed.format.bytes_per_block() as u32;
            for (mip_level, level) in compressed.levels.iter().enumerate() {
                let width = (SIDE as u32 >> mip_level).max(1);
                let height = (page.used_height as u32 >> mip_level).max(1);
                let blocks_x = width.div_ceil(4);
                let blocks_y = height.div_ceil(4);
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &image,
                        mip_level: mip_level as u32,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    level,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(blocks_x * block_bytes),
                        rows_per_image: Some(blocks_y),
                    },
                    wgpu::Extent3d {
                        width: blocks_x * 4,
                        height: blocks_y * 4,
                        depth_or_array_layers: 1,
                    },
                );
            }
        } else if can_gpu_bc {
            let mut levels: Vec<(u32, u32, &[u8])> = Vec::with_capacity(8);
            let mut w = SIDE as u32;
            let mut h = page.used_height as u32;
            levels.push((w, h, &page.atlas[..SIDE * page.used_height * 4]));
            for mip in &page.mips {
                w = (w / 2).max(1);
                h = (h / 2).max(1);
                levels.push((w, h, mip.as_slice()));
            }
            if let Some(uploader) = GPU_BC_UPLOADER.get() {
                if let Err(err) = uploader(device, queue, &levels, gpu_bc_has_alpha, &image) {
                    eprintln!("[world_objects] GPU BC encode failed ({err})");
                }
            }
        } else {
            let mut width = SIDE;
            let mut height = page.used_height;
            for mip in 0..8u32 {
                let level = if mip == 0 {
                    &page.atlas
                } else {
                    &page.mips[(mip - 1) as usize]
                };
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &image,
                        mip_level: mip,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    level,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some((width * 4) as u32),
                        rows_per_image: Some(height as u32),
                    },
                    wgpu::Extent3d {
                        width: width as u32,
                        height: height as u32,
                        depth_or_array_layers: 1,
                    },
                );
                width /= 2;
                height /= 2;
            }
        }
        let atlas_bytes = compressed
            .map(|atlas| atlas.total_bytes)
            .unwrap_or_else(|| page.atlas.len() + page.mips.iter().map(Vec::len).sum::<usize>());
        let atlas_allocation = reused_allocation.unwrap_or_else(|| {
            std::sync::Arc::new(crate::mem_stats::Allocation::new(
                crate::mem_stats::Category::ScenerAtlas,
                atlas_bytes as u64,
            ))
        });
        let view = image.create_view(&Default::default());
        let pbr_height = (page.used_height / 2).max(1);
        let pbr_expected = PBR_SIDE * pbr_height * 4;
        if page.pbr_atlas.len() != pbr_expected {
            let mut neutral = vec![128u8; pbr_expected];
            for px in neutral.chunks_exact_mut(4) {
                px[3] = 230;
            }
            page.pbr_atlas = neutral;
        }
        if page.pbr_mips.len() != 7 {
            page.pbr_mips = generate_pbr_mips(&page.pbr_atlas, pbr_height);
        }
        let pbr_image = Arc::new(device.create_texture(&wgpu::TextureDescriptor {
            label: Some("local scenery PBR material atlas"),
            size: wgpu::Extent3d {
                width: PBR_SIDE as u32,
                height: pbr_height as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 8,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        }));
        {
            let mut width = PBR_SIDE;
            let mut height = pbr_height;
            for mip in 0..8u32 {
                let level = if mip == 0 {
                    &page.pbr_atlas
                } else {
                    &page.pbr_mips[(mip - 1) as usize]
                };
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &pbr_image,
                        mip_level: mip,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    level,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some((width * 4) as u32),
                        rows_per_image: Some(height as u32),
                    },
                    wgpu::Extent3d {
                        width: width as u32,
                        height: height as u32,
                        depth_or_array_layers: 1,
                    },
                );
                width /= 2;
                height /= 2;
            }
        }
        let pbr_bytes = page.pbr_atlas.len() + page.pbr_mips.iter().map(Vec::len).sum::<usize>();
        let pbr_allocation = std::sync::Arc::new(crate::mem_stats::Allocation::new(
            crate::mem_stats::Category::ScenerAtlas,
            pbr_bytes as u64,
        ));
        let pbr_view = pbr_image.create_view(&Default::default());
        let make = |buf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("whole-world object material"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&pbr_view),
                    },
                ],
            })
        };
        let normal = Arc::new(make(normal));
        let reflected = Arc::new(make(reflected));
        // Retain mip 2 (1024 x used_height/4, 32x32 px per 128px leaf tile) for
        // shared-atlas RT texture & 7x7 alpha cutout extraction. Only ~22 base atlases
        // exist across the whole world, so mip 2 keeps foliage cutouts razor-sharp
        // instead of smearing transparent leaf margins into solid quads at mip 4.
        let atlas_thumb: AtlasThumb = if let Some(mip2) = page.mips.get_mut(1) {
            let saved = page.atlas.len().saturating_sub(mip2.len());
            eprintln!(
                "[MEM] thumb saved {:.1} MiB (mip-2 atlas thumbnail)",
                saved as f64 / (1024.0 * 1024.0)
            );
            Arc::new((
                (SIDE / 4).max(1),
                (page.used_height / 4).max(1),
                std::mem::take(mip2),
            ))
        } else {
            // The RT cutout extractor still needs the authored atlas. Move it only
            // after extraction instead of duplicating the full RGBA allocation.
            Arc::new((SIDE, page.used_height, Vec::new()))
        };
        Self::geometry(
            device,
            page,
            normal,
            reflected,
            image,
            pbr_image,
            atlas_thumb,
            atlas_format,
            atlas_allocation,
            pbr_allocation,
        )
    }
    /// Upload only geometry for a reused atlas. Bind groups keep the exact
    /// original texture/view alive; no second allocation or texture upload.
    pub fn upload_world(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        normal: &wgpu::Buffer,
        reflected: &wgpu::Buffer,
        existing: &[Self],
        page: Page,
    ) -> Self {
        if let Some(source) = page.shared_atlas {
            let source = existing
                .get(source)
                .expect("shared atlas must precede its geometry");
            Self::geometry(
                device,
                page,
                Arc::clone(&source.normal),
                Arc::clone(&source.reflected),
                Arc::clone(&source.atlas_texture),
                Arc::clone(&source.pbr_texture),
                Arc::clone(&source.atlas_thumb),
                source.atlas_format,
                Arc::clone(&source.atlas_allocation),
                Arc::clone(&source._pbr_allocation),
            )
        } else {
            Self::upload(device, queue, layout, sampler, normal, reflected, page)
        }
    }
    pub fn atlas_format(&self) -> wgpu::TextureFormat {
        self.atlas_format
    }
    pub fn rt_triangles(&self) -> &[RtMeshTriangle] {
        &self.rt_triangles
    }
    pub fn rt_triangles_arc(&self) -> Arc<[RtMeshTriangle]> {
        Arc::clone(&self.rt_triangles)
    }
    pub fn rt_diag(&self) -> RtPageDiag {
        self.rt_diag
    }

    pub fn page_bounds(&self) -> ([f32; 3], [f32; 3]) {
        (self.page_min, self.page_max)
    }

    pub fn placement_bounds(&self) -> &[PlacementBounds] {
        &self.bounds
    }

    fn geometry(
        device: &wgpu::Device,
        mut page: Page,
        normal: Arc<wgpu::BindGroup>,
        reflected: Arc<wgpu::BindGroup>,
        atlas_texture: Arc<wgpu::Texture>,
        pbr_texture: Arc<wgpu::Texture>,
        mut atlas_thumb: AtlasThumb,
        atlas_format: wgpu::TextureFormat,
        atlas_allocation: std::sync::Arc<crate::mem_stats::Allocation>,
        pbr_allocation: std::sync::Arc<crate::mem_stats::Allocation>,
    ) -> Self {
        use wgpu::util::DeviceExt;
        let (rt_triangles, rt_diag) = if let Some(precomputed) = page.rt_triangles.take() {
            precomputed
        } else if !page.atlas.is_empty() {
            let atlas_h = page.atlas.len() / (SIDE * 4);
            let (rt_vec, rt_diag) = extract_rt_triangles(
                &page.vertices,
                &page.indices,
                &page.atlas,
                SIDE,
                atlas_h,
                false,
            );
            (rt_vec.into(), rt_diag)
        } else {
            let (rt_vec, rt_diag) = extract_rt_triangles(
                &page.vertices,
                &page.indices,
                &atlas_thumb.2,
                atlas_thumb.0,
                atlas_thumb.1,
                true,
            );
            (rt_vec.into(), rt_diag)
        };
        if atlas_thumb.2.is_empty() && !page.atlas.is_empty() {
            let saved = page.atlas.len();
            atlas_thumb = Arc::new((SIDE, page.used_height, std::mem::take(&mut page.atlas)));
            eprintln!(
                "[MEM] thumb saved {:.1} MiB (moved fallback atlas after RT extraction)",
                saved as f64 / (1024.0 * 1024.0)
            );
        }
        let vertex = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("whole-world object vertices"),
            contents: bytemuck::cast_slice(&page.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_format = page_index_format(page.vertices.len());
        let (index, index_bytes_saved) = match index_format {
            wgpu::IndexFormat::Uint16 => {
                // Prefer indices pre-narrowed by the background worker so the
                // render thread uploads directly without a conversion loop.
                let narrow: Vec<u16> = page
                    .narrow_indices
                    .take()
                    .unwrap_or_else(|| page.indices.iter().map(|&index| index as u16).collect());
                (
                    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("whole-world object indices (u16)"),
                        contents: bytemuck::cast_slice(&narrow),
                        usage: wgpu::BufferUsages::INDEX,
                    }),
                    (narrow.len() * std::mem::size_of::<u16>()) as u64,
                )
            }
            wgpu::IndexFormat::Uint32 => (
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("whole-world object indices (u32)"),
                    contents: bytemuck::cast_slice(&page.indices),
                    usage: wgpu::BufferUsages::INDEX,
                }),
                0,
            ),
        };
        if index_bytes_saved > 0 {
            eprintln!(
                "[MEM] scenery page indices u16 saved={:.2} MiB vertices={} indices={}",
                index_bytes_saved as f64 / (1024.0 * 1024.0),
                page.vertices.len(),
                page.indices.len()
            );
        }
        // RT extraction at the top of geometry() and GPU buffer creation are
        // finished. Keep draw metadata and the compact RT triangles, not the
        // source arrays needed only for upload.
        let count = page.indices.len() as u32;
        let vertex_bytes = page.vertices.capacity() * std::mem::size_of::<Vertex>();
        let index_bytes = page.indices.capacity() * std::mem::size_of::<u32>();
        let atlas_bytes = page.atlas.capacity()
            + page.mips.iter().map(Vec::capacity).sum::<usize>()
            + page.pbr_atlas.capacity()
            + page.pbr_mips.iter().map(Vec::capacity).sum::<usize>()
            + page.compressed_atlas.as_ref().map_or(0, |atlas| {
                atlas.levels.iter().map(Vec::capacity).sum::<usize>()
            });
        drop(page.vertices);
        drop(page.indices);
        drop(page.atlas);
        drop(page.mips);
        drop(page.pbr_atlas);
        drop(page.pbr_mips);
        drop(page.compressed_atlas);
        let released = vertex_bytes + index_bytes + atlas_bytes;
        if released >= 1024 * 1024 {
            crate::diag!(
                TimingLoad,
                "[MEM] scenery CPU upload sources released {:.2} MiB",
                released as f64 / (1024.0 * 1024.0)
            );
        }
        let vertex_allocation =
            crate::mem_stats::Allocation::new(crate::mem_stats::Category::Other, vertex.size());
        let index_allocation =
            crate::mem_stats::Allocation::new(crate::mem_stats::Category::Other, index.size());
        let full_draw = page.placements.is_empty();
        if full_draw {
            eprintln!("scenery page has no placement visibility ranges; drawing all indices");
        }
        // Main, fog, minimap and full-map share the default visibility rule.
        // Only reflection/refraction have different native gates.
        let draw_spans = [
            fold_page_spans(&page.placements, Pass::Main),
            fold_page_spans(&page.placements, Pass::Reflection),
            fold_page_spans(&page.placements, Pass::Refraction),
        ];
        // Multi-draw indirect is core on wgpu 30; the commands built below use
        // `first_instance: 0`, so the optional `INDIRECT_FIRST_INSTANCE`
        // feature is not required here (see crate::indirect_args). Gating on it
        // silently dropped batching on adapters lacking the feature.
        let draw_args = if crate::indirect_args::multi_draw(device) {
            std::array::from_fn(|index| {
                let commands = page_draw_args(&draw_spans[index]);
                (!commands.is_empty()).then(|| {
                    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("scenery page indirect draw list"),
                        contents: bytemuck::cast_slice(&commands),
                        usage: wgpu::BufferUsages::INDIRECT,
                    })
                })
            })
        } else {
            std::array::from_fn(|_| None)
        };
        Self {
            vertex,
            index,
            index_format,
            index_bytes_saved,
            count,
            normal,
            reflected,
            atlas_texture,
            pbr_texture,
            _pbr_allocation: pbr_allocation,
            atlas_thumb,
            atlas_allocation,
            _vertex_allocation: vertex_allocation,
            _index_allocation: index_allocation,
            atlas_format,
            placements: page.placements,
            draw_spans,
            draw_args,
            full_draw,
            bounds: page.bounds,
            page_min: page.page_min,
            page_max: page.page_max,
            page_has_sdr: page.page_has_sdr,
            rt_triangles,
            rt_diag,
            visible_cache: std::collections::VecDeque::new(),
        }
    }
    pub fn index_bytes_saved(&self) -> u64 {
        self.index_bytes_saved
    }

    /// Submits only the placements the recovered EC-BSD flags admit in this
    /// view. A page built without per-placement ranges is a diagnostic page:
    /// draw it in full, but say so instead of silently dropping it.
    pub fn draw_selected<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        reflected: bool,
        view: Pass,
    ) {
        pass.set_bind_group(
            0,
            if reflected {
                self.reflected.as_ref()
            } else {
                self.normal.as_ref()
            },
            &[],
        );
        pass.set_vertex_buffer(0, self.vertex.slice(..));
        pass.set_index_buffer(self.index.slice(..), self.index_format);
        if self.full_draw {
            pass.draw_indexed(0..self.count, 0, 0..1);
            return;
        }
        let view_index = match view {
            Pass::Main | Pass::Fog | Pass::Minimap | Pass::FullMap => 0,
            Pass::Reflection => 1,
            Pass::Refraction => 2,
        };
        if let Some(args) = &self.draw_args[view_index] {
            pass.multi_draw_indexed_indirect(args, 0, self.draw_spans[view_index].len() as u32);
        } else {
            for &(start, end) in &self.draw_spans[view_index] {
                pass.draw_indexed(start..end, 0, 0..1);
            }
        }
    }
    /// Freeze the original submission sequence once loading is complete.
    /// Texture sharing changes storage, never coplanar/depth-tie winners.
    pub fn draw_order(pages: &[Self]) -> Vec<(usize, usize)> {
        let mut order = Vec::new();
        for (page, p) in pages.iter().enumerate() {
            if p.placements.is_empty() {
                order.push((u64::MAX, page, usize::MAX));
            } else {
                for (range, r) in p.placements.iter().enumerate() {
                    order.push((r.order, page, range));
                }
            }
        }
        order.sort_unstable();
        order
            .into_iter()
            .map(|(_, page, range)| (page, range))
            .collect()
    }
    /// Commands for one view, built from the live pages.
    pub fn draw_commands(pages: &[Self], order: &[(usize, usize)], view: Pass) -> Vec<DrawCmd> {
        let spans: Vec<PageSpans> = pages
            .iter()
            .map(|p| PageSpans {
                count: p.count,
                placements: &p.placements,
            })
            .collect();
        fold_commands(&spans, order, view)
    }
    /// The command lists the viewer keeps for the whole-world pages: the main
    /// (unfiltered) list, then the reflection and refraction gates.
    pub fn world_commands(pages: &[Self]) -> [Vec<DrawCmd>; WORLD_VIEWS] {
        let order = Self::draw_order(pages);
        [
            Self::draw_commands(pages, &order, Pass::Main),
            Self::draw_commands(pages, &order, Pass::Reflection),
            Self::draw_commands(pages, &order, Pass::Refraction),
        ]
    }
    /// Which `world_commands` list a pass reads. Fog, minimap and full-map see
    /// exactly what the main view sees, so they share its list.
    pub fn world_view_slot(pass: Pass) -> usize {
        match pass {
            Pass::Reflection => 1,
            Pass::Refraction => 2,
            Pass::Main | Pass::Fog | Pass::Minimap | Pass::FullMap => 0,
        }
    }
    /// Issue a command list: bind on a page change, one draw per command.
    pub fn draw_world<'a>(
        pages: &'a [Self],
        cmds: &[DrawCmd],
        pass: &mut wgpu::RenderPass<'a>,
        reflected: bool,
    ) {
        let mut bound = None;
        for cmd in cmds {
            let p = &pages[cmd.page];
            if bound != Some(cmd.page) {
                pass.set_bind_group(
                    0,
                    if reflected {
                        p.reflected.as_ref()
                    } else {
                        p.normal.as_ref()
                    },
                    &[],
                );
                pass.set_vertex_buffer(0, p.vertex.slice(..));
                pass.set_index_buffer(p.index.slice(..), p.index_format);
                bound = Some(cmd.page);
            }
            pass.draw_indexed(cmd.start..cmd.end, 0, 0..1);
        }
    }

    pub fn world_culled_commands(pages: &[Self]) -> [WorldDrawList; WORLD_VIEWS] {
        let metadata = pages
            .iter()
            .map(WorldPageMeta::from_gpu)
            .collect::<Vec<_>>();
        world_culled_commands_from_meta(&metadata)
    }

    pub fn prepare_world_culled(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        list: &mut WorldDrawList,
        frustum: &[[f32; 4]; 6],
        sdr_only: bool,
        cull_slot: usize,
        hiz: Option<(&crate::hiz::Pyramid, [[f32; 4]; 4])>,
        subpixel: Option<([[f32; 4]; 4], u32, u32)>,
    ) {
        if sdr_only && !list.any_sdr {
            return;
        }
        let frustum = cached_culling_frustum(*frustum);
        if crate::indirect_args::multi_draw(device) {
            if list.gpu_cull.is_none() {
                list.gpu_cull = WorldGpuCull::new(device, &list.cmds);
            }
            if let Some(cull) = list.gpu_cull.as_mut() {
                cull.prepare(
                    device,
                    queue,
                    encoder,
                    frustum,
                    sdr_only,
                    list.cmds.len(),
                    cull_slot,
                    hiz,
                    subpixel,
                );
                return;
            }
        }
        // CPU fallback for devices without storage-buffer/MultiDraw support or
        // command lists larger than the adapter's storage-buffer binding limit.
        if let Some(index) = list
            .visible_cache
            .iter()
            .position(|entry| entry.frustum == frustum && entry.sdr_only == sdr_only)
        {
            let last = list.visible_cache.len() - 1;
            if index != last {
                let mut entry = list.visible_cache.remove(index).expect("cache index valid");
                entry.stable_frames = entry.stable_frames.saturating_add(1).min(3);
                list.visible_cache.push_back(entry);
            } else {
                let entry = &mut list.visible_cache[index];
                entry.stable_frames = entry.stable_frames.saturating_add(1).min(3);
            }
            return;
        }
        let mut runs = Vec::new();
        world_visible_runs_into(list, &frustum, sdr_only, &mut runs);
        let mut indirect = Vec::new();
        if crate::indirect_args::multi_draw(device) {
            use wgpu::util::DeviceExt;
            let mut cursor = 0usize;
            while cursor < runs.len() {
                let page = runs[cursor].0;
                let start = cursor;
                while cursor < runs.len() && runs[cursor].0 == page {
                    cursor += 1;
                }
                let commands: Vec<_> = runs[start..cursor]
                    .iter()
                    .map(|(_, first, end)| crate::indirect_args::DrawIndexedArgs {
                        index_count: end - first,
                        instance_count: 1,
                        first_index: *first,
                        base_vertex: 0,
                        first_instance: 0,
                    })
                    .collect();
                let args = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("whole-world scenery visible indirect draws"),
                    contents: bytemuck::cast_slice(&commands),
                    usage: wgpu::BufferUsages::INDIRECT,
                });
                indirect.push(WorldIndirectPage {
                    page,
                    args: std::sync::Arc::new(args),
                    count: commands.len() as u32,
                });
            }
        }
        if list.visible_cache.len() == WORLD_VISIBLE_CACHE_LIMIT {
            list.visible_cache.pop_front();
        }
        // Compare only with the most recent preparation for this pipeline
        // variant. Returning A -> B -> A restarts the warm-up rather than
        // inheriting A's older stability count.
        let stable_frames = list
            .visible_cache
            .iter()
            .rev()
            .find(|entry| entry.sdr_only == sdr_only)
            .map_or(1, |entry| {
                next_stable_visibility(&entry.runs, &runs, entry.stable_frames)
            });
        list.visible_cache.push_back(WorldVisibleRuns {
            frustum,
            sdr_only,
            runs,
            indirect,
            bundles: [None, None],
            stable_frames,
        });
    }

    /// Records reusable commands for the CPU-culling fallback. The native
    /// MultiDrawIndirect path is intentionally left alone: one multi-draw call
    /// per page is cheaper than expanding it into individual bundle commands.
    pub fn prepare_world_culled_bundles(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        regular_pipeline: &wgpu::RenderPipeline,
        sdr_pipeline: &wgpu::RenderPipeline,
        pages: &[Self],
        list: &mut WorldDrawList,
        frustum: &[[f32; 4]; 6],
        sdr_only: bool,
        reflected: bool,
    ) {
        if (sdr_only && !list.any_sdr) || list.gpu_cull.is_some() {
            return;
        }
        let frustum = cached_culling_frustum(*frustum);
        let Some(index) = list
            .visible_cache
            .iter()
            .rposition(|entry| entry.frustum == frustum && entry.sdr_only == sdr_only)
        else {
            return;
        };
        let slot = usize::from(reflected);
        {
            let visible = &list.visible_cache[index];
            // A bundle is worthwhile only for a long direct-draw list that has
            // survived several consecutive frame preparations. Keep the early
            // changing-camera frames on the direct path.
            if !visible.indirect.is_empty()
                || visible.runs.len() <= 2
                || visible.stable_frames < 3
                || visible.bundles[slot].is_some()
            {
                return;
            }
        }

        // Frustum keys are deliberately separate for culling correctness, but
        // the recorded commands depend only on the actual ordered run list,
        // pipeline variant and reflected bind groups. Reuse a previous bundle
        // when camera movement changes the frustum without changing visibility.
        let shared = {
            let target = &list.visible_cache[index];
            list.visible_cache
                .iter()
                .enumerate()
                .rev()
                .find(|(candidate, entry)| {
                    *candidate != index
                        && entry.sdr_only == target.sdr_only
                        && entry.runs == target.runs
                })
                .and_then(|(_, entry)| entry.bundles[slot].as_ref())
                .cloned()
        };
        if let Some(bundle) = shared {
            list.visible_cache[index].bundles[slot] = Some(bundle);
            return;
        }

        let pipeline = if sdr_only {
            sdr_pipeline
        } else {
            regular_pipeline
        };
        let bundle = {
            let visible = &list.visible_cache[index];
            let mut encoder =
                scenery_bundle_encoder(device, format, "whole-world scenery CPU-cull bundle");
            encoder.set_pipeline(pipeline);
            let mut bound = None;
            for &(page_index, start, end) in &visible.runs {
                if bound != Some(page_index) {
                    let page = &pages[page_index];
                    encoder.set_bind_group(
                        0,
                        if reflected {
                            page.reflected.as_ref()
                        } else {
                            page.normal.as_ref()
                        },
                        &[],
                    );
                    encoder.set_vertex_buffer(0, page.vertex.slice(..));
                    encoder.set_index_buffer(page.index.slice(..), page.index_format);
                    bound = Some(page_index);
                }
                encoder.draw_indexed(start..end, 0, 0..1);
            }
            std::sync::Arc::new(encoder.finish(&wgpu::RenderBundleDescriptor {
                label: Some("whole-world scenery CPU-cull bundle"),
            }))
        };
        list.visible_cache[index].bundles[slot] = Some(bundle);
        crate::perf_timing::scenery_bundle_record();
    }

    pub fn draw_world_culled<'a>(
        pages: &'a [Self],
        list: &'a WorldDrawList,
        pass: &mut wgpu::RenderPass<'a>,
        reflected: bool,
        frustum: &[[f32; 4]; 6],
        sdr_only: bool,
        execute_bundle: bool,
        distance_cull: Option<([f32; 3], f32)>,
    ) {
        if sdr_only && !list.any_sdr {
            // Do not fall through to the CPU visible-cache path: no SDR geometry
            // exists in this view, even if the regular cull variant is prepared.
            return;
        }
        let frustum = cached_culling_frustum(*frustum);
        let variant = usize::from(sdr_only);
        let max_dist_sq = distance_cull.map(|(_, d)| d * d);
        if let Some(cull) = list.gpu_cull.as_ref() {
            if cull.prepared[variant] {
                let Some(outputs) = cull
                    .slots
                    .get(cull.active_slot[variant])
                    .and_then(|pair| pair[variant].as_ref())
                    .map(|slot| &slot.outputs)
                else {
                    return;
                };
                let mut bound = None;
                for group in &list.groups {
                    if (sdr_only && !group.has_sdr)
                        || !aabb_in_frustum(&frustum, group.min, group.max)
                    {
                        continue;
                    }
                    if let (Some((origin, _)), Some(limit_sq)) = (distance_cull, max_dist_sq) {
                        if aabb_min_dist_sq(origin, group.min, group.max) > limit_sq {
                            continue;
                        }
                    }
                    if bound != Some(group.page) {
                        let page = &pages[group.page];
                        pass.set_bind_group(
                            0,
                            if reflected {
                                page.reflected.as_ref()
                            } else {
                                page.normal.as_ref()
                            },
                            &[],
                        );
                        pass.set_vertex_buffer(0, page.vertex.slice(..));
                        pass.set_index_buffer(page.index.slice(..), page.index_format);
                        bound = Some(group.page);
                    }
                    pass.multi_draw_indexed_indirect(
                        outputs,
                        group.first_cmd as u64 * crate::indirect_args::DRAW_ARGS,
                        group.count,
                    );
                }
                return;
            }
        }
        let Some(visible) = list
            .visible_cache
            .iter()
            .rev()
            .find(|entry| entry.frustum == frustum && entry.sdr_only == sdr_only)
        else {
            return;
        };
        if execute_bundle {
            if let Some(bundle) = visible.bundles[usize::from(reflected)].as_deref() {
                pass.execute_bundles(std::iter::once(bundle));
                return;
            }
        }
        if !visible.indirect.is_empty() {
            let mut bound = None;
            for batch in &visible.indirect {
                if bound != Some(batch.page) {
                    let page = &pages[batch.page];
                    pass.set_bind_group(
                        0,
                        if reflected {
                            page.reflected.as_ref()
                        } else {
                            page.normal.as_ref()
                        },
                        &[],
                    );
                    pass.set_vertex_buffer(0, page.vertex.slice(..));
                    pass.set_index_buffer(page.index.slice(..), page.index_format);
                    bound = Some(batch.page);
                }
                pass.multi_draw_indexed_indirect(&batch.args, 0, batch.count);
            }
        } else {
            let mut bound = None;
            for &(page_index, start, end) in &visible.runs {
                if bound != Some(page_index) {
                    let page = &pages[page_index];
                    pass.set_bind_group(
                        0,
                        if reflected {
                            page.reflected.as_ref()
                        } else {
                            page.normal.as_ref()
                        },
                        &[],
                    );
                    pass.set_vertex_buffer(0, page.vertex.slice(..));
                    pass.set_index_buffer(page.index.slice(..), page.index_format);
                    bound = Some(page_index);
                }
                pass.draw_indexed(start..end, 0, 0..1);
            }
        }
    }

    pub fn has_sdr(&self) -> bool {
        self.page_has_sdr
    }

    pub fn prepare_selected_culled(
        &mut self,
        device: &wgpu::Device,
        view: Pass,
        frustum: &[[f32; 4]; 6],
        sdr_only: bool,
    ) {
        if sdr_only && !self.page_has_sdr {
            return;
        }
        use wgpu::util::DeviceExt;
        let frustum = cached_culling_frustum(*frustum);
        if let Some(index) = self.visible_cache.iter().position(|entry| {
            entry.frustum == frustum && entry.view == view && entry.sdr_only == sdr_only
        }) {
            let last = self.visible_cache.len() - 1;
            if index != last {
                let mut entry = self.visible_cache.remove(index).expect("cache index valid");
                entry.stable_frames = entry.stable_frames.saturating_add(1).min(3);
                self.visible_cache.push_back(entry);
            } else {
                let entry = &mut self.visible_cache[index];
                entry.stable_frames = entry.stable_frames.saturating_add(1).min(3);
            }
            return;
        }
        let mut runs = Vec::new();
        selected_visible_runs_into(
            self.count,
            &self.placements,
            &self.bounds,
            self.page_min,
            self.page_max,
            self.page_has_sdr,
            view,
            &frustum,
            sdr_only,
            &mut runs,
        );
        let indirect = if crate::indirect_args::multi_draw(device) && runs.len() > 1 {
            let commands: Vec<_> = runs
                .iter()
                .map(|(start, end)| crate::indirect_args::DrawIndexedArgs {
                    index_count: end - start,
                    instance_count: 1,
                    first_index: *start,
                    base_vertex: 0,
                    first_instance: 0,
                })
                .collect();
            let args = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("local scenery visible indirect draws"),
                contents: bytemuck::cast_slice(&commands),
                usage: wgpu::BufferUsages::INDIRECT,
            });
            Some(std::sync::Arc::new(args))
        } else {
            None
        };
        if self.visible_cache.len() == PAGE_VISIBLE_CACHE_LIMIT {
            self.visible_cache.pop_front();
        }
        // Only the most recently prepared signature for this view/variant
        // contributes to stability; older cached entries cannot satisfy the
        // consecutive-frame warm-up after an intervening visibility change.
        let stable_frames = self
            .visible_cache
            .iter()
            .rev()
            .find(|entry| entry.view == view && entry.sdr_only == sdr_only)
            .map_or(1, |entry| {
                next_stable_visibility(&entry.runs, &runs, entry.stable_frames)
            });
        self.visible_cache.push_back(PageVisibleRuns {
            frustum,
            view,
            sdr_only,
            runs,
            indirect,
            bundles: [None, None],
            stable_frames,
        });
    }

    /// Build the regular/reflected render bundles for a cached local-page
    /// visibility result. A cache hit reuses both bundles without re-recording.
    pub fn prepare_selected_culled_bundles(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        regular_pipeline: &wgpu::RenderPipeline,
        sdr_pipeline: &wgpu::RenderPipeline,
        view: Pass,
        frustum: &[[f32; 4]; 6],
        sdr_only: bool,
        reflected: bool,
    ) {
        if sdr_only && !self.page_has_sdr {
            return;
        }
        let frustum = cached_culling_frustum(*frustum);
        let Some(index) = self.visible_cache.iter().rposition(|entry| {
            entry.frustum == frustum && entry.view == view && entry.sdr_only == sdr_only
        }) else {
            return;
        };
        let slot = usize::from(reflected);
        {
            let visible = &self.visible_cache[index];
            if visible.runs.len() <= 2
                || visible.indirect.is_some()
                || visible.stable_frames < 3
                || visible.bundles[slot].is_some()
            {
                return;
            }
        }

        // A local page owns the same vertex/index buffers and normal/reflected
        // bind groups for every pass. If a moving camera yields an identical run
        // list, reuse the existing bundle rather than re-recording it for a new
        // frustum or view-cache key.
        let shared = {
            let target = &self.visible_cache[index];
            self.visible_cache
                .iter()
                .enumerate()
                .rev()
                .find(|(candidate, entry)| {
                    *candidate != index
                        && entry.sdr_only == target.sdr_only
                        && entry.runs == target.runs
                })
                .and_then(|(_, entry)| entry.bundles[slot].as_ref())
                .cloned()
        };
        if let Some(bundle) = shared {
            self.visible_cache[index].bundles[slot] = Some(bundle);
            return;
        }

        let pipeline = if sdr_only {
            sdr_pipeline
        } else {
            regular_pipeline
        };
        let bundle = {
            let visible = &self.visible_cache[index];
            let mut encoder =
                scenery_bundle_encoder(device, format, "local scenery visibility bundle");
            encoder.set_pipeline(pipeline);
            encoder.set_bind_group(
                0,
                if reflected {
                    self.reflected.as_ref()
                } else {
                    self.normal.as_ref()
                },
                &[],
            );
            encoder.set_vertex_buffer(0, self.vertex.slice(..));
            encoder.set_index_buffer(self.index.slice(..), self.index_format);
            for &(start, end) in &visible.runs {
                encoder.draw_indexed(start..end, 0, 0..1);
            }
            std::sync::Arc::new(encoder.finish(&wgpu::RenderBundleDescriptor {
                label: Some("local scenery visibility bundle"),
            }))
        };
        self.visible_cache[index].bundles[slot] = Some(bundle);
        crate::perf_timing::scenery_bundle_record();
    }

    pub fn draw_selected_culled<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        reflected: bool,
        view: Pass,
        frustum: &[[f32; 4]; 6],
        sdr_only: bool,
        execute_bundle: bool,
    ) {
        let frustum = cached_culling_frustum(*frustum);
        let Some(visible) = self.visible_cache.iter().rev().find(|entry| {
            entry.frustum == frustum && entry.view == view && entry.sdr_only == sdr_only
        }) else {
            return;
        };
        if visible.runs.is_empty() {
            return;
        }
        if execute_bundle {
            if let Some(bundle) = visible.bundles[usize::from(reflected)].as_deref() {
                pass.execute_bundles(std::iter::once(bundle));
                return;
            }
        }
        pass.set_bind_group(
            0,
            if reflected {
                self.reflected.as_ref()
            } else {
                self.normal.as_ref()
            },
            &[],
        );
        pass.set_vertex_buffer(0, self.vertex.slice(..));
        pass.set_index_buffer(self.index.slice(..), self.index_format);
        if let Some(args) = &visible.indirect {
            pass.multi_draw_indexed_indirect(args, 0, visible.runs.len() as u32);
        } else {
            for &(start, end) in &visible.runs {
                pass.draw_indexed(start..end, 0, 0..1);
            }
        }
    }
    /// Convenience wrapper for callers that hold the raw order (the atlas
    /// check): build the view's commands, then draw them.
    pub fn draw_ordered<'a>(
        pages: &'a [Self],
        order: &[(usize, usize)],
        pass: &mut wgpu::RenderPass<'a>,
        reflected: bool,
        view: Pass,
    ) {
        let cmds = Self::draw_commands(pages, order, view);
        Self::draw_world(pages, &cmds, pass, reflected);
    }
    pub fn shares_atlas_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.normal, &other.normal) && Arc::ptr_eq(&self.reflected, &other.reflected)
    }
    pub fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, reflected: bool) {
        self.draw_selected(pass, reflected, Pass::Main);
    }
}

fn world_culled_commands_from_meta(pages: &[WorldPageMeta]) -> [WorldDrawList; WORLD_VIEWS] {
    let mut order = Vec::new();
    for (page_idx, page) in pages.iter().enumerate() {
        if page.placements.is_empty() {
            order.push((page_idx, u64::MAX, usize::MAX));
        } else {
            for (range_idx, range) in page.placements.iter().enumerate() {
                order.push((page_idx, range.order, range_idx));
            }
        }
    }
    order.sort_unstable();
    let build = |view: Pass| -> WorldDrawList {
        let mut out: Vec<WorldDrawCmd> = Vec::new();
        let mut counters = PlacementCounters::default();
        for &(page_idx, _, range_idx) in &order {
            let page = &pages[page_idx];
            if page.count == 0 {
                counters.empty_page += 1;
                continue;
            }
            if range_idx == usize::MAX {
                out.push(WorldDrawCmd {
                    page: page_idx,
                    start: 0,
                    end: page.count,
                    min: page.page_min,
                    max: page.page_max,
                    has_sdr: page.page_has_sdr,
                });
                counters.full_page_cmd += 1;
                continue;
            }
            let range = &page.placements[range_idx];
            if !allows_with_context(view, range.visibility, RenderContext::default()) {
                counters.hidden_by_view += 1;
                continue;
            }
            let start = range.start.min(page.count);
            let end = range.end.min(page.count);
            if start >= end {
                counters.empty_span += 1;
                continue;
            }
            counters.drawn += 1;
            let bound = page.bounds[range_idx];
            if let Some(previous) = out.last_mut() {
                if previous.page == page_idx && previous.end == start {
                    let min = [
                        previous.min[0].min(bound.min[0]),
                        previous.min[1].min(bound.min[1]),
                        previous.min[2].min(bound.min[2]),
                    ];
                    let max = [
                        previous.max[0].max(bound.max[0]),
                        previous.max[1].max(bound.max[1]),
                        previous.max[2].max(bound.max[2]),
                    ];
                    if max[0] - min[0] <= 128.0
                        && max[1] - min[1] <= 128.0
                        && max[2] - min[2] <= 128.0
                    {
                        previous.end = end;
                        previous.min = min;
                        previous.max = max;
                        previous.has_sdr |= bound.has_sdr;
                        counters.merged_contiguous += 1;
                        continue;
                    }
                }
            }
            out.push(WorldDrawCmd {
                page: page_idx,
                start,
                end,
                min: bound.min,
                max: bound.max,
                has_sdr: bound.has_sdr,
            });
        }
        let mut groups = Vec::with_capacity(out.len());
        let mut cursor = 0usize;
        while cursor < out.len() {
            let first_cmd = cursor;
            let page = out[cursor].page;
            let mut min = out[cursor].min;
            let mut max = out[cursor].max;
            let mut has_sdr = out[cursor].has_sdr;
            cursor += 1;
            while cursor < out.len() && out[cursor].page == page {
                let command = &out[cursor];
                for axis in 0..3 {
                    min[axis] = min[axis].min(command.min[axis]);
                    max[axis] = max[axis].max(command.max[axis]);
                }
                has_sdr |= command.has_sdr;
                cursor += 1;
            }
            groups.push(WorldDrawGroup {
                page,
                first_cmd,
                count: (cursor - first_cmd) as u32,
                min,
                max,
                has_sdr,
            });
        }
        let any_sdr = groups.iter().any(|group| group.has_sdr);

        let mut chunks = Vec::with_capacity(out.len().div_ceil(32));
        for (i, group) in out.chunks(32).enumerate() {
            let start = i * 32;
            let end = start + group.len();
            let mut min = group[0].min;
            let mut max = group[0].max;
            let mut has_sdr = group[0].has_sdr;
            for cmd in &group[1..] {
                for axis in 0..3 {
                    min[axis] = min[axis].min(cmd.min[axis]);
                    max[axis] = max[axis].max(cmd.max[axis]);
                }
                has_sdr |= cmd.has_sdr;
            }
            chunks.push(WorldDrawChunk {
                min,
                max,
                has_sdr,
                start,
                end,
            });
        }
        WorldDrawList {
            cmds: out,
            chunks,
            groups,
            any_sdr,
            gpu_cull: None,
            visible_cache: std::collections::VecDeque::new(),
        }
    };
    [
        build(Pass::Main),
        build(Pass::Reflection),
        build(Pass::Refraction),
    ]
}

#[cfg(test)]
mod page_tests {
    use super::*;

    #[test]
    fn bounded_rt_page_retention_replaces_translucent_cards_with_solid_faces() {
        let triangle = |opacity: f32, alpha_mask: u64, x: f32| RtMeshTriangle {
            a: [x, 0.0, 0.0],
            b: [x + 1.0, 0.0, 0.0],
            c: [x, 1.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            albedo: [0.5, 0.5, 0.5],
            opacity,
            alpha_mask,
        };
        let mut retained = Vec::new();
        let mut replaceable = Vec::new();
        let mut cursor = 0;
        retain_rt_triangle(
            &mut retained,
            &mut replaceable,
            &mut cursor,
            triangle(0.6, 0, 0.0),
            2,
        );
        retain_rt_triangle(
            &mut retained,
            &mut replaceable,
            &mut cursor,
            triangle(1.0, 1, 2.0),
            2,
        );
        retain_rt_triangle(
            &mut retained,
            &mut replaceable,
            &mut cursor,
            triangle(1.0, 0, 4.0),
            2,
        );
        retain_rt_triangle(
            &mut retained,
            &mut replaceable,
            &mut cursor,
            triangle(1.0, 0, 6.0),
            2,
        );
        retain_rt_triangle(
            &mut retained,
            &mut replaceable,
            &mut cursor,
            triangle(0.4, 0, 8.0),
            2,
        );

        assert_eq!(
            retained.len(),
            2,
            "the per-page memory budget stays bounded"
        );
        assert!(retained
            .iter()
            .all(|triangle| triangle.alpha_mask == 0 && triangle.opacity >= 0.99));
        assert!(retained.iter().any(|triangle| triangle.a[0] == 4.0));
        assert!(retained.iter().any(|triangle| triangle.a[0] == 6.0));
    }

    #[test]
    fn world_scenery_compute_cull_shader_parses_and_validates() {
        let module = naga::front::wgsl::parse_str(WORLD_CULL_SHADER)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(WORLD_CULL_SHADER)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("world scenery culling WGSL must validate");
    }

    #[test]
    fn bundle_warmup_requires_three_consecutive_identical_visible_run_lists() {
        let a = [(0usize, 0u32, 30u32), (1, 0, 12)];
        let b = [(0usize, 0u32, 30u32), (1, 0, 13)];

        assert_eq!(next_stable_visibility(&[], &a, 0), 1);
        assert_eq!(next_stable_visibility(&a, &a, 1), 2);
        assert_eq!(next_stable_visibility(&a, &a, 2), 3);
        assert_eq!(next_stable_visibility(&a, &a, 3), 3);

        // A -> B -> A is a new run of stability, not a continuation of A.
        assert_eq!(next_stable_visibility(&a, &b, 3), 1);
        assert_eq!(next_stable_visibility(&b, &a, 1), 1);
        assert_eq!(next_stable_visibility(&a, &a, 1), 2);
    }

    #[test]
    fn cached_culling_frustum_is_stable_for_sub_cell_motion_and_conservative() {
        let base = broad_test_frustum();
        let mut moved = base;
        moved[0][3] -= 0.6;
        moved[1][3] -= 0.6;
        moved[2][3] += 0.6;
        moved[3][3] += 0.6;
        assert_eq!(cached_culling_frustum(base), cached_culling_frustum(moved));
        let broad = cached_culling_frustum(base);
        assert!(aabb_in_frustum(&broad, [104.0; 3], [104.5; 3]));
        assert!(!aabb_in_frustum(&base, [104.0; 3], [104.5; 3]));
    }

    fn broad_test_frustum() -> [[f32; 4]; 6] {
        [
            [1., 0., 0., 100.],
            [-1., 0., 0., 100.],
            [0., 1., 0., 100.],
            [0., -1., 0., 100.],
            [0., 0., 1., 100.],
            [0., 0., -1., 100.],
        ]
    }

    #[test]
    fn cached_local_visibility_builder_preserves_native_gates_and_contiguous_ranges() {
        let placements = [
            PlacementRange {
                start: 0,
                end: 10,
                export_id: 1,
                order: 0,
                visibility: Visibility {
                    reflect: true,
                    refract: false,
                },
            },
            PlacementRange {
                start: 10,
                end: 20,
                export_id: 2,
                order: 1,
                visibility: Visibility {
                    reflect: true,
                    refract: false,
                },
            },
            PlacementRange {
                start: 20,
                end: 30,
                export_id: 3,
                order: 2,
                visibility: Visibility {
                    reflect: false,
                    refract: true,
                },
            },
            PlacementRange {
                start: 30,
                end: 40,
                export_id: 4,
                order: 3,
                visibility: Visibility {
                    reflect: true,
                    refract: true,
                },
            },
        ];
        let bounds = [
            PlacementBounds {
                min: [-5.; 3],
                max: [5.; 3],
                has_sdr: true,
            },
            PlacementBounds {
                min: [-5.; 3],
                max: [5.; 3],
                has_sdr: true,
            },
            PlacementBounds {
                min: [-5.; 3],
                max: [5.; 3],
                has_sdr: true,
            },
            PlacementBounds {
                min: [200.; 3],
                max: [210.; 3],
                has_sdr: true,
            },
        ];
        let frustum = broad_test_frustum();
        assert_eq!(
            selected_visible_runs(
                40,
                &placements,
                &bounds,
                [-10.; 3],
                [10.; 3],
                true,
                Pass::Reflection,
                &frustum,
                false
            ),
            vec![(0, 20)]
        );
        assert_eq!(
            selected_visible_runs(
                40,
                &placements,
                &bounds,
                [-10.; 3],
                [10.; 3],
                true,
                Pass::Refraction,
                &frustum,
                false
            ),
            vec![(20, 30)]
        );
    }

    #[test]
    fn cached_sdr_visibility_keeps_only_pages_and_placements_with_sdr() {
        let placements = [
            PlacementRange {
                start: 0,
                end: 10,
                export_id: 1,
                order: 0,
                visibility: Visibility {
                    reflect: true,
                    refract: true,
                },
            },
            PlacementRange {
                start: 10,
                end: 20,
                export_id: 2,
                order: 1,
                visibility: Visibility {
                    reflect: true,
                    refract: true,
                },
            },
        ];
        let bounds = [
            PlacementBounds {
                min: [-5.; 3],
                max: [5.; 3],
                has_sdr: true,
            },
            PlacementBounds {
                min: [-5.; 3],
                max: [5.; 3],
                has_sdr: false,
            },
        ];
        let frustum = broad_test_frustum();
        assert_eq!(
            selected_visible_runs(
                20,
                &placements,
                &bounds,
                [-10.; 3],
                [10.; 3],
                true,
                Pass::Main,
                &frustum,
                true
            ),
            vec![(0, 10)]
        );
        assert!(selected_visible_runs(
            20,
            &placements,
            &bounds,
            [-10.; 3],
            [10.; 3],
            false,
            Pass::Main,
            &frustum,
            true
        )
        .is_empty());
    }

    #[test]
    fn cached_world_visibility_merges_adjacent_draws_without_changing_order() {
        let frustum = broad_test_frustum();
        let list = WorldDrawList {
            cmds: vec![
                WorldDrawCmd {
                    page: 0,
                    start: 0,
                    end: 10,
                    min: [-5.; 3],
                    max: [5.; 3],
                    has_sdr: true,
                },
                WorldDrawCmd {
                    page: 0,
                    start: 10,
                    end: 20,
                    min: [-5.; 3],
                    max: [5.; 3],
                    has_sdr: true,
                },
                WorldDrawCmd {
                    page: 1,
                    start: 0,
                    end: 10,
                    min: [-5.; 3],
                    max: [5.; 3],
                    has_sdr: true,
                },
                WorldDrawCmd {
                    page: 1,
                    start: 10,
                    end: 20,
                    min: [200.; 3],
                    max: [210.; 3],
                    has_sdr: true,
                },
            ],
            chunks: vec![WorldDrawChunk {
                min: [-10.; 3],
                max: [10.; 3],
                has_sdr: true,
                start: 0,
                end: 4,
            }],
            groups: Vec::new(),
            any_sdr: true,
            gpu_cull: None,
            visible_cache: std::collections::VecDeque::new(),
        };
        assert_eq!(
            world_visible_runs(&list, &frustum, false),
            vec![(0, 0, 20), (1, 0, 10)]
        );
    }

    #[test]
    fn selected_visibility_refills_the_existing_run_allocation() {
        let placements = [PlacementRange {
            start: 0,
            end: 10,
            export_id: 1,
            order: 0,
            visibility: Visibility {
                reflect: true,
                refract: true,
            },
        }];
        let bounds = [PlacementBounds {
            min: [-5.; 3],
            max: [5.; 3],
            has_sdr: true,
        }];
        let frustum = broad_test_frustum();
        let mut runs = Vec::with_capacity(2);
        let allocation = runs.as_ptr();

        selected_visible_runs_into(
            10,
            &placements,
            &bounds,
            [-10.; 3],
            [10.; 3],
            true,
            Pass::Main,
            &frustum,
            false,
            &mut runs,
        );
        assert_eq!(runs, vec![(0, 10)]);
        assert_eq!(runs.as_ptr(), allocation);

        selected_visible_runs_into(
            10,
            &placements,
            &bounds,
            [-10.; 3],
            [10.; 3],
            true,
            Pass::Main,
            &frustum,
            false,
            &mut runs,
        );
        assert_eq!(runs, vec![(0, 10)]);
        assert_eq!(runs.as_ptr(), allocation);
    }

    #[test]
    fn world_visibility_refills_the_existing_run_allocation() {
        let frustum = broad_test_frustum();
        let list = WorldDrawList {
            cmds: vec![WorldDrawCmd {
                page: 0,
                start: 0,
                end: 10,
                min: [-5.; 3],
                max: [5.; 3],
                has_sdr: true,
            }],
            chunks: vec![WorldDrawChunk {
                min: [-10.; 3],
                max: [10.; 3],
                has_sdr: true,
                start: 0,
                end: 1,
            }],
            groups: Vec::new(),
            any_sdr: true,
            gpu_cull: None,
            visible_cache: std::collections::VecDeque::new(),
        };
        let mut runs = Vec::with_capacity(2);
        let allocation = runs.as_ptr();

        world_visible_runs_into(&list, &frustum, false, &mut runs);
        assert_eq!(runs, vec![(0, 0, 10)]);
        assert_eq!(runs.as_ptr(), allocation);

        world_visible_runs_into(&list, &frustum, false, &mut runs);
        assert_eq!(runs, vec![(0, 0, 10)]);
        assert_eq!(runs.as_ptr(), allocation);
    }

    #[test]
    fn index_format_is_selected_per_page_vertex_count() {
        assert_eq!(page_index_format(0), wgpu::IndexFormat::Uint16);
        assert_eq!(page_index_format(65_535), wgpu::IndexFormat::Uint16);
        assert_eq!(page_index_format(65_536), wgpu::IndexFormat::Uint16);
        assert_eq!(page_index_format(65_537), wgpu::IndexFormat::Uint32);
        assert_eq!(
            page_index_format(MAX_PAGE_VERTICES),
            wgpu::IndexFormat::Uint32
        );
    }
    fn solid(fill: u8, side: usize) -> crate::objects::Texture {
        crate::objects::Texture {
            width: side,
            height: side,
            rgba: vec![fill; side * side * 4],
        }
    }
    #[test]
    fn emitted_atlas_reuses_slots_without_pixels_or_mip_allocations() {
        let mut original = Builder::new();
        let texture = solid(71, 128);
        let key = TextureKey::Content(71);
        let (slot, _) = allocate_slot(&mut original, key, &texture).unwrap();
        let mut slots = HashMap::new();
        remember_atlas(&original, 3, &mut slots);
        let reference = slots[&key];
        assert_eq!(reference.source, 3);
        assert_eq!(reference.height, 128);
        assert_eq!(reference.slot.x, slot.x);
        let vertex = Vertex {
            pos: [0.; 3],
            normal: [0.; 3],
            uv: [0.01, 0.015625],
            color: [0., 0., 0.03125, 0.03125],
            kind: 2.,
            diffuse: 0,
            night_diffuse: 0,
        };
        let mut geometry = Builder::shared(reference.source, reference.height);
        geometry.vertices.push(vertex);
        geometry.indices.push(0);
        let page = geometry.page(32);
        assert_eq!(page.shared_atlas, Some(3));
        assert!(page.atlas.is_empty() && page.mips.is_empty());
        assert_eq!(page.vertices[0].uv[1], 0.5);
        assert_eq!(page.vertices[0].color[3], 1.);
        // Geometry chunks no longer multiply the source texture's pixel cost.
        assert_eq!(
            atlas_mip_bytes(128),
            (0..8).map(|l| (4096 >> l) * (128 >> l) * 4).sum::<usize>()
        );
    }
    #[test]
    fn integer_blit_preserves_center_nearest_texture_sampling() {
        let texture = crate::objects::Texture {
            width: 3,
            height: 2,
            rgba: (0u8..24).collect(),
        };
        let mut page = Builder::new();
        let (slot, _) = allocate_slot(&mut page, TextureKey::Content(7), &texture).unwrap();
        for (x, y) in [(0, 0), (1, 1), (63, 17), (127, 127)] {
            let expected = texture.sample_rgba(
                (x as f32 + 0.5) / slot.w as f32,
                (y as f32 + 0.5) / slot.h as f32,
            );
            let offset = ((slot.y + y) * SIDE + slot.x + x) * 4;
            assert_eq!(&page.atlas[offset..offset + 4], &expected);
        }
    }
    #[test]
    fn content_dedup_reduces_page_turns() {
        // 512x512 textures occupy 16 atlas cells each; a 4096^2 page holds
        // 1024 cells = 64 of them. Push 128 references through both keying
        // schemes and count page turns.
        let textures: Vec<_> = (0..64).map(|i| solid(i as u8 + 1, 512)).collect();
        // Content-keyed: the 128 references are 64 contents twice, so every
        // second reference reuses a slot and ONE page suffices.
        let mut page = Builder::new();
        page.indices.push(0);
        let mut dedup_turns = 0;
        for i in 0..128 {
            let tex = &textures[i % 64];
            let (_slot, turned) =
                allocate_slot(&mut page, TextureKey::Content((i % 64) as u64), tex).unwrap();
            if turned.is_some() {
                dedup_turns += 1;
            }
        }
        assert_eq!(dedup_turns, 0);
        assert_eq!(page.slots.len(), 64);
        // Name-keyed with 65 distinct contents: the 65th overflows the page
        // and forces a turn — exactly what content dedup avoids when the
        // extra references are aliases.
        let mut page = Builder::new();
        page.indices.push(0);
        let mut unique_turns = 0;
        let extra = solid(200, 512);
        for i in 0..65 {
            let tex = if i < 64 { &textures[i] } else { &extra };
            let (_slot, turned) =
                allocate_slot(&mut page, TextureKey::Content(1000 + i as u64), tex).unwrap();
            if turned.is_some() {
                unique_turns += 1;
            }
        }
        assert_eq!(unique_turns, 1);
        assert!(dedup_turns < unique_turns);
    }
    #[test]
    fn missing_references_share_one_fallback_slot() {
        let mut page = Builder::new();
        page.indices.push(0);
        let fallback = solid(160, 1);
        for _ in 0..3 {
            let (_slot, turned) = allocate_slot(&mut page, TextureKey::Missing, &fallback).unwrap();
            assert!(turned.is_none());
        }
        assert_eq!(page.slots.len(), 1);
    }
    #[test]
    fn trim_scales_y_and_builds_independent_mips() {
        let vertex = Vertex {
            pos: [0.; 3],
            normal: [0.; 3],
            uv: [0.25, 0.03125],
            color: [0., 0.03125, 0.125, 0.03125],
            kind: 2.,
            diffuse: 0xffffffff,
            night_diffuse: 0xffff_ffff,
        };
        let page = Page {
            shared_atlas: None,
            vertices: vec![vertex],
            indices: vec![0],
            atlas: vec![255; SIDE * 256 * 4],
pbr_atlas: Vec::new(),
pbr_mips: Vec::new(),
            compressed_atlas: None,
            processed: 0,
            used_height: 256,
            mips: Vec::new(),
            placements: Vec::new(),
            bounds: Vec::new(),
            page_min: [f32::INFINITY; 3],
            page_max: [f32::NEG_INFINITY; 3],
            page_has_sdr: false,
            rt_triangles: None,
            narrow_indices: None,
        }
        .finish();
        assert_eq!(page.mips.len(), 7);
        assert_eq!(page.atlas.len(), SIDE * 256 * 4);
        assert_eq!(page.vertices[0].uv[1], 0.5);
        assert_eq!(page.vertices[0].color[3], 0.5);
        assert_eq!(page.mips[6].len(), (SIDE / 128) * 2 * 4);
    }
    /// The streamer grows a page atlas as its rectangles are packed instead of
    /// allocating 4096 square up front, so a page arrives with a buffer that is
    /// exactly as tall as the rows it used. `finish` must hand the upload a
    /// buffer of exactly the extent it copies, and keep all seven mips valid.
    #[test]
    fn a_page_grown_to_its_used_rows_uploads_exactly_its_extent() {
        let rows = SIDE / 8;
        let page = Page {
            shared_atlas: None,
            vertices: Vec::new(),
            indices: Vec::new(),
            atlas: vec![17; SIDE * rows * 4],
pbr_atlas: Vec::new(),
pbr_mips: Vec::new(),
            compressed_atlas: None,
            processed: 0,
            used_height: rows,
            mips: Vec::new(),
            placements: Vec::new(),
            bounds: Vec::new(),
            page_min: [f32::INFINITY; 3],
            page_max: [f32::NEG_INFINITY; 3],
            page_has_sdr: false,
            rt_triangles: None,
            narrow_indices: None,
        }
        .finish();
        assert_eq!(page.atlas.len(), SIDE * rows * 4);
        assert_eq!(page.mips.len(), 7);
        let (mut w, mut h) = (SIDE, rows);
        for level in 0..7 {
            assert_eq!(page.mips[level].len(), (w / 2) * (h / 2) * 4, "mip {level}");
            w /= 2;
            h /= 2;
        }
    }

    /// A page whose packer reserved less than its reported height — the short
    /// buffer an incremental grow can leave behind — is padded rather than read
    /// past the end.
    #[test]
    fn a_short_page_atlas_is_padded_to_its_upload_extent() {
        let rows = 256;
        let page = Page {
            shared_atlas: None,
            vertices: Vec::new(),
            indices: Vec::new(),
            atlas: vec![3; SIDE * 128 * 4],
pbr_atlas: Vec::new(),
pbr_mips: Vec::new(),
            compressed_atlas: None,
            processed: 0,
            used_height: rows,
            mips: Vec::new(),
            placements: Vec::new(),
            bounds: Vec::new(),
            page_min: [f32::INFINITY; 3],
            page_max: [f32::NEG_INFINITY; 3],
            page_has_sdr: false,
            rt_triangles: None,
            narrow_indices: None,
        }
        .finish();
        assert_eq!(page.atlas.len(), SIDE * rows * 4);
        assert!(page.atlas[SIDE * 128 * 4..].iter().all(|&v| v == 0));
    }

    /// A placement span as the builder writes them: touching, in order.
    fn span(start: u32, end: u32, order: u64, reflect: bool, refract: bool) -> PlacementRange {
        PlacementRange {
            start,
            end,
            export_id: 0,
            order,
            visibility: Visibility { reflect, refract },
        }
    }

    fn cmd(page: usize, start: u32, end: u32) -> DrawCmd {
        DrawCmd { page, start, end }
    }

    fn pages<'a>(spans: &[&'a [PlacementRange]], counts: &[u32]) -> Vec<PageSpans<'a>> {
        spans
            .iter()
            .zip(counts)
            .map(|(placements, count)| PageSpans {
                count: *count,
                placements: *placements,
            })
            .collect()
    }

    /// Every index a command list draws, expanded back out: the property the
    /// fold has to preserve, whatever it does to the command count.
    fn drawn(cmds: &[DrawCmd]) -> Vec<(usize, u32)> {
        cmds.iter()
            .flat_map(|c| (c.start..c.end).map(move |i| (c.page, i)))
            .collect()
    }

    #[test]
    fn a_page_run_folds_into_one_draw() {
        // Four touching placements of one page, submitted back to back, are one
        // draw. The whole-world pass used to issue four.
        let p = [
            span(0, 30, 10, true, true),
            span(30, 60, 11, true, true),
            span(60, 100, 12, true, true),
            span(100, 140, 13, true, true),
        ];
        let pages = pages(&[&p], &[140]);
        let order = [(0, 0), (0, 1), (0, 2), (0, 3)];
        let cmds = fold_commands(&pages, &order, Pass::Main);
        assert_eq!(cmds, vec![cmd(0, 0, 140)]);
        assert_eq!(drawn(&cmds).len(), 140);
    }

    #[test]
    fn a_local_page_folds_its_visible_placements_and_skips_the_hidden_ones() {
        let p = [
            span(0, 30, 0, true, true),
            span(30, 60, 1, false, true),
            span(60, 100, 2, true, true),
            span(100, 140, 3, true, true),
        ];
        assert_eq!(fold_page_spans(&p, Pass::Main), vec![(0, 140)]);
        assert_eq!(
            fold_page_spans(&p, Pass::Reflection),
            vec![(0, 30), (60, 140)]
        );
        assert_eq!(fold_page_spans(&p, Pass::Refraction), vec![(0, 140)]);
        // The hidden placement's indices stay out of the reflection spans.
        let drawn: u32 = fold_page_spans(&p, Pass::Reflection)
            .iter()
            .map(|(start, end)| end - start)
            .sum();
        assert_eq!(drawn, 30 + 80);
    }

    #[test]
    fn page_indirect_args_preserve_span_order_and_index_ranges() {
        let args = page_draw_args(&[(0, 12), (24, 36), (48, 60)]);
        assert_eq!(args.len(), 3);
        assert_eq!(
            args.iter().map(|arg| arg.first_index).collect::<Vec<_>>(),
            vec![0, 24, 48]
        );
        assert_eq!(
            args.iter().map(|arg| arg.index_count).collect::<Vec<_>>(),
            vec![12, 12, 12]
        );
        assert!(args.iter().all(|arg| {
            arg.instance_count == 1 && arg.base_vertex == 0 && arg.first_instance == 0
        }));
    }

    #[test]
    fn a_hidden_placement_splits_the_run_and_is_never_drawn() {
        let p = [
            span(0, 30, 10, true, true),
            span(30, 60, 11, false, true),
            span(60, 100, 12, true, true),
            span(100, 140, 13, true, true),
        ];
        let pages = pages(&[&p], &[140]);
        let order = [(0, 0), (0, 1), (0, 2), (0, 3)];
        // Reflection hides the second placement, so no span may cross it.
        let reflection = fold_commands(&pages, &order, Pass::Reflection);
        assert_eq!(reflection, vec![cmd(0, 0, 30), cmd(0, 60, 140)]);
        assert!(!drawn(&reflection)
            .iter()
            .any(|&(_, i)| (30..60).contains(&i)));
        // Refraction sees all four and folds them into one draw.
        let refraction = fold_commands(&pages, &order, Pass::Refraction);
        assert_eq!(refraction, vec![cmd(0, 0, 140)]);
    }

    #[test]
    fn interleaved_pages_keep_their_own_draws() {
        // The frozen order is a global sort, so pages interleave. A fold never
        // crosses a page boundary and the drawn sequence stays as submitted.
        let a = [span(0, 30, 10, true, true), span(30, 60, 30, true, true)];
        let b = [span(0, 40, 20, true, true)];
        let pages = pages(&[&a, &b], &[60, 40]);
        let order = [(0, 0), (1, 0), (0, 1)];
        let cmds = fold_commands(&pages, &order, Pass::Main);
        assert_eq!(cmds, vec![cmd(0, 0, 30), cmd(1, 0, 40), cmd(0, 30, 60)]);
        assert_eq!(drawn(&cmds).len(), 100);
    }

    #[test]
    fn a_page_without_placements_draws_every_index() {
        let pages = pages(&[&[]], &[512]);
        let cmds = fold_commands(&pages, &[(0, usize::MAX)], Pass::Reflection);
        assert_eq!(cmds, vec![cmd(0, 0, 512)]);
    }

    #[test]
    fn the_fold_draws_exactly_what_the_per_placement_loop_drew() {
        // Touching spans over three pages, submitted in a global order, under
        // every view: the folded spans must equal the per-placement spans the
        // visibility gate allows, and the fold must never need more draws.
        let mut spans: Vec<Vec<PlacementRange>> = Vec::new();
        for page in 0..3u32 {
            let mut list = Vec::new();
            let mut start = 0u32;
            for i in 0..6u32 {
                let len = 3 + (page * 7 + i * 5) % 11;
                let order = (page * 100 + i) as u64;
                list.push(span(start, start + len, order, i % 2 == 0, i % 3 != 0));
                start += len;
            }
            spans.push(list);
        }
        let refs: Vec<&[PlacementRange]> = spans.iter().map(|list| list.as_slice()).collect();
        let counts: Vec<u32> = spans.iter().map(|list| list.last().unwrap().end).collect();
        let pages = pages(&refs, &counts);
        let mut order: Vec<(u64, usize, usize)> = Vec::new();
        for (page, list) in spans.iter().enumerate() {
            for (range, r) in list.iter().enumerate() {
                order.push((r.order, page, range));
            }
        }
        order.sort_unstable();
        let order: Vec<(usize, usize)> = order.into_iter().map(|(_, p, r)| (p, r)).collect();
        for view in [Pass::Main, Pass::Reflection, Pass::Refraction] {
            let mut expected = Vec::new();
            for &(page, range) in &order {
                let r = &spans[page][range];
                if allows_with_context(view, r.visibility, RenderContext::default()) {
                    expected.extend((r.start..r.end).map(|i| (page, i)));
                }
            }
            let cmds = fold_commands(&pages, &order, view);
            assert_eq!(drawn(&cmds), expected, "view {view:?}");
            assert!(cmds.iter().all(|c| c.start <= c.end));
            assert!(cmds.len() <= order.len());
        }
    }

    #[test]
    fn placement_counters_status_line_reports_all_required_fields() {
        let examples = vec![
            "A3DLitModel::Load(), Wrong version! (model version 0x10000003)".to_string(),
            "unsupported BMD mesh version 0x10000006 for baked draw state".to_string(),
            "A3DLitModel::Load(), Wrong version! (model version 0x10000003)".to_string(),
        ];
        let counters = PlacementCounters {
            placements_in_map: 120,
            selected: 100,
            drawn: 85,
            names_not_resolved: 15,
            versions_refused: extract_refused_versions(&examples),
            archives_not_indexed: vec![("litmodels.pck".into(), "split tail missing".into())],
            lossy_gbk_names: 2,
            ..Default::default()
        };
        let line = counters.status_line();
        assert!(line.contains("placements in map: 120"), "{line}");
        assert!(line.contains("selected: 100"), "{line}");
        assert!(line.contains("drawn: 85"), "{line}");
        assert!(line.contains("names not resolved: 15"), "{line}");
        assert!(line.contains("lossy gbk names: 2"), "{line}");
        assert!(line.contains("0x10000003 (2)"), "{line}");
        assert!(line.contains("0x10000006 (1)"), "{line}");
        assert!(line.contains("litmodels.pck: split tail missing"), "{line}");
    }
}

#[cfg(test)]
mod raywatcher_extract_tests {
    use super::*;

    #[test]
    fn opaque_bmd_triangles_with_zero_vertex_alpha_remain_fully_opaque() {
        let v = |pos: [f32; 3], diffuse: u32, kind: f32| Vertex {
            pos,
            normal: [0.0, 1.0, 0.0],
            uv: [0.0, 0.0],
            color: [1.0, 1.0, 1.0, 1.0],
            kind,
            diffuse,
            night_diffuse: diffuse,
        };
        let verts = vec![
            v([0.0, 0.0, 0.0], 0x0080_7060, 2.0),
            v([4.0, 0.0, 0.0], 0x0080_7060, 2.0),
            v([0.0, 4.0, 0.0], 0x0080_7060, 2.0),
            // Unbaked day_diffuse == 0
            v([0.0, 0.0, 0.0], 0x0000_0000, 2.0),
            v([4.0, 0.0, 0.0], 0x0000_0000, 2.0),
            v([0.0, 4.0, 0.0], 0x0000_0000, 2.0),
        ];
        let (tris, _diag) = extract_rt_triangles(&verts, &[0, 1, 2, 3, 4, 5], &[], 0, 0, false);
        assert_eq!(tris.len(), 2);
        assert!(
            (tris[0].opacity - 1.0).abs() < 1e-5,
            "opaque building with 0x00 alpha must stay opacity=1.0, got {}",
            tris[0].opacity
        );
        assert!(
            (tris[1].opacity - 1.0).abs() < 1e-5,
            "unbaked opaque building with diffuse=0 must stay opacity=1.0, got {}",
            tris[1].opacity
        );
        assert!(
            tris[1].albedo[0] >= 0.35,
            "unbaked opaque building should use neutral midtone albedo, got {:?}",
            tris[1].albedo
        );
    }

    #[test]
    fn bc1_equivalent_but_bc3_distinct_tiles_do_not_alias() {
        // Both alpha values remain opaque to BC1's punch-through mode, so its
        // colour blocks match. BC3 preserves the fractional alpha and must differ.
        let texture = |alpha: u8| crate::objects::Texture {
            width: 512,
            height: 512,
            rgba: [80, 120, 180, alpha].repeat(512 * 512),
        };
        let opaque = texture(255);
        let fractional = texture(200);
        let (_, opaque_bc1, opaque_bc3) =
            crate::scenery_bc::encoded_tile_hashes(&opaque.rgba, 512, 512).unwrap();
        let (_, fractional_bc1, fractional_bc3) =
            crate::scenery_bc::encoded_tile_hashes(&fractional.rgba, 512, 512).unwrap();
        assert_eq!(opaque_bc1, fractional_bc1);
        assert_ne!(opaque_bc3, fractional_bc3);

        let mut builder = Builder::new();
        let (opaque_slot, first_turn) =
            allocate_slot(&mut builder, TextureKey::Content(3), &opaque).unwrap();
        assert!(first_turn.is_none());
        let (fractional_slot, second_turn) =
            allocate_slot(&mut builder, TextureKey::Content(4), &fractional).unwrap();
        assert!(second_turn.is_none());
        assert_ne!(
            (opaque_slot.x, opaque_slot.y, opaque_slot.w, opaque_slot.h),
            (
                fractional_slot.x,
                fractional_slot.y,
                fractional_slot.w,
                fractional_slot.h
            ),
            "a matching BC1 hash alone must not merge tiles whose BC3 alpha differs"
        );
        assert_eq!(builder.deduplicated_tiles, 0);
        assert_eq!(builder.deduplicated_tile_bytes, 0);
    }

    #[test]
    fn bc_encoded_equivalent_but_source_distinct_tiles_keep_separate_slots() {
        let texture = |rgba: [u8; 4]| crate::objects::Texture {
            width: 512,
            height: 512,
            rgba: rgba.repeat(512 * 512),
        };
        let first = texture([80, 120, 180, 255]);
        let second = texture([81, 121, 181, 255]);
        assert_ne!(first.rgba, second.rgba);
        let first_hashes = crate::scenery_bc::encoded_tile_hashes(&first.rgba, 512, 512).unwrap();
        let second_hashes = crate::scenery_bc::encoded_tile_hashes(&second.rgba, 512, 512).unwrap();
        assert_ne!(first_hashes.0, second_hashes.0);
        assert_eq!(first_hashes.1, second_hashes.1);
        assert_eq!(first_hashes.2, second_hashes.2);
        let mut builder = Builder::new();
        let (first_slot, first_turn) =
            allocate_slot(&mut builder, TextureKey::Content(1), &first).unwrap();
        assert!(first_turn.is_none());
        let allocated_bytes = builder.atlas.len();
        let (second_slot, second_turn) =
            allocate_slot(&mut builder, TextureKey::Content(2), &second).unwrap();
        assert!(second_turn.is_none());
        assert_ne!(
            (first_slot.x, first_slot.y, first_slot.w, first_slot.h),
            (second_slot.x, second_slot.y, second_slot.w, second_slot.h)
        );
        assert_eq!(builder.deduplicated_tiles, 0);
        assert_eq!(builder.deduplicated_tile_bytes, 0);
        assert_eq!(builder.atlas.len(), allocated_bytes);
    }

    #[test]
    fn identical_source_tiles_reuse_slot_and_count_all_mips() {
        let texture = crate::objects::Texture {
            width: 512,
            height: 512,
            rgba: [80, 120, 180, 255].repeat(512 * 512),
        };
        let duplicate = crate::objects::Texture {
            width: 512,
            height: 512,
            rgba: texture.rgba.clone(),
        };
        let mut builder = Builder::new();
        let mut stats = AtlasTileDedupStats::default();
        let (first, _) = allocate_slot_impl(
            &mut builder,
            TextureKey::Content(41),
            &texture,
            Some(&mut stats),
        )
        .unwrap();
        let (second, _) = allocate_slot_impl(
            &mut builder,
            TextureKey::Content(42),
            &duplicate,
            Some(&mut stats),
        )
        .unwrap();
        assert_eq!(
            (first.x, first.y, first.w, first.h),
            (second.x, second.y, second.w, second.h)
        );
        assert_eq!(stats.duplicate_tiles, 1);
        assert_eq!(stats.rgba_mip_bytes_saved, atlas_tile_mip_bytes(512, 512));
    }
}
