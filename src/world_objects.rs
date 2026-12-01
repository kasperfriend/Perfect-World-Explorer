//! Incremental whole-world BMD preload. Native-size texture atlases are shared
//! globally across geometry chunks, rather than duplicated at every page turn.
use crate::{
    gpu::Vertex,
    objects::Objects,
    scene::Ornament,
    scenery_visibility::{allows_with_context, Pass, RenderContext, Visibility},
};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::SyncSender,
        Arc,
    },
};
use wgpu::util::DeviceExt;
pub(crate) const SIDE: usize = 4096;
const DEFAULT_MAX_VERTICES: usize = 2_000_000;
const MAX_PAGE_VERTICES: usize = 8_000_000;

/// User-selected options for the whole-world page builder. These are supplied
/// from persisted viewer settings; normal builds do not depend on process
/// environment variables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WorldBuildOptions {
    pub max_page_vertices: usize,
    pub meshopt_lods: bool,
    pub gpu_cache_upload: bool,
}
impl Default for WorldBuildOptions {
    fn default() -> Self {
        Self {
            max_page_vertices: DEFAULT_MAX_VERTICES,
            meshopt_lods: false,
            gpu_cache_upload: false,
        }
    }
}
impl WorldBuildOptions {
    fn sanitized(self) -> Self {
        Self {
            max_page_vertices: self
                .max_page_vertices
                .clamp(1_000_000, MAX_PAGE_VERTICES),
            ..self
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum MeshOptimizationMode {
    /// Fully opaque, baked static geometry: eligible for geometric simplification.
    OpaqueStatic,
    /// Textured baked geometry uses alpha cutout; topology and silhouettes must remain exact.
    AlphaCutoutStatic,
    /// Water/lava curtains use ordered source-over blending and keep original triangles/order.
    BlendedStatic,
    /// Skinned/animated models are owned by WorldModelsGpu and never enter the baked-BMD builder.
    Animated,
}

impl MeshOptimizationMode {
    pub(crate) fn from_baked_kind(kind: f32) -> Self {
        if (2.01..2.03).contains(&kind) || (2.11..2.13).contains(&kind) {
            Self::BlendedStatic
        } else if kind > 1.5 && kind < 2.5 {
            Self::AlphaCutoutStatic
        } else {
            Self::OpaqueStatic
        }
    }

    fn supports_meshlets(self) -> bool {
        // Draw/cull records are per BMD mesh, not per meshlet. Meshlet
        // partitioning only pays for itself when an opaque mesh can produce
        // simplified LODs; cutout meshes must stay exact and are not simplified.
        matches!(self, Self::OpaqueStatic)
    }

    fn supports_simplification(self) -> bool {
        matches!(self, Self::OpaqueStatic)
    }
}

/// A placement's lower-detail index range. Zero error aliases LOD0 when the
/// geometry is intentionally retained verbatim (for alpha cutouts/animation).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LodRange {
    pub start: u32,
    pub end: u32,
    /// Conservative world-space geometric error for projected-pixel selection.
    pub geometric_error: f32,
}

#[derive(Clone, Debug)]
pub(crate) struct MeshletLodData {
    pub(crate) lod0: Vec<u32>,
    pub(crate) lod1: Option<(Vec<u32>, f32)>,
    pub(crate) lod2: Option<(Vec<u32>, f32)>,
}

/// Build meshlets only for sufficiently large, opaque static BMD meshes.
/// The renderer emits one draw/culling record per original BMD mesh, not per
/// meshlet, so clustering cutouts or tiny props creates no runtime benefit.
/// Alpha-cutout, blended and animated meshes retain their original index order;
/// only opaque meshes with at least 32 triangles enter the LOD builder.
pub(crate) fn build_bmd_meshlet_lods(
    positions: &[[f32; 3]],
    attributes: &[[f32; 13]],
    indices: &[u32],
    mode: MeshOptimizationMode,
) -> Option<Vec<MeshletLodData>> {
    if !mode.supports_meshlets()
        || !mode.supports_simplification()
        || indices.len() < 96
        || positions.is_empty()
        || (mode.supports_simplification()
            && indices.len() >= 96
            && attributes.len() != positions.len())
        || (!attributes.is_empty() && attributes.len() != positions.len())
        || positions.iter().flatten().any(|value| !value.is_finite())
        || attributes.iter().flatten().any(|value| !value.is_finite())
        || indices.is_empty()
        || indices.len() % 3 != 0
        || indices
            .iter()
            .any(|&index| index as usize >= positions.len())
    {
        return None;
    }
    // meshopt 0.6.2 exposes the spatial builder in its safe clusterize API.
    // Only meshes which can produce useful opaque LODs reach this call.
    let adapter = meshopt::VertexDataAdapter::new(
        bytemuck::cast_slice(positions),
        std::mem::size_of::<[f32; 3]>(),
        0,
    )
    .ok()?;
    let meshlets = match mode {
        MeshOptimizationMode::OpaqueStatic => {
            meshopt::clusterize::build_meshlets(indices, &adapter, 64, 124, 0.0)
        }
        MeshOptimizationMode::AlphaCutoutStatic
        | MeshOptimizationMode::BlendedStatic
        | MeshOptimizationMode::Animated => return None,
    };
    if meshlets.is_empty() {
        return None;
    }
    let mut output = Vec::with_capacity(meshlets.len());
    for meshlet in meshlets.iter() {
        if meshlet.vertices.is_empty()
            || meshlet.triangles.is_empty()
            || meshlet.triangles.len() % 3 != 0
            || meshlet
                .triangles
                .iter()
                .any(|&index| index as usize >= meshlet.vertices.len())
        {
            return None;
        }
        let local_indices: Vec<u32> = meshlet
            .triangles
            .iter()
            .map(|&index| u32::from(index))
            .collect();
        let cluster_positions: Vec<[f32; 3]> = meshlet
            .vertices
            .iter()
            .map(|&index| positions[index as usize])
            .collect();
        // Only sizeable opaque meshlets simplify. Cutouts and tiny props do
        // not consume an attribute stream they cannot use.
        let attribute_stream: Vec<f32> =
            if mode.supports_simplification() && local_indices.len() >= 96 {
                meshlet
                    .vertices
                    .iter()
                    .flat_map(|&index| attributes[index as usize].iter().copied())
                    .collect()
            } else {
                Vec::new()
            };
        let mut minimum = [f32::INFINITY; 3];
        let mut maximum = [f32::NEG_INFINITY; 3];
        for position in &cluster_positions {
            for axis in 0..3 {
                minimum[axis] = minimum[axis].min(position[axis]);
                maximum[axis] = maximum[axis].max(position[axis]);
            }
        }
        let diagonal = ((maximum[0] - minimum[0]).powi(2)
            + (maximum[1] - minimum[1]).powi(2)
            + (maximum[2] - minimum[2]).powi(2))
        .sqrt();
        let simplify_lod = |fraction: f32, allowed_error: f32| {
            // Tiny prop meshlets do not benefit from another two topology passes.
            // Keep them as LOD0; the saved simplification work adds up across a world.
            if !mode.supports_simplification() || local_indices.len() < 96 {
                return None;
            }
            let triangles = local_indices.len() / 3;
            let target_triangles = ((triangles as f32 * fraction).floor() as usize).max(1);
            let target_indices = target_triangles * 3;
            if target_indices >= local_indices.len() {
                return None;
            }
            let adapter = meshopt::VertexDataAdapter::new(
                bytemuck::cast_slice(&cluster_positions),
                std::mem::size_of::<[f32; 3]>(),
                0,
            )
            .ok()?;
            let mut relative_error = 0.0f32;
            let vertex_locks = vec![false; cluster_positions.len()];
            let attribute_weights = [1.0f32; 13];
            let simplified = meshopt::simplify::simplify_with_attributes_and_locks(
                &local_indices,
                &adapter,
                &attribute_stream,
                &attribute_weights,
                std::mem::size_of::<[f32; 13]>(),
                &vertex_locks,
                target_indices,
                allowed_error,
                meshopt::simplify::SimplifyOptions::None,
                Some(&mut relative_error),
            );
            if simplified.len() < 3
                || simplified.len() >= local_indices.len()
                || simplified.len() % 3 != 0
                || !relative_error.is_finite()
                || relative_error < 0.0
            {
                return None;
            }
            let world_error = relative_error * diagonal;
            if !world_error.is_finite() {
                return None;
            }
            let mapped = simplified
                .into_iter()
                .map(|local| meshlet.vertices[local as usize])
                .collect();
            Some((mapped, world_error))
        };
        let lod0 = local_indices
            .iter()
            .map(|&local| meshlet.vertices[local as usize])
            .collect();
        output.push(MeshletLodData {
            lod0,
            lod1: simplify_lod(0.5, 0.02),
            lod2: simplify_lod(0.25, 0.08),
        });
    }
    Some(output)
}

/*
 * Build reusable LOD data in BMD-local space. Placement transforms are applied
 * when vertices are baked; repeated instances can share the meshlet work.
 */
pub(crate) fn build_bmd_meshlet_lods_for_mesh(
    mesh: &crate::bmd::Mesh,
    mode: MeshOptimizationMode,
) -> Option<Vec<MeshletLodData>> {
    // Avoid even allocating a position/attribute copy for paths that cannot
    // simplify: alpha-cutout meshes must preserve their silhouette, and
    // sub-32-triangle opaque props never produce a lower LOD.
    if !meshopt_lods_enabled() || !mode.supports_meshlets() || mesh.indices.len() < 96 {
        return None;
    }
    let positions: Vec<[f32; 3]> = mesh.vertices.iter().map(|vertex| vertex.position).collect();
    let build_attributes = mode.supports_simplification() && mesh.indices.len() >= 96;
    let attributes: Vec<[f32; 13]> = if build_attributes {
        mesh.vertices
            .iter()
            .map(|vertex| {
                let normal = Vec3::from_array(vertex.normal).normalize_or_zero();
                let unpack = |packed: u32| {
                    [
                        (packed & 0xff) as f32 / 255.0,
                        ((packed >> 8) & 0xff) as f32 / 255.0,
                        ((packed >> 16) & 0xff) as f32 / 255.0,
                        ((packed >> 24) & 0xff) as f32 / 255.0,
                    ]
                };
                let day = unpack(vertex.day_diffuse);
                let night = unpack(vertex.night_diffuse);
                [
                    normal.x,
                    normal.y,
                    normal.z,
                    vertex.uv[0],
                    vertex.uv[1],
                    day[0],
                    day[1],
                    day[2],
                    day[3],
                    night[0],
                    night[1],
                    night[2],
                    night[3],
                ]
            })
            .collect()
    } else {
        Vec::new()
    };
    build_bmd_meshlet_lods(&positions, &attributes, &mesh.indices, mode)
}

/// Append meshlet LODs as contiguous per-mesh ranges. Meshlets are an offline
/// clustering format here, not individual GPU workgroups/draw records.
pub(crate) fn append_meshlet_lods(
    page_indices: &mut Vec<u32>,
    base_vertex: u32,
    clusters: &[MeshletLodData],
    transform_scale: f32,
) -> (LodRange, LodRange, LodRange) {
    let lod0_start = page_indices.len() as u32;
    for cluster in clusters {
        page_indices.extend(cluster.lod0.iter().map(|&index| base_vertex + index));
    }
    let lod0 = LodRange {
        start: lod0_start,
        end: page_indices.len() as u32,
        geometric_error: 0.0,
    };

    let has_lod1 = clusters.iter().any(|cluster| {
        cluster.lod1.as_ref().is_some_and(|(indices, error)| {
            !indices.is_empty() && error.is_finite() && *error >= 0.0
        })
    });
    let lod1 = if has_lod1 {
        let start = page_indices.len() as u32;
        let mut error_bound = 0.0f32;
        for cluster in clusters {
            if let Some((indices, error)) = cluster.lod1.as_ref().filter(|(indices, error)| {
                !indices.is_empty() && error.is_finite() && *error >= 0.0
            }) {
                page_indices.extend(indices.iter().map(|&index| base_vertex + index));
                error_bound = error_bound.max(*error * transform_scale);
            } else {
                page_indices.extend(cluster.lod0.iter().map(|&index| base_vertex + index));
            }
        }
        LodRange {
            start,
            end: page_indices.len() as u32,
            geometric_error: error_bound,
        }
    } else {
        lod0
    };

    let has_lod2 = clusters.iter().any(|cluster| {
        cluster.lod2.as_ref().is_some_and(|(indices, error)| {
            !indices.is_empty() && error.is_finite() && *error >= 0.0
        })
    });
    let lod2 = if has_lod2 {
        let start = page_indices.len() as u32;
        let mut error_bound = 0.0f32;
        for cluster in clusters {
            let candidate = cluster
                .lod2
                .as_ref()
                .filter(|(indices, error)| {
                    !indices.is_empty() && error.is_finite() && *error >= 0.0
                })
                .or_else(|| {
                    cluster.lod1.as_ref().filter(|(indices, error)| {
                        !indices.is_empty() && error.is_finite() && *error >= 0.0
                    })
                });
            if let Some((indices, error)) = candidate {
                page_indices.extend(indices.iter().map(|&index| base_vertex + index));
                error_bound = error_bound.max(*error * transform_scale);
            } else {
                page_indices.extend(cluster.lod0.iter().map(|&index| base_vertex + index));
            }
        }
        LodRange {
            start,
            end: page_indices.len() as u32,
            geometric_error: error_bound.max(lod1.geometric_error),
        }
    } else {
        lod1
    };
    (lod0, lod1, lod2)
}

/// One ornament's index range inside a page. The two EC-BSD flags decide
/// whether this range is submitted in reflection/refraction; the main and map
/// passes always submit it. `start`/`end` are indices into `Page::indices`.
#[derive(Clone, Debug)]
pub struct PlacementRange {
    pub start: u32,
    pub end: u32,
    pub lod1: LodRange,
    pub lod2: LodRange,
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
    pub lod1: LodRange,
    pub lod2: LodRange,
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

static NEXT_WORLD_DRAW_LIST_GENERATION: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);

#[derive(Clone, Debug)]
pub struct WorldDrawList {
    pub cmds: Vec<WorldDrawCmd>,
    pub chunks: Vec<WorldDrawChunk>,
    generation: u64,
}
impl Default for WorldDrawList {
    fn default() -> Self {
        Self {
            cmds: Vec::new(),
            chunks: Vec::new(),
            generation: NEXT_WORLD_DRAW_LIST_GENERATION
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        }
    }
}

/// Project a world-space geometric deviation into pixels using the current
/// render view's vertical resolution. The closest AABB corner supplies the
/// worst-case perspective divisor; uncertain/clipped bounds stay at LOD0.
fn projected_geometric_error_pixels(
    error: f32,
    min: [f32; 3],
    max: [f32; 3],
    view_projection: glam::Mat4,
    render_extent: (u32, u32),
) -> f32 {
    if !error.is_finite() || error < 0.0 || render_extent.0 == 0 || render_extent.1 == 0 {
        return f32::INFINITY;
    }
    if error == 0.0 {
        return 0.0;
    }
    if min.iter().chain(max.iter()).any(|value| !value.is_finite())
        || (0..3).any(|axis| min[axis] > max[axis])
    {
        return f32::INFINITY;
    }
    let mut nearest_w = f32::INFINITY;
    let mut max_abs_clip_x = 0.0f32;
    let mut max_abs_clip_y = 0.0f32;
    for corner in 0..8 {
        let world = glam::Vec3::new(
            if corner & 1 == 0 { min[0] } else { max[0] },
            if corner & 2 == 0 { min[1] } else { max[1] },
            if corner & 4 == 0 { min[2] } else { max[2] },
        );
        let clip = view_projection * world.extend(1.0);
        if !clip.is_finite() || clip.w <= 1.0e-4 {
            return f32::INFINITY;
        }
        nearest_w = nearest_w.min(clip.w);
        max_abs_clip_x = max_abs_clip_x.max(clip.x.abs());
        max_abs_clip_y = max_abs_clip_y.max(clip.y.abs());
    }
    let row_x = glam::Vec3::new(
        view_projection.x_axis.x,
        view_projection.y_axis.x,
        view_projection.z_axis.x,
    )
    .length();
    let row_y = glam::Vec3::new(
        view_projection.x_axis.y,
        view_projection.y_axis.y,
        view_projection.z_axis.y,
    )
    .length();
    let row_w = glam::Vec3::new(
        view_projection.x_axis.w,
        view_projection.y_axis.w,
        view_projection.z_axis.w,
    )
    .length();
    let inverse_w = 1.0 / nearest_w;
    let ndc_x_per_world = row_x * inverse_w + max_abs_clip_x * row_w * inverse_w * inverse_w;
    let ndc_y_per_world = row_y * inverse_w + max_abs_clip_y * row_w * inverse_w * inverse_w;
    // Frobenius norm upper-bounds the largest singular value of the 2x3
    // projection Jacobian, so this does not underestimate off-axis error.
    let pixel_x = ndc_x_per_world * render_extent.0 as f32 * 0.5;
    let pixel_y = ndc_y_per_world * render_extent.1 as f32 * 0.5;
    let pixels = error * (pixel_x * pixel_x + pixel_y * pixel_y).sqrt();
    if pixels.is_finite() && pixels >= 0.0 {
        pixels
    } else {
        f32::INFINITY
    }
}

fn selected_lod_range(
    cmd: &WorldDrawCmd,
    view_projection: glam::Mat4,
    render_extent: (u32, u32),
) -> (u32, u32) {
    if (cmd.lod2.start != cmd.start || cmd.lod2.end != cmd.end)
        && projected_geometric_error_pixels(
            cmd.lod2.geometric_error,
            cmd.min,
            cmd.max,
            view_projection,
            render_extent,
        ) <= 1.0
    {
        (cmd.lod2.start, cmd.lod2.end)
    } else if (cmd.lod1.start != cmd.start || cmd.lod1.end != cmd.end)
        && projected_geometric_error_pixels(
            cmd.lod1.geometric_error,
            cmd.min,
            cmd.max,
            view_projection,
            render_extent,
        ) <= 1.0
    {
        (cmd.lod1.start, cmd.lod1.end)
    } else {
        (cmd.start, cmd.end)
    }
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

/// One independently compressed DirectStorage sidecar block. The CPU page
/// stream remains authoritative; this metadata only describes an optional GPU
/// upload mirror and is ignored when any block cannot use GPU decompression.
#[derive(Clone, Debug)]
pub(crate) struct GpuPageUploadChunk {
    pub file_offset: u64,
    pub stored_size: u32,
    pub raw_size: u32,
    pub raw_offset: u64,
    pub codec: u8,
    pub checksum: [u8; 32],
}

/// Tight description of one mip in the sidecar's row-padded atlas payload.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GpuPageUploadRegion {
    pub mip_level: u32,
    pub offset: u64,
    pub row_pitch: u32,
    pub width: u32,
    pub height: u32,
}

/// GPU upload sidecar location for a CPU-cache page.
#[derive(Clone, Debug)]
pub(crate) struct GpuPageUpload {
    pub path: PathBuf,
    pub raw_size: u32,
    pub vertex_bytes: u32,
    pub index_bytes: u32,
    pub chunks: Vec<GpuPageUploadChunk>,
    pub atlas_regions: Vec<GpuPageUploadRegion>,
}

pub struct Page {
    pub gpu_upload: Option<GpuPageUpload>,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub atlas: Vec<u8>,
    /// Earlier emitted page whose immutable atlas this geometry reuses.
    pub shared_atlas: Option<usize>,
    pub processed: usize,
    pub used_height: usize,
    pub mips: Vec<Vec<u8>>,
    pub placements: Vec<PlacementRange>,
    /// Compact LOD0-only index ranges retained for Raywatcher's CPU triangle extraction.
    /// LOD1/LOD2 are alternate render ranges, not additional scene geometry.
    pub rt_ranges: Vec<(u32, u32)>,
    /// Bounds are prepared by the loader worker rather than on the UI thread.
    pub bounds: Vec<PlacementBounds>,
    pub page_min: [f32; 3],
    pub page_max: [f32; 3],
    pub page_has_sdr: bool,
}
impl Page {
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
        self.used_height = height;
        self.vertices.shrink_to_fit();
        self.indices.shrink_to_fit();
        self.placements.shrink_to_fit();
        // Keep the ray-tracing source list separate from the concatenated LOD
        // index buffer. Placements are discarded after world-page metadata is
        // frozen, but the RT extractor still needs only the original LOD0 spans.
        if self.rt_ranges.is_empty() {
            self.rt_ranges
                .extend(self.placements.iter().map(|placement| (placement.start, placement.end)));
        }
        self.rt_ranges.shrink_to_fit();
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
            let threads = if nw * nh * 4 >= 2 * 1024 * 1024 {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
                    .min(16)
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
                                    for c in 0..4 {
                                        out_chunk[dst + c] = ((source[row0 + x0 + c] as u32
                                            + source[row0 + x0 + 4 + c] as u32
                                            + source[row1 + x0 + c] as u32
                                            + source[row1 + x0 + 4 + c] as u32
                                            + 2)
                                            >> 2)
                                            as u8;
                                    }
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
                        for c in 0..4 {
                            out[dst + c] = ((source[a + c] as u32
                                + source[a + 4 + c] as u32
                                + source[b + c] as u32
                                + source[b + 4 + c] as u32
                                + 2)
                                >> 2) as u8;
                        }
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

pub(crate) fn conservative_transform_scale(x: Vec3, y: Vec3, z: Vec3, scale: [f32; 3]) -> f32 {
    let c0 = x * scale[0];
    let c1 = y * scale[1];
    let c2 = z * scale[2];
    let norm_one = (c0.x.abs() + c0.y.abs() + c0.z.abs())
        .max(c1.x.abs() + c1.y.abs() + c1.z.abs())
        .max(c2.x.abs() + c2.y.abs() + c2.z.abs());
    let norm_infinity = (c0.x.abs() + c1.x.abs() + c2.x.abs())
        .max(c0.y.abs() + c1.y.abs() + c2.y.abs())
        .max(c0.z.abs() + c1.z.abs() + c2.z.abs());
    (norm_one * norm_infinity).sqrt()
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
    shared_atlas: Option<usize>,
    slots: HashMap<TextureKey, crate::texture_atlas::Slot>,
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
            shared_atlas: None,
            slots: HashMap::new(),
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
            shared_atlas: Some(source),
            slots: HashMap::new(),
            packing: crate::texture_atlas::Atlas::new(),
            used_height: height,
            placements: Vec::new(),
        }
    }
    fn page(self, processed: usize) -> Page {
        Page {
            gpu_upload: None,
            vertices: self.vertices,
            indices: self.indices,
            atlas: self.atlas,
            shared_atlas: self.shared_atlas,
            processed,
            used_height: self.used_height,
            mips: Vec::new(),
            placements: self.placements,
            rt_ranges: Vec::new(),
            bounds: Vec::new(),
            page_min: [f32::INFINITY; 3],
            page_max: [f32::NEG_INFINITY; 3],
            page_has_sdr: false,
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
fn atlas_mip_bytes(height: usize) -> usize {
    let height = height.clamp(crate::texture_atlas::UNIT, SIDE);
    (0..8)
        .map(|level| (SIDE >> level) * (height >> level) * 4)
        .sum()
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
    if let Some(&s) = page.slots.get(&key) {
        return Ok((s, None));
    }
    let mut slot = page.packing.allocate(tex.width, tex.height, 0, false);
    let mut turned = None;
    if slot.is_none() && !page.indices.is_empty() {
        turned = Some(std::mem::replace(page, Builder::new()));
        slot = page.packing.allocate(tex.width, tex.height, 0, false);
    }
    let s = slot.ok_or("scenery texture exceeds atlas capacity")?;
    let required = (s.y + s.h) * SIDE * 4;
    if page.atlas.len() < required {
        page.atlas.resize(required, 0);
    }
    if tex.width == s.w && tex.height == s.h {
        for py in 0..s.h {
            let src = py * tex.width * 4;
            let dst = ((s.y + py) * SIDE + s.x) * 4;
            page.atlas[dst..dst + s.w * 4].copy_from_slice(&tex.rgba[src..src + s.w * 4]);
        }
    } else {
        for py in 0..s.h {
            let sy = (((2 * py + 1) * tex.height) / (2 * s.h)).min(tex.height - 1);
            for px in 0..s.w {
                let sx = (((2 * px + 1) * tex.width) / (2 * s.w)).min(tex.width - 1);
                let src = (sy * tex.width + sx) * 4;
                let dst = ((s.y + py) * SIDE + s.x + px) * 4;
                page.atlas[dst..dst + 4].copy_from_slice(&tex.rgba[src..src + 4]);
            }
        }
    }
    page.used_height = page.used_height.max(s.y + s.h);
    page.slots.insert(key, s);
    Ok((s, turned))
}
fn emit_page(
    tx: &SyncSender<Message>,
    cache: &mut Option<crate::world_page_cache::Writer>,
    metadata: &mut Vec<WorldPageMeta>,
    mut page: Page,
) -> bool {
    let write_error = cache
        .as_mut()
        .and_then(|writer| writer.write_page(&page).err());
    if let Some(error) = write_error {
        eprintln!("Whole-world cache write disabled: {error}");
        *cache = None;
    }
    metadata.push(WorldPageMeta::from_page(&page));
    // The worker has frozen all world draw/cull commands from this metadata.
    // Whole-world GPU pages need only the buffers afterward; avoid retaining a
    // second copy of every placement and bound until the Done message arrives.
    page.placements = Vec::new();
    page.bounds = Vec::new();
    tx.send(Message::Page(page)).is_ok()
}

pub fn build<O: Into<Arc<[Ornament]>>>(
    element: PathBuf,
    ornaments: O,
    tx: SyncSender<Message>,
    cancel: Arc<AtomicBool>,
    options: WorldBuildOptions,
) {
    let result = run(element, ornaments.into(), &tx, &cancel, options);
    if let Err(e) = result {
        let _ = tx.send(Message::Error(e));
    }
}
fn run(
    element: PathBuf,
    ornaments: Arc<[Ornament]>,
    tx: &SyncSender<Message>,
    cancel: &AtomicBool,
    options: WorldBuildOptions,
) -> Result<(), String> {
    let options = options.sanitized();
    // Sort compact indices instead of cloning/reordering every Ornament on
    // each enable. This preserves the source array shared by the renderer and
    // keeps the draw-order key tied to the original placement index.
    let mut order: Vec<usize> = (0..ornaments.len()).collect();
    if std::env::var_os("PW_WORLD_KEEP_ORDER_TEST").is_none() {
        order.sort_by(|&a, &b| ornaments[a].path.cmp(&ornaments[b].path));
    }
    let vertex_limit = options.max_page_vertices;
    let cache_key = crate::world_page_cache::identity(
        &element,
        &ornaments,
        &order,
        vertex_limit,
        options.meshopt_lods,
        options.gpu_cache_upload,
    );
    if let Some(key) = cache_key {
        if let Some(mut reader) = crate::world_page_cache::Reader::open(&key) {
            let mut metadata = Vec::with_capacity(reader.page_count());
            let mut valid = true;
            if reader.page_count() == 0 && !ornaments.is_empty() {
                eprintln!("Whole-world cache rejected: 0 cached pages for non-empty map");
                crate::diagnostics::session(
                    "[WorldPageCache] empty cache for a non-empty map; rebuilding from source",
                );
                reader.invalidate();
                let _ = tx.send(Message::CacheInvalid);
                valid = false;
            }
            for index in 0..reader.page_count() {
                match reader.read_page(index) {
                    Ok(page) => {
                        if page.shared_atlas.is_some_and(|source| source >= index) {
                            eprintln!("Whole-world cache rejected: forward/shared atlas reference at page {index}");
                            crate::diagnostics::session(&format!("[WorldPageCache] invalid forward/shared atlas reference at page {index}; rebuilding from source"));
                            reader.invalidate();
                            let _ = tx.send(Message::CacheInvalid);
                            valid = false;
                            break;
                        }
                        metadata.push(WorldPageMeta::from_page(&page));
                        let mut page = page;
                        page.placements = Vec::new();
                        page.bounds = Vec::new();
                        if tx.send(Message::Page(page)).is_err() {
                            return Ok(());
                        }
                    }
                    Err(error) => {
                        eprintln!("Whole-world cache rejected at page {index}: {error}");
                        crate::diagnostics::session(&format!("[WorldPageCache] rejected page {index}: {error}; rebuilding from source"));
                        reader.invalidate();
                        let _ = tx.send(Message::CacheInvalid);
                        valid = false;
                        break;
                    }
                }
            }
            if valid {
                if let Err(error) = reader.complete() {
                    eprintln!("Whole-world cache rejected after last page: {error}");
                    crate::diagnostics::session(&format!("[WorldPageCache] trailing cache validation failed: {error}; rebuilding from source"));
                    reader.invalidate();
                    let _ = tx.send(Message::CacheInvalid);
                    valid = false;
                }
            }
            if valid {
                let world_draw_cmds = world_culled_commands_from_meta(&metadata);
                log_world_submission_summary("warm cache", &metadata, &world_draw_cmds);
                let _ = tx.send(Message::Done {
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
                        cache_hit: true,
                        counters: PlacementCounters {
                            placements_in_map: ornaments.len(),
                            selected: reader.processed,
                            drawn: reader.processed,
                            ..Default::default()
                        },
                    },
                    world_draw_cmds,
                });
                return Ok(());
            }
        }
    }
    let mut cache = cache_key.and_then(|key| match crate::world_page_cache::Writer::new(key, options.gpu_cache_upload) {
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
    let mut shared_slots: HashMap<TextureKey, SharedSlot> = HashMap::new();
    let mut shared_geometry = HashMap::<usize, Builder>::new();
    let mut skipped = 0usize;
    let mut names_not_resolved = 0usize;
    let mut drawn_placements = 0usize;
    let mut lossy_gbk_names = 0usize;
    let mut refused_mesh_messages: Vec<String> = Vec::new();
    // order is path-sorted, so only one source BMD's meshlet output needs to
    // stay resident at a time. Repeated placements reuse its expensive LOD
    // work, including when the path group crosses a load batch boundary.
    let mut meshlet_cache_path = String::new();
    let mut meshlet_cache =
        HashMap::<(usize, MeshOptimizationMode), Option<Arc<Vec<MeshletLodData>>>>::new();
    let mut meshlet_cache_builds = 0usize;
    let mut meshlet_cache_hits = 0usize;
    let mut meshlet_build_micros = 0u128;
    let mut pages = 0usize;
    let mut atlas_pages = 0usize;
    let mut atlas_bytes = 0usize;
    let fallback = crate::objects::Texture {
        width: 1,
        height: 1,
        rgba: vec![160, 160, 160, 255],
    };
    let batch_size = if crate::objects::unbounded_textures() {
        64
    } else {
        24
    };
    for start in (first..limit).step_by(batch_size) {
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
        let end = (start + batch_size).min(limit);
        let ids = &order[start..end];
        objects.load_ids(ids)?;
        for &id in ids {
            if cancel.load(Ordering::Relaxed) {
                return Ok(());
            }
            let model_path = &objects.ornaments[id].path;
            if meshlet_cache_path.as_str() != model_path.as_str() {
                meshlet_cache.clear();
                meshlet_cache_path.clone_from(model_path);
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
            let z = basis(model.direction);
            let y = basis(model.up);
            let x = y.cross(z).normalize_or_zero();
            let lod_error_scale = conservative_transform_scale(x, y, z, model.scale);
            let lod_transform_valid =
                lod_error_scale.is_finite() && model.position.iter().all(|value| value.is_finite());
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
                    if !emit_page(tx, &mut cache, &mut world_metadata, finished.page(id)) {
                        return Ok(());
                    }
                }
                let (page, slot) = if let Some(shared) = shared_slots.get(&key).copied() {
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
                        if !emit_page(tx, &mut cache, &mut world_metadata, ready.page(id)) {
                            return Ok(());
                        }
                    }
                    (target, shared.slot)
                } else {
                    let (slot, turned) = allocate_slot(&mut page, key, tex)?;
                    if let Some(finished) = turned {
                        atlas_pages += 1;
                        atlas_bytes += atlas_mip_bytes(finished.used_height);
                        remember_atlas(&finished, pages, &mut shared_slots);
                        pages += 1;
                        if !emit_page(tx, &mut cache, &mut world_metadata, finished.page(id)) {
                            return Ok(());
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
                    let normal =
                        (x * v.normal[0] + y * v.normal[1] + z * v.normal[2]).normalize_or_zero();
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

                // WorldPages are the baked/static BMD path. Only opaque
                // meshes with enough triangles enter meshoptimizer; animated,
                // cutout and blended geometry keeps its original index stream.
                let optimization = MeshOptimizationMode::from_baked_kind(kind);
                let cache_key = (mesh_index, optimization);
                if !meshlet_cache.contains_key(&cache_key) {
                    let build_started = std::time::Instant::now();
                    let built = options
                        .meshopt_lods
                        .then(|| build_bmd_meshlet_lods_for_mesh(mesh, optimization))
                        .flatten()
                        .map(Arc::new);
                    meshlet_build_micros += build_started.elapsed().as_micros();
                    meshlet_cache_builds += 1;
                    meshlet_cache.insert(cache_key, built);
                } else {
                    meshlet_cache_hits += 1;
                }
                let clusters = meshlet_cache
                    .get(&cache_key)
                    .and_then(|cached| cached.as_deref());
                let base_order = ((id as u64) << 32) | ((mesh_index as u64) << 16);
                if let Some(clusters) = clusters
                    .filter(|clusters| lod_transform_valid && mesh_index <= u16::MAX as usize)
                {
                    let (lod0, lod1, lod2) =
                        append_meshlet_lods(&mut page.indices, base, clusters, lod_error_scale);
                    if lod0.end > lod0.start {
                        page.placements.push(PlacementRange {
                            start: lod0.start,
                            end: lod0.end,
                            lod1,
                            lod2,
                            export_id: objects.ornaments[id].export_id,
                            order: base_order,
                            visibility,
                        });
                    }
                } else {
                    // Blended curtains and malformed/oversized meshes retain the
                    // original complete index stream and source submission order.
                    page.indices.extend(mesh.indices.iter().map(|&n| base + n));
                    let range_end = page.indices.len() as u32;
                    if range_end > range_start {
                        let lod0 = LodRange {
                            start: range_start,
                            end: range_end,
                            geometric_error: 0.0,
                        };
                        page.placements.push(PlacementRange {
                            start: range_start,
                            end: range_end,
                            lod1: lod0,
                            lod2: lod0,
                            export_id: objects.ornaments[id].export_id,
                            order: base_order,
                            visibility,
                        });
                    }
                }
            }
            if model_emitted_mesh {
                drawn_placements += 1;
            }
        }
        // A batch holds at most 32 placements' reused-atlas geometry; unlike
        // keeping every atlas builder alive this never retains world pixels.
        let mut ready: Vec<_> = shared_geometry.drain().collect();
        ready.sort_by_key(|(source, _)| *source);
        for (_, builder) in ready {
            if !builder.indices.is_empty() {
                pages += 1;
                if !emit_page(tx, &mut cache, &mut world_metadata, builder.page(end)) {
                    return Ok(());
                }
            }
        }
    }
    if !page.indices.is_empty() {
        atlas_pages += 1;
        atlas_bytes += atlas_mip_bytes(page.used_height);
        pages += 1;
        if !emit_page(tx, &mut cache, &mut world_metadata, page.page(limit)) {
            return Ok(());
        }
    }
    let world_draw_cmds = world_culled_commands_from_meta(&world_metadata);
    log_world_submission_summary("cold build", &world_metadata, &world_draw_cmds);
    eprintln!(
        "[WorldMeshopt] LOD preprocessing {}; {} unique model-mesh builds, {} repeated-placement reuses, {:.1} ms spent in meshlet/LOD construction",
        if options.meshopt_lods { "enabled in Settings" } else { "disabled in Settings" },
        meshlet_cache_builds,
        meshlet_cache_hits,
        meshlet_build_micros as f64 / 1000.0,
    );
    // The pages have already been sent in FIFO order. Publish readiness as soon
    // as the main thread has uploaded them; optional cache compression and fsync
    // must not hold the visible world hostage.
    let done = Message::Done {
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
    };
    if tx.send(done).is_err() {
        return Ok(());
    }
    // The remaining task is only disk-cache publication. Release the decoded
    // archive/resolver, placement metadata and meshlet working sets before
    // spending CPU on compression so the renderer does not compete with
    // otherwise-dead world-build memory and model data.
    drop(objects);
    drop(world_metadata);
    drop(order);
    drop(meshlet_cache);
    drop(shared_slots);
    drop(shared_geometry);
    if pages > 0 {
        if let Some(writer) = cache.take() {
            let cache_started = std::time::Instant::now();
            match writer.finish(limit, skipped, atlas_pages, atlas_bytes) {
                Ok(()) => eprintln!(
                    "[WorldPageCache] cache publication finished after page hand-off in {:.1} ms",
                    cache_started.elapsed().as_secs_f64() * 1000.0
                ),
                Err(error) => eprintln!("Whole-world cache publish failed: {error}"),
            }
        }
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

/// Hard per-page cap on retained CPU triangles so whole-world preloads across
/// hundreds of pages stay within a few megabytes of RAM while near-camera
/// buildings and props retain real mesh silhouettes for shadows & reflections.
const MAX_RT_TRIS_PER_PAGE: usize = 262_144;

#[inline]
fn srgb_to_linear_u8(v: u8) -> f32 {
    let s = v as f32 / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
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
    rt_ranges: &[(u32, u32)],
    atlas: &[u8],
    atlas_w: usize,
    atlas_h: usize,
    used_thumb_atlas: bool,
) -> (Vec<RtMeshTriangle>, RtPageDiag) {
    let mut diag = RtPageDiag {
        used_thumb_atlas,
        ..Default::default()
    };
    // Placement LOD0 spans identify the actual source scene. LOD1/LOD2 are
    // alternatives appended to the same index buffer, and must never be
    // expanded into duplicate RT triangles. Empty ranges are used by small
    // diagnostic/test pages and retain the historical whole-buffer behavior.
    let full_range = [(0u32, indices.len().min(u32::MAX as usize) as u32)];
    let ranges = if rt_ranges.is_empty() {
        &full_range[..]
    } else {
        rt_ranges
    };
    let tri_count: usize = ranges
        .iter()
        .map(|(start, end)| end.saturating_sub(*start) as usize / 3)
        .sum();
    if tri_count == 0 {
        return (Vec::new(), diag);
    }
    let mut out = Vec::with_capacity(tri_count.min(MAX_RT_TRIS_PER_PAGE));
    for &(range_start, range_end) in ranges {
        let mut index_offset = (range_start as usize).min(indices.len());
        let end_index = (range_end as usize).min(indices.len());
        while index_offset.saturating_add(2) < end_index
            && out.len() < MAX_RT_TRIS_PER_PAGE
        {
            let i0 = indices[index_offset] as usize;
            let i1 = indices[index_offset + 1] as usize;
            let i2 = indices[index_offset + 2] as usize;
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
                                index_offset += 3;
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
                    out.push(RtMeshTriangle {
                        a,
                        b,
                        c,
                        normal: smooth_n,
                        albedo,
                        opacity,
                        alpha_mask,
                    });
                } else {
                    diag.degenerate_tris += 1;
                }
            }
            index_offset += 3;
        }
        if out.len() >= MAX_RT_TRIS_PER_PAGE {
            break;
        }
    }
    (out, diag)
}

/// Compact downsampled RGBA8 atlas thumbnail (`(width, height, rgba)`) kept on
/// `GpuPage` and shared via `Arc` across `shared_atlas` pages so deduplicated
/// scenery still extracts true textured RGB albedo and alpha cutouts for RT.
type AtlasThumb = Arc<(usize, usize, Vec<u8>)>;

/// GPU-side per-command frustum culling for the frozen whole-world scenery
/// submission list. Each command retains its original order and index range;
/// the compute pass only changes its indirect instance count from one to zero.
const GPU_CULL_MIN_COMMANDS: usize = 64;
static GPU_CULL_LIMIT_FALLBACK_LOGGED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static GPU_CULL_CREATE_FALLBACK_LOGGED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static GPU_CULL_PATH_LOGGED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

pub struct GpuCuller {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    multi_draw: bool,
    hiz_available: bool,
    hiz_view: wgpu::TextureView,
    _dummy_hiz: Option<wgpu::Texture>,
    slots: std::sync::Mutex<Vec<GpuCullSlot>>,
    next_slot: std::sync::atomic::AtomicUsize,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuCullBounds {
    min: [f32; 4],
    max: [f32; 4],
    lod0: [u32; 4],
    lod1: [u32; 4],
    lod2: [u32; 4],
    errors: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuCullParams {
    planes: [[f32; 4]; 6],
    matrix: [[f32; 4]; 4],
    /// View width/height followed by the Hi-Z base-layer width/height.
    viewport: [u32; 4],
    /// Command count, Hi-Z enabled, mip/layer count, reserved.
    count: [u32; 4],
    mips: [[u32; 4]; 16],
}

const GPU_CULL_SHADER: &str = r#"
struct Params {
    planes: array<vec4<f32>, 6>,
    matrix: mat4x4<f32>,
    viewport: vec4<u32>,
    count: vec4<u32>,
    mips: array<vec4<u32>, 16>,
};
struct Bounds {
    min: vec4<f32>,
    max: vec4<f32>,
    lod0: vec4<u32>,
    lod1: vec4<u32>,
    lod2: vec4<u32>,
    errors: vec4<f32>,
};
struct Args {
    index_count: u32,
    instance_count: atomic<u32>,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> bounds: array<Bounds>;
@group(0) @binding(2) var<storage, read_write> args: array<Args>;
@group(0) @binding(3) var hiz: texture_2d_array<f32>;
@group(0) @binding(4) var<storage, read_write> visibility_history: array<u32>;

fn finite(v: f32) -> bool {
    return v >= -3.0e38 && v <= 3.0e38;
}
fn finite3(v: vec3<f32>) -> bool {
    return all(v >= vec3<f32>(-3.0e38)) && all(v <= vec3<f32>(3.0e38));
}

fn in_frustum(b: Bounds) -> bool {
    // Invalid or inverted bounds are fail-open: uncertain source data cannot
    // make a world placement disappear.
    if !finite3(b.min.xyz) || !finite3(b.max.xyz) || any(b.min.xyz > b.max.xyz) {
        return true;
    }
    for (var i = 0u; i < 6u; i += 1u) {
        let plane = p.planes[i];
        if !finite3(plane.xyz) || !finite(plane.w) {
            return true;
        }
        let support = select(b.min.xyz, b.max.xyz, plane.xyz >= vec3<f32>(0.0));
        if dot(plane.xyz, support) + plane.w < 0.0 {
            return false;
        }
    }
    return true;
}

// Worst-case projected geometric deviation in pixels at the actual view
// resolution. The minimum clip-w over the AABB corners makes perspective
// selection conservative for the nearest part of the placement.
fn projected_error_pixels(error: f32, b: Bounds) -> f32 {
    if !finite(error) || error < 0.0 ||
       p.viewport.x == 0u || p.viewport.y == 0u {
        return 1.0e30;
    }
    if error == 0.0 {
        return 0.0;
    }
    var nearest_w = 1.0e30;
    var max_abs_clip_x = 0.0;
    var max_abs_clip_y = 0.0;
    for (var corner = 0u; corner < 8u; corner += 1u) {
        let choose_max = vec3<bool>(
            (corner & 1u) != 0u,
            (corner & 2u) != 0u,
            (corner & 4u) != 0u
        );
        let world = select(b.min.xyz, b.max.xyz, choose_max);
        let clip = p.matrix * vec4<f32>(world, 1.0);
        if !finite(clip.x) || !finite(clip.y) ||
           !finite(clip.w) || clip.w <= 1.0e-4 {
            return 1.0e30;
        }
        nearest_w = min(nearest_w, clip.w);
        max_abs_clip_x = max(max_abs_clip_x, abs(clip.x));
        max_abs_clip_y = max(max_abs_clip_y, abs(clip.y));
    }
    let row_x = length(vec3<f32>(p.matrix[0].x, p.matrix[1].x, p.matrix[2].x));
    let row_y = length(vec3<f32>(p.matrix[0].y, p.matrix[1].y, p.matrix[2].y));
    let row_w = length(vec3<f32>(p.matrix[0].w, p.matrix[1].w, p.matrix[2].w));
    let inverse_w = 1.0 / nearest_w;
    let ndc_x_per_world = row_x * inverse_w +
        max_abs_clip_x * row_w * inverse_w * inverse_w;
    let ndc_y_per_world = row_y * inverse_w +
        max_abs_clip_y * row_w * inverse_w * inverse_w;
    let pixel_x = ndc_x_per_world * f32(p.viewport.x) * 0.5;
    let pixel_y = ndc_y_per_world * f32(p.viewport.y) * 0.5;
    // Frobenius norm upper-bounds the projection Jacobian's largest singular
    // value, retaining a conservative one-pixel error ceiling off axis.
    let pixels = error * sqrt(pixel_x * pixel_x + pixel_y * pixel_y);
    return select(1.0e30, pixels, finite(pixels) && pixels >= 0.0);
}

// Returns true only when every Hi-Z cell intersecting the padded screen-space
// AABB has a strictly nearer reversed-Z depth. Any uncertain projection or
// depth value is a visible result.
fn hiz_occluded(b: Bounds) -> bool {
    if p.count.y == 0u || p.count.z == 0u ||
       p.viewport.x == 0u || p.viewport.y == 0u ||
       p.viewport.z == 0u || p.viewport.w == 0u {
        return false;
    }
    var min_pixel = vec2<f32>(1.0e30);
    var max_pixel = vec2<f32>(-1.0e30);
    var nearest_depth = 0.0;
    for (var corner = 0u; corner < 8u; corner += 1u) {
        let sign = select(vec3<f32>(-1.0), vec3<f32>(1.0),
                          vec3<bool>((corner & 1u) != 0u,
                                     (corner & 2u) != 0u,
                                     (corner & 4u) != 0u));
        let world = select(b.min.xyz, b.max.xyz, sign > vec3<f32>(0.0));
        let clip = p.matrix * vec4<f32>(world, 1.0);
        if !finite(clip.x) || !finite(clip.y) || !finite(clip.z) ||
           !finite(clip.w) || clip.w <= 1.0e-4 {
            return false;
        }
        let ndc = clip.xyz / clip.w;
        if !finite3(ndc) || ndc.z < 0.0 || ndc.z > 1.0 {
            return false;
        }
        let pixel = vec2<f32>(
            (ndc.x * 0.5 + 0.5) * f32(p.viewport.x),
            (0.5 - ndc.y * 0.5) * f32(p.viewport.y)
        );
        min_pixel = min(min_pixel, pixel);
        max_pixel = max(max_pixel, pixel);
        nearest_depth = max(nearest_depth, ndc.z);
    }

    // Padding covers rasterization and half-resolution base-level quantization.
    let scale = vec2<f32>(p.viewport.zw) / vec2<f32>(p.viewport.xy);
    let rect_min_f = min_pixel * scale;
    let rect_max_f = max_pixel * scale;
    if rect_max_f.x < 0.0 || rect_max_f.y < 0.0 ||
       rect_min_f.x >= f32(p.viewport.z) ||
       rect_min_f.y >= f32(p.viewport.w) {
        return false;
    }
    let max_base = vec2<f32>(p.viewport.zw) - vec2<f32>(1.0);
    let rect_min = vec2<u32>(clamp(floor(rect_min_f) - vec2<f32>(2.0),
                                   vec2<f32>(0.0), max_base));
    let rect_max = vec2<u32>(clamp(ceil(rect_max_f) + vec2<f32>(2.0),
                                   vec2<f32>(0.0), max_base));

    var selected = p.count.z - 1u;
    for (var level = 0u; level < p.count.z; level += 1u) {
        let shift = min(level, 31u);
        let lo = rect_min >> vec2<u32>(shift);
        let hi = rect_max >> vec2<u32>(shift);
        if hi.x - lo.x < 2u && hi.y - lo.y < 2u {
            selected = level;
            break;
        }
    }
    let dims = p.mips[selected].xy;
    if dims.x == 0u || dims.y == 0u {
        return false;
    }
    let shift = min(selected, 31u);
    let lo = min(rect_min >> vec2<u32>(shift), dims - vec2<u32>(1u));
    let hi = min(rect_max >> vec2<u32>(shift), dims - vec2<u32>(1u));
    let threshold = nearest_depth + 0.0015;
    if !finite(threshold) || threshold >= 1.0 {
        return false;
    }
    for (var y = lo.y; y <= hi.y; y += 1u) {
        for (var x = lo.x; x <= hi.x; x += 1u) {
            let depth = textureLoad(hiz, vec2<i32>(i32(x), i32(y)),
                                    i32(selected), 0).r;
            if !finite(depth) || depth < 0.0 || depth > 1.0 ||
               depth <= threshold {
                return false;
            }
        }
    }
    return true;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if index >= p.count.x { return; }
    let b = bounds[index];
    // Restore LOD0 every frame before any early return. The indirect records
    // persist across frames and may have selected another LOD previously.
    args[index].index_count = b.lod0.y - b.lod0.x;
    args[index].first_index = b.lod0.x;

    // Reject off-screen placements before doing any perspective-corner or
    // Hi-Z work. They also leave the temporal visible set, so re-entry receives
    // the usual one-frame grace draw.
    if !in_frustum(b) {
        atomicStore(&args[index].instance_count, 0u);
        visibility_history[index] = 0u;
        return;
    }

    // History is tri-state: 0 = not in the previous visible set, 1 = drawn,
    // 2 = in-frustum but occluded. A newly entering placement gets one grace
    // draw before Hi-Z can reject it. Once occluded, it is tested against the
    // current hierarchy every frame; disocclusion immediately restores it.
    let history_state = visibility_history[index];
    if history_state != 0u && hiz_occluded(b) {
        atomicStore(&args[index].instance_count, 0u);
        visibility_history[index] = 2u;
        return;
    }
    visibility_history[index] = 1u;

    // Projected-error selection is only needed for a placement that will be
    // drawn. Frustum-rejected and Hi-Z-occluded meshes skip all corner math.
    if p.count.w != 0u {
        let error_lod2 = projected_error_pixels(b.errors.z, b);
        if (b.lod2.x != b.lod0.x || b.lod2.y != b.lod0.y) && error_lod2 <= 1.0 {
            args[index].index_count = b.lod2.y - b.lod2.x;
            args[index].first_index = b.lod2.x;
        } else {
            let error_lod1 = projected_error_pixels(b.errors.y, b);
            if (b.lod1.x != b.lod0.x || b.lod1.y != b.lod0.y) && error_lod1 <= 1.0 {
                args[index].index_count = b.lod1.y - b.lod1.x;
                args[index].first_index = b.lod1.x;
            }
        }
    }
    atomicStore(&args[index].instance_count, 1u);
}
"#;

struct GpuCullSlot {
    capacity: usize,
    generation: u64,
    bounds: wgpu::Buffer,
    args: std::sync::Arc<wgpu::Buffer>,
    params: wgpu::Buffer,
    history: wgpu::Buffer,
    bind: std::sync::Arc<wgpu::BindGroup>,
}

pub struct GpuCullBatch {
    args: std::sync::Arc<wgpu::Buffer>,
    count: u32,
    multi_draw: bool,
}

impl GpuCullBatch {
    pub(crate) fn args_buffer(&self) -> &wgpu::Buffer {
        &self.args
    }

    pub(crate) fn count(&self) -> u32 {
        self.count
    }
}

impl GpuCuller {
    pub fn new(device: &wgpu::Device) -> Result<Self, String> {
        Self::new_with_hiz(device, None)
    }

    pub fn new_with_hiz(
        device: &wgpu::Device,
        hiz_texture: Option<&wgpu::Texture>,
    ) -> Result<Self, String> {
        let hiz_available = hiz_texture.is_some();
        let (dummy_hiz, hiz_view) = if let Some(texture) = hiz_texture {
            let extent = texture.size();
            (
                None,
                texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("world culler Hi-Z array view"),
                    format: Some(wgpu::TextureFormat::R32Float),
                    dimension: Some(wgpu::TextureViewDimension::D2Array),
                    aspect: wgpu::TextureAspect::All,
                    base_mip_level: 0,
                    mip_level_count: Some(1),
                    base_array_layer: 0,
                    array_layer_count: Some(extent.depth_or_array_layers),
                }),
            )
        } else {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("disabled Hi-Z culler fallback"),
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
            let view = texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("disabled Hi-Z D2Array view"),
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                base_array_layer: 0,
                array_layer_count: Some(1),
                ..Default::default()
            });
            (Some(texture), view)
        };
        device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("whole-world GPU culling layout"),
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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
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
            label: Some("whole-world GPU culling pipeline layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("whole-world per-command frustum culling"),
            source: wgpu::ShaderSource::Wgsl(GPU_CULL_SHADER.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("whole-world per-command frustum culling"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: "main",
        });
        device.poll(wgpu::Maintain::Wait);
        let validation_error = pollster::block_on(device.pop_error_scope());
        let memory_error = pollster::block_on(device.pop_error_scope());
        if let Some(error) = validation_error.or(memory_error) {
            return Err(format!(
                "GPU frustum-culling pipeline creation failed: {error}"
            ));
        }
        Ok(Self {
            pipeline,
            layout,
            multi_draw: crate::indirect_args::multi_draw(device),
            hiz_available,
            hiz_view,
            _dummy_hiz: dummy_hiz,
            slots: std::sync::Mutex::new(Vec::new()),
            next_slot: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// Start a new renderer frame. Each view gets a distinct persistent slot,
    /// preventing later queue writes from overwriting arguments recorded for
    /// an earlier reflection/refraction pass in the same submission.
    pub fn begin_frame(&self) {
        self.next_slot
            .store(0, std::sync::atomic::Ordering::Relaxed);
    }

    fn make_slot(
        &self,
        device: &wgpu::Device,
        capacity: usize,
        generation: u64,
    ) -> Result<GpuCullSlot, String> {
        device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let bounds = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("persistent whole-world culling bounds"),
            size: (capacity * std::mem::size_of::<GpuCullBounds>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let args = std::sync::Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("persistent GPU-generated world draw arguments"),
            size: capacity as u64 * crate::indirect_args::DRAW_ARGS,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }));
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("persistent world culling parameters"),
            size: std::mem::size_of::<GpuCullParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let history = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("persistent per-view world visibility history"),
            size: capacity as u64 * std::mem::size_of::<u32>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = std::sync::Arc::new(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("persistent whole-world culling bindings"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bounds.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: args.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.hiz_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: history.as_entire_binding(),
                },
            ],
        }));
        device.poll(wgpu::Maintain::Wait);
        let validation_error = pollster::block_on(device.pop_error_scope());
        let memory_error = pollster::block_on(device.pop_error_scope());
        if let Some(error) = validation_error.or(memory_error) {
            return Err(format!("GPU culling buffer creation failed: {error}"));
        }
        Ok(GpuCullSlot {
            capacity,
            generation,
            bounds,
            args,
            params,
            history,
            bind,
        })
    }

    pub fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        list: &WorldDrawList,
        frustum: &[[f32; 4]; 6],
    ) -> Option<GpuCullBatch> {
        self.prepare_internal(
            device,
            queue,
            encoder,
            list,
            frustum,
            glam::Mat4::IDENTITY,
            None,
            None,
            None,
        )
    }

    pub fn prepare_at_slot(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        list: &WorldDrawList,
        frustum: &[[f32; 4]; 6],
        slot: usize,
    ) -> Option<GpuCullBatch> {
        self.prepare_internal(
            device,
            queue,
            encoder,
            list,
            frustum,
            glam::Mat4::IDENTITY,
            None,
            None,
            Some(slot),
        )
    }

    pub fn prepare_with_hiz(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        list: &WorldDrawList,
        frustum: &[[f32; 4]; 6],
        view_projection: glam::Mat4,
        pyramid: &crate::hiz::Pyramid,
    ) -> Option<GpuCullBatch> {
        let extent = pyramid.source_extent();
        self.prepare_internal(
            device,
            queue,
            encoder,
            list,
            frustum,
            view_projection,
            Some(pyramid),
            Some(extent),
            None,
        )
    }

    pub fn prepare_with_hiz_at_slot(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        list: &WorldDrawList,
        frustum: &[[f32; 4]; 6],
        view_projection: glam::Mat4,
        pyramid: &crate::hiz::Pyramid,
        slot: usize,
    ) -> Option<GpuCullBatch> {
        let extent = pyramid.source_extent();
        self.prepare_internal(
            device,
            queue,
            encoder,
            list,
            frustum,
            view_projection,
            Some(pyramid),
            Some(extent),
            Some(slot),
        )
    }

    pub fn prepare_with_lod(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        list: &WorldDrawList,
        frustum: &[[f32; 4]; 6],
        view_projection: glam::Mat4,
        render_extent: (u32, u32),
    ) -> Option<GpuCullBatch> {
        self.prepare_internal(
            device,
            queue,
            encoder,
            list,
            frustum,
            view_projection,
            None,
            Some(render_extent),
            None,
        )
    }

    pub fn prepare_with_lod_at_slot(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        list: &WorldDrawList,
        frustum: &[[f32; 4]; 6],
        view_projection: glam::Mat4,
        render_extent: (u32, u32),
        slot: usize,
    ) -> Option<GpuCullBatch> {
        self.prepare_internal(
            device,
            queue,
            encoder,
            list,
            frustum,
            view_projection,
            None,
            Some(render_extent),
            Some(slot),
        )
    }

    fn prepare_internal(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        list: &WorldDrawList,
        frustum: &[[f32; 4]; 6],
        view_projection: glam::Mat4,
        pyramid: Option<&crate::hiz::Pyramid>,
        render_extent: Option<(u32, u32)>,
        fixed_slot: Option<usize>,
    ) -> Option<GpuCullBatch> {
        let count = u32::try_from(list.cmds.len()).ok()?;
        if count < GPU_CULL_MIN_COMMANDS as u32 {
            return None;
        }
        let workgroups = count.div_ceil(64);
        let limits = device.limits();
        let bounds_size = list.cmds.len() * std::mem::size_of::<GpuCullBounds>();
        let args_size = list.cmds.len() as u64 * crate::indirect_args::DRAW_ARGS;
        let storage_limit = u64::from(limits.max_storage_buffer_binding_size);
        if workgroups > limits.max_compute_workgroups_per_dimension
            || bounds_size as u64 > storage_limit
            || args_size > storage_limit
            || bounds_size as u64 > limits.max_buffer_size
            || args_size > limits.max_buffer_size
        {
            if !GPU_CULL_LIMIT_FALLBACK_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                crate::diagnostics::session(
                    "[WorldCulling] GPU command buffers exceed adapter storage/workgroup limits; using CPU frustum culling",
                );
            }
            return None;
        }
        if !GPU_CULL_PATH_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            let line = format!(
                "[WorldCulling] GPU indirect path: {count} mesh draw records, {workgroups} workgroups, multi_draw={}, Hi-Z available={}, sampled this dispatch={}",
                self.multi_draw,
                self.hiz_available,
                pyramid.is_some(),
            );
            eprintln!("{line}");
            crate::diagnostics::session(&line);
        }
        let mut mips = [[1, 1, 0, 0]; 16];
        if let Some(pyramid) = pyramid {
            mips = pyramid.shader_mips();
        }
        let viewport = render_extent.unwrap_or((1, 1));
        let base = pyramid.map(crate::hiz::Pyramid::extent).unwrap_or((1, 1));
        let params = GpuCullParams {
            planes: *frustum,
            matrix: view_projection.to_cols_array_2d(),
            viewport: [viewport.0, viewport.1, base.0, base.1],
            count: [
                count,
                if pyramid.is_some() { 1 } else { 0 },
                pyramid.map_or(0, |h| h.levels().len() as u32),
                if render_extent.is_some() { 1 } else { 0 },
            ],
            mips,
        };
        let slot_index = fixed_slot.unwrap_or_else(|| {
            self.next_slot
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        });
        let (args_buffer, bind) = {
            let mut slots = match self.slots.lock() {
                Ok(slots) => slots,
                Err(_) => {
                    if !GPU_CULL_CREATE_FALLBACK_LOGGED
                        .swap(true, std::sync::atomic::Ordering::Relaxed)
                    {
                        crate::diagnostics::session(
                            "[WorldCulling] persistent slot lock poisoned; retaining CPU culling",
                        );
                    }
                    return None;
                }
            };
            let mut upload_static_data = false;
            // Explicit view IDs may be used out of numeric order (for example
            // main + reflection when no refraction pass ran). Fill skipped IDs
            // with inert generations so indexing the stable slot never panics.
            while slot_index >= slots.len() {
                let index = slots.len();
                let capacity = list.cmds.len().max(GPU_CULL_MIN_COMMANDS);
                let generation = if index == slot_index {
                    list.generation
                } else {
                    u64::MAX
                };
                let slot = match self.make_slot(device, capacity, generation) {
                    Ok(slot) => slot,
                    Err(error) => {
                        if !GPU_CULL_CREATE_FALLBACK_LOGGED
                            .swap(true, std::sync::atomic::Ordering::Relaxed)
                        {
                            crate::diagnostics::session(&format!(
                                "[WorldCulling] {error}; retaining CPU culling"
                            ));
                        }
                        return None;
                    }
                };
                slots.push(slot);
                if index == slot_index {
                    upload_static_data = true;
                }
            }
            let slot = &mut slots[slot_index];
            if slot.capacity < list.cmds.len() || slot.generation != list.generation {
                let capacity = list.cmds.len().max(GPU_CULL_MIN_COMMANDS);
                let new_slot = match self.make_slot(device, capacity, list.generation) {
                    Ok(slot) => slot,
                    Err(error) => {
                        if !GPU_CULL_CREATE_FALLBACK_LOGGED
                            .swap(true, std::sync::atomic::Ordering::Relaxed)
                        {
                            crate::diagnostics::session(&format!(
                                "[WorldCulling] {error}; retaining CPU culling"
                            ));
                        }
                        return None;
                    }
                };
                *slot = new_slot;
                upload_static_data = true;
            }
            let slot = &mut slots[slot_index];
            if upload_static_data {
                let bounds: Vec<GpuCullBounds> = list
                    .cmds
                    .iter()
                    .map(|cmd| GpuCullBounds {
                        min: [cmd.min[0], cmd.min[1], cmd.min[2], 0.0],
                        max: [cmd.max[0], cmd.max[1], cmd.max[2], 0.0],
                        lod0: [cmd.start, cmd.end, 0, 0],
                        lod1: [cmd.lod1.start, cmd.lod1.end, 0, 0],
                        lod2: [cmd.lod2.start, cmd.lod2.end, 0, 0],
                        errors: [0.0, cmd.lod1.geometric_error, cmd.lod2.geometric_error, 0.0],
                    })
                    .collect();
                let args: Vec<_> = list
                    .cmds
                    .iter()
                    .map(|cmd| crate::indirect_args::record(cmd.start..cmd.end, 0..1))
                    .collect();
                queue.write_buffer(&slot.bounds, 0, bytemuck::cast_slice(&bounds));
                queue.write_buffer(&slot.args, 0, bytemuck::cast_slice(&args));
                // A new world-list generation has no trustworthy temporal
                // visibility: every new placement enters the newly-visible
                // phase and is submitted once before Hi-Z can reject it.
                let initial_history = vec![0u32; list.cmds.len()];
                queue.write_buffer(&slot.history, 0, bytemuck::cast_slice(&initial_history));
            }
            queue.write_buffer(&slot.params, 0, bytemuck::bytes_of(&params));
            (
                std::sync::Arc::clone(&slot.args),
                std::sync::Arc::clone(&slot.bind),
            )
        };
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(if pyramid.is_some() {
                    "whole-world frustum and Hi-Z visibility"
                } else {
                    "whole-world GPU frustum culling"
                }),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        Some(GpuCullBatch {
            args: args_buffer,
            count,
            multi_draw: self.multi_draw,
        })
    }
}

pub struct GpuPage {
    vertex: wgpu::Buffer,
    index: wgpu::Buffer,
    count: u32,
    normal: Arc<wgpu::BindGroup>,
    reflected: Arc<wgpu::BindGroup>,
    atlas_thumb: AtlasThumb,
    placements: Vec<PlacementRange>,
    bounds: Vec<PlacementBounds>,
    page_min: [f32; 3],
    page_max: [f32; 3],
    page_has_sdr: bool,
    rt_triangles: Arc<[RtMeshTriangle]>,
    rt_diag: RtPageDiag,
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
    fn from_page(page: &Page) -> Self {
        Self {
            count: page.indices.len() as u32,
            placements: page.placements.clone(),
            bounds: page.bounds.clone(),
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

fn log_world_submission_summary(
    source: &str,
    pages: &[WorldPageMeta],
    lists: &[WorldDrawList; WORLD_VIEWS],
) {
    let triangles: u64 = pages.iter().map(|page| u64::from(page.count / 3)).sum();
    let page_runs = |list: &WorldDrawList| {
        if list.cmds.is_empty() {
            0
        } else {
            1 + list
                .cmds
                .windows(2)
                .filter(|pair| pair[0].page != pair[1].page)
                .count()
        }
    };
    let line = format!(
        "[WorldCulling] {source}: {} pages, {:.2}M stored index triangles (all LODs), mesh draw records main={} ({} page runs) reflection={} ({} page runs) refraction={} ({} page runs)",
        pages.len(),
        triangles as f64 / 1_000_000.0,
        lists[0].cmds.len(),
        page_runs(&lists[0]),
        lists[1].cmds.len(),
        page_runs(&lists[1]),
        lists[2].cmds.len(),
        page_runs(&lists[2]),
    );
    eprintln!("{line}");
    crate::diagnostics::session(&line);
}
#[cfg(all(windows, pwe_directstorage))]
fn try_gpu_cached_page_upload(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    page: &Page,
    atlas: Option<&wgpu::Texture>,
) -> Result<(wgpu::Buffer, wgpu::Buffer), String> {
    use sha2::Digest;
    use std::io::{Read, Seek, SeekFrom};

    let upload = page
        .gpu_upload
        .as_ref()
        .ok_or_else(|| "page has no GDeflate GPU upload sidecar".to_string())?;
    if upload.chunks.is_empty() || upload.chunks.len() > 64 {
        return Err("GPU sidecar block count is outside DirectStorage batch limits".into());
    }
    if upload.vertex_bytes as usize != page.vertices.len() * std::mem::size_of::<Vertex>()
        || upload.index_bytes as usize != page.indices.len() * std::mem::size_of::<u32>()
        || upload.raw_size == 0
    {
        return Err("GPU sidecar geometry sizes do not match the CPU page".into());
    }
    if page.shared_atlas.is_none() {
        let texture = atlas.ok_or("GPU atlas target is missing")?;
        if upload.atlas_regions.len() != 8 {
            return Err("GPU sidecar does not contain all eight atlas mip levels".into());
        }
        let extent = texture.size();
        if extent.width != SIDE as u32 || extent.height != page.used_height as u32 {
            return Err("GPU atlas target extent does not match the cached page".into());
        }
    } else if atlas.is_some() || !upload.atlas_regions.is_empty() {
        return Err("shared-atlas GPU page unexpectedly owns atlas mip data".into());
    }

    // Validate the stored compressed bytes before DirectStorage reads the file
    // by path. This keeps a damaged sidecar from becoming a successful but
    // visibly corrupted GPU upload; the checksummed CPU page remains available.
    let mut file = std::fs::File::open(&upload.path)
        .map_err(|e| format!("could not open GPU page sidecar: {e}"))?;
    let mut ranges = Vec::with_capacity(upload.chunks.len());
    let mut expected_raw_offset = 0u64;
    for chunk in &upload.chunks {
        if chunk.codec != 1 || chunk.raw_offset != expected_raw_offset || chunk.raw_size == 0 {
            return Err("GPU page sidecar has a non-GDeflate or non-contiguous block".into());
        }
        file.seek(SeekFrom::Start(chunk.file_offset))
            .map_err(|e| format!("could not seek GPU page sidecar: {e}"))?;
        let mut compressed = vec![0u8; chunk.stored_size as usize];
        file.read_exact(&mut compressed)
            .map_err(|e| format!("could not read GPU page sidecar block: {e}"))?;
        let digest = sha2::Sha256::digest(&compressed);
        if digest.as_slice() != chunk.checksum {
            return Err("GPU page sidecar compressed-block checksum mismatch".into());
        }
        ranges.push((
            chunk.file_offset,
            chunk.stored_size,
            chunk.raw_offset,
            chunk.raw_size,
        ));
        expected_raw_offset = expected_raw_offset
            .checked_add(u64::from(chunk.raw_size))
            .ok_or_else(|| "GPU page sidecar raw offset overflow".to_string())?;
    }
    if expected_raw_offset != u64::from(upload.raw_size) {
        return Err("GPU page sidecar blocks do not cover the output buffer".into());
    }

    device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let destination_result = crate::direct_storage::create_gpu_destination_buffer(
        device,
        "DirectStorage GDeflate page staging buffer",
        u64::from(upload.raw_size),
    );
    // Buffer import/validation is synchronous with resource creation. Poll the
    // device to collect scope errors, but do not idle prior frame rendering for
    // every cached page in the whole-world stream.
    device.poll(wgpu::Maintain::Poll);
    let validation_error = pollster::block_on(device.pop_error_scope());
    let memory_error = pollster::block_on(device.pop_error_scope());
    let destination = destination_result?;
    if let Some(error) = validation_error.or(memory_error) {
        return Err(format!(
            "wgpu could not import the DirectStorage buffer: {error}"
        ));
    }

    // The DirectStorage queue uses the D3D12 device recovered from this same
    // wgpu device. Its status fence/event is complete before wgpu records copies.
    let support = crate::direct_storage::gpu_decompress_file_chunks(&file, &destination, &ranges)?;
    crate::diagnostics::session(&format!(
        "[WorldPageCache] DirectStorage GPU GDeflate completed {} page blocks (support=0x{support:08x})",
        ranges.len()
    ));

    device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    device.push_error_scope(wgpu::ErrorFilter::Validation);
    let vertex = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("whole-world object vertices (GPU cache copy)"),
        size: u64::from(upload.vertex_bytes).max(4),
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let index = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("whole-world object indices (GPU cache copy)"),
        size: u64::from(upload.index_bytes).max(4),
        usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("copy DirectStorage page buffer into wgpu resources"),
    });
    if upload.vertex_bytes > 0 {
        encoder.copy_buffer_to_buffer(
            destination.buffer(),
            0,
            &vertex,
            0,
            u64::from(upload.vertex_bytes),
        );
    }
    if upload.index_bytes > 0 {
        encoder.copy_buffer_to_buffer(
            destination.buffer(),
            u64::from(upload.vertex_bytes),
            &index,
            0,
            u64::from(upload.index_bytes),
        );
    }
    if let Some(texture) = atlas {
        for region in &upload.atlas_regions {
            encoder.copy_buffer_to_texture(
                wgpu::ImageCopyBuffer {
                    buffer: destination.buffer(),
                    layout: wgpu::ImageDataLayout {
                        offset: region.offset,
                        bytes_per_row: Some(region.row_pitch),
                        rows_per_image: Some(region.height),
                    },
                },
                wgpu::ImageCopyTexture {
                    texture,
                    mip_level: region.mip_level,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: region.width,
                    height: region.height,
                    depth_or_array_layers: 1,
                },
            );
        }
    }
    // Later page draws are submitted to this same queue, so their resource
    // reads are already ordered after these copies. Waiting for the copy to
    // finish on the CPU here serialized every page upload and stalled rendering.
    queue.submit(Some(encoder.finish()));
    device.poll(wgpu::Maintain::Poll);
    let validation_error = pollster::block_on(device.pop_error_scope());
    let memory_error = pollster::block_on(device.pop_error_scope());
    if let Some(error) = validation_error.or(memory_error) {
        return Err(format!("wgpu page buffer/atlas copy failed: {error}"));
    }
    Ok((vertex, index))
}

#[cfg(not(all(windows, pwe_directstorage)))]
fn try_gpu_cached_page_upload(
    _device: &wgpu::Device,
    _queue: &wgpu::Queue,
    _page: &Page,
    _atlas: Option<&wgpu::Texture>,
) -> Result<(wgpu::Buffer, wgpu::Buffer), String> {
    Err("DirectStorage GPU page upload is unavailable in this build".into())
}

impl GpuPage {
    pub fn release_cpu_ranges(&mut self) {
        self.placements.clear();
        self.placements.shrink_to_fit();
        self.bounds.clear();
        self.bounds.shrink_to_fit();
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
        assert!(
            page.shared_atlas.is_none(),
            "shared atlas requires upload_world"
        );
        let image = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("whole-world object atlas"),
            size: wgpu::Extent3d {
                width: SIDE as u32,
                height: page.used_height as u32,
                depth_or_array_layers: 1,
            },
            // Tiles start on 128-pixel boundaries; seven reductions preserve
            // those boundaries and avoid cross-material mip contamination.
            mip_level_count: 8,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            // Match the D3D8 encoded-color sampling used by the local atlas.
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let gpu_buffers = if page.gpu_upload.is_some() {
            match try_gpu_cached_page_upload(device, queue, &page, Some(&image)) {
                Ok(buffers) => Some(buffers),
                Err(error) => {
                    crate::diagnostics::session(&format!(
                        "[WorldPageCache] GPU atlas/geometry upload fell back to CPU: {error}"
                    ));
                    None
                }
            }
        } else {
            None
        };
        if gpu_buffers.is_none() {
            let mut width = SIDE;
            let mut height = page.used_height;
            for mip in 0..8u32 {
                let level = if mip == 0 {
                    &page.atlas
                } else {
                    &page.mips[(mip - 1) as usize]
                };
                queue.write_texture(
                    wgpu::ImageCopyTexture {
                        texture: &image,
                        mip_level: mip,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    level,
                    wgpu::ImageDataLayout {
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
        let view = image.create_view(&Default::default());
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
                ],
            })
        };
        let normal = Arc::new(make(normal));
        let reflected = Arc::new(make(reflected));
        // Retain mip 2 (1024 x used_height/4, 32x32 px per 128px leaf tile) for
        // shared-atlas RT texture & 7x7 alpha cutout extraction. Only ~22 base atlases
        // exist across the whole world, so mip 2 keeps foliage cutouts razor-sharp
        // instead of smearing transparent leaf margins into solid quads at mip 4.
        let atlas_thumb: AtlasThumb = if let Some(mip2) = page.mips.get(1) {
            Arc::new((
                (SIDE / 4).max(1),
                (page.used_height / 4).max(1),
                mip2.clone(),
            ))
        } else {
            Arc::new((SIDE, page.used_height, page.atlas.clone()))
        };
        if let Some((vertex, index)) = gpu_buffers {
            Self::geometry_with_buffers(device, page, normal, reflected, atlas_thumb, vertex, index)
        } else {
            Self::geometry(device, page, normal, reflected, atlas_thumb)
        }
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
            let atlas_thumb = Arc::clone(&source.atlas_thumb);
            if page.gpu_upload.is_some() {
                match try_gpu_cached_page_upload(device, queue, &page, None) {
                    Ok((vertex, index)) => {
                        return Self::geometry_with_buffers(
                            device,
                            page,
                            Arc::clone(&source.normal),
                            Arc::clone(&source.reflected),
                            atlas_thumb,
                            vertex,
                            index,
                        );
                    }
                    Err(error) => crate::diagnostics::session(&format!(
                        "[WorldPageCache] GPU shared-atlas geometry upload fell back to CPU: {error}"
                    )),
                }
            }
            Self::geometry(
                device,
                page,
                Arc::clone(&source.normal),
                Arc::clone(&source.reflected),
                atlas_thumb,
            )
        } else {
            Self::upload(device, queue, layout, sampler, normal, reflected, page)
        }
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
        page: Page,
        normal: Arc<wgpu::BindGroup>,
        reflected: Arc<wgpu::BindGroup>,
        atlas_thumb: AtlasThumb,
    ) -> Self {
        use wgpu::util::DeviceExt;
        let vertex = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("whole-world object vertices"),
            contents: bytemuck::cast_slice(&page.vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("whole-world object indices"),
            contents: bytemuck::cast_slice(&page.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        Self::geometry_with_buffers(device, page, normal, reflected, atlas_thumb, vertex, index)
    }

    fn geometry_with_buffers(
        _device: &wgpu::Device,
        page: Page,
        normal: Arc<wgpu::BindGroup>,
        reflected: Arc<wgpu::BindGroup>,
        atlas_thumb: AtlasThumb,
        vertex: wgpu::Buffer,
        index: wgpu::Buffer,
    ) -> Self {
        let (rt_vec, rt_diag) = if !page.atlas.is_empty() {
            let atlas_h = page.atlas.len() / (SIDE * 4);
            extract_rt_triangles(
                &page.vertices,
                &page.indices,
                &page.rt_ranges,
                &page.atlas,
                SIDE,
                atlas_h,
                false,
            )
        } else {
            extract_rt_triangles(
                &page.vertices,
                &page.indices,
                &page.rt_ranges,
                &atlas_thumb.2,
                atlas_thumb.0,
                atlas_thumb.1,
                true,
            )
        };
        let rt_triangles: Arc<[RtMeshTriangle]> = rt_vec.into();
        Self {
            vertex,
            index,
            count: page.indices.len() as u32,
            normal,
            reflected,
            atlas_thumb,
            placements: page.placements,
            bounds: page.bounds,
            page_min: page.page_min,
            page_max: page.page_max,
            page_has_sdr: page.page_has_sdr,
            rt_triangles,
            rt_diag,
        }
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
                &self.reflected
            } else {
                &self.normal
            },
            &[],
        );
        pass.set_vertex_buffer(0, self.vertex.slice(..));
        pass.set_index_buffer(self.index.slice(..), wgpu::IndexFormat::Uint32);
        if self.placements.is_empty() {
            eprintln!("scenery page has no placement visibility ranges; drawing all indices");
            pass.draw_indexed(0..self.count, 0, 0..1);
            return;
        }
        for (start, end) in fold_page_spans(&self.placements, view) {
            pass.draw_indexed(start..end, 0, 0..1);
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
                pass.set_bind_group(0, if reflected { &p.reflected } else { &p.normal }, &[]);
                pass.set_vertex_buffer(0, p.vertex.slice(..));
                pass.set_index_buffer(p.index.slice(..), wgpu::IndexFormat::Uint32);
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

    /// Draw the frozen whole-world command list using GPU-generated indirect
    /// counts. Page and command order are preserved exactly; multi-draw is used
    /// only when the adapter advertises that feature, otherwise each record is
    /// submitted with draw_indexed_indirect.
    pub fn draw_world_gpu_culled<'a>(
        pages: &'a [Self],
        list: &WorldDrawList,
        prepared: &'a GpuCullBatch,
        pass: &mut wgpu::RenderPass<'a>,
        reflected: bool,
        sdr_only: bool,
    ) {
        debug_assert_eq!(prepared.count as usize, list.cmds.len());
        let mut bound = None;
        let mut index = 0usize;
        while index < list.cmds.len() {
            if sdr_only && !list.cmds[index].has_sdr {
                index += 1;
                continue;
            }
            let page_index = list.cmds[index].page;
            let first = index;
            index += 1;
            while index < list.cmds.len()
                && list.cmds[index].page == page_index
                && (!sdr_only || list.cmds[index].has_sdr)
            {
                index += 1;
            }
            let page = &pages[page_index];
            if bound != Some(page_index) {
                pass.set_bind_group(
                    0,
                    if reflected {
                        &page.reflected
                    } else {
                        &page.normal
                    },
                    &[],
                );
                pass.set_vertex_buffer(0, page.vertex.slice(..));
                pass.set_index_buffer(page.index.slice(..), wgpu::IndexFormat::Uint32);
                bound = Some(page_index);
            }
            let record_count = (index - first) as u32;
            let offset = first as u64 * crate::indirect_args::DRAW_ARGS;
            if prepared.multi_draw && record_count > 1 {
                pass.multi_draw_indexed_indirect(&prepared.args, offset, record_count);
            } else {
                for record in first..index {
                    pass.draw_indexed_indirect(
                        &prepared.args,
                        record as u64 * crate::indirect_args::DRAW_ARGS,
                    );
                }
            }
        }
    }

    pub fn draw_world_culled<'a>(
        pages: &'a [Self],
        list: &WorldDrawList,
        pass: &mut wgpu::RenderPass<'a>,
        reflected: bool,
        frustum: &[[f32; 4]; 6],
        sdr_only: bool,
    ) {
        Self::draw_world_culled_with_lod(
            pages,
            list,
            pass,
            reflected,
            frustum,
            sdr_only,
            glam::Mat4::IDENTITY,
            (0, 0),
        );
    }

    pub fn draw_world_culled_with_lod<'a>(
        pages: &'a [Self],
        list: &WorldDrawList,
        pass: &mut wgpu::RenderPass<'a>,
        reflected: bool,
        frustum: &[[f32; 4]; 6],
        sdr_only: bool,
        view_projection: glam::Mat4,
        render_extent: (u32, u32),
    ) {
        let mut bound = None;
        let mut pending: Option<(usize, u32, u32)> = None;
        let mut counters = PlacementCounters::default();
        for chunk in &list.chunks {
            if (sdr_only && !chunk.has_sdr) || !aabb_in_frustum(frustum, chunk.min, chunk.max) {
                counters.culled_by_frustum += 1;
                continue;
            }
            for cmd in &list.cmds[chunk.start..chunk.end] {
                if sdr_only && !cmd.has_sdr {
                    counters.culled_by_sdr += 1;
                    continue;
                }
                if !aabb_in_frustum(frustum, cmd.min, cmd.max) {
                    counters.culled_by_frustum += 1;
                    continue;
                }
                counters.drawn += 1;
                let (selected_start, selected_end) =
                    selected_lod_range(cmd, view_projection, render_extent);
                if let Some((cur_page, cur_start, cur_end)) = pending {
                    if cur_page == cmd.page && cur_end == selected_start {
                        pending = Some((cur_page, cur_start, selected_end));
                        counters.merged_contiguous += 1;
                        continue;
                    }
                    if bound != Some(cur_page) {
                        let p = &pages[cur_page];
                        pass.set_bind_group(
                            0,
                            if reflected { &p.reflected } else { &p.normal },
                            &[],
                        );
                        pass.set_vertex_buffer(0, p.vertex.slice(..));
                        pass.set_index_buffer(p.index.slice(..), wgpu::IndexFormat::Uint32);
                        bound = Some(cur_page);
                    }
                    pass.draw_indexed(cur_start..cur_end, 0, 0..1);
                }
                pending = Some((cmd.page, selected_start, selected_end));
            }
        }
        if let Some((cur_page, cur_start, cur_end)) = pending {
            if bound != Some(cur_page) {
                let p = &pages[cur_page];
                pass.set_bind_group(0, if reflected { &p.reflected } else { &p.normal }, &[]);
                pass.set_vertex_buffer(0, p.vertex.slice(..));
                pass.set_index_buffer(p.index.slice(..), wgpu::IndexFormat::Uint32);
            }
            pass.draw_indexed(cur_start..cur_end, 0, 0..1);
        }
    }

    pub fn draw_selected_culled<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        reflected: bool,
        view: Pass,
        frustum: &[[f32; 4]; 6],
        sdr_only: bool,
    ) {
        if self.count == 0 {
            return;
        }
        if sdr_only && !self.page_has_sdr {
            return;
        }
        if !aabb_in_frustum(frustum, self.page_min, self.page_max) {
            return;
        }
        pass.set_bind_group(
            0,
            if reflected {
                &self.reflected
            } else {
                &self.normal
            },
            &[],
        );
        pass.set_vertex_buffer(0, self.vertex.slice(..));
        pass.set_index_buffer(self.index.slice(..), wgpu::IndexFormat::Uint32);
        if self.placements.is_empty() {
            pass.draw_indexed(0..self.count, 0, 0..1);
            return;
        }
        let mut cursor = None::<(u32, u32)>;
        let mut counters = PlacementCounters::default();
        for (r, b) in self.placements.iter().zip(&self.bounds) {
            if sdr_only && !b.has_sdr {
                counters.culled_by_sdr += 1;
                continue;
            }
            if !allows_with_context(view, r.visibility, RenderContext::default()) {
                counters.hidden_by_view += 1;
                continue;
            }
            if !aabb_in_frustum(frustum, b.min, b.max) {
                counters.culled_by_frustum += 1;
                continue;
            }
            let start = r.start.min(self.count);
            let end = r.end.min(self.count);
            if start >= end {
                counters.empty_span += 1;
                continue;
            }
            counters.drawn += 1;
            match &mut cursor {
                Some((_, prev_end)) if *prev_end == start => *prev_end = end,
                Some((prev_start, prev_end)) => {
                    pass.draw_indexed(*prev_start..*prev_end, 0, 0..1);
                    cursor = Some((start, end));
                }
                None => cursor = Some((start, end)),
            }
        }
        if let Some((start, end)) = cursor {
            pass.draw_indexed(start..end, 0, 0..1);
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
            order.push((u64::MAX, page_idx, usize::MAX));
        } else {
            for (range_idx, range) in page.placements.iter().enumerate() {
                order.push((range.order, page_idx, range_idx));
            }
        }
    }
    order.sort_unstable();
    let build = |view: Pass| -> WorldDrawList {
        let mut out: Vec<WorldDrawCmd> = Vec::new();
        let mut counters = PlacementCounters::default();
        for &(_, page_idx, range_idx) in &order {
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
                    lod1: LodRange {
                        start: 0,
                        end: page.count,
                        geometric_error: 0.0,
                    },
                    lod2: LodRange {
                        start: 0,
                        end: page.count,
                        geometric_error: 0.0,
                    },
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
            // Keep one indirect command per placement mesh. Merging adjacent
            // ranges here collapses independent object bounds into a single AABB,
            // preventing the GPU culler from rejecting individual instances.
            out.push(WorldDrawCmd {
                page: page_idx,
                start,
                end,
                lod1: range.lod1,
                lod2: range.lod2,
                min: bound.min,
                max: bound.max,
                has_sdr: bound.has_sdr,
            });
        }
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
        let mut list = WorldDrawList::default();
        list.cmds = out;
        list.chunks = chunks;
        list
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
            gpu_upload: None,
            shared_atlas: None,
            vertices: vec![vertex],
            indices: vec![0],
            atlas: vec![255; SIDE * 256 * 4],
            processed: 0,
            used_height: 256,
            mips: Vec::new(),
            placements: Vec::new(),
            rt_ranges: Vec::new(),
            bounds: Vec::new(),
            page_min: [f32::INFINITY; 3],
            page_max: [f32::NEG_INFINITY; 3],
            page_has_sdr: false,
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
            gpu_upload: None,
            shared_atlas: None,
            vertices: Vec::new(),
            indices: Vec::new(),
            atlas: vec![17; SIDE * rows * 4],
            processed: 0,
            used_height: rows,
            mips: Vec::new(),
            placements: Vec::new(),
            rt_ranges: Vec::new(),
            bounds: Vec::new(),
            page_min: [f32::INFINITY; 3],
            page_max: [f32::NEG_INFINITY; 3],
            page_has_sdr: false,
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
            gpu_upload: None,
            shared_atlas: None,
            vertices: Vec::new(),
            indices: Vec::new(),
            atlas: vec![3; SIDE * 128 * 4],
            processed: 0,
            used_height: rows,
            mips: Vec::new(),
            placements: Vec::new(),
            rt_ranges: Vec::new(),
            bounds: Vec::new(),
            page_min: [f32::INFINITY; 3],
            page_max: [f32::NEG_INFINITY; 3],
            page_has_sdr: false,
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
            lod1: LodRange {
                start,
                end,
                geometric_error: 0.0,
            },
            lod2: LodRange {
                start,
                end,
                geometric_error: 0.0,
            },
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
    fn rt_extraction_uses_only_lod0_ranges_when_lods_share_the_index_buffer() {
        let v = |pos: [f32; 3]| Vertex {
            pos,
            normal: [0.0, 1.0, 0.0],
            uv: [0.0, 0.0],
            color: [1.0, 1.0, 1.0, 1.0],
            kind: 2.0,
            diffuse: 0xffff_ffff,
            night_diffuse: 0xffff_ffff,
        };
        let verts = vec![
            v([0.0, 0.0, 0.0]), v([1.0, 0.0, 0.0]), v([0.0, 1.0, 0.0]),
            v([2.0, 0.0, 0.0]), v([3.0, 0.0, 0.0]), v([2.0, 1.0, 0.0]),
            v([4.0, 0.0, 0.0]), v([5.0, 0.0, 0.0]), v([4.0, 1.0, 0.0]),
        ];
        // Three appended ranges stand for LOD0, LOD1 and LOD2.
        let indices = [0, 1, 2, 3, 4, 5, 6, 7, 8];
        let (tris, _) = extract_rt_triangles(&verts, &indices, &[(0, 3)], &[], 0, 0, false);
        assert_eq!(tris.len(), 1, "alternate LOD triangles must not be duplicated into RT");
    }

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
        let (tris, _diag) = extract_rt_triangles(&verts, &[0, 1, 2, 3, 4, 5], &[], &[], 0, 0, false);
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
}
#[cfg(test)]
mod gpu_culler_tests {
    use super::*;

    #[test]
    fn visibility_history_graces_new_placements_and_stays_stable_when_occluded() {
        // 0 = outside/not yet seen, 1 = visible, 2 = occluded but in-frustum.
        fn transition(previous: u32, in_frustum: bool, occluded: bool) -> (bool, u32) {
            if !in_frustum {
                return (false, 0);
            }
            if previous == 0 {
                return (true, 1);
            }
            if occluded {
                (false, 2)
            } else {
                (true, 1)
            }
        }
        // First arrival gets a single grace draw, then repeated occlusion stays
        // hidden without the every-other-frame popping caused by a boolean bit.
        assert_eq!(transition(0, true, true), (true, 1));
        assert_eq!(transition(1, true, true), (false, 2));
        assert_eq!(transition(2, true, true), (false, 2));
        assert_eq!(transition(2, true, true), (false, 2));
        // The current hierarchy reveals disocclusion immediately.
        assert_eq!(transition(2, true, false), (true, 1));
        assert_eq!(transition(1, false, false), (false, 0));
        // Re-entry after leaving the frustum gets a new grace draw.
        assert_eq!(transition(0, true, true), (true, 1));
    }

    #[test]
    fn meshlet_lods_are_coalesced_into_one_mesh_draw_record() {
        let clusters = vec![
            MeshletLodData {
                lod0: vec![0, 1, 2, 0, 2, 3],
                lod1: Some((vec![0, 1, 2], 0.1)),
                lod2: Some((vec![0, 1, 2], 0.2)),
            },
            MeshletLodData {
                lod0: vec![4, 5, 6, 4, 6, 7],
                lod1: None,
                lod2: None,
            },
        ];
        let mut indices = Vec::new();
        let (lod0, lod1, lod2) = append_meshlet_lods(&mut indices, 10, &clusters, 2.0);
        assert_eq!((lod0.start, lod0.end), (0, 12));
        assert_eq!((lod1.start, lod1.end), (12, 21));
        assert_eq!((lod2.start, lod2.end), (21, 30));
        assert_eq!(lod1.geometric_error, 0.2);
        assert_eq!(lod2.geometric_error, 0.4);
        assert_eq!(
            &indices[0..12],
            &[10, 11, 12, 10, 12, 13, 14, 15, 16, 14, 16, 17]
        );
        assert_eq!(&indices[12..21], &[10, 11, 12, 14, 15, 16, 14, 16, 17]);
        assert_eq!(&indices[21..30], &[10, 11, 12, 14, 15, 16, 14, 16, 17]);
    }

    #[test]
    fn placement_transform_scale_bound_is_exact_for_diagonal_scale_and_conservative_for_shear() {
        assert!(
            (conservative_transform_scale(Vec3::X, Vec3::Y, Vec3::Z, [1.0; 3]) - 1.0).abs() < 1e-6
        );
        assert!(
            (conservative_transform_scale(Vec3::X, Vec3::Y, Vec3::Z, [2.0, 0.5, 3.0]) - 3.0).abs()
                < 1e-6
        );
        let bound = conservative_transform_scale(
            Vec3::X,
            Vec3::new(0.5, 0.8660254, 0.0),
            Vec3::Z,
            [1.0; 3],
        );
        assert!(bound >= 1.0 && bound.is_finite());
    }

    #[test]
    fn very_small_opaque_mesh_skips_meshlet_construction_entirely() {
        let positions = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.5, 0.0],
        ];
        let indices = vec![0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4];
        assert!(
            build_bmd_meshlet_lods(
                &positions,
                &[],
                &indices,
                MeshOptimizationMode::OpaqueStatic,
            )
            .is_none(),
            "a sub-32-triangle prop cannot produce a simplified LOD"
        );
    }

    #[test]
    fn bmd_mesh_optimization_policy_separates_opaque_cutout_blended_and_animated() {
        assert_eq!(
            MeshOptimizationMode::from_baked_kind(1.1),
            MeshOptimizationMode::OpaqueStatic
        );
        assert_eq!(
            MeshOptimizationMode::from_baked_kind(2.0),
            MeshOptimizationMode::AlphaCutoutStatic
        );
        assert_eq!(
            MeshOptimizationMode::from_baked_kind(2.02),
            MeshOptimizationMode::BlendedStatic
        );
        assert!(!MeshOptimizationMode::AlphaCutoutStatic.supports_meshlets());
        assert!(!MeshOptimizationMode::AlphaCutoutStatic.supports_simplification());
        assert!(!MeshOptimizationMode::BlendedStatic.supports_meshlets());
        assert!(!MeshOptimizationMode::Animated.supports_meshlets());
        assert!(!MeshOptimizationMode::Animated.supports_simplification());
    }

    #[test]
    fn only_opaque_meshes_use_meshlets_and_receive_lods() {
        let width = 20u32;
        let mut positions = Vec::new();
        let mut attributes: Vec<[f32; 13]> = Vec::new();
        for y in 0..width {
            for x in 0..width {
                positions.push([x as f32, y as f32, 0.0]);
                attributes.push([
                    0.0,
                    0.0,
                    1.0,
                    x as f32 / width as f32,
                    y as f32 / width as f32,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    0.5,
                    0.5,
                    0.5,
                    1.0,
                ]);
            }
        }
        let mut indices = Vec::new();
        for y in 0..width - 1 {
            for x in 0..width - 1 {
                let a = y * width + x;
                let b = a + 1;
                let c = a + width;
                let d = c + 1;
                indices.extend_from_slice(&[a, b, d, a, d, c]);
            }
        }

        fn canonical_triangles(indices: &[u32]) -> Vec<[u32; 3]> {
            let mut triangles: Vec<[u32; 3]> = indices
                .chunks_exact(3)
                .map(|triangle| {
                    let mut result = [triangle[0], triangle[1], triangle[2]];
                    result.sort_unstable();
                    result
                })
                .collect();
            triangles.sort_unstable();
            triangles
        }

        // Alpha-cutout geometry is never simplified, and this renderer does
        // not issue meshlet-level draws/culling. The original mesh index stream
        // is therefore the exact and cheaper representation.
        assert!(
            build_bmd_meshlet_lods(
                &positions,
                &[],
                &indices,
                MeshOptimizationMode::AlphaCutoutStatic,
            )
            .is_none()
        );

        let opaque = build_bmd_meshlet_lods(
            &positions,
            &attributes,
            &indices,
            MeshOptimizationMode::OpaqueStatic,
        )
        .expect("opaque meshlets");
        let opaque_indices: Vec<u32> = opaque
            .iter()
            .flat_map(|meshlet| meshlet.lod0.iter().copied())
            .collect();
        assert_eq!(
            canonical_triangles(&opaque_indices),
            canonical_triangles(&indices)
        );
        assert!(opaque.iter().all(|meshlet| {
            meshlet.lod0.len() % 3 == 0
                && meshlet
                    .lod0
                    .iter()
                    .all(|&index| index < positions.len() as u32)
                && meshlet.lod1.as_ref().map_or(true, |(lod, error)| {
                    lod.len() >= 3
                        && lod.len() < meshlet.lod0.len()
                        && lod.len() % 3 == 0
                        && error.is_finite()
                        && *error >= 0.0
                })
                && meshlet.lod2.as_ref().map_or(true, |(lod, error)| {
                    lod.len() >= 3
                        && lod.len() < meshlet.lod0.len()
                        && lod.len() % 3 == 0
                        && error.is_finite()
                        && *error >= 0.0
                })
        }));
        assert!(
            opaque
                .iter()
                .any(|meshlet| meshlet.lod1.is_some() || meshlet.lod2.is_some()),
            "opaque BMD meshlets should produce at least one simplified LOD"
        );
    }

    #[test]
    fn projected_lod_selection_enforces_one_pixel_at_actual_render_height() {
        let cmd = WorldDrawCmd {
            page: 0,
            start: 0,
            end: 3,
            lod1: LodRange {
                start: 3,
                end: 6,
                geometric_error: 0.004,
            },
            lod2: LodRange {
                start: 6,
                end: 9,
                geometric_error: 1.0 / (500.0f32 * 500.0 + 500.0 * 500.0).sqrt(),
            },
            min: [-0.5, -0.5, -0.5],
            max: [0.5, 0.5, 0.5],
            has_sdr: false,
        };
        assert_eq!(
            selected_lod_range(&cmd, glam::Mat4::IDENTITY, (1000, 1000)),
            (6, 9),
            "the exact projected-error boundary selects LOD2 at 1000x1000"
        );
        assert_eq!(
            selected_lod_range(&cmd, glam::Mat4::IDENTITY, (2000, 2000)),
            (0, 3),
            "the same LOD exceeds one pixel at twice the render height"
        );
    }

    #[test]
    fn gpu_world_draw_list_keeps_one_command_per_placement_mesh() {
        let page = WorldPageMeta {
            count: 6,
            placements: vec![
                PlacementRange {
                    start: 0,
                    end: 3,
                    lod1: LodRange {
                        start: 0,
                        end: 3,
                        geometric_error: 0.0,
                    },
                    lod2: LodRange {
                        start: 0,
                        end: 3,
                        geometric_error: 0.0,
                    },
                    export_id: 10,
                    order: 0,
                    visibility: Visibility {
                        reflect: true,
                        refract: true,
                    },
                },
                PlacementRange {
                    start: 3,
                    end: 6,
                    lod1: LodRange {
                        start: 3,
                        end: 6,
                        geometric_error: 0.0,
                    },
                    lod2: LodRange {
                        start: 3,
                        end: 6,
                        geometric_error: 0.0,
                    },
                    export_id: 11,
                    order: 1,
                    visibility: Visibility {
                        reflect: true,
                        refract: true,
                    },
                },
            ],
            bounds: vec![
                PlacementBounds {
                    min: [0.0, 0.0, 0.0],
                    max: [1.0, 1.0, 1.0],
                    has_sdr: false,
                },
                PlacementBounds {
                    min: [100.0, 0.0, 0.0],
                    max: [101.0, 1.0, 1.0],
                    has_sdr: false,
                },
            ],
            page_min: [0.0, 0.0, 0.0],
            page_max: [101.0, 1.0, 1.0],
            page_has_sdr: false,
        };
        let lists = world_culled_commands_from_meta(&[page]);
        assert_eq!(
            lists[0].cmds.len(),
            2,
            "each placement must remain independently cullable"
        );
        assert_eq!((lists[0].cmds[0].start, lists[0].cmds[0].end), (0, 3));
        assert_eq!((lists[0].cmds[1].start, lists[0].cmds[1].end), (3, 6));
        assert_eq!(lists[0].cmds[0].min, [0.0, 0.0, 0.0]);
        assert_eq!(lists[0].cmds[1].min, [100.0, 0.0, 0.0]);
    }

    #[test]
    #[ignore = "requires a software Vulkan adapter; run in the dedicated CI regression step"]
    fn gpu_world_culler_executes_and_updates_indirect_visibility() {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
        }))
        .expect("software Vulkan adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("world culler regression device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
            },
            None,
        ))
        .expect("world culler regression device");

        let culler = GpuCuller::new(&device).expect("world culler compute pipeline");
        let mut list = WorldDrawList::default();
        for index in 0..64u32 {
            let (min, max) = if index < 32 {
                ([-1.0; 3], [1.0; 3])
            } else {
                ([20.0, -1.0, -1.0], [21.0, 1.0, 1.0])
            };
            list.cmds.push(WorldDrawCmd {
                page: 0,
                start: index * 3,
                end: index * 3 + 3,
                lod1: LodRange {
                    start: index * 3,
                    end: index * 3 + 3,
                    geometric_error: 0.0,
                },
                lod2: LodRange {
                    start: index * 3,
                    end: index * 3 + 3,
                    geometric_error: 0.0,
                },
                min,
                max,
                has_sdr: false,
            });
        }
        let frustum = [
            [1.0, 0.0, 0.0, 10.0],
            [-1.0, 0.0, 0.0, 10.0],
            [0.0, 1.0, 0.0, 10.0],
            [0.0, -1.0, 0.0, 10.0],
            [0.0, 0.0, 1.0, 10.0],
            [0.0, 0.0, -1.0, 10.0],
        ];
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("world culler regression encoder"),
        });
        let batch = culler
            .prepare(&device, &queue, &mut encoder, &list, &frustum)
            .expect("GPU culling batch");
        assert_eq!(batch.count(), 64);

        let byte_len = u64::from(batch.count()) * crate::indirect_args::DRAW_ARGS;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("world culler indirect visibility readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(batch.args_buffer(), 0, &readback, 0, byte_len);
        queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .expect("map callback")
            .expect("map indirect visibility");
        let mapped = slice.get_mapped_range();
        for index in 0..64usize {
            let offset = index * crate::indirect_args::DRAW_ARGS as usize + 4;
            let instances = u32::from_le_bytes(
                mapped[offset..offset + 4]
                    .try_into()
                    .expect("instance count bytes"),
            );
            assert_eq!(instances, if index < 32 { 1 } else { 0 }, "command {index}");
        }
        drop(mapped);
        readback.unmap();

        // Exercise the production Hi-Z path and its persistent per-view history.
        // The reversed-Z depth plane is nearer (0.8) than the test placements
        // (0.4), so a stable placement is occluded after its newly-visible grace
        // frame. Clearing the depth to zero then proves disocclusion is restored.
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("world culler synthetic reversed-Z depth"),
            size: wgpu::Extent3d {
                width: 16,
                height: 16,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth_view = depth.create_view(&Default::default());
        let pyramid = crate::hiz::Pyramid::new_half_resolution(&device, 16, 16)
            .expect("world culler Hi-Z pyramid");
        let hiz_culler = GpuCuller::new_with_hiz(&device, Some(pyramid.texture()))
            .expect("world culler Hi-Z compute pipeline");
        let mut occlusion_list = WorldDrawList::default();
        for index in 0..64u32 {
            occlusion_list.cmds.push(WorldDrawCmd {
                page: 0,
                start: index * 3,
                end: index * 3 + 3,
                lod1: LodRange {
                    start: index * 3,
                    end: index * 3 + 3,
                    geometric_error: 0.0,
                },
                lod2: LodRange {
                    start: index * 3,
                    end: index * 3 + 3,
                    geometric_error: 0.0,
                },
                min: [-0.25, -0.25, 0.4],
                max: [0.25, 0.25, 0.4],
                has_sdr: false,
            });
        }
        let identity_frustum = [
            [1.0, 0.0, 0.0, 10.0],
            [-1.0, 0.0, 0.0, 10.0],
            [0.0, 1.0, 0.0, 10.0],
            [0.0, -1.0, 0.0, 10.0],
            [0.0, 0.0, 1.0, 10.0],
            [0.0, 0.0, -1.0, 10.0],
        ];
        let read_first_visibility = |encoder: wgpu::CommandEncoder, batch: GpuCullBatch| {
            let byte_len = u64::from(batch.count()) * crate::indirect_args::DRAW_ARGS;
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("world culler Hi-Z visibility readback"),
                size: byte_len,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = encoder;
            encoder.copy_buffer_to_buffer(batch.args_buffer(), 0, &buffer, 0, byte_len);
            queue.submit(Some(encoder.finish()));
            let slice = buffer.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
            device.poll(wgpu::Maintain::Wait);
            rx.recv()
                .expect("Hi-Z readback callback")
                .expect("Hi-Z visibility map");
            let bytes = slice.get_mapped_range();
            let value = u32::from_le_bytes(bytes[4..8].try_into().expect("instance count"));
            drop(bytes);
            buffer.unmap();
            value
        };
        let encode_depth = |clear: f32, encoder: &mut wgpu::CommandEncoder| {
            {
                let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("world culler synthetic depth clear"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(clear),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
            }
            pyramid.encode(&device, encoder, &depth_view);
        };

        // A placement never seen in this view is submitted once even though
        // the current hierarchy would otherwise reject it.
        let mut first = device.create_command_encoder(&Default::default());
        encode_depth(0.8, &mut first);
        let first_batch = hiz_culler
            .prepare_with_hiz_at_slot(
                &device,
                &queue,
                &mut first,
                &occlusion_list,
                &identity_frustum,
                glam::Mat4::IDENTITY,
                &pyramid,
                0,
            )
            .expect("first Hi-Z cull batch");
        assert_eq!(
            read_first_visibility(first, first_batch),
            1,
            "newly visible placement must receive a grace draw"
        );

        // The same view now has trustworthy history, so the nearer depth
        // occludes the placement on the following frame.
        let mut second = device.create_command_encoder(&Default::default());
        encode_depth(0.8, &mut second);
        let second_batch = hiz_culler
            .prepare_with_hiz_at_slot(
                &device,
                &queue,
                &mut second,
                &occlusion_list,
                &identity_frustum,
                glam::Mat4::IDENTITY,
                &pyramid,
                0,
            )
            .expect("second Hi-Z cull batch");
        assert_eq!(
            read_first_visibility(second, second_batch),
            0,
            "previously visible placement should be rejected by conservative Hi-Z"
        );

        // Disocclusion in the new hierarchy must immediately restore the
        // placement instead of leaving it stuck in the occluded history state.
        let mut third = device.create_command_encoder(&Default::default());
        encode_depth(0.0, &mut third);
        let third_batch = hiz_culler
            .prepare_with_hiz_at_slot(
                &device,
                &queue,
                &mut third,
                &occlusion_list,
                &identity_frustum,
                glam::Mat4::IDENTITY,
                &pyramid,
                0,
            )
            .expect("third Hi-Z cull batch");
        assert_eq!(
            read_first_visibility(third, third_batch),
            1,
            "disoccluded placement must become visible again"
        );

        // A second view owns a different history slot. It must receive its own
        // newly-visible grace even though view zero has already occluded it.
        let mut other_view = device.create_command_encoder(&Default::default());
        encode_depth(0.8, &mut other_view);
        let other_batch = hiz_culler
            .prepare_with_hiz_at_slot(
                &device,
                &queue,
                &mut other_view,
                &occlusion_list,
                &identity_frustum,
                glam::Mat4::IDENTITY,
                &pyramid,
                1,
            )
            .expect("independent view Hi-Z cull batch");
        assert_eq!(
            read_first_visibility(other_view, other_batch),
            1,
            "visibility history must be independent per view"
        );
    }
}
