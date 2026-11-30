//! Harvesting the loaded world into the ray scene.
//!
//! The renderer already has the world as GPU meshes and an instance list. This
//! file turns those into [`SceneGeometry`] without asking the raster path for
//! anything it does not already have, and without copying the world: the caller
//! hands in triangle soups and transforms, and this file packs them.
//!
//! Two sources matter for a scene this size:
//!
//! * **Terrain** — the height grid the renderer already streams. It is by far
//!   the largest surface and the one shadows and ambient occlusion are about,
//!   so it is harvested at a coarser stride than the render mesh would suggest
//!   and only inside a bounded window around the camera.
//! * **Instances** — every placed model with a box proxy and a material taken
//!   from its placement. A model's own triangles would be a million-triangle
//!   build for a town, which is not what a real-time tracer of this budget can
//!   afford; the proxy is what the rays can actually resolve anyway, and it
//!   keeps the build linear in *placed objects* rather than in geometry.
//!
//! The result is deliberately cached: [`Harvester`] remembers the inputs it was
//! built from and returns the previous scene when nothing that matters changed,
//! so a still camera does not rebuild a BVH every frame.

use glam::{Mat4, Vec3};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

use super::bvh::{RayMaterial, RayTriangle, SceneGeometry};

/// Per-triangle source tag stored in `RayTriangle.normal[3]` for
/// `DebugView::OccluderKind` and `DebugView::ReflectionHitKind`.
pub const KIND_NONE: f32 = 0.0;
pub const KIND_WATER: f32 = 1.0;
pub const KIND_TERRAIN_LOD: f32 = 2.0;
pub const KIND_REAL_MESH: f32 = 3.0;
pub const KIND_PROXY: f32 = 4.0;
/// Hard cap on total BVH/BLAS triangles (about 77 MB for the 64-byte
/// `RayTriangle` records alone, before nodes/materials) so extreme `ray_length`
/// values cannot exceed the GPU storage-buffer budget.
pub const MAX_SCENE_TRIANGLES: usize = 1_200_000;
/// Maximum horizontal terrain harvest radius (world units).
const MAX_TERRAIN_HARVEST_FAR: f32 = 2048.0;

/// How the harvest is bounded. Every field is a knob the module's UI could
/// expose later; the defaults are what a 1080p frame at 60 Hz can afford.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HarvestConfig {
    /// Half-extent in world units of the square the terrain is harvested over,
    /// around the camera.
    pub radius: f32,
    /// Terrain grid cells are `cell` world units wide; the harvest samples every
    /// `stride`-th grid line, so the ray mesh has `cell * stride` spacing.
    pub stride: u32,
    /// Instance proxies smaller than this are skipped: a plant or a lamp post
    /// contributes no visible occlusion.
    pub min_instance_size: f32,
    /// Hard cap on instance proxies **per spatial chunk**. The nearest ones
    /// within each chunk win, so a dense town degrades gracefully instead of
    /// growing without bound while distant chunks still keep their own budget.
    pub max_instances: usize,
    /// Side length of one spatial harvest chunk in world units. Terrain LOD
    /// and per-chunk instance budgets are evaluated per chunk across the full
    /// visible frustum.
    pub chunk_size: f32,
    /// Optional explicit view-distance override in world units (`0.0` uses the
    /// camera's far plane / view distance).
    pub max_distance: f32,
}

impl Default for HarvestConfig {
    fn default() -> Self {
        Self {
            radius: 128.0,
            stride: 2,
            min_instance_size: 0.75,
            max_instances: 4096,
            chunk_size: 256.0,
            max_distance: 0.0,
        }
    }
}

/// Inputs for expanding the resident SpeedTree LOD cache into real RT
/// triangles. The cache is an Arc snapshot, so this work runs on the scene
/// worker instead of blocking the renderer when Hardware mode is selected.
#[derive(Clone, Copy, Debug)]
pub struct TreeHarvestConfig {
    pub eye: Vec3,
    pub view_direction: Vec3,
    pub max_distance: f32,
    pub lod_scale: f32,
    pub triangle_budget: usize,
    pub source_fingerprint: [u8; 32],
}

/// Camera view frustum (six inward-pointing half-space planes) extracted from a
/// reversed-Z `view_projection` matrix (`z_ndc` in `[0, 1]`).
#[derive(Clone, Copy, Debug)]
pub struct Frustum {
    planes: [[f32; 4]; 6],
}

impl Frustum {
    pub fn from_view_projection(vp: Mat4) -> Self {
        let m = vp.to_cols_array();
        let r0 = [m[0], m[4], m[8], m[12]];
        let r1 = [m[1], m[5], m[9], m[13]];
        let r2 = [m[2], m[6], m[10], m[14]];
        let r3 = [m[3], m[7], m[11], m[15]];
        Self {
            planes: [
                [r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3]],
                [r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3]],
                [r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3]],
                [r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3]],
                r2,
                [r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3]],
            ],
        }
    }

    /// Conservative AABB-vs-frustum test: returns `true` if any corner could be
    /// inside all six frustum half-spaces.
    pub fn intersects_aabb(&self, min: Vec3, max: Vec3) -> bool {
        for p in &self.planes {
            let px = if p[0] >= 0.0 { max.x } else { min.x };
            let py = if p[1] >= 0.0 { max.y } else { min.y };
            let pz = if p[2] >= 0.0 { max.z } else { min.z };
            if p[0] * px + p[1] * py + p[2] * pz + p[3] < 0.0 {
                return false;
            }
        }
        true
    }
}

/// Real world-space mesh triangle harvested from the raster pass's resident
/// pages (used near the camera so shadows and reflections match actual building
/// and prop silhouettes rather than coarse bounding boxes).
#[derive(Clone, Copy, Debug)]
pub struct MeshTriangle {
    pub a: Vec3,
    pub b: Vec3,
    pub c: Vec3,
    pub normal: Vec3,
    pub albedo: [f32; 3],
    pub roughness: f32,
    pub opacity: f32,
    /// Optional 7x7 (49-bit) texture-sampled alpha cutout mask (`0` = unmasked).
    pub alpha_mask: u64,
}

/// Axis-aligned water surface plane harvested from the renderer's water
/// batches. Given a low roughness (`0.06`) so water receives crisp ray-traced
/// reflections across the entire visible frustum.
#[derive(Clone, Copy, Debug)]
pub struct WaterSurface {
    /// `[min_x, max_x, min_z, max_z]` in world units.
    pub bounds: [f32; 4],
    pub height: f32,
}

/// One placed model the harvester needs to know about: where its box sits and
/// what it is made of. The renderer fills this from its solved transforms.
#[derive(Clone, Copy, Debug)]
pub struct InstanceProxy {
    /// World-space centre of the model's bounding box.
    pub centre: Vec3,
    /// World-space half-extents of the model's bounding box.
    pub half: Vec3,
    /// Linear albedo; the harvester darkens it by how rough the model reads.
    pub albedo: [f32; 3],
    /// A yaw rotation the box is spun by, if the placement has one. Boxes stay
    /// axis-aligned in the BVH either way — this only changes which faces are
    /// presented, which is what a reflection needs to not be a flat wall.
    pub yaw: f32,
}

/// The inputs a scene is built from, kept so an unchanged frame is a cache hit.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Signature {
    config: HarvestConfig,
    /// Camera position rounded to the harvest cell: sub-cell motion cannot move
    /// a terrain vertex, so it must not invalidate the build.
    anchor: (i32, i32),
    /// Quantised view direction & view distance for frustum-wide builds (0 for
    /// legacy radius-only calls).
    frustum_key: u64,
    /// A hash of the instance / real-mesh / water inputs.
    instances: u64,
    /// The height grid's generation counter, bumped by whoever replaces it.
    terrain: u64,
}

/// Terrain heights sampled from the caller's own ground function.
///
/// The renderer's terrain is a streamed block tree, which is not something this
/// module should reach into; instead the renderer samples its own
/// `MapSpace::ground` into this flat grid once per rebuild. The rows run along
/// `+z` from `origin`, and `heights[z * width + x]` is the height at
/// `origin + (x * cell, 0, z * cell)`.
pub fn sample_heights(
    width: u32,
    height: u32,
    origin: Vec3,
    cell: f32,
    ground: impl Fn(f32, f32) -> f32,
) -> Vec<f32> {
    let mut heights = vec![0f32; (width as usize).saturating_mul(height as usize)];
    for z in 0..height {
        let wz = origin.z + z as f32 * cell;
        for x in 0..width {
            let wx = origin.x + x as f32 * cell;
            heights[(z * width + x) as usize] = ground(wx, wz);
        }
    }
    heights
}

/// Terrain heights, as the harvester needs them: a dense grid plus its origin.
///
/// The renderer's own terrain resource is a streamed block tree; rather than
/// reach into it, the caller samples it into this flat grid once per rebuild.
pub struct HeightField<'a> {
    /// Heights in row-major order, `width * height` entries, world units.
    pub heights: &'a [f32],
    pub width: u32,
    pub height: u32,
    /// World position of grid cell `(0, 0)`.
    pub origin: Vec3,
    /// World units between grid cells.
    pub cell: f32,
    /// A counter that changes whenever `heights` is replaced, so the harvester
    /// can tell a reloaded block from a still one.
    pub generation: u64,
}

impl HeightField<'_> {
    fn sample(&self, x: f32, z: f32) -> Option<f32> {
        if self.width == 0 || self.height == 0 {
            return None;
        }
        let u = (x - self.origin.x) / self.cell;
        let v = (z - self.origin.z) / self.cell;
        if u < 0. || v < 0. || u >= (self.width - 1) as f32 || v >= (self.height - 1) as f32 {
            return None;
        }
        let ix = u.floor() as usize;
        let iz = v.floor() as usize;
        let fx = u - ix as f32;
        let fz = v - iz as f32;
        let at = |ix: usize, iz: usize| self.heights[iz * self.width as usize + ix];
        let h00 = at(ix, iz);
        let h10 = at(ix + 1, iz);
        let h01 = at(ix, iz + 1);
        let h11 = at(ix + 1, iz + 1);
        Some((h00 * (1. - fx) + h10 * fx) * (1. - fz) + (h01 * (1. - fx) + h11 * fx) * fz)
    }
}

/// Minimum horizontal camera displacement before triggering a frustum ray-scene
/// rebuild: at least 256 world units or 25% of `view_distance`, whichever is
/// larger. Prevents rebuild stalls on small camera movements.
pub fn rebuild_distance_threshold(view_distance: f32) -> f32 {
    (view_distance * 0.25).max(256.0)
}

/// Latest Raywatcher scene-build timings. The snapshot is shared with shader,
/// GPU-upload and DXR initialization so the settings tab and diagnostics log
/// show one correlated build rather than independent startup messages.
#[derive(Clone, Copy, Debug, Default)]
pub struct BuildTimings {
    pub build_id: u64,
    /// CPU worker elapsed time from cache-key calculation through the final scene.
    /// This already includes near_pass_ms; the latter is a diagnostic sub-phase.
    pub cpu_build_ms: f64,
    pub near_pass_ms: f64,
    pub terrain_sampling_ms: f64,
    pub tree_harvest_ms: f64,
    pub real_mesh_proxy_ms: f64,
    pub bvh_build_ms: f64,
    pub gpu_upload_ms: f64,
    pub shader_compile_ms: f64,
    /// Complete device-specific wgpu pipeline prewarm, including validation.
    /// This overlaps shader-module creation and is reported separately.
    pub pipeline_prewarm_ms: f64,
    pub dxr_blas_tlas_ms: f64,
    pub dxr_pso_compile_ms: f64,
    pub dxr_resources_ms: f64,
    pub total_ms: f64,
    pub cache_hit: bool,
}
static NEXT_BUILD_ID: AtomicU64 = AtomicU64::new(1);
static LAST_BUILD_TIMINGS: Mutex<BuildTimings> = Mutex::new(BuildTimings {
    build_id: 0,
    cpu_build_ms: 0.0,
    near_pass_ms: 0.0,
    terrain_sampling_ms: 0.0,
    tree_harvest_ms: 0.0,
    real_mesh_proxy_ms: 0.0,
    bvh_build_ms: 0.0,
    gpu_upload_ms: 0.0,
    shader_compile_ms: 0.0,
    pipeline_prewarm_ms: 0.0,
    dxr_blas_tlas_ms: 0.0,
    dxr_pso_compile_ms: 0.0,
    dxr_resources_ms: 0.0,
    total_ms: 0.0,
    cache_hit: false,
});

pub fn latest_build_timings() -> BuildTimings {
    *LAST_BUILD_TIMINGS.lock().unwrap_or_else(|e| e.into_inner())
}

fn shader_time_carried_into_new_build(previous: &BuildTimings) -> f64 {
    // Pipelines are prewarmed before the first scene build. Preserve that
    // duration once; later builds reuse the same device pipeline bundle.
    if previous.build_id == 0 {
        previous.shader_compile_ms
    } else {
        0.0
    }
}

fn pipeline_prewarm_time_carried_into_new_build(previous: &BuildTimings) -> f64 {
    if previous.build_id == 0 {
        previous.pipeline_prewarm_ms
    } else {
        0.0
    }
}

fn begin_background_build_timings(build_id: u64) {
    let mut timings = LAST_BUILD_TIMINGS.lock().unwrap_or_else(|e| e.into_inner());
    let prewarmed_shader_ms = shader_time_carried_into_new_build(&timings);
    let prewarmed_pipeline_ms = pipeline_prewarm_time_carried_into_new_build(&timings);
    *timings = BuildTimings {
        build_id,
        shader_compile_ms: prewarmed_shader_ms,
        pipeline_prewarm_ms: prewarmed_pipeline_ms,
        ..BuildTimings::default()
    };
    timings.total_ms = aggregate_build_work_ms(&timings);
    write_build_timing_line(*timings);
}

fn record_near_pass_ms(build_id: u64, ms: f64) {
    update_latest_build_timings(|timings| {
        if timings.build_id == build_id {
            timings.near_pass_ms = ms;
        }
    });
}

const MAX_BUILD_TIMING_LOG_ENTRIES: usize = 256;

/// Replace the current build's row and retain only the newest diagnostic rows.
/// Phase updates rewrite the active row, so one slow startup cannot grow this
/// file without bound over the lifetime of the application.
fn updated_build_timing_log(
    previous: &str,
    current_prefix: &str,
    current_line: &str,
    max_entries: usize,
) -> String {
    let keep = max_entries.max(1).saturating_sub(1);
    let mut entries: Vec<&str> = previous
        .lines()
        .filter(|entry| !entry.starts_with(current_prefix))
        .collect();
    if entries.len() > keep {
        entries.drain(..entries.len() - keep);
    }
    entries.push(current_line.trim_end());
    let mut output = entries.join("\n");
    output.push('\n');
    output
}

fn write_build_timing_line(t: BuildTimings) {
    use std::fmt::Write as _;
    let dir = crate::diagnostics::dir().unwrap_or_else(crate::diagnostics::default_log_dir);
    if let Err(error) = std::fs::create_dir_all(&dir) {
        eprintln!(
            "[Raywatcher] cannot create timing log directory {}: {error}",
            dir.display()
        );
        return;
    }
    let path = dir.join("raywatcher-builds.log");
    let mut line = String::new();
    writeln!(
        line,
        "build={} cache_hit={} cpu_build_ms={:.2} near_pass_ms={:.2} terrain_sampling_ms={:.2} tree_harvest_ms={:.2} real_mesh_proxy_ms={:.2} bvh_build_ms={:.2} gpu_upload_ms={:.2} shader_compile_ms={:.2} pipeline_prewarm_ms={:.2} dxr_blas_tlas_ms={:.2} dxr_pso_compile_ms={:.2} dxr_resources_ms={:.2} total_ms={:.2}",
        t.build_id, t.cache_hit, t.cpu_build_ms, t.near_pass_ms, t.terrain_sampling_ms, t.tree_harvest_ms,
        t.real_mesh_proxy_ms, t.bvh_build_ms, t.gpu_upload_ms,
        t.shader_compile_ms, t.pipeline_prewarm_ms, t.dxr_blas_tlas_ms, t.dxr_pso_compile_ms,
        t.dxr_resources_ms, t.total_ms
    )
    .expect("writing Raywatcher build timing into String is infallible");
    let previous = match std::fs::read_to_string(&path) {
        Ok(contents) => contents,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(error) => {
            eprintln!(
                "[Raywatcher] cannot read timing log {}: {error}",
                path.display()
            );
            return;
        }
    };
    let prefix = format!("build={} ", t.build_id);
    let contents = updated_build_timing_log(
        &previous,
        &prefix,
        &line,
        MAX_BUILD_TIMING_LOG_ENTRIES,
    );
    if let Err(error) = std::fs::write(&path, contents) {
        eprintln!(
            "[Raywatcher] cannot write timing log {}: {error}",
            path.display()
        );
    }
}

/// Aggregate worker and device work once. Near-pass time is nested in the
/// worker elapsed time and must not be added as an independent phase.
fn aggregate_build_work_ms(timings: &BuildTimings) -> f64 {
    // Shader-module creation is a nested phase inside pipeline prewarm.
    // Count the encompassing prewarm once while still reporting shader time
    // independently for cache-hit/miss diagnostics.
    timings.cpu_build_ms
        + timings.pipeline_prewarm_ms
        + timings.gpu_upload_ms
        + timings.dxr_blas_tlas_ms
        + timings.dxr_pso_compile_ms
        + timings.dxr_resources_ms
}

fn update_latest_build_timings(update: impl FnOnce(&mut BuildTimings)) {
    let mut timings = LAST_BUILD_TIMINGS.lock().unwrap_or_else(|e| e.into_inner());
    if timings.build_id == 0 {
        return;
    }
    update(&mut timings);
    timings.total_ms = aggregate_build_work_ms(&timings);
    write_build_timing_line(*timings);
}

/// Called by shader-module creation; includes cache hits and misses. Update the
/// active build immediately so warm scene-cache hits (which publish before
/// GPU initialization begins) retain their shader timing as well.
fn add_shader_compile_ms(timings: &mut BuildTimings, ms: f64) {
    if ms.is_finite() && ms > 0.0 {
        timings.shader_compile_ms += ms;
    }
}

pub(super) fn record_shader_compile_ms(ms: f64) {
    let mut timings = LAST_BUILD_TIMINGS.lock().unwrap_or_else(|e| e.into_inner());
    add_shader_compile_ms(&mut timings, ms);
    if timings.build_id != 0 {
        timings.total_ms = aggregate_build_work_ms(&timings);
        write_build_timing_line(*timings);
    }
}

/// Called after device-specific wgpu pipelines have been created and validated.
/// This is reported separately from module creation because it includes that
/// nested phase and overlaps the CPU scene worker.
pub(super) fn record_pipeline_prewarm_ms(ms: f64) {
    if !ms.is_finite() || ms <= 0.0 {
        return;
    }
    let mut timings = LAST_BUILD_TIMINGS.lock().unwrap_or_else(|e| e.into_inner());
    timings.pipeline_prewarm_ms += ms;
    if timings.build_id != 0 {
        timings.total_ms = aggregate_build_work_ms(&timings);
        write_build_timing_line(*timings);
    }
}

/// Called after the immutable scene buffers have been uploaded to wgpu.
pub(super) fn record_gpu_upload_ms(ms: f64) {
    if ms.is_finite() && ms >= 0.0 {
        update_latest_build_timings(|t| t.gpu_upload_ms = ms);
    }
}

/// Called by the DXR worker after the initial acceleration structures and PSO
/// are ready. Software mode leaves these phases at zero.
pub(super) fn record_dxr_timings(blas_tlas_ms: f64, pso_compile_ms: f64, resources_ms: f64) {
    update_latest_build_timings(|t| {
        if blas_tlas_ms > 0.0 {
            t.dxr_blas_tlas_ms = blas_tlas_ms;
        }
        if pso_compile_ms > 0.0 {
            t.dxr_pso_compile_ms = pso_compile_ms;
        }
        if resources_ms > 0.0 {
            t.dxr_resources_ms = resources_ms;
        }
    });
}

fn record_background_build_timings(
    build_id: u64,
    near_pass_ms: f64,
    terrain_sampling_ms: f64,
    tree_harvest_ms: f64,
    real_mesh_proxy_ms: f64,
    bvh_build_ms: f64,
    cpu_total_ms: f64,
    cache_hit: bool,
) {
    let mut timings = LAST_BUILD_TIMINGS.lock().unwrap_or_else(|e| e.into_inner());
    let previous = *timings;
    let same_build = previous.build_id == build_id;
    let gpu_upload_ms = if same_build {
        previous.gpu_upload_ms
    } else {
        0.0
    };
    let shader_compile_ms = if same_build {
        previous.shader_compile_ms
    } else {
        0.0
    };
    let pipeline_prewarm_ms = if same_build {
        previous.pipeline_prewarm_ms
    } else {
        0.0
    };
    let dxr_blas_tlas_ms = if same_build {
        previous.dxr_blas_tlas_ms
    } else {
        0.0
    };
    let dxr_pso_compile_ms = if same_build {
        previous.dxr_pso_compile_ms
    } else {
        0.0
    };
    let dxr_resources_ms = if same_build {
        previous.dxr_resources_ms
    } else {
        0.0
    };
    *timings = BuildTimings {
        build_id,
        cpu_build_ms: cpu_total_ms,
        near_pass_ms,
        terrain_sampling_ms,
        tree_harvest_ms,
        real_mesh_proxy_ms,
        bvh_build_ms,
        gpu_upload_ms,
        shader_compile_ms,
        pipeline_prewarm_ms,
        dxr_blas_tlas_ms,
        dxr_pso_compile_ms,
        dxr_resources_ms,
        total_ms: 0.0,
        cache_hit,
    };
    timings.total_ms = aggregate_build_work_ms(&timings);
    write_build_timing_line(*timings);
}

struct BgBuildResult {
    sig: Signature,
    eye: Vec3,
    far_bucket: u32,
    terrain_generation: u64,
    content_hash: u64,
    config: HarvestConfig,
    scene: std::sync::Arc<SceneGeometry>,
    triangles: usize,
    final_pass: bool,
    instances: usize,
    note: Option<String>,
}

/// Coarse view sectors avoid rebuilding camera-facing tree/frustum geometry on
/// every mouse movement while still refreshing the RT scene after a meaningful
/// yaw or pitch change. Sixteen yaw sectors and eight pitch sectors give a
/// 22.5-degree cell in each direction.
pub(crate) fn view_direction_sector(direction: Vec3) -> [u8; 2] {
    use std::f32::consts::{PI, TAU};

    let direction = direction.normalize_or_zero();
    if direction.length_squared() < 0.5 {
        return [0, 0];
    }

    let yaw = direction.x.atan2(direction.z).rem_euclid(TAU);
    let pitch = direction.y.clamp(-1.0, 1.0).asin();
    let yaw_step = TAU / 16.0;
    let pitch_step = PI / 8.0;
    let yaw_sector = ((yaw / yaw_step).round() as i32).rem_euclid(16) as u8;
    let pitch_sector = ((pitch + PI * 0.5) / pitch_step)
        .round()
        .clamp(0.0, 8.0) as u8;
    [yaw_sector, pitch_sector]
}

/// Partition the hard scene cap before expensive geometry generation. Ten
/// percent remains available to instance proxies even when terrain is dense;
/// page meshes receive at most one quarter of the cap, after all resident real-mesh
/// triangles (including expanded trees) have been accounted for.
fn harvest_triangle_budgets(
    scene_cap: usize,
    resident_mesh_triangles: usize,
    requested_page_triangles: usize,
) -> (usize, usize, usize) {
    let proxy_reserve = scene_cap / 10;
    let remaining_after_resident = scene_cap
        .saturating_sub(resident_mesh_triangles)
        .saturating_sub(proxy_reserve);
    let page_budget = requested_page_triangles
        .min(scene_cap / 4)
        .min(remaining_after_resident);
    let terrain_budget = remaining_after_resident.saturating_sub(page_budget);
    (terrain_budget, page_budget, proxy_reserve)
}

fn scene_cache_key(
    config: HarvestConfig,
    eye: Vec3,
    view_forward: Vec3,
    view_projection: Mat4,
    view_distance: f32,
    base_cell: f32,
    terrain_generation: u64,
    content_hash: u64,
    content_fingerprint: [u8; 32],
    page_tri_budget: usize,
    tree_harvest: TreeHarvestConfig,
    skip_cpu_bvh: bool,
    real_meshes: &[MeshTriangle],
    instances: &[InstanceProxy],
    water: &[WaterSurface],
) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update(b"PWE-RAYWATCHER-SCENE-INPUT-2");
    for value in [
        config.radius,
        config.min_instance_size,
        config.chunk_size,
        config.max_distance,
        eye.x,
        eye.y,
        eye.z,
        view_forward.x,
        view_forward.y,
        view_forward.z,
        view_distance,
        base_cell,
        tree_harvest.eye.x,
        tree_harvest.eye.y,
        tree_harvest.eye.z,
        tree_harvest.view_direction.x,
        tree_harvest.view_direction.y,
        tree_harvest.view_direction.z,
        tree_harvest.max_distance,
        tree_harvest.lod_scale,
    ] {
        hash.update(value.to_bits().to_le_bytes());
    }
    hash.update((config.stride as u64).to_le_bytes());
    hash.update((config.max_instances as u64).to_le_bytes());
    hash.update(terrain_generation.to_le_bytes());
    hash.update(content_hash.to_le_bytes());
    hash.update(content_fingerprint);
    hash.update((page_tri_budget as u64).to_le_bytes());
    hash.update((tree_harvest.triangle_budget as u64).to_le_bytes());
    hash.update(tree_harvest.source_fingerprint);
    hash.update([u8::from(skip_cpu_bvh)]);
    for value in view_projection.to_cols_array() {
        hash.update(value.to_bits().to_le_bytes());
    }
    hash.update((real_meshes.len() as u64).to_le_bytes());
    for triangle in real_meshes {
        for value in triangle
            .a
            .to_array()
            .into_iter()
            .chain(triangle.b.to_array())
            .chain(triangle.c.to_array())
            .chain(triangle.normal.to_array())
            .chain(triangle.albedo)
            .chain([triangle.roughness, triangle.opacity])
        {
            hash.update(value.to_bits().to_le_bytes());
        }
        hash.update(triangle.alpha_mask.to_le_bytes());
    }
    hash.update((instances.len() as u64).to_le_bytes());
    for instance in instances {
        for value in instance
            .centre
            .to_array()
            .into_iter()
            .chain(instance.half.to_array())
            .chain(instance.albedo)
            .chain([instance.yaw])
        {
            hash.update(value.to_bits().to_le_bytes());
        }
    }
    hash.update((water.len() as u64).to_le_bytes());
    for surface in water {
        for value in surface.bounds.into_iter().chain([surface.height]) {
            hash.update(value.to_bits().to_le_bytes());
        }
    }
    hash.finalize().into()
}

fn harvest_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

/// Builds and caches the ray scene.
#[derive(Default)]
pub struct Harvester {
    cached: Option<(Signature, std::sync::Arc<SceneGeometry>)>,
    cached_final: bool,
    last_build_eye: Option<Vec3>,
    last_build_far_bucket: u32,
    last_build_terrain_gen: u64,
    last_build_content_hash: u64,
    last_build_config: Option<HarvestConfig>,
    pending_bg: Option<std::sync::mpsc::Receiver<BgBuildResult>>,
    /// Cooperative stop flag for the detached builder. Dropping the receiver
    /// alone does not stop its CPU work.
    pending_bg_cancel: Option<std::sync::Arc<AtomicBool>>,
    pending_bg_key: Option<(u64, u64, u32)>,
    pending_bg_config: Option<HarvestConfig>,
    pending_bg_eye: Option<Vec3>,
    last_build_finished: Option<std::time::Instant>,
    /// Signature of the newest streamed-content snapshot being coalesced.
    content_dirty_key: Option<(u64, u64, u32)>,
    /// Start of the quiet window for that exact content snapshot.
    content_dirty_since: Option<std::time::Instant>,
    /// Why the last build was refused or clipped, for the tab.
    pub note: Option<String>,
    /// Triangles in the last build.
    pub triangles: usize,
    /// Instances that made it into the last build.
    pub instances: usize,
}

impl Harvester {
    pub fn new() -> Self {
        Self::default()
    }

    /// Cancel only a worker whose source snapshot has become obsolete.
    fn cancel_pending_background_build(&mut self) {
        if let Some(cancel) = self.pending_bg_cancel.take() {
            cancel.store(true, Ordering::Relaxed);
        }
        self.pending_bg = None;
        self.pending_bg_key = None;
        self.pending_bg_config = None;
        self.pending_bg_eye = None;
    }

    /// The scene for this frame, rebuilding only when an input moved.
    ///
    /// `instances` must be in the order the caller wants ties broken by
    /// distance; it does not matter, because the harvester sorts by distance
    /// itself, but a stable input makes the cache hash stable too.
    /// Fast-path cache check that lets callers skip sampling the terrain height
    /// field when neither the camera anchor cell, the terrain generation, nor
    /// the instance list changed.
    pub fn cached_if_unchanged(
        &self,
        config: HarvestConfig,
        eye: Vec3,
        terrain_generation: u64,
        instances: &[InstanceProxy],
    ) -> Option<std::sync::Arc<SceneGeometry>> {
        let anchor = (
            (eye.x / (config.radius.max(1.) / 64.)).round() as i32,
            (eye.z / (config.radius.max(1.) / 64.)).round() as i32,
        );
        let signature = Signature {
            config,
            anchor,
            frustum_key: 0,
            instances: hash_instances(instances, eye, config),
            terrain: terrain_generation,
        };
        if !self.cached_final {
            return None;
        }
        let (cached, scene) = self.cached.as_ref()?;
        if *cached == signature {
            Some(scene.clone())
        } else {
            None
        }
    }

    pub fn scene(
        &mut self,
        config: HarvestConfig,
        eye: Vec3,
        terrain: Option<&HeightField<'_>>,
        instances: &[InstanceProxy],
    ) -> std::sync::Arc<SceneGeometry> {
        let anchor = (
            (eye.x / (config.radius.max(1.) / 64.)).round() as i32,
            (eye.z / (config.radius.max(1.) / 64.)).round() as i32,
        );
        let signature = Signature {
            config,
            anchor,
            frustum_key: 0,
            instances: hash_instances(instances, eye, config),
            terrain: terrain.map(|t| t.generation).unwrap_or(0),
        };
        if self.cached_final {
            if let Some((cached, scene)) = &self.cached {
                if *cached == signature {
                    return scene.clone();
                }
            }
        }
        let mut triangles = Vec::new();
        let mut materials = Vec::new();
        self.instances = push_instances(&mut triangles, &mut materials, instances, eye, config);
        if let Some(field) = terrain {
            push_terrain(&mut triangles, &mut materials, field, eye, config);
        }
        self.note = if triangles.is_empty() {
            Some("no geometry inside the harvest radius yet".to_string())
        } else if self.instances == 0 {
            Some("terrain only: no placed model is close enough to occlude".to_string())
        } else {
            None
        };
        self.triangles = triangles.len();
        let scene = std::sync::Arc::new(SceneGeometry::build(triangles, materials));
        self.cached = Some((signature, scene.clone()));
        self.cached_final = true;
        scene
    }

    /// Whether the frustum ray scene needs to be rebuilt based on hysteresis
    /// (`>= max(256, 0.25 * view_distance)` horizontal camera travel) or world
    /// content/config changes.
    pub fn needs_frustum_rebuild(
        &mut self,
        config: HarvestConfig,
        eye: Vec3,
        view_distance: f32,
        terrain_generation: u64,
        content_hash: u64,
    ) -> bool {
        let far_bucket = (view_distance / 128.0).round() as u32;
        if self.cached.is_none() {
            if self.pending_bg_eye.is_some_and(|pending_eye| {
                (eye.x - pending_eye.x).hypot(eye.z - pending_eye.z)
                    >= rebuild_distance_threshold(view_distance)
            }) {
                self.cancel_pending_background_build();
            }
            return true;
        }
        if !self.cached_final && self.pending_bg.is_none() {
            // A near-only scene is not complete. If its worker failed or was
            // cancelled, schedule a replacement rather than treating it as
            // an unchanged scene cache hit.
            return true;
        }
        // A deliberate harvest-config change is user-controlled and may take
        // effect immediately. Streamed terrain/pages and far-bucket changes,
        // however, are noisy while the world is still loading: coalesce them
        // into one rebuild using the newest snapshot after the quiet window.
        if self.last_build_config != Some(config) {
            self.content_dirty_key = None;
            self.content_dirty_since = None;
            if self
                .pending_bg_config
                .is_some_and(|pending_config| pending_config != config)
            {
                self.cancel_pending_background_build();
            }
            return true;
        }
        let content_changed = self.last_build_terrain_gen != terrain_generation
            || self.last_build_content_hash != content_hash
            || self.last_build_far_bucket != far_bucket;
        if content_changed {
            let dirty_key = (terrain_generation, content_hash, far_bucket);
            // A new snapshot arriving while a previous build is still running
            // restarts the quiet window, instead of inheriting an old timer.
            if self.content_dirty_key != Some(dirty_key) {
                self.content_dirty_key = Some(dirty_key);
                self.content_dirty_since = Some(std::time::Instant::now());
            }
            let dirty_since = self
                .content_dirty_since
                .get_or_insert_with(std::time::Instant::now);
            if dirty_since.elapsed() < std::time::Duration::from_millis(1500) {
                return false;
            }
            if self.pending_bg.is_some() {
                // A worker already building this exact snapshot should finish;
                // a stale worker is cancelled only after the new snapshot settles.
                if self.pending_bg_key == Some(dirty_key) && self.pending_bg_config == Some(config)
                {
                    return false;
                }
                self.cancel_pending_background_build();
            }
            return true;
        }
        self.content_dirty_key = None;
        self.content_dirty_since = None;
        if let Some(t) = self.last_build_finished {
            if t.elapsed() < std::time::Duration::from_millis(1500) {
                return false;
            }
        }
        let threshold = rebuild_distance_threshold(view_distance);
        let moved = match self.last_build_eye {
            Some(last) => (eye.x - last.x).hypot(eye.z - last.z) >= threshold,
            None => true,
        };
        if moved
            && self.pending_bg_eye.is_some_and(|pending_eye| {
                (eye.x - pending_eye.x).hypot(eye.z - pending_eye.z) >= threshold
            })
        {
            self.cancel_pending_background_build();
        }
        moved
    }

    /// Fast-path cache check for [`Self::scene_frustum`].
    #[allow(clippy::too_many_arguments)]
    pub fn cached_if_unchanged_frustum(
        &mut self,
        config: HarvestConfig,
        eye: Vec3,
        _view_forward: Vec3,
        view_distance: f32,
        terrain_generation: u64,
        content_hash: u64,
    ) -> Option<std::sync::Arc<SceneGeometry>> {
        if !self.cached_final
            || self.needs_frustum_rebuild(
                config,
                eye,
                view_distance,
                terrain_generation,
                content_hash,
            )
        {
            None
        } else {
            self.cached.as_ref().map(|(_, scene)| scene.clone())
        }
    }

    /// True while a background BVH build thread is currently running.
    pub fn is_building_in_background(&self) -> bool {
        self.pending_bg.is_some()
    }

    /// Poll a background BVH build without blocking the render thread. When
    /// ready, swaps the new scene into the cache and returns it.
    pub fn poll_background_build(&mut self) -> Option<std::sync::Arc<SceneGeometry>> {
        let rx = self.pending_bg.as_ref()?;
        match rx.try_recv() {
            Ok(result) => {
                self.triangles = result.triangles;
                self.instances = result.instances;
                self.note = result.note;
                self.cached = Some((result.sig, result.scene.clone()));
                self.cached_final = result.final_pass;
                if result.final_pass {
                    self.pending_bg = None;
                    self.pending_bg_cancel = None;
                    self.pending_bg_key = None;
                    self.pending_bg_config = None;
                    self.pending_bg_eye = None;
                    self.last_build_eye = Some(result.eye);
                    self.last_build_far_bucket = result.far_bucket;
                    self.last_build_terrain_gen = result.terrain_generation;
                    self.last_build_content_hash = result.content_hash;
                    self.last_build_config = Some(result.config);
                    self.last_build_finished = Some(std::time::Instant::now());
                    if self.content_dirty_key
                        == Some((
                            result.terrain_generation,
                            result.content_hash,
                            result.far_bucket,
                        ))
                    {
                        self.content_dirty_key = None;
                        self.content_dirty_since = None;
                    }
                }
                Some(result.scene)
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => None,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.pending_bg = None;
                self.pending_bg_cancel = None;
                self.pending_bg_key = None;
                self.pending_bg_config = None;
                self.pending_bg_eye = None;
                self.cached_final = false;
                self.note =
                    Some("Background BVH worker disconnected before returning its scene".into());
                eprintln!(
                    "[Raywatcher] background BVH worker disconnected before returning a result"
                );
                None
            }
        }
    }

    /// Start building the frustum ray scene on a background worker thread so
    /// the render thread keeps drawing with the previous scene and never
    /// stalls during camera movement.
    #[allow(clippy::too_many_arguments)]
    pub fn start_background_frustum_build(
        &mut self,
        config: HarvestConfig,
        eye: Vec3,
        view_forward: Vec3,
        view_projection: Mat4,
        view_distance: f32,
        base_cell: f32,
        terrain_generation: u64,
        content_hash: u64,
        content_fingerprint: [u8; 32],
        ground: Option<Box<dyn Fn(f32, f32) -> f32 + Send>>,
        page_tris: Vec<std::sync::Arc<[crate::world_objects::RtMeshTriangle]>>,
        near_page_count: usize,
        page_tri_budget: usize,
        mut real_meshes: Vec<MeshTriangle>,
        instances: Vec<InstanceProxy>,
        water: Vec<WaterSurface>,
        tree_species: std::sync::Arc<[crate::far_trees_gpu::RtTreeSpecies]>,
        tree_harvest: TreeHarvestConfig,
        skip_cpu_bvh: bool,
    ) {
        if self.pending_bg.is_some() {
            return;
        }
        let sig = frustum_signature(
            config,
            eye,
            view_forward,
            view_distance,
            terrain_generation,
            content_hash,
        );
        let far_bucket = (view_distance / 128.0).round() as u32;
        let far = if config.max_distance > 0.0 {
            config.max_distance
        } else {
            view_distance.max(config.radius)
        };
        let frustum = Frustum::from_view_projection(view_projection);

        // Run terrain sampling, mesh/proxy ingestion, and SAH BVH construction
        // entirely on the background worker thread so moving the camera never
        // stalls the main render thread.
        let t_start = std::time::Instant::now();
        let water_quads = 0usize;

        let build_id = NEXT_BUILD_ID.fetch_add(1, Ordering::Relaxed);
        // One slot for the near pass and one for the complete far pass.
        let (tx, rx) = std::sync::mpsc::sync_channel(2);
        let cancel = std::sync::Arc::new(AtomicBool::new(false));
        let worker_cancel = std::sync::Arc::clone(&cancel);
        let spawn = std::thread::Builder::new()
            .name("raywatcher-bvh".to_string())
            .spawn(move || {
                if worker_cancel.load(Ordering::Relaxed) {
                    return;
                }
                begin_background_build_timings(build_id);
                let cache_key = scene_cache_key(
                    config,
                    eye,
                    view_forward,
                    view_projection,
                    view_distance,
                    base_cell,
                    terrain_generation,
                    content_hash,
                    content_fingerprint,
                    page_tri_budget,
                    tree_harvest,
                    skip_cpu_bvh,
                    &real_meshes,
                    &instances,
                    &water,
                );
                if let Some(cached_scene) = super::scene_cache::load(&cache_key) {
                    if worker_cancel.load(Ordering::Relaxed) {
                        return;
                    }
                    let elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                    let triangle_count = cached_scene.triangle_count();
                    let proxy_triangles = cached_scene
                        .triangles()
                        .iter()
                        .filter(|triangle| (triangle.kind() - KIND_PROXY).abs() < 0.25)
                        .count();
                    let note = if triangle_count == 0 {
                        Some("no geometry inside the visible frustum yet".to_string())
                    } else {
                        None
                    };
                    record_background_build_timings(
                        build_id, 0.0, 0.0, 0.0, 0.0, 0.0, elapsed_ms, true,
                    );
                    if tx
                        .send(BgBuildResult {
                            sig,
                            eye,
                            far_bucket,
                            terrain_generation,
                            content_hash,
                            config,
                            scene: std::sync::Arc::new(cached_scene),
                            triangles: triangle_count,
                            final_pass: true,
                            instances: proxy_triangles / 12,
                            note,
                        })
                        .is_err()
                    {
                        eprintln!(
                            "[Raywatcher] cached scene receiver disconnected before publication"
                        );
                    }
                    return;
                }
                // Publish a compact near-camera scene before the full far pass.
                let near_started = std::time::Instant::now();
                let near_radius = far.min(tree_harvest.max_distance).min(512.0).max(128.0);
                let near_radius_sq = near_radius * near_radius;
                let mut near_triangles = Vec::with_capacity(180_000);
                let mut near_materials = Vec::with_capacity(512);
                let mut near_meshes: Vec<MeshTriangle> = real_meshes
                    .iter()
                    .filter(|triangle| {
                        let centre = (triangle.a + triangle.b + triangle.c) / 3.0;
                        centre.distance_squared(eye) <= near_radius_sq
                    })
                    .take(120_000)
                    .cloned()
                    .collect();
                let near_tree_budget = tree_harvest.triangle_budget.min(120_000);
                let mut near_tree_tris = Vec::with_capacity(near_tree_budget.min(32_768));
                let (near_tree_instances, near_tree_count, _) =
                    crate::far_trees_gpu::harvest_rt_tree_species_cached(
                        tree_species.as_ref(),
                        tree_harvest.source_fingerprint,
                        tree_harvest.eye,
                        tree_harvest.view_direction,
                        near_radius,
                        tree_harvest.lod_scale,
                        near_tree_budget,
                        &mut near_tree_tris,
                        Some(worker_cancel.as_ref()),
                    );
                if worker_cancel.load(Ordering::Relaxed) { return; }
                near_meshes.reserve(near_tree_tris.len());
                for triangle in near_tree_tris {
                    near_meshes.push(MeshTriangle {
                        a: triangle.a, b: triangle.b, c: triangle.c,
                        normal: triangle.normal, albedo: triangle.albedo,
                        roughness: triangle.roughness, opacity: triangle.opacity,
                        alpha_mask: triangle.alpha_mask,
                    });
                }
                let near_page_budget = page_tri_budget.min(150_000);
                let mut near_page_added = 0usize;
                let near_min_x = eye.x - near_radius;
                let near_max_x = eye.x + near_radius;
                let near_min_z = eye.z - near_radius;
                let near_max_z = eye.z + near_radius;
                for tris in page_tris.iter().take(near_page_count) {
                    if worker_cancel.load(Ordering::Relaxed) || near_page_added >= near_page_budget {
                        break;
                    }
                    for triangle in tris.iter() {
                        if near_page_added >= near_page_budget { break; }
                        let max_x = triangle.a[0].max(triangle.b[0]).max(triangle.c[0]);
                        let min_x = triangle.a[0].min(triangle.b[0]).min(triangle.c[0]);
                        let max_z = triangle.a[2].max(triangle.b[2]).max(triangle.c[2]);
                        let min_z = triangle.a[2].min(triangle.b[2]).min(triangle.c[2]);
                        if max_x < near_min_x || min_x > near_max_x
                            || max_z < near_min_z || min_z > near_max_z { continue; }
                        near_meshes.push(MeshTriangle {
                            a: Vec3::from_array(triangle.a),
                            b: Vec3::from_array(triangle.b),
                            c: Vec3::from_array(triangle.c),
                            normal: Vec3::from_array(triangle.normal),
                            albedo: triangle.albedo,
                            roughness: 0.72,
                            opacity: triangle.opacity,
                            alpha_mask: triangle.alpha_mask,
                        });
                        near_page_added += 1;
                    }
                }
                if worker_cancel.load(Ordering::Relaxed) { return; }
                if !push_real_meshes_cancellable(
                    &mut near_triangles, &mut near_materials, &near_meshes,
                    Some(worker_cancel.as_ref()),
                ) { return; }
                let mut near_terrain_lod = [0usize; 4];
                if let Some(ground_fn) = ground.as_ref() {
                    let Some(lod) = push_terrain_frustum_cancellable(
                        &mut near_triangles, &mut near_materials, eye, &frustum,
                        near_radius, base_cell.max(0.5), config, ground_fn.as_ref(),
                        180_000, Some(worker_cancel.as_ref()),
                    ) else { return; };
                    near_terrain_lod = lod;
                }
                let Some(near_instance_count) = push_instances_chunked_cancellable(
                    &mut near_triangles, &mut near_materials, &instances, eye, &frustum,
                    near_radius, config, Some(worker_cancel.as_ref()),
                    MAX_SCENE_TRIANGLES / 20,
                ) else { return; };
                if worker_cancel.load(Ordering::Relaxed) { return; }
                let near_triangle_count = near_triangles.len();
                let near_note = if near_triangle_count == 0 {
                    Some("no geometry inside the near frustum yet".to_string())
                } else { None };
                let near_scene = if skip_cpu_bvh {
                    SceneGeometry::build_triangles_only(near_triangles, near_materials)
                } else {
                    let Some(scene) = SceneGeometry::build_cancellable(
                        near_triangles, near_materials, worker_cancel.as_ref(),
                    ) else { return; };
                    scene
                };
                if worker_cancel.load(Ordering::Relaxed) { return; }
                let near_pass_ms = near_started.elapsed().as_secs_f64() * 1000.0;
                record_near_pass_ms(build_id, near_pass_ms);
                eprintln!(
                    "[Raywatcher] near_pass: radius={near_radius:.0}u tree_instances={near_tree_instances} tree_tris={near_tree_count} page_tris={near_page_added} terrain_lod=[{},{},{},{}] total_tris={} build_ms={near_pass_ms:.2}",
                    near_terrain_lod[0], near_terrain_lod[1], near_terrain_lod[2],
                    near_terrain_lod[3], near_triangle_count,
                );
                if near_triangle_count > 0 {
                    if tx.send(BgBuildResult {
                        sig, eye, far_bucket, terrain_generation, content_hash, config,
                        scene: std::sync::Arc::new(near_scene),
                        triangles: near_triangle_count,
                        final_pass: false,
                        instances: near_instance_count,
                        note: near_note,
                    }).is_err() {
                        return;
                    }
                } else {
                    eprintln!("[Raywatcher] near_pass: empty; keeping raster output until full scene is ready");
                }
                if worker_cancel.load(Ordering::Relaxed) { return; }

                // Boost #18: Pre-allocate triangle/material storage to avoid multi-MB Vec reallocations.
                let mut triangles = Vec::with_capacity(512_000);
                let mut materials = Vec::with_capacity(2048);
                let mut terrain_lod_tris = [0usize; 4];

                // SpeedTree placement/LOD expansion used to run synchronously
                // in Renderer::raywatcher_record and could hold the UI for tens
                // of seconds in dense regions. Keep the resident LOD data shared
                // and expand it here, with the same cancellation token as the
                // rest of the scene build.
                let tree_started = std::time::Instant::now();
                let mut tree_tris = Vec::with_capacity(tree_harvest.triangle_budget.min(65_536));
                let (real_tree_instances, real_tree_tris, tree_budget_skips) =
                    crate::far_trees_gpu::harvest_rt_tree_species_cached(
                        tree_species.as_ref(),
                        tree_harvest.source_fingerprint,
                        tree_harvest.eye,
                        tree_harvest.view_direction,
                        tree_harvest.max_distance,
                        tree_harvest.lod_scale,
                        tree_harvest.triangle_budget,
                        &mut tree_tris,
                        Some(worker_cancel.as_ref()),
                    );
                if worker_cancel.load(Ordering::Relaxed) {
                    return;
                }
                let tree_triangle_count = tree_tris.len();
                real_meshes.reserve(tree_triangle_count);
                for t in tree_tris {
                    real_meshes.push(MeshTriangle {
                        a: t.a,
                        b: t.b,
                        c: t.c,
                        normal: t.normal,
                        albedo: t.albedo,
                        roughness: t.roughness,
                        opacity: t.opacity,
                        alpha_mask: t.alpha_mask,
                    });
                }
                let tree_harvest_ms = tree_started.elapsed().as_secs_f64() * 1000.0;
                // Reserve every already-expanded real mesh, not only trees:
                // the incoming resident mesh batch can contain substantial geometry too.
                let (terrain_budget, page_mesh_budget, proxy_reserve) = harvest_triangle_budgets(
                    MAX_SCENE_TRIANGLES,
                    real_meshes.len(),
                    page_tri_budget,
                );
                let terrain_started = std::time::Instant::now();
                if let Some(ground_fn) = ground {
                    let Some(lod) = push_terrain_frustum_cancellable(
                        &mut triangles,
                        &mut materials,
                        eye,
                        &frustum,
                        far,
                        base_cell.max(0.5),
                        config,
                        ground_fn.as_ref(),
                        terrain_budget,
                        Some(worker_cancel.as_ref()),
                    ) else {
                        return;
                    };
                    terrain_lod_tris = lod;
                }
                let terrain_sampling_ms = terrain_started.elapsed().as_secs_f64() * 1000.0;
                let mesh_proxy_started = std::time::Instant::now();
                // Unpack O(1)-cloned page Arc slices entirely off the main thread.
                // Never stride individual triangles (`step > 1` skips every 2nd
                // triangle of quads, turning sails/walls into checkerboards).
                // Quad-safe triangle-AABB vs horizontal window test: both triangles
                // of any quad straddling the boundary share the diagonal and AABB, so
                // objects near `cull_r` are never sliced into lone half-quad triangles.
                let cull_r = far.clamp(512.0, 960.0);
                let min_x = eye.x - cull_r;
                let max_x = eye.x + cull_r;
                let min_z = eye.z - cull_r;
                let max_z = eye.z + cull_r;
                let remaining_cap = MAX_SCENE_TRIANGLES
                    .saturating_sub(triangles.len())
                    .saturating_sub(real_meshes.len())
                    .saturating_sub(proxy_reserve);
                let eff_page_budget = page_mesh_budget.min(remaining_cap);
                let mut page_added = 0usize;
                for tris in &page_tris {
                    if worker_cancel.load(Ordering::Relaxed) {
                        return;
                    }
                    if tris.is_empty() || page_added >= eff_page_budget {
                        break;
                    }
                    for (triangle_index, t) in tris.iter().enumerate() {
                        if triangle_index & 0x3ff == 0
                            && worker_cancel.load(Ordering::Relaxed)
                        {
                            return;
                        }
                        if page_added >= eff_page_budget {
                            break;
                        }
                        let t_max_x = t.a[0].max(t.b[0]).max(t.c[0]);
                        let t_min_x = t.a[0].min(t.b[0]).min(t.c[0]);
                        if t_max_x < min_x || t_min_x > max_x {
                            continue;
                        }
                        let t_max_z = t.a[2].max(t.b[2]).max(t.c[2]);
                        let t_min_z = t.a[2].min(t.b[2]).min(t.c[2]);
                        if t_max_z < min_z || t_min_z > max_z {
                            continue;
                        }
                        real_meshes.push(MeshTriangle {
                            a: Vec3::from_array(t.a),
                            b: Vec3::from_array(t.b),
                            c: Vec3::from_array(t.c),
                            normal: Vec3::from_array(t.normal),
                            albedo: t.albedo,
                            roughness: 0.72,
                            opacity: t.opacity,
                            alpha_mask: t.alpha_mask,
                        });
                        page_added += 1;
                    }
                }
                let before_mesh = triangles.len();
                if !push_real_meshes_cancellable(
                    &mut triangles,
                    &mut materials,
                    &real_meshes,
                    Some(worker_cancel.as_ref()),
                ) {
                    return;
                }
                let real_mesh_tris = triangles.len() - before_mesh;

                let before_proxy = triangles.len();
                let proxy_triangle_budget = MAX_SCENE_TRIANGLES.saturating_sub(triangles.len());
                debug_assert!(proxy_triangle_budget >= proxy_reserve, "terrain/page reservations must preserve the proxy budget");
                let Some(instance_count) = push_instances_chunked_cancellable(
                    &mut triangles,
                    &mut materials,
                    &instances,
                    eye,
                    &frustum,
                    far,
                    config,
                    Some(worker_cancel.as_ref()),
                    proxy_triangle_budget,
                ) else {
                    return;
                };
                let proxy_tris = triangles.len() - before_proxy;
                if worker_cancel.load(Ordering::Relaxed) {
                    return;
                }

                if triangles.len() > MAX_SCENE_TRIANGLES {
                    eprintln!("[Raywatcher] ERROR: triangle budget invariant violated ({} > {}); applying final safety truncate", triangles.len(), MAX_SCENE_TRIANGLES);
                    triangles.truncate(MAX_SCENE_TRIANGLES);
                }
                let real_mesh_proxy_ms = mesh_proxy_started.elapsed().as_secs_f64() * 1000.0;
                let total_tris = triangles.len();
                let note = if total_tris == 0 {
                    Some("no geometry inside the visible frustum yet".to_string())
                } else {
                    None
                };
                let t_bvh = std::time::Instant::now();
                let scene = if skip_cpu_bvh {
                    if worker_cancel.load(Ordering::Relaxed) {
                        return;
                    }
                    SceneGeometry::build_triangles_only(triangles, materials)
                } else {
                    let Some(scene) = SceneGeometry::build_cancellable(
                        triangles,
                        materials,
                        worker_cancel.as_ref(),
                    ) else {
                        return;
                    };
                    scene
                };
                if worker_cancel.load(Ordering::Relaxed) {
                    return;
                }
                let scene = std::sync::Arc::new(scene);
                let bvh_ms = t_bvh.elapsed().as_secs_f64() * 1000.0;
                let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                let (mut k_water, mut k_terrain, mut k_mesh, mut k_proxy) = (0usize, 0usize, 0usize, 0usize);
                for t in scene.triangles() {
                    match t.kind() as u32 {
                        1 => k_water += 1,
                        2 => k_terrain += 1,
                        3 => k_mesh += 1,
                        4 => k_proxy += 1,
                        _ => {}
                    }
                }
                eprintln!(
                    "[Raywatcher] bg_build: kinds(water={k_water}, terrain_lod={k_terrain}, real_mesh={k_mesh}, tree_proxy={k_proxy}) water_quads={water_quads} lod_terrain_tris=[near:{}, mid:{}, far:{}, vfar:{}] real_mesh_tris={real_mesh_tris} trees(instances={real_tree_instances}, tris={real_tree_tris}, budget_skips={tree_budget_skips}, harvest_ms={tree_harvest_ms:.1}) proxy_tris={proxy_tris} total_tris={total_tris} terrain_sampling_ms={terrain_sampling_ms:.2} real_mesh_proxy_ms={real_mesh_proxy_ms:.2} bvh_build_ms={bvh_ms:.2} total_ms={total_ms:.2}",
                    terrain_lod_tris[0], terrain_lod_tris[1], terrain_lod_tris[2], terrain_lod_tris[3],
                );
                if let Err(error) = super::scene_cache::store(&cache_key, scene.as_ref()) {
                    eprintln!("[Raywatcher] could not persist harvested scene: {error}");
                }
                record_background_build_timings(
                    build_id,
                    near_pass_ms,
                    terrain_sampling_ms,
                    tree_harvest_ms,
                    real_mesh_proxy_ms,
                    bvh_ms,
                    total_ms,
                    false,
                );
                if worker_cancel.load(Ordering::Relaxed) {
                    return;
                }
                if tx
                    .send(BgBuildResult {
                        sig,
                        eye,
                        far_bucket,
                        terrain_generation,
                        content_hash,
                        config,
                        scene,
                        triangles: total_tris,
                        final_pass: true,
                        instances: instance_count,
                        note,
                    })
                    .is_err()
                {
                    eprintln!(
                        "[Raywatcher] background BVH result receiver disconnected; completed scene was not consumed"
                    );
                }
            });
        if spawn.is_ok() {
            self.pending_bg = Some(rx);
            self.pending_bg_cancel = Some(cancel);
            self.pending_bg_key = Some((terrain_generation, content_hash, far_bucket));
            self.pending_bg_config = Some(config);
            self.pending_bg_eye = Some(eye);
        } else {
            self.note = Some("could not start the background ray-scene builder".into());
        }
    }

    /// Build a frustum-wide, chunked multi-LOD ray scene covering the full
    /// visible frustum out to `view_distance` (the camera's far plane).
    ///
    /// * **Terrain** is partitioned into world-aligned chunks of `chunk_size`
    ///   and frustum-culled (keeping a near shadow-caster ring around the eye).
    ///   Near chunks use fine `stride`, mid chunks use `stride * 2`, and far
    ///   chunks use coarser LOD strides out to `view_distance`.
    /// * **Real meshes** (`real_meshes`) are inserted directly for near-camera
    ///   scenery/buildings so shadows and reflections match actual silhouettes
    ///   and baked material albedo.
    /// * **Proxy instances** (`instances`) are grouped by spatial chunk and
    ///   capped at `config.max_instances` **per chunk** (nearest winning).
    ///   Proxies are used for distant scenery and trees where full per-leaf
    ///   triangle soups would exceed the real-time BVH/BLAS budget.
    /// * **Water surfaces** (`water`) are emitted as low-roughness (`0.06`)
    ///   reflective quads across the visible frustum.
    #[allow(clippy::too_many_arguments)]
    pub fn scene_frustum(
        &mut self,
        config: HarvestConfig,
        eye: Vec3,
        view_forward: Vec3,
        view_projection: Mat4,
        view_distance: f32,
        base_cell: f32,
        terrain_generation: u64,
        content_hash: u64,
        ground: Option<&dyn Fn(f32, f32) -> f32>,
        real_meshes: &[MeshTriangle],
        instances: &[InstanceProxy],
        water: &[WaterSurface],
    ) -> std::sync::Arc<SceneGeometry> {
        let sig = frustum_signature(
            config,
            eye,
            view_forward,
            view_distance,
            terrain_generation,
            content_hash,
        );
        if !self.needs_frustum_rebuild(config, eye, view_distance, terrain_generation, content_hash)
        {
            if let Some((_, scene)) = &self.cached {
                return scene.clone();
            }
        }
        let far = if config.max_distance > 0.0 {
            config.max_distance
        } else {
            view_distance.max(config.radius)
        };
        let frustum = Frustum::from_view_projection(view_projection);
        let mut triangles = Vec::new();
        let mut materials = Vec::new();

        let t_harvest = std::time::Instant::now();
        // Preserve space for terrain and instance proxies even if the caller
        // hands this synchronous helper an unusually large mesh batch.
        let direct_proxy_reserve = MAX_SCENE_TRIANGLES / 10;
        let direct_mesh_limit = MAX_SCENE_TRIANGLES
            .saturating_sub(direct_proxy_reserve)
            .saturating_sub(MAX_SCENE_TRIANGLES / 3);
        // 1. Real mesh triangles (near-camera buildings/props with real
        //    normals and baked vertex diffuse albedo).
        let before_mesh = triangles.len();
        let direct_meshes = &real_meshes[..real_meshes.len().min(direct_mesh_limit)];
        push_real_meshes(&mut triangles, &mut materials, direct_meshes);
        let real_mesh_tris = triangles.len() - before_mesh;

        // 2. Proxies are added after terrain so the far end of the scene
        //    cannot starve them; their exact remaining budget is computed below.
        let before_proxy = triangles.len();

        // 3. Phase 1: Water sheets are excluded from the occluder BVH so they
        //    never cast phantom shadows/AO or wedges on dry ground.
        let water_quads = 0usize;

        // 4. Chunked multi-LOD terrain across the entire visible frustum out to
        //    `far`.
        let mut terrain_lod_tris = [0usize; 4];
        if let Some(ground_fn) = ground {
            // Compute the remaining budget before borrowing the triangle vector
            // mutably for the terrain emitter.
            let terrain_budget = MAX_SCENE_TRIANGLES
                .saturating_sub(triangles.len())
                .saturating_sub(direct_proxy_reserve);
            terrain_lod_tris = push_terrain_frustum_cancellable(
                &mut triangles,
                &mut materials,
                eye,
                &frustum,
                far,
                base_cell.max(0.5),
                config,
                ground_fn,
                terrain_budget,
                None,
            )
            .unwrap_or([0; 4]);
        }
        self.instances = push_instances_chunked(
            &mut triangles,
            &mut materials,
            instances,
            eye,
            &frustum,
            far,
            config,
        );
        let proxy_tris = triangles.len() - before_proxy;

        self.note = if triangles.is_empty() {
            Some("no geometry inside the visible frustum yet".to_string())
        } else {
            None
        };
        self.triangles = triangles.len();
        let t_bvh = std::time::Instant::now();
        let scene = std::sync::Arc::new(SceneGeometry::build(triangles, materials));
        let bvh_ms = t_bvh.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_harvest.elapsed().as_secs_f64() * 1000.0;
        if std::env::var_os("PWE_RT_DEBUG").is_some() {
            eprintln!(
                "[Raywatcher] scene_frustum: water_quads={water_quads} lod_terrain_tris=[near:{}, mid:{}, far:{}, vfar:{}] real_mesh_tris={real_mesh_tris} proxy_tris={proxy_tris} total_tris={} bvh_build_ms={bvh_ms:.2} total_ms={total_ms:.2}",
                terrain_lod_tris[0],
                terrain_lod_tris[1],
                terrain_lod_tris[2],
                terrain_lod_tris[3],
                self.triangles,
            );
        }
        self.content_dirty_key = None;
        self.content_dirty_since = None;
        self.last_build_eye = Some(eye);
        self.last_build_far_bucket = (view_distance / 128.0).round() as u32;
        self.last_build_terrain_gen = terrain_generation;
        self.last_build_content_hash = content_hash;
        self.last_build_config = Some(config);
        self.cached = Some((sig, scene.clone()));
        self.cached_final = true;
        scene
    }

    /// Forget the cache, so the next [`Self::scene`] rebuilds.
    pub fn invalidate(&mut self) {
        self.cached = None;
        self.cached_final = false;
        self.last_build_eye = None;
        self.last_build_config = None;
        self.content_dirty_key = None;
        self.content_dirty_since = None;
        self.cancel_pending_background_build();
        self.last_build_finished = None;
    }

    pub fn cached(&self) -> Option<&std::sync::Arc<SceneGeometry>> {
        self.cached.as_ref().map(|(_, scene)| scene)
    }
}

impl Drop for Harvester {
    fn drop(&mut self) {
        if let Some(cancel) = self.pending_bg_cancel.take() {
            cancel.store(true, Ordering::Relaxed);
        }
    }
}

fn hash_instances(instances: &[InstanceProxy], eye: Vec3, config: HarvestConfig) -> u64 {
    // FNV-1a over the quantised proxy state, mixed with the eye so that a camera
    // move which pulls different instances into range is a miss.
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |bits: u64| {
        hash ^= bits;
        hash = hash.wrapping_mul(0x100_0000_01b3);
    };
    mix((eye.x / config.radius.max(1.) * 64.).round() as i64 as u64);
    mix((eye.z / config.radius.max(1.) * 64.).round() as i64 as u64);
    mix(instances.len() as u64);
    for instance in instances {
        for value in [
            instance.centre.x,
            instance.centre.y,
            instance.centre.z,
            instance.half.x,
            instance.half.y,
            instance.half.z,
            instance.albedo[0],
            instance.albedo[1],
            instance.albedo[2],
            instance.yaw,
        ] {
            mix((value * 64.).round() as i64 as u64);
        }
    }
    hash
}

/// Push the twelve triangles of a box per instance, nearest first, up to the
/// budget. Boxes are built in world space already; no transform is stored.
fn push_instances(
    triangles: &mut Vec<RayTriangle>,
    materials: &mut Vec<RayMaterial>,
    instances: &[InstanceProxy],
    eye: Vec3,
    config: HarvestConfig,
) -> usize {
    let mut order: Vec<(f32, usize)> = instances
        .iter()
        .enumerate()
        .filter(|(_, instance)| {
            instance.half.min_element() >= config.min_instance_size * 0.5
                && instance.half.max_element() > 0.
        })
        .map(|(index, instance)| {
            (
                instance.centre.distance_squared(eye) + instance.half.length_squared(),
                index,
            )
        })
        .collect();
    if order.len() > config.max_instances && config.max_instances > 0 {
        order.select_nth_unstable_by(config.max_instances, |a, b| a.0.total_cmp(&b.0));
        order.truncate(config.max_instances);
    }
    order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut pushed = 0;
    for (_, index) in order {
        let instance = instances[index];
        let material = materials.len() as u32;
        materials.push(RayMaterial {
            albedo: [
                instance.albedo[0],
                instance.albedo[1],
                instance.albedo[2],
                1.,
            ],
            // Buildings read as rough dielectric; the slight sheen keeps a
            // grazing reflection from being a flat wash.
            surface: [
                0.75,
                0.05,
                0.0,
                if instance.albedo[1] > instance.albedo[0] * 1.15
                    && instance.albedo[1] > instance.albedo[2] * 1.15
                {
                    0.58
                } else {
                    1.0
                },
            ],
        });
        push_box(triangles, instance, material);
        pushed += 1;
    }
    pushed
}

/// The twelve triangles of a yawed box.
fn push_box(triangles: &mut Vec<RayTriangle>, instance: InstanceProxy, material: u32) {
    let (sin, cos) = instance.yaw.sin_cos();
    let rotate = |local: Vec3| {
        Vec3::new(
            instance.centre.x + local.x * cos - local.z * sin,
            instance.centre.y + local.y,
            instance.centre.z + local.x * sin + local.z * cos,
        )
    };
    let h = instance.half.abs().max(Vec3::splat(0.01));
    // Corner order: -x -y -z, +x -y -z, +x -y +z, -x -y +z, and the same four
    // one half-extent up.
    let bottom = [
        Vec3::new(-h.x, -h.y, -h.z),
        Vec3::new(h.x, -h.y, -h.z),
        Vec3::new(h.x, -h.y, h.z),
        Vec3::new(-h.x, -h.y, h.z),
    ];
    let top = [
        Vec3::new(-h.x, h.y, -h.z),
        Vec3::new(h.x, h.y, -h.z),
        Vec3::new(h.x, h.y, h.z),
        Vec3::new(-h.x, h.y, h.z),
    ];
    let b: [Vec3; 4] = bottom.map(rotate);
    let t: [Vec3; 4] = top.map(rotate);
    let mut quad = |a: Vec3, b: Vec3, c: Vec3, d: Vec3, normal: Vec3| {
        let n = (b - a).cross(c - a).normalize_or_zero();
        let normal = if n.length_squared() > 0.5 { n } else { normal };
        triangles.push(RayTriangle::with_kind(
            a, b, c, normal, material, KIND_PROXY,
        ));
        triangles.push(RayTriangle::with_kind(
            a, c, d, normal, material, KIND_PROXY,
        ));
    };
    let up = Vec3::Y;
    let down = Vec3::NEG_Y;
    // Top and bottom.
    quad(t[0], t[1], t[2], t[3], up);
    quad(b[3], b[2], b[1], b[0], down);
    // The four walls, each with a normal pointing away from the box centre.
    for i in 0..4 {
        let j = (i + 1) % 4;
        let outward = ((b[i] - instance.centre) + (b[j] - instance.centre))
            .normalize_or_zero()
            .reject_from(up)
            .normalize_or_zero();
        quad(b[i], b[j], t[j], t[i], outward);
    }
}

/// Terrain: one quad per `stride * stride` cell block inside the radius.
fn push_terrain(
    triangles: &mut Vec<RayTriangle>,
    materials: &mut Vec<RayMaterial>,
    field: &HeightField<'_>,
    eye: Vec3,
    config: HarvestConfig,
) {
    if field.width < 2
        || field.height < 2
        || field.heights.len() < (field.width * field.height) as usize
    {
        return;
    }
    let material = materials.len() as u32;
    materials.push(RayMaterial {
        albedo: [0.32, 0.36, 0.28, 1.],
        // Ground is as rough as a surface gets; a tiny sheen only catches the
        // sun at grazing angles, where a wet field should.
        surface: [0.92, 0., 0., 1.],
    });
    let stride = config.stride.max(1);
    let spacing = field.cell * stride as f32;
    if spacing <= 0. {
        return;
    }
    // Snap the grid to the stride so neighbouring frames share vertices: without
    // this the whole mesh slides under the camera and the BVH cache never hits.
    let min_x = eye.x - config.radius;
    let max_x = eye.x + config.radius;
    let min_z = eye.z - config.radius;
    let max_z = eye.z + config.radius;
    // The first lattice node at or before `min`, clamped into the grid. A
    // window larger than the grid is the normal case near the edge of a loaded
    // block, so this must clamp rather than give up: the harvest simply covers
    // the part of the window the heights actually describe.
    let first = |min: f32, origin: f32, size: u32, cell: f32| -> u32 {
        let index = ((min - origin) / cell.max(1e-3)).floor();
        if index <= 0. {
            0
        } else if index >= size as f32 {
            // Entirely past the grid: report a start the loop will reject
            // immediately, by pointing at the last usable node.
            size.saturating_sub(1)
        } else {
            index as u32
        }
    };
    let mut x = first(min_x, field.origin.x, field.width - 1, field.cell);
    let mut z = first(min_z, field.origin.z, field.height - 1, field.cell);
    // Align to the stride lattice in grid space, so a camera that moves by less
    // than one harvested cell reuses every vertex and the cache still hits.
    x -= x % stride;
    z -= z % stride;
    let width_usize = field.width as usize;
    let step = field.cell * stride as f32;
    let est_x = ((field.width.saturating_sub(x)) / stride) as usize;
    let est_z = ((field.height.saturating_sub(z)) / stride) as usize;
    triangles.reserve(est_x.saturating_mul(est_z).saturating_mul(2));
    let mut wz = z;
    while wz + stride < field.height {
        let world_z = field.origin.z + wz as f32 * field.cell;
        if world_z > max_z {
            break;
        }
        let row0 = (wz as usize) * width_usize;
        let row1 = ((wz + stride) as usize) * width_usize;
        let mut wx = x;
        while wx + stride < field.width {
            let world_x = field.origin.x + wx as f32 * field.cell;
            if world_x > max_x {
                break;
            }
            let ix0 = wx as usize;
            let ix1 = (wx + stride) as usize;
            let h0 = field.heights[row0 + ix0];
            let h1 = field.heights[row0 + ix1];
            let h2 = field.heights[row1 + ix1];
            let h3 = field.heights[row1 + ix0];
            let p0 = Vec3::new(world_x, h0, world_z);
            let p1 = Vec3::new(world_x + step, h1, world_z);
            let p2 = Vec3::new(world_x + step, h2, world_z + step);
            let p3 = Vec3::new(world_x, h3, world_z + step);
            // Compute upward-facing (+Y) normals per triangle.
            let n0 = (p2 - p0).cross(p1 - p0).normalize_or_zero();
            let n0 = if n0.length_squared() > 0.5 {
                n0
            } else {
                Vec3::Y
            };
            let n1 = (p3 - p0).cross(p2 - p0).normalize_or_zero();
            let n1 = if n1.length_squared() > 0.5 {
                n1
            } else {
                Vec3::Y
            };
            triangles.push(RayTriangle::with_kind(
                p0,
                p2,
                p1,
                n0,
                material,
                KIND_TERRAIN_LOD,
            ));
            triangles.push(RayTriangle::with_kind(
                p0,
                p3,
                p2,
                n1,
                material,
                KIND_TERRAIN_LOD,
            ));
            wx += stride;
        }
        wz += stride;
    }
}

/// Convenience for callers that already hold a world matrix: the instance's box
/// corners in world space, reduced to a centre and half-extents.
pub fn proxy_from_box(centre: Vec3, half: Vec3, matrix: &Mat4, albedo: [f32; 3]) -> InstanceProxy {
    let centre = matrix.transform_point3(centre);
    let scale = matrix.to_scale_rotation_translation().0.abs();
    InstanceProxy {
        centre,
        half: Vec3::new(half.x * scale.x, half.y * scale.y, half.z * scale.z),
        albedo,
        yaw: 0.,
    }
}

fn frustum_signature(
    config: HarvestConfig,
    eye: Vec3,
    _view_forward: Vec3,
    view_distance: f32,
    terrain_generation: u64,
    content_hash: u64,
) -> Signature {
    // Snap to 64-unit steps and omit camera yaw/pitch: the harvested BVH/BLAS
    // covers 360 degrees around the camera out to `view_distance`, so rotating
    // the camera never triggers a CPU BVH or DXR BLAS rebuild stall, and
    // buildings behind the camera still cast shadows into the view.
    let snap = config.chunk_size.max(256.0);
    let anchor = ((eye.x / snap).round() as i32, (eye.z / snap).round() as i32);
    let far_bucket = ((view_distance / 128.0).round() as u32) as u64;
    let frustum_key = (far_bucket & 0xffff) | (1u64 << 63);
    Signature {
        config,
        anchor,
        frustum_key,
        instances: content_hash,
        terrain: terrain_generation,
    }
}

/// Push real mesh triangles from resident scenery pages. Materials are bucketed
/// by quantised albedo so the material table stays compact while preserving
/// real surface colours for reflections and GI bounces.
fn push_real_meshes(
    triangles: &mut Vec<RayTriangle>,
    materials: &mut Vec<RayMaterial>,
    meshes: &[MeshTriangle],
) {
    assert!(
        push_real_meshes_cancellable(triangles, materials, meshes, None),
        "uncancellable real-mesh harvest unexpectedly reported cancellation"
    );
}

fn push_real_meshes_cancellable(
    triangles: &mut Vec<RayTriangle>,
    materials: &mut Vec<RayMaterial>,
    meshes: &[MeshTriangle],
    cancel: Option<&AtomicBool>,
) -> bool {
    if meshes.is_empty() {
        return true;
    }
    // Boost #19: Packed u32 material key + pre-sized HashMap + length_squared normal check
    // (eliminates up to 1.8M sqrt calls per 900k-tri scene build).
    let mut palette: std::collections::HashMap<u32, u32> =
        std::collections::HashMap::with_capacity(2048);
    // Opt #28: 1-entry MRU material cache bypasses HashMap lookup on 95%+ consecutive same-mesh tris.
    let mut last_key = u32::MAX;
    let mut last_mat_id = 0u32;
    triangles.reserve(meshes.len());
    let mut dropped = 0usize;
    let before = triangles.len();
    for (mesh_index, m) in meshes.iter().enumerate() {
        if mesh_index & 0x3ff == 0 && harvest_cancelled(cancel) {
            return false;
        }
        if !m.a.is_finite() || !m.b.is_finite() || !m.c.is_finite() {
            dropped += 1;
            continue;
        }
        let geo = (m.b - m.a).cross(m.c - m.a);
        let area2_sq = geo.length_squared();
        // Opt #28: Reject sub-pixel degenerate slivers (`area2_sq <= 1e-6`) from BLAS/BVH.
        if !area2_sq.is_finite() || area2_sq <= 1e-6 {
            dropped += 1;
            continue;
        }
        let n_len2 = m.normal.length_squared();
        let normal = if m.normal.is_finite() && (n_len2 - 1.0).abs() <= 2e-3 {
            m.normal
        } else if m.normal.is_finite() && n_len2 > 1e-6 {
            m.normal * n_len2.sqrt().recip()
        } else {
            geo * area2_sq.sqrt().recip()
        };
        if !normal.is_finite() {
            dropped += 1;
            continue;
        }
        let has_mask = m.alpha_mask != 0
            && (m.alpha_mask & RayTriangle::ALPHA_MASK49_ALL) != RayTriangle::ALPHA_MASK49_ALL;
        let opacity = if has_mask {
            m.opacity.clamp(0.15, 0.94)
        } else {
            m.opacity.clamp(0.0, 1.0)
        };
        let r5 = (m.albedo[0].clamp(0.0, 1.0) * 31.0 + 0.5) as u32;
        let g5 = (m.albedo[1].clamp(0.0, 1.0) * 31.0 + 0.5) as u32;
        let b5 = (m.albedo[2].clamp(0.0, 1.0) * 31.0 + 0.5) as u32;
        let ro4 = (m.roughness.clamp(0.0, 1.0) * 15.0 + 0.5) as u32;
        let op4 = (opacity * 15.0 + 0.5) as u32;
        let key = (r5 << 18) | (g5 << 13) | (b5 << 8) | (ro4 << 4) | op4;
        let mat_id = if key == last_key {
            last_mat_id
        } else {
            let id = *palette.entry(key).or_insert_with(|| {
                let id = materials.len() as u32;
                materials.push(RayMaterial {
                    albedo: [m.albedo[0], m.albedo[1], m.albedo[2], 1.0],
                    surface: [m.roughness.clamp(0.04, 1.0), 0.05, 0.0, opacity],
                });
                id
            });
            last_key = key;
            last_mat_id = id;
            id
        };
        triangles.push(RayTriangle::with_kind_and_mask(
            m.a,
            m.b,
            m.c,
            normal,
            mat_id,
            KIND_REAL_MESH,
            m.alpha_mask,
        ));
    }
    if dropped > 0 && std::env::var_os("PWE_RT_DEBUG").is_some() {
        eprintln!(
            "[Raywatcher] Phase R3 push_real_meshes: kept={}, dropped_invalid={dropped}",
            triangles.len() - before
        );
    }
    true
}

/// Push reflective water quads across the visible frustum. Water uses low
/// roughness (`0.06`) so both the WGSL and DXR shaders trace mirror-like
/// Fresnel reflections on lakes, rivers, and seas.
///
/// When a terrain height function (`ground`) is supplied, each water body is
/// subdivided into world cells and any cell whose terrain rises above
/// `w.height` is dropped. This prevents rectangular water AABBs from placing
/// phantom water occluders over dry sandbanks, islands, or adjacent ground.
#[cfg_attr(not(test), allow(dead_code))]
fn push_water(
    triangles: &mut Vec<RayTriangle>,
    materials: &mut Vec<RayMaterial>,
    water: &[WaterSurface],
    eye: Vec3,
    _frustum: &Frustum,
    far: f32,
    ground: Option<&dyn Fn(f32, f32) -> f32>,
) {
    if water.is_empty() {
        return;
    }
    let mut water_mat: Option<u32> = None;
    let far_sq = far * far;
    for w in water {
        let [x0, x1, z0, z1] = w.bounds;
        if x1 <= x0 || z1 <= z0 {
            continue;
        }
        let cx = (x0 + x1) * 0.5;
        let cz = (z0 + z1) * 0.5;
        let dx = (eye.x - cx).abs().saturating_sub_f32((x1 - x0) * 0.5);
        let dz = (eye.z - cz).abs().saturating_sub_f32((z1 - z0) * 0.5);
        if dx * dx + dz * dz > far_sq {
            continue;
        }
        let Some(ground_fn) = ground else {
            let mat_id = *water_mat.get_or_insert_with(|| {
                let id = materials.len() as u32;
                materials.push(RayMaterial {
                    albedo: [0.10, 0.22, 0.28, 1.0],
                    surface: [0.06, 0.02, 0.0, 1.0],
                });
                id
            });
            let p0 = Vec3::new(x0, w.height, z0);
            let p1 = Vec3::new(x1, w.height, z0);
            let p2 = Vec3::new(x1, w.height, z1);
            let p3 = Vec3::new(x0, w.height, z1);
            triangles.push(RayTriangle::with_kind(
                p0,
                p1,
                p2,
                Vec3::Y,
                mat_id,
                KIND_WATER,
            ));
            triangles.push(RayTriangle::with_kind(
                p0,
                p2,
                p3,
                Vec3::Y,
                mat_id,
                KIND_WATER,
            ));
            continue;
        };

        // Clamp the subdivided footprint to the visible radius so large sea
        // planes spend cell resolution near the camera rather than far away.
        let vx0 = x0.max(eye.x - far);
        let vx1 = x1.min(eye.x + far);
        let vz0 = z0.max(eye.z - far);
        let vz1 = z1.min(eye.z + far);
        if vx1 <= vx0 || vz1 <= vz0 {
            continue;
        }
        let target_cell = 8.0_f32;
        let nx = (((vx1 - vx0) / target_cell).ceil() as usize).clamp(1, 64);
        let nz = (((vz1 - vz0) / target_cell).ceil() as usize).clamp(1, 64);
        let step_x = (vx1 - vx0) / nx as f32;
        let step_z = (vz1 - vz0) / nz as f32;

        // Pre-sample grid corner heights once per vertex to avoid redundant
        // height lookups across shared cell corners.
        let side_x = nx + 1;
        let mut corner_h = Vec::with_capacity(side_x * (nz + 1));
        for iz in 0..=nz {
            let wz = vz0 + iz as f32 * step_z;
            for ix in 0..=nx {
                let wx = vx0 + ix as f32 * step_x;
                corner_h.push(ground_fn(wx, wz));
            }
        }

        for iz in 0..nz {
            let cz0 = vz0 + iz as f32 * step_z;
            let cz1 = cz0 + step_z;
            let row0 = iz * side_x;
            let row1 = (iz + 1) * side_x;
            for ix in 0..nx {
                let cx0 = vx0 + ix as f32 * step_x;
                let cx1 = cx0 + step_x;
                let h00 = corner_h[row0 + ix];
                let h10 = corner_h[row0 + ix + 1];
                let h11 = corner_h[row1 + ix + 1];
                let h01 = corner_h[row1 + ix];
                let h_min = h00.min(h10).min(h11).min(h01);
                // Drop cells where all corners are above the water plane.
                if h_min > w.height {
                    continue;
                }
                let hc = ground_fn((cx0 + cx1) * 0.5, (cz0 + cz1) * 0.5);
                // Drop cells whose centre is dry ground above the water plane.
                if hc > w.height {
                    continue;
                }
                let mat_id = *water_mat.get_or_insert_with(|| {
                    let id = materials.len() as u32;
                    materials.push(RayMaterial {
                        albedo: [0.10, 0.22, 0.28, 1.0],
                        surface: [0.06, 0.02, 0.0, 1.0],
                    });
                    id
                });
                let p0 = Vec3::new(cx0, w.height, cz0);
                let p1 = Vec3::new(cx1, w.height, cz0);
                let p2 = Vec3::new(cx1, w.height, cz1);
                let p3 = Vec3::new(cx0, w.height, cz1);
                triangles.push(RayTriangle::with_kind(
                    p0,
                    p1,
                    p2,
                    Vec3::Y,
                    mat_id,
                    KIND_WATER,
                ));
                triangles.push(RayTriangle::with_kind(
                    p0,
                    p2,
                    p3,
                    Vec3::Y,
                    mat_id,
                    KIND_WATER,
                ));
            }
        }
    }
}

trait SatSubF32 {
    fn saturating_sub_f32(self, rhs: f32) -> f32;
}
impl SatSubF32 for f32 {
    #[inline]
    fn saturating_sub_f32(self, rhs: f32) -> f32 {
        (self - rhs).max(0.0)
    }
}

/// Group instance proxies into spatial chunks, frustum-cull chunks (keeping a
/// near shadow-caster ring around `eye`), and enforce `config.max_instances`
/// **per chunk** with the nearest instances winning.
fn push_instances_chunked(
    triangles: &mut Vec<RayTriangle>,
    materials: &mut Vec<RayMaterial>,
    instances: &[InstanceProxy],
    eye: Vec3,
    frustum: &Frustum,
    far: f32,
    config: HarvestConfig,
) -> usize {
    let remaining = MAX_SCENE_TRIANGLES.saturating_sub(triangles.len());
    push_instances_chunked_cancellable(
        triangles, materials, instances, eye, frustum, far, config, None, remaining,
    )
    .unwrap_or(0)
}

fn push_instances_chunked_cancellable(
    triangles: &mut Vec<RayTriangle>,
    materials: &mut Vec<RayMaterial>,
    instances: &[InstanceProxy],
    eye: Vec3,
    _frustum: &Frustum,
    far: f32,
    config: HarvestConfig,
    cancel: Option<&AtomicBool>,
    triangle_budget: usize,
) -> Option<usize> {
    if harvest_cancelled(cancel) {
        return None;
    }
    // Each proxy is a closed box made from exactly 12 triangles. Apply the
    // global scene budget before expanding boxes, not after allocating and
    // truncating potentially millions of triangles.
    let instance_budget = triangle_budget / 12;
    let start_triangle_count = triangles.len();
    if instances.is_empty() || config.max_instances == 0 || instance_budget == 0 {
        return Some(0);
    }
    let chunk = config.chunk_size.max(32.0);
    let far_sq = far * far;
    let mut chunks: std::collections::HashMap<(i32, i32), Vec<(f32, usize)>> =
        std::collections::HashMap::new();
    for (index, inst) in instances.iter().enumerate() {
        if index & 0x3ff == 0 && harvest_cancelled(cancel) {
            return None;
        }
        if inst.half.min_element() < config.min_instance_size * 0.5
            || inst.half.max_element() <= 0.0
        {
            continue;
        }
        let dist_sq = inst.centre.distance_squared(eye);
        if dist_sq > far_sq {
            continue;
        }
        let cx = (inst.centre.x / chunk).floor() as i32;
        let cz = (inst.centre.z / chunk).floor() as i32;
        chunks
            .entry((cx, cz))
            .or_default()
            .push((dist_sq + inst.half.length_squared(), index));
    }

    // Enforce the existing nearest-per-chunk limit first, then apply the hard
    // scene-wide triangle budget globally. HashMap iteration order is random;
    // sorting the retained candidates makes both the selected geometry and
    // material assignment deterministic while preserving the nearest objects.
    let mut candidates = Vec::new();
    for (_, mut list) in chunks {
        if harvest_cancelled(cancel) {
            return None;
        }
        if list.len() > config.max_instances {
            list.select_nth_unstable_by(config.max_instances, |a, b| {
                a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
            });
            list.truncate(config.max_instances);
        }
        candidates.extend(list);
    }
    let by_distance =
        |a: &(f32, usize), b: &(f32, usize)| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1));
    if candidates.len() > instance_budget {
        // Partition in linear expected time rather than sorting every
        // candidate when the global budget is much smaller than the world.
        candidates.select_nth_unstable_by(instance_budget, by_distance);
        candidates.truncate(instance_budget);
    }
    candidates.sort_unstable_by(by_distance);

    let mut palette: std::collections::HashMap<(u8, u8, u8), u32> =
        std::collections::HashMap::new();
    triangles.reserve(candidates.len().saturating_mul(12));
    for (list_index, (_, index)) in candidates.into_iter().enumerate() {
        if list_index & 0x3ff == 0 && harvest_cancelled(cancel) {
            return None;
        }
        let instance = instances[index];
        let key = (
            (instance.albedo[0].clamp(0.0, 1.0) * 31.0).round() as u8,
            (instance.albedo[1].clamp(0.0, 1.0) * 31.0).round() as u8,
            (instance.albedo[2].clamp(0.0, 1.0) * 31.0).round() as u8,
        );
        let material = *palette.entry(key).or_insert_with(|| {
            let id = materials.len() as u32;
            let is_foliage = instance.albedo[1] > instance.albedo[0] * 1.2
                && instance.albedo[1] > instance.albedo[2] * 1.2;
            let opacity = if is_foliage { 0.62 } else { 1.0 };
            materials.push(RayMaterial {
                albedo: [
                    instance.albedo[0],
                    instance.albedo[1],
                    instance.albedo[2],
                    1.0,
                ],
                surface: [0.75, 0.05, 0.0, opacity],
            });
            id
        });
        push_box(triangles, instance, material);
    }
    Some(triangles.len().saturating_sub(start_triangle_count) / 12)
}

/// Chunked multi-LOD terrain harvesting covering the entire visible frustum
/// from the eye out to `far`.
///
/// Near chunks use `base_cell * stride`, mid-distance chunks double the step,
/// and far chunks use coarse LOD steps so the BVH reaches the far frustum edge
/// without exploding triangle counts.
#[allow(clippy::too_many_arguments)]
fn push_terrain_frustum(
    triangles: &mut Vec<RayTriangle>,
    materials: &mut Vec<RayMaterial>,
    eye: Vec3,
    frustum: &Frustum,
    far: f32,
    base_cell: f32,
    config: HarvestConfig,
    ground: &dyn Fn(f32, f32) -> f32,
) -> [usize; 4] {
    push_terrain_frustum_cancellable(
        triangles,
        materials,
        eye,
        frustum,
        far,
        base_cell,
        config,
        ground,
        MAX_SCENE_TRIANGLES.saturating_sub(triangles.len()),
        None,
    )
    .unwrap_or([0; 4])
}

#[allow(clippy::too_many_arguments)]
fn push_terrain_frustum_cancellable(
    triangles: &mut Vec<RayTriangle>,
    materials: &mut Vec<RayMaterial>,
    eye: Vec3,
    _frustum: &Frustum,
    far: f32,
    base_cell: f32,
    config: HarvestConfig,
    ground: &dyn Fn(f32, f32) -> f32,
    triangle_budget: usize,
    cancel: Option<&AtomicBool>,
) -> Option<[usize; 4]> {
    if harvest_cancelled(cancel) {
        return None;
    }
    let mut lod_tris = [0usize; 4];
    let mut remaining_budget = triangle_budget;
    if remaining_budget < 128 {
        return Some(lod_tris);
    }
    let chunk_size = config.chunk_size.max(64.0);
    let near_r = config.radius.max(64.0);
    let mid_r = near_r * 3.0;
    let far_r = near_r * 6.0;

    let material = materials.len() as u32;
    materials.push(RayMaterial {
        albedo: [0.32, 0.36, 0.28, 1.0],
        surface: [0.92, 0.0, 0.0, 1.0],
    });

    let clamped_far = far.clamp(64.0, MAX_TERRAIN_HARVEST_FAR);
    let min_cx = ((eye.x - clamped_far) / chunk_size).floor() as i32;
    let max_cx = ((eye.x + clamped_far) / chunk_size).floor() as i32;
    let min_cz = ((eye.z - clamped_far) / chunk_size).floor() as i32;
    let max_cz = ((eye.z + clamped_far) / chunk_size).floor() as i32;

    // Stable distance ordering is essential when the cap is reached: near
    // chunks must not be displaced by arbitrary negative/positive coordinates.
    let mut chunks = Vec::new();
    for cz in min_cz..=max_cz {
        for cx in min_cx..=max_cx {
            let x0 = cx as f32 * chunk_size;
            let x1 = x0 + chunk_size;
            let z0 = cz as f32 * chunk_size;
            let z1 = z0 + chunk_size;
            let dx = if eye.x < x0 {
                x0 - eye.x
            } else if eye.x > x1 {
                eye.x - x1
            } else {
                0.0
            };
            let dz = if eye.z < z0 {
                z0 - eye.z
            } else if eye.z > z1 {
                eye.z - z1
            } else {
                0.0
            };
            let dist = (dx * dx + dz * dz).sqrt();
            if dist <= clamped_far {
                chunks.push((dist, cz, cx));
            }
        }
    }
    chunks.sort_unstable_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    for (dist, cz, cx) in chunks {
        if harvest_cancelled(cancel) {
            return None;
        }
        if remaining_budget < 128 {
            break;
        }
        let z0 = cz as f32 * chunk_size;
        let x0 = cx as f32 * chunk_size;
        // Phase 2: Use power-of-two subdivisions aligned to the raster
        // terrain grid (`base_cell`, e.g. 2.0u) with the exact same
        // diagonal (`(p0, p2)` == `(c, d)` in `terrain_lod::block_surface`
        // and `MapSpace::ground`). Cells immediately around the camera use
        // 1:1 `base_cell` spacing so RT terrain matches the raster terrain
        // within 0.1 world units on slopes and paths (no sharp wedges).
        let cells_per_chunk = (chunk_size / base_cell.max(0.5)).round().max(8.0) as u32;
        let (lod_band, mut divs) = if dist <= 160.0 {
            (0usize, cells_per_chunk.min(128))
        } else if dist <= near_r.max(320.0) {
            (0usize, (cells_per_chunk / 2).clamp(24, 64))
        } else if dist <= mid_r.max(640.0) {
            (1usize, (cells_per_chunk / 4).clamp(16, 32))
        } else if dist <= far_r {
            (2usize, (cells_per_chunk / 8).clamp(8, 16))
        } else {
            (3usize, (cells_per_chunk / 16).clamp(4, 8))
        };
        // A cell can emit at most eight triangles (the watertight
        // centre/edge fan). Step down LOD until the whole chunk fits; if
        // even the coarsest chunk cannot fit, all later chunks are farther.
        while divs > 4
            && (divs as usize)
                .saturating_mul(divs as usize)
                .saturating_mul(8)
                > remaining_budget
        {
            divs = (divs / 2).max(4);
        }
        let worst_case_chunk = (divs as usize)
            .saturating_mul(divs as usize)
            .saturating_mul(8);
        if worst_case_chunk > remaining_budget {
            break;
        }
        let chunk_start_triangles = triangles.len();
        let step = chunk_size / divs as f32;
        let side = (divs + 1) as usize;
        let mut heights = Vec::with_capacity(side * side);
        for iz in 0..side {
            if harvest_cancelled(cancel) {
                return None;
            }
            let wz = z0 + iz as f32 * step;
            for ix in 0..side {
                let wx = x0 + ix as f32 * step;
                heights.push(ground(wx, wz));
            }
        }
        // Phase R2: Emit terrain triangles with CCW upward-facing (+Y)
        // winding so geometric normal `(b - a).cross(c - a)` matches the
        // stored normal on every subdivision (2-tri quads and 4-tri fans).
        let tri_normal = |a: Vec3, b: Vec3, c: Vec3| -> Vec3 {
            let n = (b - a).cross(c - a).normalize_or_zero();
            if n.length_squared() > 0.5 {
                n
            } else {
                Vec3::Y
            }
        };
        // Boost #10: On 1:1 raster cells (`step <= base_cell + 0.01`), `ground()`
        // is piecewise-linear inside each cell so midpoints match linear edges
        // exactly; skip all 5 redundant midpoint queries per cell (5x faster!).
        // On coarser LOD chunks, pre-sample shared horizontal/vertical edge
        // midpoints once instead of redundantly querying each shared edge twice.
        let is_unit_cell = step <= base_cell + 0.01;
        let (h_edges, v_edges) = if is_unit_cell {
            (Vec::new(), Vec::new())
        } else {
            let mut he = Vec::with_capacity(side * divs as usize);
            for iz in 0..side {
                if harvest_cancelled(cancel) {
                    return None;
                }
                let wz = z0 + iz as f32 * step;
                for ix in 0..divs as usize {
                    he.push(ground(x0 + (ix as f32 + 0.5) * step, wz));
                }
            }
            let mut ve = Vec::with_capacity(divs as usize * side);
            for iz in 0..divs as usize {
                if harvest_cancelled(cancel) {
                    return None;
                }
                let wzc = z0 + (iz as f32 + 0.5) * step;
                for ix in 0..side {
                    ve.push(ground(x0 + ix as f32 * step, wzc));
                }
            }
            (he, ve)
        };
        triangles.reserve((divs * divs * 2) as usize);
        let divs_u = divs as usize;
        for iz in 0..divs_u {
            if harvest_cancelled(cancel) {
                return None;
            }
            let wz0 = z0 + iz as f32 * step;
            let wz1 = wz0 + step;
            let wzc = (wz0 + wz1) * 0.5;
            let row0 = iz * side;
            let row1 = (iz + 1) * side;
            for ix in 0..divs_u {
                let wx0 = x0 + ix as f32 * step;
                let wx1 = wx0 + step;
                let wxc = (wx0 + wx1) * 0.5;
                let h0 = heights[row0 + ix];
                let h1 = heights[row0 + ix + 1];
                let h2 = heights[row1 + ix + 1];
                let h3 = heights[row1 + ix];
                let (hc, hm_n, hm_s, hm_w, hm_e, err_c, edge_err) = if is_unit_cell {
                    ((h0 + h2) * 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                } else {
                    let hc = ground(wxc, wzc);
                    let hm_n = h_edges[iz * divs_u + ix];
                    let hm_s = h_edges[(iz + 1) * divs_u + ix];
                    let hm_w = v_edges[iz * side + ix];
                    let hm_e = v_edges[iz * side + ix + 1];
                    let err_c = ((h0 + h2) * 0.5 - hc).abs();
                    let edge_err = ((h0 + h1) * 0.5 - hm_n)
                        .abs()
                        .max(((h3 + h2) * 0.5 - hm_s).abs())
                        .max(((h0 + h3) * 0.5 - hm_w).abs())
                        .max(((h1 + h2) * 0.5 - hm_e).abs());
                    (hc, hm_n, hm_s, hm_w, hm_e, err_c, edge_err)
                };

                if edge_err > 0.04 {
                    // Watertight 8-triangle star pinning both the cell
                    // centre AND all 4 edge midpoints to exact `ground()`
                    // heights: eliminates elevated bridges over valley
                    // roads between hills and seals LOD-boundary T-junctions
                    // on curved slopes.
                    let p0 = Vec3::new(wx0, h0, wz0);
                    let pm_n = Vec3::new(wxc, hm_n, wz0);
                    let p1 = Vec3::new(wx1, h1, wz0);
                    let pm_e = Vec3::new(wx1, hm_e, wzc);
                    let p2 = Vec3::new(wx1, h2, wz1);
                    let pm_s = Vec3::new(wxc, hm_s, wz1);
                    let p3 = Vec3::new(wx0, h3, wz1);
                    let pm_w = Vec3::new(wx0, hm_w, wzc);
                    let pc = Vec3::new(wxc, hc, wzc);
                    let ring = [p0, pm_n, p1, pm_e, p2, pm_s, p3, pm_w];
                    for k in 0..8 {
                        let a = ring[k];
                        let b = ring[(k + 1) & 7];
                        triangles.push(RayTriangle::with_kind(
                            a,
                            pc,
                            b,
                            tri_normal(a, pc, b),
                            material,
                            KIND_TERRAIN_LOD,
                        ));
                    }
                    lod_tris[lod_band] += 8;
                } else if err_c > 0.04 {
                    // Watertight 4-triangle fan through the exact centre
                    // height when all 4 perimeter edges are linear.
                    let p0 = Vec3::new(wx0, h0, wz0);
                    let p1 = Vec3::new(wx1, h1, wz0);
                    let p2 = Vec3::new(wx1, h2, wz1);
                    let p3 = Vec3::new(wx0, h3, wz1);
                    let pc = Vec3::new(wxc, hc, wzc);
                    triangles.push(RayTriangle::with_kind(
                        p0,
                        pc,
                        p1,
                        tri_normal(p0, pc, p1),
                        material,
                        KIND_TERRAIN_LOD,
                    ));
                    triangles.push(RayTriangle::with_kind(
                        p1,
                        pc,
                        p2,
                        tri_normal(p1, pc, p2),
                        material,
                        KIND_TERRAIN_LOD,
                    ));
                    triangles.push(RayTriangle::with_kind(
                        p2,
                        pc,
                        p3,
                        tri_normal(p2, pc, p3),
                        material,
                        KIND_TERRAIN_LOD,
                    ));
                    triangles.push(RayTriangle::with_kind(
                        p3,
                        pc,
                        p0,
                        tri_normal(p3, pc, p0),
                        material,
                        KIND_TERRAIN_LOD,
                    ));
                    lod_tris[lod_band] += 4;
                } else {
                    let p0 = Vec3::new(wx0, h0, wz0);
                    let p1 = Vec3::new(wx1, h1, wz0);
                    let p2 = Vec3::new(wx1, h2, wz1);
                    let p3 = Vec3::new(wx0, h3, wz1);
                    triangles.push(RayTriangle::with_kind(
                        p0,
                        p2,
                        p1,
                        tri_normal(p0, p2, p1),
                        material,
                        KIND_TERRAIN_LOD,
                    ));
                    triangles.push(RayTriangle::with_kind(
                        p0,
                        p3,
                        p2,
                        tri_normal(p0, p3, p2),
                        material,
                        KIND_TERRAIN_LOD,
                    ));
                    lod_tris[lod_band] += 2;
                }
            }
        }
        remaining_budget = remaining_budget.saturating_sub(triangles.len() - chunk_start_triangles);
    }
    Some(lod_tris)
}

/// Sample the vertical height of the harvested RT terrain triangles at `(x, z)`
/// by projecting a vertical downward ray onto the terrain triangle list.
pub(crate) fn sample_terrain_tris_height(tris: &[RayTriangle], x: f32, z: f32) -> Option<f32> {
    for t in tris {
        let ax = t.a[0];
        let az = t.a[2];
        let bx = t.b[0];
        let bz = t.b[2];
        let cx = t.c[0];
        let cz = t.c[2];
        let min_x = ax.min(bx).min(cx) - 1e-4;
        let max_x = ax.max(bx).max(cx) + 1e-4;
        let min_z = az.min(bz).min(cz) - 1e-4;
        let max_z = az.max(bz).max(cz) + 1e-4;
        if x < min_x || x > max_x || z < min_z || z > max_z {
            continue;
        }
        let v0x = bx - ax;
        let v0z = bz - az;
        let v1x = cx - ax;
        let v1z = cz - az;
        let v2x = x - ax;
        let v2z = z - az;
        let det = v0x * v1z - v1x * v0z;
        if det.abs() < 1e-8 {
            continue;
        }
        let inv = 1.0 / det;
        let u = (v2x * v1z - v1x * v2z) * inv;
        let v = (v0x * v2z - v2x * v0z) * inv;
        if u >= -1e-4 && v >= -1e-4 && u + v <= 1.0001 {
            let w = 1.0 - u - v;
            return Some(w * t.a[1] + u * t.b[1] + v * t.c[1]);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregate_timing_counts_pipeline_prewarm_once_not_nested_shader_time() {
        let timings = BuildTimings {
            cpu_build_ms: 10.0,
            gpu_upload_ms: 5.0,
            shader_compile_ms: 2.0,
            pipeline_prewarm_ms: 4.0,
            dxr_blas_tlas_ms: 1.0,
            dxr_pso_compile_ms: 2.0,
            dxr_resources_ms: 3.0,
            ..BuildTimings::default()
        };
        assert_eq!(aggregate_build_work_ms(&timings), 25.0);
    }

    #[test]
    fn scene_cache_identity_uses_all_256_content_fingerprint_bits() {
        let config = HarvestConfig::default();
        let trees = TreeHarvestConfig {
            eye: Vec3::ZERO,
            view_direction: Vec3::Z,
            max_distance: 640.0,
            lod_scale: 1.0,
            triangle_budget: 420_000,
            source_fingerprint: [0; 32],
        };
        let make_key = |content_fingerprint| {
            scene_cache_key(
                config,
                Vec3::ZERO,
                Vec3::Z,
                Mat4::IDENTITY,
                1024.0,
                2.0,
                7,
                123,
                content_fingerprint,
                60_000,
                trees,
                false,
                &[],
                &[],
                &[],
            )
        };
        let first = [0u8; 32];
        let mut second = first;
        // The low 64-bit fast rebuild key is unchanged; the persistent key must
        // still observe changes anywhere in the full SHA-256 fingerprint.
        second[31] = 1;
        assert_ne!(make_key(first), make_key(second));
    }

    fn flat_field(heights: &[f32], w: u32, h: u32) -> HeightField<'_> {
        HeightField {
            heights,
            width: w,
            height: h,
            origin: Vec3::new(-64., 0., -64.),
            cell: 2.,
            generation: 1,
        }
    }

    #[test]
    fn a_flat_field_produces_upward_facing_terrain_that_occludes_from_above() {
        let heights = vec![0.0; 65 * 65];
        let field = flat_field(&heights, 65, 65);
        let mut harvester = Harvester::new();
        let scene = harvester.scene(
            HarvestConfig {
                stride: 4,
                ..HarvestConfig::default()
            },
            Vec3::new(0., 10., 0.),
            Some(&field),
            &[],
        );
        assert!(scene.triangle_count() > 0, "terrain harvested");
        // Straight down from above the middle must hit the ground.
        let hit = scene.closest_hit(Vec3::new(0., 10., 0.), Vec3::NEG_Y, 0., 100.);
        let hit = hit.expect("ground under the camera");
        assert!(hit.t > 9. && hit.t < 11., "{hit:?}");
        // From below it occludes too: traversal is two-sided, which is what
        // lets a wall of single-sided quads still stop a shadow ray.
        assert!(scene
            .closest_hit(Vec3::new(0., -10., 0.), Vec3::Y, 0., 100.)
            .is_some());
        // And the ground faces the sky, which is what the shading normal is for.
        assert!(hit.normal.y > 0.9, "{hit:?}");
    }

    #[test]
    fn a_box_instance_occludes_its_own_volume_and_stops_a_shadow_ray() {
        let mut harvester = Harvester::new();
        let instance = InstanceProxy {
            centre: Vec3::new(0., 5., 0.),
            half: Vec3::splat(2.),
            albedo: [0.8, 0.2, 0.2],
            yaw: 0.3,
        };
        let scene = harvester.scene(
            HarvestConfig::default(),
            Vec3::new(0., 0., 40.),
            None,
            &[instance],
        );
        assert_eq!(harvester.instances, 1);
        assert_eq!(scene.triangle_count(), 12);
        // A ray from the side must hit the box.
        let hit = scene
            .closest_hit(Vec3::new(0., 5., 20.), Vec3::NEG_Z, 0., 100.)
            .expect("box in the way");
        assert!((hit.t - 18.).abs() < 1., "{hit:?}");
        // And a ray under it must miss.
        assert!(scene
            .closest_hit(Vec3::new(0., -10., 20.), Vec3::NEG_Z, 0., 100.)
            .is_none());
    }

    #[test]
    fn an_unchanged_frame_reuses_the_cached_scene() {
        let mut harvester = Harvester::new();
        let config = HarvestConfig::default();
        let eye = Vec3::new(0., 2., 0.);
        let instance = InstanceProxy {
            centre: Vec3::ZERO,
            half: Vec3::splat(1.),
            albedo: [1.; 3],
            yaw: 0.,
        };
        let first = harvester.scene(config, eye, None, &[instance]);
        let second = harvester.scene(config, eye, None, &[instance]);
        assert!(std::sync::Arc::ptr_eq(&first, &second));
        // A different eye at the far end of the world is a miss.
        let third = harvester.scene(config, Vec3::new(9000., 2., 0.), None, &[instance]);
        assert!(!std::sync::Arc::ptr_eq(&first, &third));
    }

    #[test]
    fn instances_beyond_the_budget_are_dropped_nearest_last() {
        let mut harvester = Harvester::new();
        let instances: Vec<InstanceProxy> = (0..40)
            .map(|i| InstanceProxy {
                centre: Vec3::new(0., 0., -(i as f32) * 10.),
                half: Vec3::splat(1.),
                albedo: [1.; 3],
                yaw: 0.,
            })
            .collect();
        let config = HarvestConfig {
            max_instances: 4,
            ..HarvestConfig::default()
        };
        harvester.scene(config, Vec3::ZERO, None, &instances);
        assert_eq!(harvester.instances, 4);
        assert_eq!(harvester.triangles, 48);
    }

    #[test]
    fn an_empty_world_says_so_instead_of_building_an_empty_tree() {
        let mut harvester = Harvester::new();
        let scene = harvester.scene(HarvestConfig::default(), Vec3::ZERO, None, &[]);
        assert_eq!(scene.triangle_count(), 0);
        assert!(harvester.note.as_deref().unwrap().contains("no geometry"));
    }

    #[test]
    fn the_height_field_interpolates_rather_than_stepping() {
        let heights = vec![0., 0., 10., 10.];
        let field = HeightField {
            heights: &heights,
            width: 2,
            height: 2,
            origin: Vec3::ZERO,
            cell: 1.,
            generation: 0,
        };
        // The grid rows are z, so the ramp is along z: row 0 is height 0, row 1
        // is height 10, and the sample is the bilinear blend of the two.
        assert_eq!(field.sample(0.5, 0.), Some(0.));
        assert_eq!(field.sample(0., 0.5), Some(5.));
        assert_eq!(field.sample(0., 0.25), Some(2.5));
        assert_eq!(field.sample(0.5, 0.75), Some(7.5));
        // Outside the grid there is no answer, so the harvest skips the cell
        // instead of inventing a height of zero.
        assert_eq!(field.sample(-0.5, 0.), None);
        assert_eq!(field.sample(1.5, 0.), None);
    }

    #[test]
    fn frustum_harvest_covers_far_frustum_edge() {
        let mut harvester = Harvester::new();
        let eye = Vec3::new(0.0, 25.0, 0.0);
        let forward = Vec3::new(0.0, -0.05, 1.0).normalize();
        let view = Mat4::look_to_rh(eye, forward, Vec3::Y);
        let proj = Mat4::perspective_infinite_reverse_rh(60.0f32.to_radians(), 16.0 / 9.0, 0.5);
        let vp = proj * view;
        let view_distance = 1200.0;
        let ground = |_x: f32, _z: f32| 0.0f32;

        let scene = harvester.scene_frustum(
            HarvestConfig::default(),
            eye,
            forward,
            vp,
            view_distance,
            2.0,
            1,
            0,
            Some(&ground),
            &[],
            &[],
            &[],
        );
        assert!(scene.triangle_count() > 0);
        // Bounds must extend well past the legacy 128-unit tile and reach near
        // the far frustum edge along +Z.
        assert!(
            scene.bounds.max.z >= view_distance * 0.9,
            "expected far frustum coverage >= {}, got max.z = {}",
            view_distance * 0.9,
            scene.bounds.max.z
        );
        // A ray aimed down onto terrain near the far frustum edge must hit.
        let far_hit = scene.closest_hit(Vec3::new(0.0, 40.0, 1050.0), Vec3::NEG_Y, 0.01, 200.0);
        assert!(
            far_hit.is_some(),
            "terrain near far frustum edge must be traced"
        );
    }

    #[test]
    fn chunked_instance_global_budget_keeps_nearest_and_never_overbuilds() {
        let eye = Vec3::new(0.0, 10.0, 0.0);
        let mut instances = Vec::new();
        for i in 0..6 {
            instances.push(InstanceProxy {
                centre: Vec3::new(0.0, 5.0, 20.0 + i as f32 * 10.0),
                half: Vec3::splat(2.0),
                albedo: [0.5, 0.5, 0.5],
                yaw: 0.0,
            });
            instances.push(InstanceProxy {
                centre: Vec3::new(0.0, 5.0, 540.0 + i as f32 * 10.0),
                half: Vec3::splat(2.0),
                albedo: [0.5, 0.5, 0.5],
                yaw: 0.0,
            });
        }
        let cfg = HarvestConfig {
            max_instances: 3,
            chunk_size: 256.0,
            ..HarvestConfig::default()
        };
        let frustum = Frustum::from_view_projection(Mat4::IDENTITY);
        let mut triangles = Vec::new();
        let mut materials = Vec::new();
        let pushed = push_instances_chunked_cancellable(
            &mut triangles,
            &mut materials,
            &instances,
            eye,
            &frustum,
            1000.0,
            cfg,
            None,
            24, // room for exactly two proxy boxes
        )
        .expect("not cancelled");
        assert_eq!(pushed, 2);
        assert_eq!(triangles.len(), 24);
        let min_z = triangles
            .iter()
            .flat_map(|t| [t.a[2], t.b[2], t.c[2]])
            .fold(f32::INFINITY, f32::min);
        let max_z = triangles
            .iter()
            .flat_map(|t| [t.a[2], t.b[2], t.c[2]])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!((min_z - 18.0).abs() < 1e-4, "nearest box min z: {min_z}");
        assert!((max_z - 32.0).abs() < 1e-4, "nearest boxes max z: {max_z}");
    }

    #[test]
    fn chunked_instance_cap_applies_per_chunk_with_nearest_winning() {
        let mut harvester = Harvester::new();
        let eye = Vec3::new(0.0, 10.0, 0.0);
        let forward = Vec3::Z;
        let view = Mat4::look_to_rh(eye, forward, Vec3::Y);
        let proj = Mat4::perspective_infinite_reverse_rh(60.0f32.to_radians(), 16.0 / 9.0, 0.5);
        let vp = proj * view;

        // Place 6 instances in chunk (0, 0) and 6 instances in chunk (0, 2)
        // with max_instances = 3 per chunk. Both chunks must keep 3 (total 6),
        // and the nearest 3 in each chunk must win.
        let mut instances = Vec::new();
        for i in 0..6 {
            instances.push(InstanceProxy {
                centre: Vec3::new(0.0, 5.0, 20.0 + i as f32 * 10.0),
                half: Vec3::splat(2.0),
                albedo: [0.5, 0.5, 0.5],
                yaw: 0.0,
            });
            instances.push(InstanceProxy {
                centre: Vec3::new(0.0, 5.0, 540.0 + i as f32 * 10.0),
                half: Vec3::splat(2.0),
                albedo: [0.5, 0.5, 0.5],
                yaw: 0.0,
            });
        }
        let cfg = HarvestConfig {
            max_instances: 3,
            chunk_size: 256.0,
            ..HarvestConfig::default()
        };
        let scene = harvester.scene_frustum(
            cfg,
            eye,
            forward,
            vp,
            1000.0,
            2.0,
            1,
            123,
            None,
            &[],
            &instances,
            &[],
        );
        assert_eq!(
            harvester.instances, 6,
            "3 instances per chunk across 2 chunks"
        );
        // Nearest instance in chunk (0, 2) at z = 540 must be present; farthest at z = 590 dropped.
        assert!(scene
            .closest_hit(Vec3::new(0.0, 5.0, 535.0), Vec3::Z, 0.01, 10.0)
            .is_some());
        assert!(scene
            .closest_hit(Vec3::new(0.0, 20.0, 590.0), Vec3::NEG_Y, 0.01, 30.0)
            .is_none());
    }

    #[test]
    fn rotating_camera_reuses_cached_bvh_without_rebuilding() {
        let mut harvester = Harvester::new();
        let config = HarvestConfig::default();
        let eye = Vec3::new(10.0, 20.0, 10.0);
        let vp_north = Mat4::perspective_rh(60f32.to_radians(), 16.0 / 9.0, 1000.0, 0.5)
            * Mat4::look_to_rh(eye, Vec3::NEG_Z, Vec3::Y);
        let ground = |_: f32, _: f32| 0.0f32;
        let first = harvester.scene_frustum(
            config,
            eye,
            Vec3::NEG_Z,
            vp_north,
            1000.0,
            2.0,
            1,
            42,
            Some(&ground),
            &[],
            &[],
            &[],
        );
        // Rotating 180 degrees at the same position must be a cache hit so
        // looking around never triggers a CPU BVH or DXR BLAS rebuild stall.
        let cached = harvester
            .cached_if_unchanged_frustum(config, eye, Vec3::Z, 1000.0, 1, 42)
            .expect("rotating the camera must hit the 360-degree BVH cache");
        assert!(std::sync::Arc::ptr_eq(&first, &cached));
    }

    #[test]
    fn real_meshes_and_water_surfaces_are_harvested_with_expected_roughness() {
        let mut harvester = Harvester::new();
        let eye = Vec3::new(0.0, 10.0, 0.0);
        let forward = Vec3::Z;
        let view = Mat4::look_to_rh(eye, forward, Vec3::Y);
        let proj = Mat4::perspective_infinite_reverse_rh(60.0f32.to_radians(), 16.0 / 9.0, 0.5);
        let vp = proj * view;

        let mesh = MeshTriangle {
            a: Vec3::new(-4.0, 0.0, 30.0),
            b: Vec3::new(4.0, 0.0, 30.0),
            c: Vec3::new(0.0, 8.0, 30.0),
            normal: Vec3::NEG_Z,
            albedo: [0.8, 0.2, 0.1],
            roughness: 0.72,
            opacity: 1.0,
            alpha_mask: 0,
        };
        let water = WaterSurface {
            bounds: [-50.0, 50.0, 40.0, 400.0],
            height: 2.0,
        };
        let scene = harvester.scene_frustum(
            HarvestConfig::default(),
            eye,
            forward,
            vp,
            1000.0,
            2.0,
            1,
            7,
            None,
            &[mesh],
            &[],
            &[water],
        );
        // Phase 1: water sheets must NOT enter the occluder BVH; only the 1 real mesh tri is present.
        assert_eq!(scene.triangle_count(), 1);
        assert!(
            !scene
                .triangles()
                .iter()
                .any(|t| (t.kind() - KIND_WATER).abs() < 0.25),
            "water sheets must not enter the occluder BVH"
        );
        assert!(
            scene
                .materials
                .iter()
                .any(|m| (m.albedo[0] - 0.8).abs() < 0.05),
            "real mesh albedo must survive into the RT material table"
        );
    }

    #[test]
    fn rt_terrain_matches_ground_height_within_tenth_unit_on_slopes() {
        // Piecewise-linear slope/ridge defined on the exact 2.0u raster lattice.
        let spacing = 2.0f32;
        let ground = |x: f32, z: f32| {
            let gx = x / spacing;
            let gz = z / spacing;
            let ix = gx.floor();
            let iz = gz.floor();
            let fx = gx - ix;
            let fz = gz - iz;
            let h = |cx: f32, cz: f32| 3.0 * (cx * 0.25).sin() + 2.0 * (cz * 0.2).cos() + 0.1 * cx;
            let h0 = h(ix, iz);
            let h1 = h(ix + 1.0, iz);
            let h2 = h(ix + 1.0, iz + 1.0);
            let h3 = h(ix, iz + 1.0);
            if fx >= fz {
                h0 + (h1 - h0) * fx + (h2 - h1) * fz
            } else {
                h0 + (h2 - h3) * fx + (h3 - h0) * fz
            }
        };
        let eye = Vec3::new(10.0, 20.0, 10.0);
        let vp = Mat4::perspective_infinite_reverse_rh(60.0f32.to_radians(), 16.0 / 9.0, 0.5)
            * Mat4::look_to_rh(eye, Vec3::Z, Vec3::Y);
        let frustum = Frustum::from_view_projection(vp);
        let mut tris = Vec::new();
        let mut mats = Vec::new();
        push_terrain_frustum(
            &mut tris,
            &mut mats,
            eye,
            &frustum,
            128.0,
            spacing,
            HarvestConfig::default(),
            &ground,
        );
        for &(sx, sz) in &[
            (10.5, 10.25),
            (11.3, 12.7),
            (4.8, 17.1),
            (19.9, 3.4),
            (-5.2, 8.6),
        ] {
            let expected = ground(sx, sz);
            let actual = sample_terrain_tris_height(&tris, sx, sz)
                .expect("near-field terrain must cover sample point");
            assert!(
                (actual - expected).abs() < 0.1,
                "RT terrain height {actual} diverged from ground {expected} at ({sx}, {sz})"
            );
        }
    }

    #[test]
    fn water_sheets_are_excluded_from_occluder_bvh() {
        let mut harvester = Harvester::new();
        let eye = Vec3::new(0.0, 20.0, -40.0);
        let forward = Vec3::Z;
        let vp = Mat4::perspective_infinite_reverse_rh(60.0f32.to_radians(), 16.0 / 9.0, 0.5)
            * Mat4::look_to_rh(eye, forward, Vec3::Y);
        let water = [WaterSurface {
            bounds: [-32.0, 32.0, -32.0, 32.0],
            height: 5.0,
        }];
        let scene = harvester.scene_frustum(
            HarvestConfig::default(),
            eye,
            forward,
            vp,
            200.0,
            4.0,
            1,
            1,
            Some(&|_, _| 0.0),
            &[],
            &[],
            &water,
        );
        assert!(
            !scene
                .triangles()
                .iter()
                .any(|t| (t.kind() - KIND_WATER).abs() < 0.25),
            "water sheets must never appear in the occluder BVH"
        );
    }

    #[test]
    fn water_harvest_drops_cells_where_ground_is_above_water() {
        // Left half (x < 0) is a submerged lakebed (y = 0.0 < water 5.0).
        // Right half (x >= 0) is dry sand above water (y = 12.0 > water 5.0).
        let ground = |x: f32, _z: f32| if x < 0.0 { 0.0 } else { 12.0 };
        let water = WaterSurface {
            bounds: [-32.0, 32.0, -32.0, 32.0],
            height: 5.0,
        };
        let eye = Vec3::new(0.0, 20.0, -40.0);
        let vp = Mat4::perspective_infinite_reverse_rh(60.0f32.to_radians(), 16.0 / 9.0, 0.5)
            * Mat4::look_to_rh(eye, Vec3::Z, Vec3::Y);
        let frustum = Frustum::from_view_projection(vp);
        let mut triangles = Vec::new();
        let mut materials = Vec::new();
        push_water(
            &mut triangles,
            &mut materials,
            &[water],
            eye,
            &frustum,
            256.0,
            Some(&ground),
        );
        assert!(
            !triangles.is_empty(),
            "submerged half of the water body must still emit water triangles"
        );
        for tri in &triangles {
            let centroid_x = (tri.a[0] + tri.b[0] + tri.c[0]) / 3.0;
            assert!(
                centroid_x < 0.0,
                "dry sand cell (centroid_x={centroid_x}) must not receive a water occluder quad"
            );
        }
    }

    #[test]
    fn terrain_lod_does_not_overshoot_valley_floor() {
        // Concave valley dipping 4.0 units below the surrounding flat plain.
        let ground = |x: f32, z: f32| {
            let r2 = x * x + z * z;
            -4.0 * (-r2 / 36.0).exp()
        };
        let eye = Vec3::new(0.0, 12.0, -24.0);
        let vp = Mat4::perspective_infinite_reverse_rh(60.0f32.to_radians(), 16.0 / 9.0, 0.5)
            * Mat4::look_to_rh(eye, Vec3::Z, Vec3::Y);
        let frustum = Frustum::from_view_projection(vp);
        let mut triangles = Vec::new();
        let mut materials = Vec::new();
        push_terrain_frustum(
            &mut triangles,
            &mut materials,
            eye,
            &frustum,
            256.0,
            2.0,
            HarvestConfig::default(),
            &ground,
        );
        let scene = SceneGeometry::build(triangles, materials);
        // Shoot an upward ray from 0.25 units above the valley floor at (0, 0):
        // if the LOD terrain bridged above the valley, the upward ray would hit
        // the underside of the chord and report occlusion.
        let origin = Vec3::new(0.0, ground(0.0, 0.0) + 0.25, 0.0);
        assert!(
            !scene.occluded(origin, Vec3::Y, 0.05, 50.0),
            "harvested LOD terrain must not bridge above the valley floor and occlude upward rays"
        );
    }

    #[test]
    fn rebuild_hysteresis_skips_small_camera_moves_and_triggers_past_threshold() {
        let mut harvester = Harvester::new();
        let eye0 = Vec3::new(0.0, 10.0, 0.0);
        let forward = Vec3::Z;
        let vp = Mat4::perspective_infinite_reverse_rh(60.0f32.to_radians(), 16.0 / 9.0, 0.5)
            * Mat4::look_to_rh(eye0, forward, Vec3::Y);
        let ground = |_x: f32, _z: f32| 0.0;
        let view_distance = 1200.0; // threshold = max(256, 300) = 300.0
        assert!((rebuild_distance_threshold(view_distance) - 300.0).abs() < 1e-3);
        assert!((rebuild_distance_threshold(500.0) - 256.0).abs() < 1e-3);

        let first = harvester.scene_frustum(
            HarvestConfig::default(),
            eye0,
            forward,
            vp,
            view_distance,
            2.0,
            1,
            42,
            Some(&ground),
            &[],
            &[],
            &[],
        );

        // Moving 100 units (previously crossed 64u snap!) must NOT trigger a rebuild.
        let eye_small = Vec3::new(100.0, 10.0, 50.0);
        assert!(
            !harvester.needs_frustum_rebuild(
                HarvestConfig::default(),
                eye_small,
                view_distance,
                1,
                42
            ),
            "small camera move under threshold must reuse cached scene"
        );
        let reused = harvester
            .cached_if_unchanged_frustum(
                HarvestConfig::default(),
                eye_small,
                forward,
                view_distance,
                1,
                42,
            )
            .expect("cached scene must be returned within hysteresis threshold");
        assert!(std::sync::Arc::ptr_eq(&first, &reused));

        // Moving 320 units (>= 300 threshold) MUST trigger a rebuild.
        let eye_far = Vec3::new(320.0, 10.0, 0.0);
        assert!(
            harvester.needs_frustum_rebuild(
                HarvestConfig::default(),
                eye_far,
                view_distance,
                1,
                42
            ),
            "camera move beyond hysteresis threshold must request a rebuild"
        );
    }

    #[test]
    fn content_changes_coalesce_until_the_quiet_window_expires() {
        let mut harvester = Harvester::new();
        let eye = Vec3::new(0.0, 10.0, 0.0);
        let forward = Vec3::Z;
        let vp = Mat4::perspective_infinite_reverse_rh(60.0f32.to_radians(), 16.0 / 9.0, 0.5)
            * Mat4::look_to_rh(eye, forward, Vec3::Y);
        let ground = |_x: f32, _z: f32| 0.0;
        let config = HarvestConfig::default();
        let _ = harvester.scene_frustum(
            config,
            eye,
            forward,
            vp,
            1200.0,
            2.0,
            1,
            42,
            Some(&ground),
            &[],
            &[],
            &[],
        );
        // The original build just finished. Multiple streamed-generation and
        // content-hash bumps during loading share one 1.5 s quiet window.
        harvester.last_build_finished = Some(std::time::Instant::now());
        for generation in 2..=5 {
            assert!(
                !harvester.needs_frustum_rebuild(config, eye, 1200.0, generation, 42),
                "generation {generation} must be coalesced while the window is active"
            );
        }
        assert!(!harvester.needs_frustum_rebuild(config, eye, 1200.0, 5, 43));
        let previous_since = harvester.content_dirty_since.unwrap();
        assert!(!harvester.needs_frustum_rebuild(config, eye, 1200.0, 5, 44));
        let changed_since = harvester.content_dirty_since.unwrap();
        assert!(changed_since > previous_since);
        let far_bucket = (1200.0_f32 / 128.0).round() as u32;
        assert_eq!(harvester.content_dirty_key, Some((5, 44, far_bucket)));
        // Simulate a build for the earlier snapshot still running while newer
        // content arrived; its old quiet window must not carry into this key.
        harvester.content_dirty_key = Some((5, 43, far_bucket));
        // Once the quiet window expires, exactly the newest observed keys are
        // eligible for one rebuild; earlier intermediate generations are gone.
        harvester.content_dirty_since =
            Some(std::time::Instant::now() - std::time::Duration::from_millis(1501));
        assert!(harvester.needs_frustum_rebuild(config, eye, 1200.0, 5, 43));
        // Simulate poll_background_build publishing the latest snapshot. The
        // dirty state clears and another rebuild is not immediately requested.
        harvester.last_build_terrain_gen = 5;
        harvester.last_build_content_hash = 43;
        harvester.last_build_far_bucket = (1200.0_f32 / 128.0).round() as u32;
        harvester.last_build_finished = Some(std::time::Instant::now());
        assert!(!harvester.needs_frustum_rebuild(config, eye, 1200.0, 5, 43));
        let changed_config = HarvestConfig {
            radius: config.radius + 1.0,
            ..config
        };
        assert!(
            harvester.needs_frustum_rebuild(changed_config, eye, 1200.0, 5, 43),
            "an intentional config change remains immediate"
        );
    }

    #[test]
    fn abandoned_near_scene_is_not_treated_as_a_complete_cache() {
        let mut harvester = Harvester::new();
        let config = HarvestConfig::default();
        let eye = Vec3::new(0.0, 10.0, 0.0);
        let far_bucket = (1200.0_f32 / 128.0).round() as u32;
        let sig = frustum_signature(config, eye, Vec3::Z, 1200.0, 1, 1);
        harvester.cached = Some((
            sig,
            std::sync::Arc::new(SceneGeometry::build_triangles_only(Vec::new(), Vec::new())),
        ));
        harvester.cached_final = false;
        harvester.last_build_eye = Some(eye);
        harvester.last_build_far_bucket = far_bucket;
        harvester.last_build_terrain_gen = 1;
        harvester.last_build_content_hash = 1;
        harvester.last_build_config = Some(config);
        harvester.last_build_finished =
            Some(std::time::Instant::now() - std::time::Duration::from_secs(3));
        assert!(harvester.needs_frustum_rebuild(config, eye, 1200.0, 1, 1));
    }

    #[test]
    fn stale_background_build_is_cancelled_only_after_content_quiet_window() {
        let mut harvester = Harvester::new();
        let config = HarvestConfig::default();
        let eye = Vec3::new(0.0, 10.0, 0.0);
        let far_bucket = (1200.0_f32 / 128.0).round() as u32;
        let sig = frustum_signature(config, eye, Vec3::Z, 1200.0, 1, 1);
        harvester.cached = Some((
            sig,
            std::sync::Arc::new(SceneGeometry::build_triangles_only(Vec::new(), Vec::new())),
        ));
        harvester.cached_final = true;
        harvester.last_build_eye = Some(eye);
        harvester.last_build_far_bucket = far_bucket;
        harvester.last_build_terrain_gen = 1;
        harvester.last_build_content_hash = 1;
        harvester.last_build_config = Some(config);
        harvester.last_build_finished =
            Some(std::time::Instant::now() - std::time::Duration::from_secs(3));
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let cancel = std::sync::Arc::new(AtomicBool::new(false));
        harvester.pending_bg = Some(rx);
        harvester.pending_bg_cancel = Some(std::sync::Arc::clone(&cancel));
        harvester.pending_bg_key = Some((1, 1, far_bucket));
        harvester.pending_bg_config = Some(config);
        harvester.pending_bg_eye = Some(eye);

        assert!(!harvester.needs_frustum_rebuild(config, eye, 1200.0, 2, 1));
        assert!(
            !cancel.load(Ordering::Relaxed),
            "do not cancel during streaming"
        );
        harvester.content_dirty_since =
            Some(std::time::Instant::now() - std::time::Duration::from_millis(1501));
        assert!(harvester.needs_frustum_rebuild(config, eye, 1200.0, 2, 1));
        assert!(cancel.load(Ordering::Relaxed));
        assert!(!harvester.is_building_in_background());
        drop(tx);
    }

    #[test]
    fn matching_pending_snapshot_is_not_cancelled_after_quiet_window() {
        let mut harvester = Harvester::new();
        let config = HarvestConfig::default();
        let eye = Vec3::new(0.0, 10.0, 0.0);
        let far_bucket = (1200.0_f32 / 128.0).round() as u32;
        let sig = frustum_signature(config, eye, Vec3::Z, 1200.0, 1, 1);
        harvester.cached = Some((
            sig,
            std::sync::Arc::new(SceneGeometry::build_triangles_only(Vec::new(), Vec::new())),
        ));
        harvester.cached_final = true;
        harvester.last_build_eye = Some(eye);
        harvester.last_build_far_bucket = far_bucket;
        harvester.last_build_terrain_gen = 1;
        harvester.last_build_content_hash = 1;
        harvester.last_build_config = Some(config);
        harvester.last_build_finished =
            Some(std::time::Instant::now() - std::time::Duration::from_secs(3));
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let cancel = std::sync::Arc::new(AtomicBool::new(false));
        harvester.pending_bg = Some(rx);
        harvester.pending_bg_cancel = Some(std::sync::Arc::clone(&cancel));
        harvester.pending_bg_key = Some((2, 2, far_bucket));
        harvester.pending_bg_config = Some(config);
        harvester.pending_bg_eye = Some(eye);
        assert!(!harvester.needs_frustum_rebuild(config, eye, 1200.0, 2, 2));
        harvester.content_dirty_since =
            Some(std::time::Instant::now() - std::time::Duration::from_millis(1501));
        assert!(!harvester.needs_frustum_rebuild(config, eye, 1200.0, 2, 2));
        assert!(!cancel.load(Ordering::Relaxed));
        assert!(harvester.is_building_in_background());
        drop(tx);
    }

    #[test]
    fn background_build_publishes_near_then_final_without_clearing_worker_early() {
        let mut harvester = Harvester::new();
        let config = HarvestConfig::default();
        let eye = Vec3::new(0.0, 10.0, 0.0);
        let sig = frustum_signature(config, eye, Vec3::Z, 1200.0, 0, 7);
        let scene =
            std::sync::Arc::new(SceneGeometry::build_triangles_only(Vec::new(), Vec::new()));
        let (tx, rx) = std::sync::mpsc::sync_channel(2);
        let cancel = std::sync::Arc::new(AtomicBool::new(false));
        harvester.pending_bg = Some(rx);
        harvester.pending_bg_cancel = Some(std::sync::Arc::clone(&cancel));

        for final_pass in [false, true] {
            tx.send(BgBuildResult {
                sig,
                eye,
                far_bucket: 9,
                terrain_generation: 0,
                content_hash: 7,
                config,
                scene: std::sync::Arc::clone(&scene),
                triangles: 0,
                final_pass,
                instances: 0,
                note: None,
            })
            .unwrap();
        }

        assert!(harvester.poll_background_build().is_some());
        assert!(harvester.is_building_in_background());
        assert!(!harvester.cached_final);
        assert!(harvester.poll_background_build().is_some());
        assert!(!harvester.is_building_in_background());
        assert!(harvester.cached_final);
    }

    #[test]
    fn terrain_cap_is_nearest_first_and_leaves_room_for_instance_proxies() {
        const TEST_CAP: usize = 12_000;
        let (terrain_budget, page_budget, proxy_reserve) =
            harvest_triangle_budgets(TEST_CAP, 0, 9_000);
        assert!(terrain_budget > 0);
        assert!(page_budget > 0);
        assert!(proxy_reserve > 0);
        assert_eq!(terrain_budget + page_budget + proxy_reserve, TEST_CAP);

        let eye = Vec3::new(0.0, 10.0, 0.0);
        let frustum = Frustum::from_view_projection(Mat4::IDENTITY);
        let mut triangles = Vec::new();
        let mut materials = Vec::new();
        let flat_ground = |_x: f32, _z: f32| 0.0;
        let terrain = push_terrain_frustum_cancellable(
            &mut triangles,
            &mut materials,
            eye,
            &frustum,
            2048.0,
            2.0,
            HarvestConfig::default(),
            &flat_ground,
            terrain_budget,
            None,
        )
        .expect("terrain harvest");
        assert!(terrain.iter().sum::<usize>() > 0);
        assert!(triangles.len() <= terrain_budget);

        let instances: Vec<InstanceProxy> = (0..64)
            .map(|i| InstanceProxy {
                centre: Vec3::new((i % 8) as f32 * 8.0, 3.0, (i / 8) as f32 * 8.0),
                half: Vec3::splat(2.0),
                albedo: [0.4, 0.5, 0.3],
                yaw: 0.0,
            })
            .collect();
        let proxy_budget = TEST_CAP.saturating_sub(triangles.len());
        let count = push_instances_chunked_cancellable(
            &mut triangles,
            &mut materials,
            &instances,
            eye,
            &frustum,
            2048.0,
            HarvestConfig {
                max_instances: 128,
                ..HarvestConfig::default()
            },
            None,
            proxy_budget,
        )
        .expect("proxy harvest");
        assert!(count > 0, "terrain must not consume all proxy capacity");
        assert!(triangles
            .iter()
            .any(|triangle| (triangle.kind() - KIND_PROXY).abs() < 0.25));
        assert!(triangles.len() <= TEST_CAP);
    }

    #[test]
    fn terrain_budget_selects_the_nearest_chunk_before_far_chunks() {
        let eye = Vec3::new(32.0, 10.0, 32.0);
        let mut triangles = Vec::new();
        let mut materials = Vec::new();
        let flat_ground = |_x: f32, _z: f32| 0.0;
        let terrain = push_terrain_frustum_cancellable(
            &mut triangles,
            &mut materials,
            eye,
            &Frustum::from_view_projection(Mat4::IDENTITY),
            256.0,
            2.0,
            HarvestConfig {
                radius: 64.0,
                chunk_size: 64.0,
                ..HarvestConfig::default()
            },
            &flat_ground,
            128,
            None,
        )
        .expect("nearest terrain chunk");
        assert!(terrain.iter().sum::<usize>() > 0);
        assert!(triangles.len() <= 128);
        for triangle in &triangles {
            for point in [triangle.a, triangle.b, triangle.c] {
                assert!(
                    (0.0..=64.0).contains(&point[0]),
                    "tight terrain budget must spend its first chunk near the camera: {point:?}"
                );
                assert!(
                    (0.0..=64.0).contains(&point[2]),
                    "tight terrain budget must spend its first chunk near the camera: {point:?}"
                );
            }
        }
    }

    #[test]
    fn phase_r2_terrain_winding_matches_upward_normal_and_front_face_hits() {
        let mut harvester = Harvester::new();
        let eye = Vec3::new(10.0, 20.0, 10.0);
        let vp = Mat4::IDENTITY;
        let flat_ground = |_x: f32, _z: f32| -> f32 { 10.0 };
        let scene = harvester.scene_frustum(
            HarvestConfig {
                radius: 64.0,
                chunk_size: 64.0,
                max_distance: 64.0,
                ..HarvestConfig::default()
            },
            eye,
            Vec3::NEG_Z,
            vp,
            64.0,
            2.0,
            1,
            1,
            Some(&flat_ground),
            &[],
            &[],
            &[],
        );
        assert!(
            !scene.triangles.is_empty(),
            "terrain should produce triangles"
        );
        for tri in &scene.triangles {
            let geo = super::super::bvh::triangle_normal(tri).normalize();
            let stored = Vec3::new(tri.normal[0], tri.normal[1], tri.normal[2]);
            assert!(
                geo.y > 0.999 && stored.y > 0.999,
                "flat terrain geometric normal {geo:?} and stored normal {stored:?} must point +Y"
            );
            assert!(
                geo.dot(stored) > 0.999,
                "terrain winding normal {geo:?} must match stored normal {stored:?}"
            );
        }
        // Ray from above hits front-facing terrain triangle at t = 10.0.
        let down_hit = scene
            .closest_hit(Vec3::new(10.0, 20.0, 10.0), Vec3::NEG_Y, 0.01, 100.0)
            .expect("downward ray from above must hit terrain");
        let down_tri = &scene.triangles[down_hit.triangle as usize];
        let down_geo = super::super::bvh::triangle_normal(down_tri);
        assert!(
            down_geo.dot(Vec3::NEG_Y) < 0.0,
            "ray from above must hit the front (+Y) face of terrain"
        );
        assert!((down_hit.t - 10.0).abs() < 1e-3);

        // Ray from below approaches from the back face (front-face test rejects it).
        let up_hit = scene
            .closest_hit(Vec3::new(10.0, 0.0, 10.0), Vec3::Y, 0.01, 100.0)
            .expect("two-sided BVH intersects plane");
        let up_tri = &scene.triangles[up_hit.triangle as usize];
        let up_geo = super::super::bvh::triangle_normal(up_tri);
        assert!(
            up_geo.dot(Vec3::Y) > 0.0,
            "ray from below must NOT hit the front face of terrain"
        );

        // Also verify concave 4-triangle fan winding matches +Y.
        let mut valley_harvester = Harvester::new();
        let valley_ground = |x: f32, z: f32| -> f32 {
            // Concave bowl so lod_band == 0 triggers the 4-tri fan.
            ((x - 10.0) * (x - 10.0) + (z - 10.0) * (z - 10.0)) * 0.05
        };
        let valley = valley_harvester.scene_frustum(
            HarvestConfig {
                radius: 64.0,
                chunk_size: 64.0,
                max_distance: 64.0,
                ..HarvestConfig::default()
            },
            eye,
            Vec3::NEG_Z,
            vp,
            64.0,
            2.0,
            2,
            2,
            Some(&valley_ground),
            &[],
            &[],
            &[],
        );
        for tri in &valley.triangles {
            let geo = super::super::bvh::triangle_normal(tri).normalize();
            let stored = Vec3::new(tri.normal[0], tri.normal[1], tri.normal[2]);
            assert!(
                geo.y > 0.0 && stored.y > 0.0 && geo.dot(stored) > 0.999,
                "concave fan terrain winding {geo:?} must match stored normal {stored:?} and face +Y"
            );
        }
    }

    #[test]
    fn phase_r3_real_meshes_drop_zero_area_and_sanitize_normals() {
        let meshes = vec![
            // Valid triangle with non-unit normal (should be normalized to unit length).
            MeshTriangle {
                a: Vec3::new(0.0, 0.0, 0.0),
                b: Vec3::new(2.0, 0.0, 0.0),
                c: Vec3::new(0.0, 2.0, 0.0),
                normal: Vec3::new(0.0, 0.0, 5.0),
                albedo: [0.5, 0.4, 0.3],
                roughness: 0.8,
                opacity: 1.0,
                alpha_mask: 0,
            },
            // Zero-area degenerate triangle (must be dropped).
            MeshTriangle {
                a: Vec3::new(1.0, 1.0, 1.0),
                b: Vec3::new(1.0, 1.0, 1.0),
                c: Vec3::new(2.0, 2.0, 2.0),
                normal: Vec3::Y,
                albedo: [0.5, 0.5, 0.5],
                roughness: 0.8,
                opacity: 1.0,
                alpha_mask: 0,
            },
            // NaN vertex triangle (must be dropped).
            MeshTriangle {
                a: Vec3::new(f32::NAN, 0.0, 0.0),
                b: Vec3::new(1.0, 0.0, 0.0),
                c: Vec3::new(0.0, 1.0, 0.0),
                normal: Vec3::Y,
                albedo: [0.5, 0.5, 0.5],
                roughness: 0.8,
                opacity: 1.0,
                alpha_mask: 0,
            },
            // Valid triangle with zero normal (recomputed from geometry).
            MeshTriangle {
                a: Vec3::new(0.0, 0.0, 0.0),
                b: Vec3::new(0.0, 0.0, 2.0),
                c: Vec3::new(2.0, 0.0, 0.0),
                normal: Vec3::ZERO,
                albedo: [0.3, 0.6, 0.3],
                roughness: 0.85,
                opacity: 0.7,
                alpha_mask: 0,
            },
        ];
        let mut tris = Vec::new();
        let mut mats = Vec::new();
        push_real_meshes(&mut tris, &mut mats, &meshes);
        assert_eq!(tris.len(), 2, "zero-area and NaN triangles must be dropped");
        for t in &tris {
            let n = Vec3::new(t.normal[0], t.normal[1], t.normal[2]);
            assert!(
                (n.length() - 1.0).abs() <= 1e-3,
                "normal must be unit length within 1e-3, got {n:?}"
            );
            assert_eq!(t.normal[3], 0.0, "normal[3] must remain 0.0");
            assert_eq!(t.kind(), KIND_REAL_MESH, "kind must be stored in a[3]");
        }
    }

    #[test]
    fn frustum_build_caps_triangles_safely_at_extreme_ray_length() {
        let flat = |_x: f32, _z: f32| 0.0f32;
        let mut tris = Vec::new();
        let mut mats = Vec::new();
        let eye = Vec3::new(0.0, 20.0, 0.0);
        let frustum = Frustum::from_view_projection(glam::Mat4::IDENTITY);
        let cfg = HarvestConfig::default();
        push_terrain_frustum(
            &mut tris, &mut mats, eye, &frustum, 64_000.0, 2.0, cfg, &flat,
        );
        assert!(
            tris.len() <= MAX_SCENE_TRIANGLES,
            "extreme ray_length produced {} triangles (cap {})",
            tris.len(),
            MAX_SCENE_TRIANGLES
        );
        assert!(
            tris.len() > 1000,
            "terrain should still cover visible range"
        );
    }

    #[test]
    fn terrain_frustum_valley_road_has_no_elevated_bridge_over_edges() {
        // V-shaped road valley running along x = 90 between two steep hills.
        // At dist ~80u (LOD step 4u), cell [88..92] spans both hills; the
        // 8-triangle star must pin the North/South edge midpoints (x = 90)
        // to the road floor instead of bridging across at hill height.
        let valley = |x: f32, _z: f32| -> f32 { ((x - 90.0).abs() * 1.5).min(12.0) };
        let mut tris = Vec::new();
        let mut mats = Vec::new();
        let eye = Vec3::new(0.0, 10.0, 0.0);
        let frustum = Frustum::from_view_projection(glam::Mat4::IDENTITY);
        let cfg = HarvestConfig::default();
        push_terrain_frustum(
            &mut tris, &mut mats, eye, &frustum, 160.0, 2.0, cfg, &valley,
        );
        // Check right on a coarse cell boundary (z = 0, 4, 8) at road center x = 90.
        for z in [0.0f32, 4.0, 8.0, 12.0] {
            let sampled = sample_terrain_tris_height(&tris, 90.0, z)
                .expect("valley road point must be covered by terrain triangles");
            let expected = valley(90.0, z);
            assert!(
                (sampled - expected).abs() < 0.1,
                "valley road at (90, {z}) had elevated bridge: sampled={sampled}, expected={expected}"
            );
        }
    }

    #[test]
    fn terrain_frustum_slopes_have_no_step_cracks_between_adjacent_cells() {
        let mut tris = Vec::new();
        let mut mats = Vec::new();
        let frustum = Frustum::from_view_projection(Mat4::IDENTITY);
        let config = HarvestConfig::default();
        let ground = |x: f32, z: f32| -> f32 {
            (x * 0.03).sin() * 20.0 + (z * 0.025).cos() * 15.0 + 0.002 * x * x
        };
        push_terrain_frustum(
            &mut tris,
            &mut mats,
            Vec3::new(0.0, 20.0, 0.0),
            &frustum,
            256.0,
            2.0,
            config,
            &ground,
        );
        assert!(!tris.is_empty());
        for t in &tris {
            for v in [t.a, t.b, t.c] {
                let expected = ground(v[0], v[2]);
                assert!(
                    (v[1] - expected).abs() < 1e-3,
                    "terrain vertex ({}, {}, {}) detached from ground {expected} (step crack!)",
                    v[0],
                    v[1],
                    v[2]
                );
            }
        }
    }
    #[test]
    fn invalidate_signals_a_detached_scene_builder_to_stop() {
        let mut harvester = Harvester::new();
        let cancel = std::sync::Arc::new(AtomicBool::new(false));
        harvester.pending_bg_cancel = Some(std::sync::Arc::clone(&cancel));

        harvester.invalidate();

        assert!(cancel.load(Ordering::Relaxed));
        assert!(harvester.pending_bg_cancel.is_none());
        assert!(harvester.pending_bg.is_none());
    }

    #[test]
    fn dropping_harvester_signals_a_detached_scene_builder_to_stop() {
        let cancel = std::sync::Arc::new(AtomicBool::new(false));
        {
            let mut harvester = Harvester::new();
            harvester.pending_bg_cancel = Some(std::sync::Arc::clone(&cancel));
        }
        assert!(cancel.load(Ordering::Relaxed));
    }

    #[test]
    fn shader_prewarm_time_is_carried_into_only_the_first_scene_build() {
        let prewarmed = BuildTimings {
            shader_compile_ms: 6.25,
            ..BuildTimings::default()
        };
        assert_eq!(shader_time_carried_into_new_build(&prewarmed), 6.25);

        let later = BuildTimings {
            build_id: 2,
            shader_compile_ms: 6.25,
            ..BuildTimings::default()
        };
        assert_eq!(shader_time_carried_into_new_build(&later), 0.0);
    }

    #[test]
    fn pipeline_prewarm_time_is_carried_into_only_the_first_scene_build() {
        let prewarmed = BuildTimings {
            pipeline_prewarm_ms: 80.0,
            ..BuildTimings::default()
        };
        assert_eq!(pipeline_prewarm_time_carried_into_new_build(&prewarmed), 80.0);

        let later = BuildTimings {
            build_id: 2,
            pipeline_prewarm_ms: 80.0,
            ..BuildTimings::default()
        };
        assert_eq!(pipeline_prewarm_time_carried_into_new_build(&later), 0.0);
    }

    #[test]
    fn shader_module_timing_updates_an_already_published_build() {
        let mut timings = BuildTimings {
            cpu_build_ms: 20.0,
            ..BuildTimings::default()
        };
        add_shader_compile_ms(&mut timings, 3.5);
        add_shader_compile_ms(&mut timings, 1.5);
        assert_eq!(timings.shader_compile_ms, 5.0);
        // Shader time is a nested diagnostic inside the pipeline prewarm
        // duration, so it must not inflate the aggregate a second time.
        assert_eq!(aggregate_build_work_ms(&timings), 20.0);

        timings.pipeline_prewarm_ms = 12.0;
        assert_eq!(aggregate_build_work_ms(&timings), 32.0);
    }

    #[test]
    fn build_timing_log_replaces_rows_and_keeps_a_bounded_recent_history() {
        let previous = "build=1 old\nbuild=2 old\nbuild=3 old\n";
        let updated = updated_build_timing_log(previous, "build=2 ", "build=2 new", 3);
        assert_eq!(updated, "build=1 old\nbuild=3 old\nbuild=2 new\n");

        let next = updated_build_timing_log(&updated, "build=4 ", "build=4 new", 3);
        assert_eq!(next, "build=3 old\nbuild=2 new\nbuild=4 new\n");
        assert_eq!(next.lines().count(), 3);
    }

    #[test]
    fn view_direction_sector_is_stable_inside_a_cell_and_changes_at_boundaries() {
        let direction = |yaw: f32, pitch: f32| {
            Vec3::new(
                yaw.sin() * pitch.cos(),
                pitch.sin(),
                yaw.cos() * pitch.cos(),
            )
        };
        let sector = view_direction_sector(direction(0.0, 0.0));
        assert_eq!(sector, view_direction_sector(direction(0.08, 0.08)));
        assert_ne!(sector, view_direction_sector(direction(0.25, 0.0)));
        assert_ne!(sector, view_direction_sector(direction(0.0, 0.25)));
        assert_eq!(
            view_direction_sector(direction(-0.01, 0.0)),
            view_direction_sector(direction(std::f32::consts::TAU - 0.01, 0.0))
        );
    }

    #[test]
    fn build_work_total_does_not_count_near_pass_twice() {
        let timings = BuildTimings {
            cpu_build_ms: 25.0,
            near_pass_ms: 7.0,
            gpu_upload_ms: 3.0,
            pipeline_prewarm_ms: 2.0,
            dxr_blas_tlas_ms: 4.0,
            dxr_pso_compile_ms: 5.0,
            dxr_resources_ms: 6.0,
            ..BuildTimings::default()
        };
        assert_eq!(aggregate_build_work_ms(&timings), 45.0);
    }
}

#[cfg(test)]
mod resident_mesh_budget_tests {
    use super::*;

    #[test]
    fn terrain_budget_reserves_all_resident_meshes_before_generation() {
        let (terrain, pages, proxies) = harvest_triangle_budgets(1_000, 300, 400);
        assert_eq!(proxies, 100);
        assert_eq!(pages, 250);
        assert_eq!(terrain, 350);
        assert_eq!(300 + pages + terrain + proxies, 1_000);
    }

    #[test]
    fn resident_meshes_over_the_scene_cap_leave_no_terrain_or_page_budget() {
        let (terrain, pages, proxies) = harvest_triangle_budgets(1_000, 1_200, 500);
        assert_eq!((terrain, pages, proxies), (0, 0, 100));
    }
}
