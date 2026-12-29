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
use std::sync::atomic::{AtomicBool, Ordering};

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
/// Scene-build quotas protect each occluder class. Page meshes can use the
/// full non-tree/non-terrain allowance when no placement proxies are supplied;
/// a proxy reserve is taken only for callers that actually pass proxies.
const MAX_PAGE_OCCLUDER_TRIANGLES: usize = 820_000;
const MAX_TREE_OCCLUDER_TRIANGLES: usize = 160_000;
const MAX_TERRAIN_OCCLUDER_TRIANGLES: usize = 220_000;
const MAX_INSTANCE_PROXY_TRIANGLES: usize = 140_000;

fn page_occluder_triangle_budget(
    requested: usize,
    already_harvested: usize,
    proxy_reserve: usize,
) -> usize {
    requested.min(MAX_PAGE_OCCLUDER_TRIANGLES).min(
        MAX_SCENE_TRIANGLES
            .saturating_sub(already_harvested)
            .saturating_sub(MAX_TERRAIN_OCCLUDER_TRIANGLES)
            .saturating_sub(proxy_reserve.min(MAX_INSTANCE_PROXY_TRIANGLES)),
    )
}

fn instance_proxy_triangle_budget(already_harvested: usize) -> usize {
    MAX_SCENE_TRIANGLES
        .saturating_sub(already_harvested)
        .min(MAX_INSTANCE_PROXY_TRIANGLES)
}

/// Conservative upper bound for the background builder's triangle allocation.
/// Unlike a fixed half-million-entry reservation, this scales with the actual
/// resident page/mesh inputs while still reserving every category's full quota
/// before conversion starts (so the hot append loops do not repeatedly grow).
fn scene_triangle_capacity_hint(
    real_mesh_triangles: usize,
    page_candidates: usize,
    page_budget: usize,
    has_terrain: bool,
    has_instances: bool,
) -> usize {
    let page_triangles = page_candidates.min(page_budget);
    let terrain_triangles = if has_terrain {
        MAX_TERRAIN_OCCLUDER_TRIANGLES
    } else {
        0
    };
    let proxy_triangles = if has_instances {
        MAX_INSTANCE_PROXY_TRIANGLES
    } else {
        0
    };
    real_mesh_triangles
        .saturating_add(page_triangles)
        .saturating_add(terrain_triangles)
        .saturating_add(proxy_triangles)
        .min(MAX_SCENE_TRIANGLES)
}

/// Alpha-cutout and blended cards are useful secondary occluders, but solid
/// page faces must claim the finite page budget first so a dense canopy cannot
/// remove the building behind it from the shared shaft BVH.
fn page_triangle_is_solid_occluder(triangle: &crate::world_objects::RtMeshTriangle) -> bool {
    triangle.alpha_mask == 0 && triangle.opacity.is_finite() && triangle.opacity >= 0.99
}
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

struct BgBuildResult {
    sig: Signature,
    eye: Vec3,
    far_bucket: u32,
    terrain_generation: u64,
    content_hash: u64,
    config: HarvestConfig,
    scene: std::sync::Arc<SceneGeometry>,
    triangles: usize,
    instances: usize,
    note: Option<String>,
}

fn harvest_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

/// Keep an in-flight scene build only when it targets the exact requested snapshot.
#[inline]
fn pending_build_matches(pending: Option<Signature>, requested: Signature) -> bool {
    pending == Some(requested)
}

/// Bounded cache of page-local world-space mesh records. Page triangle Arcs are
/// immutable and retained by each entry, making their allocation address a safe
/// identity key even if the world streams other pages in and out.
const MAX_CACHED_PAGE_GEOMETRY_TRIANGLES: usize = 196_608;

#[derive(Clone)]
struct CachedPageData {
    converted: std::sync::Arc<[MeshTriangle]>,
    triangle_bounds_xz: std::sync::Arc<[[f32; 4]]>,
    solid_occluders: std::sync::Arc<[bool]>,
}

struct CachedPageGeometry {
    // Keep the source allocation alive so its pointer identity cannot be reused.
    _source: std::sync::Arc<[crate::world_objects::RtMeshTriangle]>,
    // Zero is the null link; non-empty Arc allocations have non-null addresses.
    lru_prev: usize,
    lru_next: usize,
    converted: std::sync::Arc<[MeshTriangle]>,
    triangle_bounds_xz: std::sync::Arc<[[f32; 4]]>,
    solid_occluders: std::sync::Arc<[bool]>,
    /// Horizontal bounds let later builds reject an entire immutable page
    /// without walking its triangle records one by one.
    bounds_xz: [f32; 4],
}

struct CachedPageBounds {
    // Retain the source allocation so this pointer key cannot be recycled.
    // Weak ownership avoids pinning very large page allocations merely for
    // broad-phase metadata; pointer reuse is checked before every hit.
    source: std::sync::Weak<[crate::world_objects::RtMeshTriangle]>,
    bounds_xz: [f32; 4],
    // Zero is the null link; non-empty Arc allocations have non-null addresses.
    lru_prev: usize,
    lru_next: usize,
}

struct PageGeometryCache {
    entries: std::collections::HashMap<usize, CachedPageGeometry>,
    cached_triangles: usize,
    geometry_lru_head: Option<usize>,
    geometry_lru_tail: Option<usize>,
    max_triangles: usize,
    // Oversized pages bypass converted geometry, but their whole-page bounds
    // are still worth caching. This metadata cache is capped independently.
    bounds_only: std::collections::HashMap<usize, CachedPageBounds>,
    bounds_lru_head: Option<usize>,
    bounds_lru_tail: Option<usize>,
    max_bounds_pages: usize,
}

impl Default for PageGeometryCache {
    fn default() -> Self {
        Self {
            entries: std::collections::HashMap::new(),
            cached_triangles: 0,
            geometry_lru_head: None,
            geometry_lru_tail: None,
            max_triangles: MAX_CACHED_PAGE_GEOMETRY_TRIANGLES,
            bounds_only: std::collections::HashMap::new(),
            bounds_lru_head: None,
            bounds_lru_tail: None,
            max_bounds_pages: 2048,
        }
    }
}

impl PageGeometryCache {
    /// Move an existing converted-page entry to the newest end of its LRU list.
    /// All operations touch only the entry and its two neighbours.
    fn touch_geometry(&mut self, key: usize) {
        let (prev, next) = match self.entries.get(&key) {
            Some(entry) if self.geometry_lru_tail != Some(key) => (entry.lru_prev, entry.lru_next),
            _ => return,
        };
        if prev != 0 {
            if let Some(entry) = self.entries.get_mut(&prev) {
                entry.lru_next = next;
            }
        } else {
            self.geometry_lru_head = (next != 0).then_some(next);
        }
        if next != 0 {
            if let Some(entry) = self.entries.get_mut(&next) {
                entry.lru_prev = prev;
            }
        }
        let old_tail = self.geometry_lru_tail.unwrap_or(0);
        if old_tail != 0 {
            if let Some(entry) = self.entries.get_mut(&old_tail) {
                entry.lru_next = key;
            }
        } else {
            self.geometry_lru_head = Some(key);
        }
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.lru_prev = old_tail;
            entry.lru_next = 0;
        }
        self.geometry_lru_tail = Some(key);
    }

    fn unlink_geometry(&mut self, key: usize) {
        let Some((prev, next)) = self
            .entries
            .get(&key)
            .map(|entry| (entry.lru_prev, entry.lru_next))
        else {
            return;
        };
        if prev != 0 {
            if let Some(entry) = self.entries.get_mut(&prev) {
                entry.lru_next = next;
            }
        } else {
            self.geometry_lru_head = (next != 0).then_some(next);
        }
        if next != 0 {
            if let Some(entry) = self.entries.get_mut(&next) {
                entry.lru_prev = prev;
            }
        } else {
            self.geometry_lru_tail = (prev != 0).then_some(prev);
        }
    }

    fn link_geometry_newest(&mut self, key: usize) {
        let old_tail = self.geometry_lru_tail.unwrap_or(0);
        if old_tail != 0 {
            if let Some(entry) = self.entries.get_mut(&old_tail) {
                entry.lru_next = key;
            }
        } else {
            self.geometry_lru_head = Some(key);
        }
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.lru_prev = old_tail;
            entry.lru_next = 0;
        }
        self.geometry_lru_tail = Some(key);
    }

    fn touch_bounds(&mut self, key: usize) {
        let (prev, next) = match self.bounds_only.get(&key) {
            Some(entry) if self.bounds_lru_tail != Some(key) => (entry.lru_prev, entry.lru_next),
            _ => return,
        };
        if prev != 0 {
            if let Some(entry) = self.bounds_only.get_mut(&prev) {
                entry.lru_next = next;
            }
        } else {
            self.bounds_lru_head = (next != 0).then_some(next);
        }
        if next != 0 {
            if let Some(entry) = self.bounds_only.get_mut(&next) {
                entry.lru_prev = prev;
            }
        }
        let old_tail = self.bounds_lru_tail.unwrap_or(0);
        if old_tail != 0 {
            if let Some(entry) = self.bounds_only.get_mut(&old_tail) {
                entry.lru_next = key;
            }
        } else {
            self.bounds_lru_head = Some(key);
        }
        if let Some(entry) = self.bounds_only.get_mut(&key) {
            entry.lru_prev = old_tail;
            entry.lru_next = 0;
        }
        self.bounds_lru_tail = Some(key);
    }

    fn unlink_bounds(&mut self, key: usize) {
        let Some((prev, next)) = self
            .bounds_only
            .get(&key)
            .map(|entry| (entry.lru_prev, entry.lru_next))
        else {
            return;
        };
        if prev != 0 {
            if let Some(entry) = self.bounds_only.get_mut(&prev) {
                entry.lru_next = next;
            }
        } else {
            self.bounds_lru_head = (next != 0).then_some(next);
        }
        if next != 0 {
            if let Some(entry) = self.bounds_only.get_mut(&next) {
                entry.lru_prev = prev;
            }
        } else {
            self.bounds_lru_tail = (prev != 0).then_some(prev);
        }
    }

    fn link_bounds_newest(&mut self, key: usize) {
        let old_tail = self.bounds_lru_tail.unwrap_or(0);
        if old_tail != 0 {
            if let Some(entry) = self.bounds_only.get_mut(&old_tail) {
                entry.lru_next = key;
            }
        } else {
            self.bounds_lru_head = Some(key);
        }
        if let Some(entry) = self.bounds_only.get_mut(&key) {
            entry.lru_prev = old_tail;
            entry.lru_next = 0;
        }
        self.bounds_lru_tail = Some(key);
    }

    fn with_capacity(max_triangles: usize) -> Self {
        Self {
            max_triangles,
            ..Self::default()
        }
    }

    /// Return cached horizontal bounds for an immutable page and refresh its
    /// recency. This makes page-level frustum rejection O(1) on subsequent
    /// scene builds instead of rescanning every triangle.
    fn cached_bounds_xz(
        &mut self,
        source: &std::sync::Arc<[crate::world_objects::RtMeshTriangle]>,
    ) -> Option<[f32; 4]> {
        let key =
            std::sync::Arc::as_ptr(source) as *const crate::world_objects::RtMeshTriangle as usize;
        // Broad-phase lookups refresh recency too: repeatedly visible pages
        // should remain hot even when their triangles are currently culled.
        if self.entries.contains_key(&key) {
            self.touch_geometry(key);
            return self.entries.get(&key).map(|entry| entry.bounds_xz);
        }
        let cached = self.bounds_only.get(&key).and_then(|entry| {
            entry
                .source
                .upgrade()
                .filter(|cached| std::sync::Arc::ptr_eq(cached, source))
                .map(|_| entry.bounds_xz)
        });
        if cached.is_some() {
            self.touch_bounds(key);
        } else if self.bounds_only.contains_key(&key) {
            self.unlink_bounds(key);
            self.bounds_only.remove(&key);
        }
        cached
    }

    /// Retain only the broad-phase bounds for an oversized immutable page.
    /// The separate page-count cap prevents metadata growth from bypassing the
    /// converted-geometry triangle budget.
    fn remember_bounds_only(
        &mut self,
        source: std::sync::Arc<[crate::world_objects::RtMeshTriangle]>,
    ) -> [f32; 4] {
        let key =
            std::sync::Arc::as_ptr(&source) as *const crate::world_objects::RtMeshTriangle as usize;
        if let Some(bounds) = self.bounds_only.get(&key).and_then(|entry| {
            entry
                .source
                .upgrade()
                .filter(|cached| std::sync::Arc::ptr_eq(cached, &source))
                .map(|_| entry.bounds_xz)
        }) {
            self.touch_bounds(key);
            return bounds;
        }
        if self.bounds_only.contains_key(&key) {
            self.unlink_bounds(key);
            self.bounds_only.remove(&key);
        }
        let mut bounds = [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        for triangle in source.iter() {
            bounds[0] = bounds[0].min(triangle.a[0].min(triangle.b[0]).min(triangle.c[0]));
            bounds[1] = bounds[1].max(triangle.a[0].max(triangle.b[0]).max(triangle.c[0]));
            bounds[2] = bounds[2].min(triangle.a[2].min(triangle.b[2]).min(triangle.c[2]));
            bounds[3] = bounds[3].max(triangle.a[2].max(triangle.b[2]).max(triangle.c[2]));
        }
        while self.bounds_only.len() >= self.max_bounds_pages && self.max_bounds_pages > 0 {
            let Some(oldest) = self.bounds_lru_head else {
                break;
            };
            self.unlink_bounds(oldest);
            self.bounds_only.remove(&oldest);
        }
        if self.max_bounds_pages > 0 {
            self.bounds_only.insert(
                key,
                CachedPageBounds {
                    source: std::sync::Arc::downgrade(&source),
                    bounds_xz: bounds,
                    lru_prev: 0,
                    lru_next: 0,
                },
            );
            self.link_bounds_newest(key);
        }
        bounds
    }

    /// Return cached converted geometry for a page, or populate it on first use.
    /// Oversized pages bypass the cache rather than exceeding its memory budget.
    fn get_or_convert(
        &mut self,
        source: std::sync::Arc<[crate::world_objects::RtMeshTriangle]>,
    ) -> (Option<CachedPageData>, bool) {
        if source.is_empty() {
            return (None, false);
        }
        if source.len() > self.max_triangles || self.max_triangles == 0 {
            self.remember_bounds_only(source);
            return (None, false);
        }
        let key =
            std::sync::Arc::as_ptr(&source) as *const crate::world_objects::RtMeshTriangle as usize;
        if self.entries.contains_key(&key) {
            self.touch_geometry(key);
            let entry = self.entries.get(&key).expect("page cache entry exists");
            return (
                Some(CachedPageData {
                    converted: std::sync::Arc::clone(&entry.converted),
                    triangle_bounds_xz: std::sync::Arc::clone(&entry.triangle_bounds_xz),
                    solid_occluders: std::sync::Arc::clone(&entry.solid_occluders),
                }),
                true,
            );
        }
        let mut bounds_xz = [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        let mut triangle_bounds_xz = Vec::with_capacity(source.len());
        let mut solid_occluders = Vec::with_capacity(source.len());
        let converted: std::sync::Arc<[MeshTriangle]> = source
            .iter()
            .map(|triangle| {
                let min_x = triangle.a[0].min(triangle.b[0]).min(triangle.c[0]);
                let max_x = triangle.a[0].max(triangle.b[0]).max(triangle.c[0]);
                let min_z = triangle.a[2].min(triangle.b[2]).min(triangle.c[2]);
                let max_z = triangle.a[2].max(triangle.b[2]).max(triangle.c[2]);
                bounds_xz[0] = bounds_xz[0].min(min_x);
                bounds_xz[1] = bounds_xz[1].max(max_x);
                bounds_xz[2] = bounds_xz[2].min(min_z);
                bounds_xz[3] = bounds_xz[3].max(max_z);
                triangle_bounds_xz.push([min_x, max_x, min_z, max_z]);
                solid_occluders.push(page_triangle_is_solid_occluder(triangle));
                page_triangle_to_mesh(triangle)
            })
            .collect::<Vec<_>>()
            .into();
        let triangle_bounds_xz: std::sync::Arc<[[f32; 4]]> = triangle_bounds_xz.into();
        let solid_occluders: std::sync::Arc<[bool]> = solid_occluders.into();
        while self.cached_triangles.saturating_add(converted.len()) > self.max_triangles {
            let Some(oldest) = self.geometry_lru_head else {
                break;
            };
            self.unlink_geometry(oldest);
            if let Some(removed) = self.entries.remove(&oldest) {
                self.cached_triangles = self
                    .cached_triangles
                    .saturating_sub(removed.converted.len());
            }
        }
        self.cached_triangles = self.cached_triangles.saturating_add(converted.len());
        self.entries.insert(
            key,
            CachedPageGeometry {
                _source: source,
                lru_prev: 0,
                lru_next: 0,
                converted: std::sync::Arc::clone(&converted),
                triangle_bounds_xz: std::sync::Arc::clone(&triangle_bounds_xz),
                solid_occluders: std::sync::Arc::clone(&solid_occluders),
                bounds_xz,
            },
        );
        self.link_geometry_newest(key);
        (
            Some(CachedPageData {
                converted,
                triangle_bounds_xz,
                solid_occluders,
            }),
            false,
        )
    }
}

#[inline]
fn page_triangle_to_mesh(t: &crate::world_objects::RtMeshTriangle) -> MeshTriangle {
    MeshTriangle {
        a: Vec3::from_array(t.a),
        b: Vec3::from_array(t.b),
        c: Vec3::from_array(t.c),
        normal: Vec3::from_array(t.normal),
        albedo: t.albedo,
        roughness: 0.72,
        opacity: t.opacity,
        alpha_mask: t.alpha_mask,
    }
}

/// Builds and caches the ray scene.
#[derive(Default)]
pub struct Harvester {
    cached: Option<(Signature, std::sync::Arc<SceneGeometry>)>,
    /// Reuses converted immutable page geometry across camera/content rebuilds.
    page_geometry_cache: std::sync::Arc<std::sync::Mutex<PageGeometryCache>>,
    last_build_eye: Option<Vec3>,
    last_build_far_bucket: u32,
    last_build_terrain_gen: u64,
    last_build_content_hash: u64,
    last_build_config: Option<HarvestConfig>,
    pending_bg: Option<std::sync::mpsc::Receiver<BgBuildResult>>,
    /// Signature of the request currently owned by the background worker.
    /// A newer request cancels and replaces stale work instead of waiting for
    /// an obsolete camera/content snapshot to finish first.
    pending_bg_sig: Option<Signature>,
    /// Cooperative stop flag for the detached builder. Dropping the receiver
    /// alone does not stop its CPU work.
    pending_bg_cancel: Option<std::sync::Arc<AtomicBool>>,
    last_build_finished: Option<std::time::Instant>,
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
        if let Some((cached, scene)) = &self.cached {
            if *cached == signature {
                return scene.clone();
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
        scene
    }

    /// Whether the frustum ray scene needs to be rebuilt based on hysteresis
    /// (`>= max(256, 0.25 * view_distance)` horizontal camera travel) or world
    /// content/config changes.
    pub fn needs_frustum_rebuild(
        &self,
        config: HarvestConfig,
        eye: Vec3,
        view_forward: Vec3,
        view_distance: f32,
        terrain_generation: u64,
        content_hash: u64,
    ) -> bool {
        let Some((cached_signature, _)) = self.cached.as_ref() else {
            return true;
        };
        // A changed view-facing leaf orientation is a correctness invalidation,
        // not camera-movement churn. It must bypass the post-build cooldown.
        if cached_signature.frustum_key != frustum_view_key(view_forward, view_distance) {
            return true;
        }
        let far_bucket = (view_distance / 128.0).round() as u32;
        // World/config changes are correctness invalidations, not camera-motion
        // churn. Never hide newly streamed pages or terrain behind the movement
        // cooldown; only apply hysteresis after the content keys match.
        if self.last_build_config != Some(config)
            || self.last_build_terrain_gen != terrain_generation
            || self.last_build_content_hash != content_hash
            || self.last_build_far_bucket != far_bucket
        {
            return true;
        }
        if let Some(t) = self.last_build_finished {
            if t.elapsed() < std::time::Duration::from_millis(1500) {
                return false;
            }
        }
        match self.last_build_eye {
            Some(last) => {
                let dist = (eye.x - last.x).hypot(eye.z - last.z);
                dist >= rebuild_distance_threshold(view_distance)
            }
            None => true,
        }
    }

    /// Fast-path cache check for [`Self::scene_frustum`].
    #[allow(clippy::too_many_arguments)]
    pub fn cached_if_unchanged_frustum(
        &self,
        config: HarvestConfig,
        eye: Vec3,
        view_forward: Vec3,
        view_distance: f32,
        terrain_generation: u64,
        content_hash: u64,
    ) -> Option<std::sync::Arc<SceneGeometry>> {
        if self.needs_frustum_rebuild(
            config,
            eye,
            view_forward,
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
                self.pending_bg = None;
                self.pending_bg_cancel = None;
                self.pending_bg_sig = None;
                self.triangles = result.triangles;
                self.instances = result.instances;
                self.note = result.note;
                self.last_build_eye = Some(result.eye);
                self.last_build_far_bucket = result.far_bucket;
                self.last_build_terrain_gen = result.terrain_generation;
                self.last_build_content_hash = result.content_hash;
                self.last_build_config = Some(result.config);
                self.last_build_finished = Some(std::time::Instant::now());
                self.cached = Some((result.sig, result.scene.clone()));
                Some(result.scene)
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => None,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.pending_bg = None;
                self.pending_bg_cancel = None;
                self.pending_bg_sig = None;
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
        ground: Option<Box<dyn Fn(f32, f32) -> f32 + Send>>,
        page_tris: Vec<std::sync::Arc<[crate::world_objects::RtMeshTriangle]>>,
        page_tri_budget: usize,
        mut real_meshes: Vec<MeshTriangle>,
        instances: Vec<InstanceProxy>,
        _water: Vec<WaterSurface>,
        tree_species: std::sync::Arc<[crate::far_trees_gpu::RtTreeSpecies]>,
        tree_harvest: TreeHarvestConfig,
        skip_cpu_bvh: bool,
    ) {
        let sig = frustum_signature(
            config,
            eye,
            view_forward,
            view_distance,
            terrain_generation,
            content_hash,
        );
        // Do not let a slow, obsolete build monopolize the worker slot. If the
        // requested scene changed while a build was running, cooperatively
        // cancel that snapshot and immediately launch the newer one. Identical
        // requests still share the in-flight build and allocate no extra work.
        if self.pending_bg.is_some() {
            if pending_build_matches(self.pending_bg_sig, sig) {
                return;
            }
            if let Some(cancel) = self.pending_bg_cancel.take() {
                cancel.store(true, Ordering::Relaxed);
            }
            self.pending_bg = None;
            self.pending_bg_sig = None;
        }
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

        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let page_geometry_cache = std::sync::Arc::clone(&self.page_geometry_cache);
        let cancel = std::sync::Arc::new(AtomicBool::new(false));
        let worker_cancel = std::sync::Arc::clone(&cancel);
        let spawn = std::thread::Builder::new()
            .name("raywatcher-bvh".to_string())
            .spawn(move || {
                if worker_cancel.load(Ordering::Relaxed) {
                    return;
                }
                // Reserve the bounded amount this resident set can actually
                // contribute. The old fixed 512k reservation allocated ~32 MB
                // even for small scenes; page/terrain/proxy quotas provide a
                // conservative upper bound without sacrificing append efficiency.
                let page_candidate_triangles = page_tris
                    .iter()
                    .fold(0usize, |total, page| total.saturating_add(page.len()));
                let triangle_capacity = scene_triangle_capacity_hint(
                    real_meshes.len(),
                    page_candidate_triangles,
                    page_tri_budget,
                    ground.is_some(),
                    !instances.is_empty(),
                );
                let mut triangles = Vec::with_capacity(triangle_capacity);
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
                    crate::far_trees_gpu::harvest_rt_tree_species_cancellable(
                        tree_species.as_ref(),
                        tree_harvest.eye,
                        tree_harvest.view_direction,
                        tree_harvest.max_distance,
                        tree_harvest.lod_scale,
                        tree_harvest.triangle_budget.min(MAX_TREE_OCCLUDER_TRIANGLES),
                        &mut tree_tris,
                        Some(worker_cancel.as_ref()),
                    );
                if worker_cancel.load(Ordering::Relaxed) {
                    return;
                }
                real_meshes.reserve(tree_tris.len());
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
                // Building/page triangles are selected before terrain is emitted.
                // The budget reserves explicit headroom for both nearby buildings
                // and the later ground mesh, instead of letting dense terrain consume
                // the space that should have held solid architecture.
                // The 2048-unit light-map square has a 1448-unit diagonal
                // radius; include its corners in the page-triangle cull.
                let cull_r = far.clamp(512.0, 1448.2);
                let min_x = eye.x - cull_r;
                let max_x = eye.x + cull_r;
                let min_z = eye.z - cull_r;
                let max_z = eye.z + cull_r;
                let tree_and_other_mesh_tris = real_meshes.len();
                let proxy_reserve = if instances.is_empty() {
                    0
                } else {
                    MAX_INSTANCE_PROXY_TRIANGLES
                };
                let eff_page_budget = page_occluder_triangle_budget(
                    page_tri_budget,
                    tree_and_other_mesh_tris,
                    proxy_reserve,
                );
                let mut page_added = 0usize;
                let mut page_added_solid = 0usize;
                // Classify and frustum-square cull page triangles in one scan.
                // Solid faces are appended immediately; secondary foliage/cutout
                // candidates are kept as borrowed references so they can be
                // appended afterward without copying triangle records or
                // rescanning every resident page. This preserves the original
                // solid-first, nearest-page-first selection and the same budget.
                let mut secondary_page_tris: Vec<(usize, usize)> =
                    Vec::with_capacity(eff_page_budget.min(page_candidate_triangles).min(65_536));
                // Convert/cache only pages the existing solid-first selection
                // actually reaches. Keep the lock local to this single worker;
                // page data is immutable and the render thread never waits on it.
                let mut page_meshes: Vec<Option<CachedPageData>> =
                    vec![None; page_tris.len()];
                let mut page_cache = page_geometry_cache.lock().unwrap_or_else(|p| p.into_inner());
                let mut page_cache_hits = 0usize;
                let mut page_cache_misses = 0usize;
                let mut page_bounds_culled = 0usize;
                // Bound the converted pages retained by this build as well as
                // the persistent LRU. Evicted entries may still be referenced by
                // this worker until its secondary-triangle pass completes.
                let mut worker_cached_triangles = 0usize;
                let page_scan_started = std::time::Instant::now();
                'pages: for (page_index, tris) in page_tris.iter().enumerate() {
                    if page_added >= eff_page_budget {
                        break;
                    }
                    // Cached page bounds and per-triangle culling metadata are
                    // immutable. A whole-page miss still falls back to the
                    // original triangle scan on first use.
                    if page_cache.cached_bounds_xz(tris).is_some_and(
                        |bounds| bounds[1] < min_x
                            || bounds[0] > max_x
                            || bounds[3] < min_z
                            || bounds[2] > max_z,
                    ) {
                        page_bounds_culled += 1;
                        continue;
                    }
                    let (converted, hit) = if worker_cached_triangles
                        .saturating_add(tris.len())
                        <= MAX_CACHED_PAGE_GEOMETRY_TRIANGLES
                    {
                        let result = page_cache.get_or_convert(std::sync::Arc::clone(tris));
                        if result.0.is_some() {
                            worker_cached_triangles += tris.len();
                        }
                        result
                    } else {
                        (None, false)
                    };
                    if hit {
                        page_cache_hits += 1;
                    } else if converted.is_some() {
                        page_cache_misses += 1;
                    }
                    page_meshes[page_index] = converted;
                    let cached_page = page_meshes[page_index].as_ref();
                    if worker_cancel.load(Ordering::Relaxed) {
                        return;
                    }
                    if tris.is_empty() {
                        break;
                    }
                    for triangle_index in 0..tris.len() {
                        if triangle_index & 0x3ff == 0
                            && worker_cancel.load(Ordering::Relaxed)
                        {
                            return;
                        }
                        if page_added >= eff_page_budget {
                            break 'pages;
                        }
                        let (t_min_x, t_max_x, t_min_z, t_max_z) =
                            if let Some(page) = cached_page {
                                let bounds = page.triangle_bounds_xz[triangle_index];
                                (bounds[0], bounds[1], bounds[2], bounds[3])
                            } else {
                                let triangle = &tris[triangle_index];
                                (
                                    triangle.a[0].min(triangle.b[0]).min(triangle.c[0]),
                                    triangle.a[0].max(triangle.b[0]).max(triangle.c[0]),
                                    triangle.a[2].min(triangle.b[2]).min(triangle.c[2]),
                                    triangle.a[2].max(triangle.b[2]).max(triangle.c[2]),
                                )
                            };
                        if t_max_x < min_x || t_min_x > max_x
                            || t_max_z < min_z || t_min_z > max_z
                        {
                            continue;
                        }
                        let is_solid = cached_page
                            .map(|page| page.solid_occluders[triangle_index])
                            .unwrap_or_else(|| {
                                page_triangle_is_solid_occluder(&tris[triangle_index])
                            });
                        if is_solid {
                            if page_added < eff_page_budget {
                                let mesh = cached_page
                                    .map(|page| page.converted[triangle_index])
                                    .unwrap_or_else(|| {
                                        page_triangle_to_mesh(&tris[triangle_index])
                                    });
                                real_meshes.push(mesh);
                                page_added += 1;
                                page_added_solid += 1;
                            }
                        } else if secondary_page_tris.len() < eff_page_budget {
                            secondary_page_tris.push((page_index, triangle_index));
                        }
                    }
                }
                drop(page_cache);
                let page_scan_ms = page_scan_started.elapsed().as_secs_f64() * 1000.0;
                let page_emit_started = std::time::Instant::now();
                let secondary_budget = eff_page_budget.saturating_sub(page_added);
                for (page_index, triangle_index) in
                    secondary_page_tris.into_iter().take(secondary_budget)
                {
                    if worker_cancel.load(Ordering::Relaxed) { return; }
                    let source = &page_tris[page_index][triangle_index];
                    let mesh = page_meshes[page_index]
                        .as_ref()
                        .map(|page| page.converted[triangle_index])
                        .unwrap_or_else(|| page_triangle_to_mesh(source));
                    real_meshes.push(mesh);
                    page_added += 1;
                }
                let page_emit_ms = page_emit_started.elapsed().as_secs_f64() * 1000.0;
                let mesh_started = std::time::Instant::now();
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
                let mesh_convert_ms = mesh_started.elapsed().as_secs_f64() * 1000.0;

                // Terrain is important, but it must not evict the solid building
                // triangles just selected above. Limit this coarse occluder layer
                // to its reserved share of the scene budget.
                let terrain_started = std::time::Instant::now();
                if let Some(ground_fn) = ground {
                    let terrain_triangle_limit = triangles
                        .len()
                        .saturating_add(MAX_TERRAIN_OCCLUDER_TRIANGLES)
                        .min(MAX_SCENE_TRIANGLES);
                    let Some(lod) = push_terrain_frustum_cancellable(
                        &mut triangles,
                        &mut materials,
                        eye,
                        &frustum,
                        far,
                        base_cell.max(0.5),
                        config,
                        ground_fn.as_ref(),
                        Some(worker_cancel.as_ref()),
                        terrain_triangle_limit,
                    ) else {
                        return;
                    };
                    terrain_lod_tris = lod;
                }
                let terrain_ms = terrain_started.elapsed().as_secs_f64() * 1000.0;

                let proxy_started = std::time::Instant::now();
                let before_proxy = triangles.len();
                let proxy_triangle_budget = if instances.is_empty() {
                    0
                } else {
                    instance_proxy_triangle_budget(triangles.len())
                };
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
                let proxy_ms = proxy_started.elapsed().as_secs_f64() * 1000.0;
                if worker_cancel.load(Ordering::Relaxed) {
                    return;
                }

                if triangles.len() > MAX_SCENE_TRIANGLES {
                    triangles.truncate(MAX_SCENE_TRIANGLES);
                }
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
                if std::env::var_os("PWE_RT_DEBUG").is_some() {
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
                        "[Raywatcher] bg_build: kinds(water={k_water}, terrain_lod={k_terrain}, real_mesh={k_mesh}, tree_proxy={k_proxy}) page_tris={page_added}/{eff_page_budget} solid_page_tris={page_added_solid} page_cache_hits={page_cache_hits} page_cache_misses={page_cache_misses} page_bounds_culled={page_bounds_culled} trees(instances={real_tree_instances}, tris={real_tree_tris}, budget_skips={tree_budget_skips}, harvest_ms={tree_harvest_ms:.1}) pages(scan_ms={page_scan_ms:.1}, emit_ms={page_emit_ms:.1}) mesh(convert_ms={mesh_convert_ms:.1}) terrain_ms={terrain_ms:.1} proxy_ms={proxy_ms:.1} lod_terrain_tris=[near:{}, mid:{}, far:{}, vfar:{}] real_mesh_tris={real_mesh_tris} proxy_tris={proxy_tris} total_tris={total_tris} bvh_build_ms={bvh_ms:.2} total_ms={total_ms:.2}",
                        terrain_lod_tris[0],
                        terrain_lod_tris[1],
                        terrain_lod_tris[2],
                        terrain_lod_tris[3],
                    );
                }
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
            self.pending_bg_sig = Some(sig);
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
        if !self.needs_frustum_rebuild(
            config,
            eye,
            view_forward,
            view_distance,
            terrain_generation,
            content_hash,
        )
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
        // 1. Real mesh triangles (near-camera buildings/props with real
        //    normals and baked vertex diffuse albedo).
        let before_mesh = triangles.len();
        push_real_meshes(&mut triangles, &mut materials, real_meshes);
        let real_mesh_tris = triangles.len() - before_mesh;

        // 2. Chunked instance proxies (distant buildings/props and trees:
        //    proxies are much cheaper than full foliage/distant meshes and
        //    still cast accurate silhouettes and reflections). `max_instances`
        //    is enforced per spatial chunk with nearest instances winning.
        let before_proxy = triangles.len();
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

        // 3. Phase 1: Water sheets are excluded from the occluder BVH so they
        //    never cast phantom shadows/AO or wedges on dry ground.
        let water_quads = 0usize;

        // 4. Chunked multi-LOD terrain across the entire visible frustum out to
        //    `far`.
        let mut terrain_lod_tris = [0usize; 4];
        if let Some(ground_fn) = ground {
            terrain_lod_tris = push_terrain_frustum(
                &mut triangles,
                &mut materials,
                eye,
                &frustum,
                far,
                base_cell.max(0.5),
                config,
                ground_fn,
            );
        }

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
        self.last_build_eye = Some(eye);
        self.last_build_far_bucket = (view_distance / 128.0).round() as u32;
        self.last_build_terrain_gen = terrain_generation;
        self.last_build_content_hash = content_hash;
        self.last_build_config = Some(config);
        self.cached = Some((sig, scene.clone()));
        scene
    }

    /// Forget the cache, so the next [`Self::scene`] rebuilds.
    pub fn invalidate(&mut self) {
        self.cached = None;
        self.last_build_eye = None;
        self.last_build_config = None;
        if let Some(cancel) = self.pending_bg_cancel.take() {
            cancel.store(true, Ordering::Relaxed);
        }
        self.pending_bg = None;
        self.pending_bg_sig = None;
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
            instance.half.max_element() >= config.min_instance_size * 0.5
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

/// Quantise the view that drives SpeedTree billboard-leaf orientation. The
/// ray scene uses those view-facing leaves as shadow casters, so its cache must
/// distinguish direction changes even though terrain and placed proxies cover
/// a full 360-degree area. Two-degree bins bound the stale orientation error
/// while avoiding rebuilds for sub-pixel mouse noise.
fn frustum_view_key(view_forward: Vec3, view_distance: f32) -> u64 {
    let direction = view_forward.normalize_or_zero();
    let horizontal = direction.x.hypot(direction.z);
    let yaw_degrees = if horizontal > 1e-5 {
        direction.z.atan2(direction.x).to_degrees().rem_euclid(360.0)
    } else {
        0.0
    };
    let pitch_degrees = direction.y.clamp(-1.0, 1.0).asin().to_degrees();
    let yaw_bin = ((yaw_degrees / 2.0).round() as u64) % 180;
    let pitch_bin = (((pitch_degrees + 90.0) / 2.0).round() as u64).min(90);
    let far_bucket = ((view_distance / 128.0).round() as u64) & 0xffff;
    (1u64 << 63) | far_bucket | (yaw_bin << 16) | (pitch_bin << 25)
}

fn frustum_signature(
    config: HarvestConfig,
    eye: Vec3,
    view_forward: Vec3,
    view_distance: f32,
    terrain_generation: u64,
    content_hash: u64,
) -> Signature {
    // The world BVH covers 360 degrees, but SpeedTree's camera-facing leaf
    // cards are baked into the RT triangles at harvest time. Preserve the
    // broad 360-degree world coverage while keying the view-dependent leaf
    // orientation separately.
    let snap = config.chunk_size.max(256.0);
    let anchor = ((eye.x / snap).round() as i32, (eye.z / snap).round() as i32);
    let frustum_key = frustum_view_key(view_forward, view_distance);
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
        if inst.half.max_element() < config.min_instance_size * 0.5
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
        None,
        usize::MAX,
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
    cancel: Option<&AtomicBool>,
    triangle_limit: usize,
) -> Option<[usize; 4]> {
    if harvest_cancelled(cancel) {
        return None;
    }
    let mut lod_tris = [0usize; 4];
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

    for cz in min_cz..=max_cz {
        if harvest_cancelled(cancel) {
            return None;
        }
        let z0 = cz as f32 * chunk_size;
        let z1 = z0 + chunk_size;
        for cx in min_cx..=max_cx {
            if harvest_cancelled(cancel) {
                return None;
            }
            let x0 = cx as f32 * chunk_size;
            let x1 = x0 + chunk_size;
            // Shortest horizontal distance from eye to chunk AABB.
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
            if dist > clamped_far {
                continue;
            }
            // Phase 2: Use power-of-two subdivisions aligned to the raster
            // terrain grid (`base_cell`, e.g. 2.0u) with the exact same
            // diagonal (`(p0, p2)` == `(c, d)` in `terrain_lod::block_surface`
            // and `MapSpace::ground`). Cells immediately around the camera use
            // 1:1 `base_cell` spacing so RT terrain matches the raster terrain
            // within 0.1 world units on slopes and paths (no sharp wedges).
            let cells_per_chunk = (chunk_size / base_cell.max(0.5)).round().max(8.0) as u32;
            let (lod_band, divs) = if dist <= 160.0 {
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
                    // Leave a small margin for the largest (eight-triangle)
                    // watertight terrain cell so this pass cannot overrun its quota.
                    if triangles.len().saturating_add(8) > triangle_limit {
                        return Some(lod_tris);
                    }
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
        }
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
    fn scene_triangle_capacity_tracks_resident_inputs_without_changing_quotas() {
        assert_eq!(
            scene_triangle_capacity_hint(2_000, 5_000, 4_000, false, false),
            6_000
        );
        assert_eq!(
            scene_triangle_capacity_hint(10_000, 900_000, 820_000, true, true),
            1_190_000
        );
        assert_eq!(
            scene_triangle_capacity_hint(1_190_000, usize::MAX, usize::MAX, true, true),
            MAX_SCENE_TRIANGLES
        );
        assert_eq!(
            scene_triangle_capacity_hint(20, 100, 80, false, true),
            20 + 80 + MAX_INSTANCE_PROXY_TRIANGLES
        );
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
    fn thin_building_proxy_is_retained_and_occludes_light() {
        let mut harvester = Harvester::new();
        let wall = InstanceProxy {
            centre: Vec3::new(0.0, 5.0, 0.0),
            half: Vec3::new(0.12, 5.0, 6.0),
            albedo: [0.55, 0.52, 0.48],
            yaw: 0.0,
        };
        let tiny_clutter = InstanceProxy {
            centre: Vec3::new(100.0, 0.0, 0.0),
            half: Vec3::splat(0.1),
            albedo: [0.2, 0.5, 0.2],
            yaw: 0.0,
        };
        let scene = harvester.scene(
            HarvestConfig::default(),
            Vec3::new(0.0, 5.0, 20.0),
            None,
            &[wall, tiny_clutter],
        );
        assert_eq!(
            harvester.instances, 1,
            "thin walls must survive the size filter"
        );
        assert_eq!(scene.triangle_count(), 12);
        assert!(
            scene
                .closest_hit(Vec3::new(0.0, 5.0, 20.0), Vec3::NEG_Z, 0.0, 100.0)
                .is_some(),
            "a ray through the thin wall must hit its proxy"
        );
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
    fn page_triangle_priority_marks_only_unmasked_opaque_faces_as_solid() {
        let triangle = |opacity: f32, alpha_mask: u64| crate::world_objects::RtMeshTriangle {
            a: [0.0, 0.0, 0.0],
            b: [1.0, 0.0, 0.0],
            c: [0.0, 1.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            albedo: [0.5, 0.5, 0.5],
            opacity,
            alpha_mask,
        };
        assert!(page_triangle_is_solid_occluder(&triangle(1.0, 0)));
        assert!(!page_triangle_is_solid_occluder(&triangle(0.75, 0)));
        assert!(!page_triangle_is_solid_occluder(&triangle(1.0, 1)));
        assert!(!page_triangle_is_solid_occluder(&triangle(f32::NAN, 0)));
    }

    #[test]
    fn scene_budget_preserves_page_capacity_when_proxies_are_not_used() {
        assert_eq!(page_occluder_triangle_budget(900_000, 160_000, 0), 820_000);
        assert_eq!(
            page_occluder_triangle_budget(900_000, 160_000, 140_000),
            680_000
        );
        assert_eq!(
            page_occluder_triangle_budget(900_000, 400_000, 140_000),
            440_000
        );
        assert_eq!(
            page_occluder_triangle_budget(900_000, 1_000_000, 140_000),
            0
        );
        assert_eq!(page_occluder_triangle_budget(100_000, 160_000, 0), 100_000);

        assert_eq!(instance_proxy_triangle_budget(1_060_000), 140_000);
        assert_eq!(instance_proxy_triangle_budget(1_150_000), 50_000);
        assert_eq!(instance_proxy_triangle_budget(MAX_SCENE_TRIANGLES), 0);

        let no_proxy_maximum = MAX_TREE_OCCLUDER_TRIANGLES
            + MAX_PAGE_OCCLUDER_TRIANGLES
            + MAX_TERRAIN_OCCLUDER_TRIANGLES;
        assert_eq!(no_proxy_maximum, MAX_SCENE_TRIANGLES);
        let proxy_maximum = MAX_TREE_OCCLUDER_TRIANGLES
            + (MAX_PAGE_OCCLUDER_TRIANGLES - MAX_INSTANCE_PROXY_TRIANGLES)
            + MAX_TERRAIN_OCCLUDER_TRIANGLES
            + MAX_INSTANCE_PROXY_TRIANGLES;
        assert_eq!(proxy_maximum, MAX_SCENE_TRIANGLES);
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
        let view = ::glam::camera::rh::view::look_to_mat4(eye, forward, Vec3::Y);
        let proj = ::glam::camera::rh::proj::directx::perspective_infinite_reverse(
            60.0f32.to_radians(),
            16.0 / 9.0,
            0.5,
        );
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
        let view = ::glam::camera::rh::view::look_to_mat4(eye, forward, Vec3::Y);
        let proj = ::glam::camera::rh::proj::directx::perspective_infinite_reverse(
            60.0f32.to_radians(),
            16.0 / 9.0,
            0.5,
        );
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
        let vp_north = ::glam::camera::rh::proj::directx::perspective(
            60f32.to_radians(),
            16.0 / 9.0,
            1000.0,
            0.5,
        ) * ::glam::camera::rh::view::look_to_mat4(eye, Vec3::NEG_Z, Vec3::Y);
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
        // Rotating changes the harvested SpeedTree leaf-card orientation even
        // though the terrain/proxy BVH covers 360 degrees. The old cache must
        // not be reused for shadows under the new camera-facing geometry.
        assert!(harvester
            .cached_if_unchanged_frustum(config, eye, Vec3::Z, 1000.0, 1, 42)
            .is_none());
        assert!(harvester.needs_frustum_rebuild(config, eye, Vec3::Z, 1000.0, 1, 42));
    }

    #[test]
    fn real_meshes_and_water_surfaces_are_harvested_with_expected_roughness() {
        let mut harvester = Harvester::new();
        let eye = Vec3::new(0.0, 10.0, 0.0);
        let forward = Vec3::Z;
        let view = ::glam::camera::rh::view::look_to_mat4(eye, forward, Vec3::Y);
        let proj = ::glam::camera::rh::proj::directx::perspective_infinite_reverse(
            60.0f32.to_radians(),
            16.0 / 9.0,
            0.5,
        );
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
        let vp = ::glam::camera::rh::proj::directx::perspective_infinite_reverse(
            60.0f32.to_radians(),
            16.0 / 9.0,
            0.5,
        ) * ::glam::camera::rh::view::look_to_mat4(eye, Vec3::Z, Vec3::Y);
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
        let vp = ::glam::camera::rh::proj::directx::perspective_infinite_reverse(
            60.0f32.to_radians(),
            16.0 / 9.0,
            0.5,
        ) * ::glam::camera::rh::view::look_to_mat4(eye, forward, Vec3::Y);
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
        let vp = ::glam::camera::rh::proj::directx::perspective_infinite_reverse(
            60.0f32.to_radians(),
            16.0 / 9.0,
            0.5,
        ) * ::glam::camera::rh::view::look_to_mat4(eye, Vec3::Z, Vec3::Y);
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
        let vp = ::glam::camera::rh::proj::directx::perspective_infinite_reverse(
            60.0f32.to_radians(),
            16.0 / 9.0,
            0.5,
        ) * ::glam::camera::rh::view::look_to_mat4(eye, Vec3::Z, Vec3::Y);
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
        let vp = ::glam::camera::rh::proj::directx::perspective_infinite_reverse(
            60.0f32.to_radians(),
            16.0 / 9.0,
            0.5,
        ) * ::glam::camera::rh::view::look_to_mat4(eye0, forward, Vec3::Y);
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
                forward,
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
                forward,
                view_distance,
                1,
                42
            ),
            "camera move beyond hysteresis threshold must request a rebuild"
        );
    }

    #[test]
    fn billboard_view_direction_changes_bypass_camera_rebuild_cooldown() {
        let mut harvester = Harvester::new();
        let eye = Vec3::new(0.0, 10.0, 0.0);
        let forward = Vec3::NEG_Z;
        let vp = ::glam::camera::rh::proj::directx::perspective_infinite_reverse(
            60.0f32.to_radians(),
            16.0 / 9.0,
            0.5,
        ) * ::glam::camera::rh::view::look_to_mat4(eye, forward, Vec3::Y);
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
        harvester.last_build_finished = Some(std::time::Instant::now());
        assert!(
            harvester.needs_frustum_rebuild(config, eye, Vec3::Z, 1200.0, 1, 42),
            "a changed SpeedTree billboard direction must bypass the camera rebuild cooldown"
        );
        assert!(
            !harvester.needs_frustum_rebuild(config, eye, Vec3::new(0.0, 0.0, -1.001), 1200.0, 1, 42),
            "sub-bin direction noise must not rebuild the ray scene"
        );
    }

    #[test]
    fn content_changes_bypass_camera_rebuild_cooldown() {
        let mut harvester = Harvester::new();
        let eye = Vec3::new(0.0, 10.0, 0.0);
        let forward = Vec3::Z;
        let vp = ::glam::camera::rh::proj::directx::perspective_infinite_reverse(
            60.0f32.to_radians(),
            16.0 / 9.0,
            0.5,
        ) * ::glam::camera::rh::view::look_to_mat4(eye, forward, Vec3::Y);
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
        // Simulate a just-completed background build. Camera-only movement is
        // throttled, but streamed content/terrain changes must rebuild now.
        harvester.last_build_finished = Some(std::time::Instant::now());
        assert!(!harvester.needs_frustum_rebuild(config, eye, forward, 1200.0, 1, 42));
        assert!(harvester.needs_frustum_rebuild(config, eye, forward, 1200.0, 2, 42));
        assert!(harvester.needs_frustum_rebuild(config, eye, forward, 1200.0, 1, 43));
        let changed_config = HarvestConfig {
            radius: config.radius + 1.0,
            ..config
        };
        assert!(harvester.needs_frustum_rebuild(changed_config, eye, forward, 1200.0, 1, 42));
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

    fn assert_geometry_lru_is_well_formed(cache: &PageGeometryCache) {
        let mut current = cache.geometry_lru_head;
        let mut previous = None;
        let mut visited = 0usize;
        while let Some(key) = current {
            let entry = cache
                .entries
                .get(&key)
                .expect("LRU key must exist in geometry map");
            assert_eq!(entry.lru_prev, previous.unwrap_or(0));
            previous = Some(key);
            current = (entry.lru_next != 0).then_some(entry.lru_next);
            visited += 1;
            assert!(
                visited <= cache.entries.len(),
                "geometry LRU contains a cycle"
            );
        }
        assert_eq!(visited, cache.entries.len());
        assert_eq!(previous, cache.geometry_lru_tail);
        assert_eq!(cache.geometry_lru_head.is_none(), cache.entries.is_empty());
        assert_eq!(cache.geometry_lru_tail.is_none(), cache.entries.is_empty());
    }

    fn assert_bounds_lru_is_well_formed(cache: &PageGeometryCache) {
        let mut current = cache.bounds_lru_head;
        let mut previous = None;
        let mut visited = 0usize;
        while let Some(key) = current {
            let entry = cache
                .bounds_only
                .get(&key)
                .expect("LRU key must exist in bounds map");
            assert_eq!(entry.lru_prev, previous.unwrap_or(0));
            previous = Some(key);
            current = (entry.lru_next != 0).then_some(entry.lru_next);
            visited += 1;
            assert!(
                visited <= cache.bounds_only.len(),
                "bounds LRU contains a cycle"
            );
        }
        assert_eq!(visited, cache.bounds_only.len());
        assert_eq!(previous, cache.bounds_lru_tail);
        assert_eq!(
            cache.bounds_lru_head.is_none(),
            cache.bounds_only.is_empty()
        );
        assert_eq!(
            cache.bounds_lru_tail.is_none(),
            cache.bounds_only.is_empty()
        );
    }

    fn test_page_triangle(x: f32) -> crate::world_objects::RtMeshTriangle {
        crate::world_objects::RtMeshTriangle {
            a: [x, 0.0, 0.0],
            b: [x + 1.0, 0.0, 0.0],
            c: [x, 1.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            albedo: [0.25, 0.5, 0.75],
            opacity: 1.0,
            alpha_mask: 0,
        }
    }

    #[test]
    fn page_geometry_cache_reuses_conversion_for_the_same_immutable_page() {
        let source: std::sync::Arc<[crate::world_objects::RtMeshTriangle]> =
            vec![test_page_triangle(3.0)].into();
        let mut cache = PageGeometryCache::with_capacity(8);

        let (first, first_hit) = cache.get_or_convert(std::sync::Arc::clone(&source));
        let (second, second_hit) = cache.get_or_convert(source);

        assert!(!first_hit);
        assert!(second_hit);
        let first = first.expect("page fits cache");
        let second = second.expect("cached page remains available");
        assert!(std::sync::Arc::ptr_eq(&first.converted, &second.converted));
        assert_eq!(first.converted[0].a, Vec3::new(3.0, 0.0, 0.0));
        assert_eq!(first.converted[0].roughness, 0.72);
        assert_eq!(first.triangle_bounds_xz[0], [3.0, 4.0, 0.0, 0.0]);
        assert!(first.solid_occluders[0]);
        assert_eq!(cache.cached_triangles, 1);
    }

    #[test]
    fn page_geometry_cache_reuses_horizontal_bounds_for_whole_page_culling() {
        let mut alpha_triangle = test_page_triangle(8.0);
        alpha_triangle.opacity = 0.5;
        let source: std::sync::Arc<[crate::world_objects::RtMeshTriangle]> =
            vec![test_page_triangle(3.0), alpha_triangle].into();
        let mut cache = PageGeometryCache::with_capacity(8);

        assert!(cache.cached_bounds_xz(&source).is_none());
        let (converted, hit) = cache.get_or_convert(std::sync::Arc::clone(&source));
        assert!(!hit);
        assert_eq!(cache.cached_bounds_xz(&source), Some([3.0, 9.0, 0.0, 0.0]));

        // The in-range conversion refreshes the entry and reuses its sidecars.
        let (again, hit) = cache.get_or_convert(source);
        assert!(hit);
        let converted = converted.expect("first conversion");
        let again = again.expect("cached conversion");
        assert!(std::sync::Arc::ptr_eq(
            &converted.converted,
            &again.converted
        ));
        assert_eq!(again.triangle_bounds_xz[1], [8.0, 9.0, 0.0, 0.0]);
        assert_eq!(again.solid_occluders.as_ref(), &[true, false]);
    }

    #[test]
    fn page_geometry_cache_evicts_least_recently_used_pages_within_budget() {
        let page_a: std::sync::Arc<[crate::world_objects::RtMeshTriangle]> =
            vec![test_page_triangle(1.0)].into();
        let page_b: std::sync::Arc<[crate::world_objects::RtMeshTriangle]> =
            vec![test_page_triangle(2.0)].into();
        let page_c: std::sync::Arc<[crate::world_objects::RtMeshTriangle]> =
            vec![test_page_triangle(3.0)].into();
        let mut cache = PageGeometryCache::with_capacity(2);

        assert!(!cache.get_or_convert(std::sync::Arc::clone(&page_a)).1);
        assert!(!cache.get_or_convert(std::sync::Arc::clone(&page_b)).1);
        assert!(cache.get_or_convert(std::sync::Arc::clone(&page_a)).1);
        assert!(!cache.get_or_convert(std::sync::Arc::clone(&page_c)).1);

        assert_eq!(cache.cached_triangles, 2);
        assert_geometry_lru_is_well_formed(&cache);
        assert!(
            cache.get_or_convert(page_a).1,
            "recently used page A stays cached"
        );
        assert_geometry_lru_is_well_formed(&cache);
        assert!(
            !cache.get_or_convert(page_b).1,
            "least-recently-used page B should have been evicted"
        );
        assert_geometry_lru_is_well_formed(&cache);
    }

    #[test]
    fn oversized_page_geometry_bypasses_cache_without_exceeding_budget() {
        let source: std::sync::Arc<[crate::world_objects::RtMeshTriangle]> = vec![
            test_page_triangle(0.0),
            test_page_triangle(1.0),
            test_page_triangle(2.0),
        ]
        .into();
        let mut cache = PageGeometryCache::with_capacity(2);

        let (converted, hit) = cache.get_or_convert(source);

        assert!(converted.is_none());
        assert!(!hit);
        assert_eq!(cache.cached_triangles, 0);
        assert!(cache.entries.is_empty());
    }

    #[test]
    fn oversized_page_bounds_are_cached_without_converted_geometry() {
        let source: std::sync::Arc<[crate::world_objects::RtMeshTriangle]> = vec![
            test_page_triangle(0.0),
            test_page_triangle(1.0),
            test_page_triangle(2.0),
        ]
        .into();
        let mut cache = PageGeometryCache::with_capacity(2);

        assert_eq!(cache.cached_bounds_xz(&source), None);
        let (converted, hit) = cache.get_or_convert(std::sync::Arc::clone(&source));
        assert!(converted.is_none());
        assert!(!hit);

        let bounds = cache
            .cached_bounds_xz(&source)
            .expect("oversized page bounds cached");
        assert!(bounds[0] <= 0.0);
        assert!(bounds[1] >= 3.0);
        assert_eq!(cache.cached_triangles, 0);
        assert!(cache.entries.is_empty());

        // A second lookup does not rescan the source and remains within the
        // independent metadata page budget.
        assert_eq!(cache.cached_bounds_xz(&source), Some(bounds));
        assert_eq!(cache.bounds_only.len(), 1);
    }

    #[test]
    fn oversized_page_bounds_cache_evicts_the_least_recently_used_page() {
        let make_page = |x| -> std::sync::Arc<[crate::world_objects::RtMeshTriangle]> {
            vec![
                test_page_triangle(x),
                test_page_triangle(x + 1.0),
                test_page_triangle(x + 2.0),
            ]
            .into()
        };
        let page_a = make_page(0.0);
        let page_b = make_page(10.0);
        let page_c = make_page(20.0);
        let mut cache = PageGeometryCache::with_capacity(2);
        cache.max_bounds_pages = 2;

        cache.get_or_convert(std::sync::Arc::clone(&page_a));
        cache.get_or_convert(std::sync::Arc::clone(&page_b));
        assert!(cache.cached_bounds_xz(&page_a).is_some());
        cache.get_or_convert(std::sync::Arc::clone(&page_c));

        assert!(cache.cached_bounds_xz(&page_a).is_some());
        assert!(cache.cached_bounds_xz(&page_b).is_none());
        assert!(cache.cached_bounds_xz(&page_c).is_some());
        assert_eq!(cache.bounds_only.len(), 2);
        assert_bounds_lru_is_well_formed(&cache);
    }

    #[test]
    fn oversized_page_bounds_cache_does_not_keep_source_allocation_alive() {
        let source: std::sync::Arc<[crate::world_objects::RtMeshTriangle]> = vec![
            test_page_triangle(0.0),
            test_page_triangle(1.0),
            test_page_triangle(2.0),
        ]
        .into();
        let weak = std::sync::Arc::downgrade(&source);
        let mut cache = PageGeometryCache::with_capacity(2);

        cache.get_or_convert(std::sync::Arc::clone(&source));
        assert!(weak.upgrade().is_some());
        drop(source);

        // The metadata entry is weak: it cannot keep an unloaded world page
        // resident just because its broad-phase bounds were cached.
        assert!(weak.upgrade().is_none());
        assert!(cache.bounds_only.len() <= cache.max_bounds_pages);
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
    fn newer_background_scene_request_replaces_obsolete_in_flight_build() {
        let mut harvester = Harvester::new();
        let old_cancel = std::sync::Arc::new(AtomicBool::new(false));
        harvester.pending_bg = Some(std::sync::mpsc::sync_channel(1).1);
        harvester.pending_bg_cancel = Some(std::sync::Arc::clone(&old_cancel));
        let old_sig = Signature {
            config: HarvestConfig::default(),
            anchor: (0, 0),
            frustum_key: 1,
            instances: 10,
            terrain: 1,
        };
        let new_sig = Signature {
            frustum_key: 2,
            ..old_sig
        };
        harvester.pending_bg_sig = Some(old_sig);

        // The same request is retained; a different one signals cancellation
        // and releases the receiver so its replacement can start immediately.
        assert!(pending_build_matches(harvester.pending_bg_sig, old_sig));
        assert!(!pending_build_matches(harvester.pending_bg_sig, new_sig));
        if let Some(cancel) = harvester.pending_bg_cancel.take() {
            cancel.store(true, Ordering::Relaxed);
        }
        harvester.pending_bg = None;
        harvester.pending_bg_sig = None;

        assert!(old_cancel.load(Ordering::Relaxed));
        assert!(harvester.pending_bg.is_none());
        assert!(harvester.pending_bg_sig.is_none());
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
}
