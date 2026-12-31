//! The scene the rays travel through: a compact triangle soup, a bounding
//! volume hierarchy over it, and the CPU traversal the Software path runs and
//! the Hardware path's BLAS is built from.
//!
//! The renderer already has the world as GPU meshes (terrain, far trees, grass,
//! scenery, water). Rather than invent a second world description, the module
//! harvests those meshes into [`SceneGeometry`] each time the resident set
//! changes — the same vertices, the same transforms, the same materials — and
//! builds one BVH the ray pass can walk.
//!
//! Two properties matter more than speed here:
//!
//! * **Determinism.** The build order, the split axis and the leaf packing
//!   depend only on the input, so two runs of the same frame produce the same
//!   tree and the tests can pin the traversal against a brute-force loop.
//! * **Flat output.** The tree is stored as a single node array with explicit
//!   child indices; the GPU compute path uploads it verbatim, so a tree that
//!   verifies here is the tree the shader walks.

use glam::Vec3;
use std::sync::atomic::{AtomicBool, Ordering};

/// One triangle in world space, with the material the ray pass shades with.
///
/// The vertex attributes are the ones the raster shader already has, reduced to
/// what transport needs: position, shading normal, and a packed material index
/// into [`SceneGeometry::materials`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RayTriangle {
    pub a: [f32; 4],
    /// `w` carries the triangle's material index as a float; the shader reads it
    /// back with `as u32`, so a 24-bit float mantissa is far more materials than
    /// the world has.
    pub b: [f32; 4],
    pub c: [f32; 4],
    pub normal: [f32; 4],
}

impl RayTriangle {
    pub fn new(a: Vec3, b: Vec3, c: Vec3, normal: Vec3, material: u32) -> Self {
        Self::with_kind(a, b, c, normal, material, 0.)
    }

    /// Bitmask with all 49 cells of the 7x7 per-triangle alpha cutout mask set.
    pub const ALPHA_MASK49_ALL: u64 = (1u64 << 49) - 1;

    /// Pack 25 mask bits into a guaranteed finite normal `f32` (bits 0..23 in
    /// mantissa + exponent LSB, bit 24 in sign bit, exponent prefix `0x3f00_0000`
    /// -> exponent 0x7e/0x7f, never NaN/Inf/subnormal).
    #[inline]
    pub fn pack_alpha_mask25(bits: u32) -> f32 {
        let b = bits & 0x01ff_ffff;
        let raw = 0x3f00_0000u32 | (b & 0x00ff_ffff) | ((b & 0x0100_0000) << 7);
        f32::from_bits(raw)
    }

    /// Pack a 49-bit (7x7) barycentric alpha cutout mask into `(c.w, normal.w)`.
    /// Returns `(0.0, 0.0)` when unmasked (`mask == 0` or all 49 bits set).
    #[inline]
    pub fn pack_alpha_mask49(mask: u64) -> (f32, f32) {
        let m = mask & Self::ALPHA_MASK49_ALL;
        if m == 0 || m == Self::ALPHA_MASK49_ALL {
            (0.0, 0.0)
        } else {
            let lo = (m & 0x01ff_ffff) as u32;
            let hi = ((m >> 25) & 0x00ff_ffff) as u32;
            (Self::pack_alpha_mask25(lo), Self::pack_alpha_mask25(hi))
        }
    }

    /// Construct a triangle with a per-triangle source kind stored in `a[3]`.
    pub fn with_kind(a: Vec3, b: Vec3, c: Vec3, normal: Vec3, material: u32, kind: f32) -> Self {
        Self::with_kind_and_mask(a, b, c, normal, material, kind, 0)
    }

    /// Construct a triangle with source kind in `a[3]` and an optional 7x7 (49-bit)
    /// real texture alpha cutout mask packed into `(c[3], normal[3])`.
    pub fn with_kind_and_mask(
        a: Vec3,
        b: Vec3,
        c: Vec3,
        normal: Vec3,
        material: u32,
        kind: f32,
        alpha_mask: u64,
    ) -> Self {
        let (cw, nw) = Self::pack_alpha_mask49(alpha_mask);
        Self {
            a: [a.x, a.y, a.z, kind],
            b: [b.x, b.y, b.z, material as f32],
            c: [c.x, c.y, c.z, cw],
            normal: [normal.x, normal.y, normal.z, nw],
        }
    }

    pub fn material(&self) -> u32 {
        self.b[3] as u32
    }

    /// Per-triangle source kind tag (`KIND_*`) stored in `a[3]`.
    pub fn kind(&self) -> f32 {
        self.a[3]
    }

    /// Twice the area, which is also the length of the un-normalised cross
    /// product: the build uses it to pick a dominant axis.
    pub fn area2(&self) -> f32 {
        let a = Vec3::from_slice(&self.a);
        let b = Vec3::new(self.b[0], self.b[1], self.b[2]);
        let c = Vec3::new(self.c[0], self.c[1], self.c[2]);
        (b - a).cross(c - a).length()
    }

    pub fn centroid(&self) -> Vec3 {
        Vec3::from_slice(&self.a)
            + Vec3::new(self.b[0], self.b[1], self.b[2])
            + Vec3::new(self.c[0], self.c[1], self.c[2])
    }
    pub fn centre(&self) -> Vec3 {
        self.centroid() / 3.
    }

    pub fn barycentric(&self, point: Vec3) -> [f32; 3] {
        let a = Vec3::from_slice(&self.a);
        let b = Vec3::new(self.b[0], self.b[1], self.b[2]);
        let c = Vec3::new(self.c[0], self.c[1], self.c[2]);
        let v0 = b - a;
        let v1 = c - a;
        let v2 = point - a;
        let d00 = v0.dot(v0);
        let d01 = v0.dot(v1);
        let d11 = v1.dot(v1);
        let d20 = v2.dot(v0);
        let d21 = v2.dot(v1);
        let denom = d00 * d11 - d01 * d01;
        if !denom.is_finite() || denom.abs() < 1e-20 {
            return [1., 0., 0.];
        }
        let v = (d11 * d20 - d01 * d21) / denom;
        let w = (d00 * d21 - d01 * d20) / denom;
        [1. - v - w, v, w]
    }
}

/// A shading material, mirroring the raster shader's per-vertex lighting inputs
/// closely enough that the ray-traced world and the raster world agree where
/// they meet (the sky, the page sprites, the UI overlay).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RayMaterial {
    /// Linear albedo, the vertex colour with its per-kind tint already applied.
    pub albedo: [f32; 4],
    /// `x` roughness, `y` metalness, `z` emission, `w` opacity.
    pub surface: [f32; 4],
}

impl Default for RayMaterial {
    fn default() -> Self {
        // A neutral dielectric: the fallback that keeps an unmapped mesh visibly
        // shaded instead of returning black.
        Self {
            albedo: [0.6, 0.6, 0.6, 1.],
            surface: [0.8, 0., 0., 1.],
        }
    }
}

/// A node in the flat BVH. The layout is the classic two-array form: a leaf
/// stores a first-triangle index and a count, an interior node stores the index
/// of its right child and the left child is always the next node.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BvhNode {
    pub min: [f32; 4],
    /// `w` is the right-child index for an interior node and the first triangle
    /// for a leaf.
    pub max: [f32; 4],
}

impl BvhNode {
    pub const LEAF_FLAG: f32 = -1.;
    /// A node is a leaf when `min.w >= 0` and its triangle count is `min.w`.
    pub fn leaf_count(&self) -> Option<u32> {
        (self.min[3] >= 0.).then_some(self.min[3] as u32)
    }
    pub fn right_child(&self) -> u32 {
        self.max[3] as u32
    }
    pub fn is_leaf(&self) -> bool {
        self.min[3] >= 0.
    }
    pub fn bounds(&self) -> Bounds {
        Bounds {
            min: Vec3::new(self.min[0], self.min[1], self.min[2]),
            max: Vec3::new(self.max[0], self.max[1], self.max[2]),
        }
    }
    /// Slab test against this node's box; see [`Bounds::hit`].
    pub fn hit(&self, origin: Vec3, dir: Vec3, t_min: f32, t_max: f32) -> Option<f32> {
        self.bounds().hit(origin, dir, t_min, t_max)
    }

    fn hit_with_slabs(&self, origin: Vec3, slabs: RaySlabs, t_min: f32, t_max: f32) -> Option<f32> {
        self.bounds().hit_with_slabs(origin, slabs, t_min, t_max)
    }
}

/// Bounds of a scene, kept as a pair of `Vec3` so the uploader can copy them
/// into a uniform without re-deriving anything.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub min: Vec3,
    pub max: Vec3,
}

#[derive(Clone, Copy)]
struct RaySlabs {
    inv_dir: Vec3,
    parallel: [bool; 3],
}

impl RaySlabs {
    const PARALLEL_EPSILON: f32 = 1e-12;

    fn new(dir: Vec3) -> Self {
        let parallel = [
            !dir.x.is_finite() || dir.x.abs() < Self::PARALLEL_EPSILON,
            !dir.y.is_finite() || dir.y.abs() < Self::PARALLEL_EPSILON,
            !dir.z.is_finite() || dir.z.abs() < Self::PARALLEL_EPSILON,
        ];
        Self {
            inv_dir: Vec3::new(
                if parallel[0] { 0.0 } else { dir.x.recip() },
                if parallel[1] { 0.0 } else { dir.y.recip() },
                if parallel[2] { 0.0 } else { dir.z.recip() },
            ),
            parallel,
        }
    }
}

impl Bounds {
    pub const EMPTY: Bounds = Bounds {
        min: Vec3::splat(f32::INFINITY),
        max: Vec3::splat(f32::NEG_INFINITY),
    };

    pub fn is_empty(&self) -> bool {
        self.min.x > self.max.x || self.min.y > self.max.y || self.min.z > self.max.z
    }

    pub fn extend(&mut self, point: Vec3) {
        self.min = self.min.min(point);
        self.max = self.max.max(point);
    }

    pub fn union(&mut self, other: &Bounds) {
        self.extend(other.min);
        self.extend(other.max);
    }

    pub fn from_points(points: impl IntoIterator<Item = Vec3>) -> Self {
        let mut b = Self::EMPTY;
        for p in points {
            b.extend(p);
        }
        b
    }

    /// Slab test. Public one-off callers build a cache for this ray; BVH walks
    /// construct it once and reuse its reciprocals across every node test.
    pub fn hit(&self, origin: Vec3, dir: Vec3, t_min: f32, t_max: f32) -> Option<f32> {
        self.hit_with_slabs(origin, RaySlabs::new(dir), t_min, t_max)
    }

    fn hit_with_slabs(&self, origin: Vec3, slabs: RaySlabs, t_min: f32, t_max: f32) -> Option<f32> {
        let mut t0 = t_min;
        let mut t1 = t_max;
        for axis in 0..3 {
            let o = origin[axis];
            let lo = self.min[axis];
            let hi = self.max[axis];
            if slabs.parallel[axis] {
                if o < lo || o > hi {
                    return None;
                }
                continue;
            }
            let mut near = (lo - o) * slabs.inv_dir[axis];
            let mut far = (hi - o) * slabs.inv_dir[axis];
            if near > far {
                std::mem::swap(&mut near, &mut far);
            }
            t0 = t0.max(near);
            t1 = t1.min(far);
            if t0 > t1 {
                return None;
            }
        }
        Some(t0)
    }

    pub fn centre(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    pub fn half_extent(&self) -> Vec3 {
        (self.max - self.min) * 0.5
    }
}

/// A hit, in the form the shading pass consumes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    /// Distance along the ray, in world units.
    pub t: f32,
    pub triangle: u32,
    /// Perspective-correct barycentrics `(a, b, c)` of the hit point.
    pub bary: [f32; 3],
    /// Geometric normal of the triangle, oriented against the ray.
    pub normal: Vec3,
}

impl Hit {
    /// The hit point, from the triangle and the barycentrics the traversal
    /// already computed. Callers need it because a hit carries no position of
    /// its own: storing one per triangle test would be a wasted write in the
    /// shader.
    pub fn point(&self, triangles: &[RayTriangle]) -> Vec3 {
        let Some(tri) = triangles.get(self.triangle as usize) else {
            return Vec3::ZERO;
        };
        let a = Vec3::from_slice(&tri.a);
        let b = Vec3::new(tri.b[0], tri.b[1], tri.b[2]);
        let c = Vec3::new(tri.c[0], tri.c[1], tri.c[2]);
        a * self.bary[0] + b * self.bary[1] + c * self.bary[2]
    }
}

/// Maximum leaf size before a node is split further. Four matches the
/// traverser's unrolled leaf loop.
pub const MAX_LEAF: usize = 4;
/// Maximum tree depth. A pathological input (all centroids coincident) stops
/// splitting here and keeps a large leaf rather than recursing forever.
pub const MAX_DEPTH: u32 = 40;
/// Traversal stack depth. Near-first depth-first traversal keeps at most
/// one deferred sibling per level; MAX_DEPTH therefore needs at most 41
/// entries. Two extra slots keep the root and deepest split safely bounded.
pub const STACK_DEPTH: usize = MAX_DEPTH as usize + 2;

/// Reserve for a balanced binary BVH with leaves of at most MAX_LEAF
/// triangles. The builder can still grow this vector for pathological SAH
/// partitions, but it no longer eagerly reserves nearly 2 nodes per triangle.
#[inline]
fn estimated_node_capacity(triangle_count: usize) -> usize {
    if triangle_count == 0 {
        return 1;
    }
    let leaves = triangle_count.div_ceil(MAX_LEAF);
    leaves.saturating_mul(2).saturating_sub(1).clamp(1, 1 << 22)
}

/// The world, in ray-tracing form.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SceneGeometry {
    pub triangles: Vec<RayTriangle>,
    pub materials: Vec<RayMaterial>,
    pub nodes: Vec<BvhNode>,
    /// Triangle indices, reordered so every leaf's triangles are contiguous.
    pub order: Vec<u32>,
    pub bounds: Bounds,
    /// Depth actually reached by the build; reported by the module's stats line.
    pub depth: u32,
    /// Highest number of triangles in a leaf.
    pub widest_leaf: u32,
}

impl Default for Bounds {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl SceneGeometry {
    /// Build a BVH over `triangles`.
    ///
    /// The split is the surface-area heuristic's cheap cousin: each axis is
    /// sorted by centroid and cut at the median, then the axis whose two halves
    /// overlap least is chosen. For a heightfield world that is enough — the
    /// terrain's cells are already spatially coherent — and it keeps the build
    /// fast enough to rerun when the resident set changes without a hitch.
    pub fn build(triangles: Vec<RayTriangle>, materials: Vec<RayMaterial>) -> Self {
        match Self::build_internal(triangles, materials, None) {
            Some(geometry) => geometry,
            None => {
                // No cancellation token is supplied to this synchronous build;
                // None indicates the builder could not produce a geometry value.
                eprintln!("[Raywatcher] BVH build returned no geometry; using empty geometry");
                Self::default()
            }
        }
    }

    /// Build a BVH while allowing its background owner to cancel expensive work.
    /// Cancellation is checked during bounds generation, SAH partitioning and
    /// recursive node construction so disabling Raywatcher doesn't leave a
    /// detached worker consuming CPU for the remainder of a large map build.
    pub fn build_cancellable(
        triangles: Vec<RayTriangle>,
        materials: Vec<RayMaterial>,
        cancel: &AtomicBool,
    ) -> Option<Self> {
        Self::build_internal(triangles, materials, Some(cancel))
    }

    fn build_internal(
        triangles: Vec<RayTriangle>,
        materials: Vec<RayMaterial>,
        cancel: Option<&AtomicBool>,
    ) -> Option<Self> {
        if is_cancelled(cancel) {
            return None;
        }
        let mut geometry = Self {
            triangles,
            materials,
            nodes: Vec::new(),
            order: Vec::new(),
            bounds: Bounds::EMPTY,
            depth: 0,
            widest_leaf: 0,
        };
        if geometry.triangles.is_empty() {
            return Some(geometry);
        }
        let n = geometry.triangles.len();
        let mut tri_bounds = vec![(Vec3::ZERO, Vec3::ZERO); n];
        let mut centroids = vec![Vec3::ZERO; n];

        // Bounds/centroid preparation is a purely independent per-triangle
        // pass. For large resident sets, split the pre-sized output arrays into
        // disjoint slices and fill them on four workers. This avoids serializing
        // the first O(n) pass before the already-parallel subtree build, while
        // avoiding per-worker result vectors and their later concatenation.
        if n >= 16_384 {
            const WORKERS: usize = 4;
            let chunk_size = n.div_ceil(WORKERS);
            let mut bounds_chunks = tri_bounds.chunks_mut(chunk_size);
            let mut centroid_chunks = centroids.chunks_mut(chunk_size);
            let mut triangle_chunks = geometry.triangles.chunks(chunk_size);
            std::thread::scope(|scope| {
                // ScopedJoinHandle borrows this scope, so its collection must
                // live inside the scope closure rather than outside it.
                let mut handles = Vec::with_capacity(WORKERS);
                while let (Some(bounds_out), Some(centroids_out), Some(triangles_in)) = (
                    bounds_chunks.next(),
                    centroid_chunks.next(),
                    triangle_chunks.next(),
                ) {
                    handles.push(scope.spawn(move || {
                        let mut local_bounds = Bounds::EMPTY;
                        for (i, ((tri, bounds_out), centroid_out)) in triangles_in
                            .iter()
                            .zip(bounds_out.iter_mut())
                            .zip(centroids_out.iter_mut())
                            .enumerate()
                        {
                            if i & 0x3ff == 0 && is_cancelled(cancel) {
                                return None;
                            }
                            let a = Vec3::new(tri.a[0], tri.a[1], tri.a[2]);
                            let b = Vec3::new(tri.b[0], tri.b[1], tri.b[2]);
                            let c = Vec3::new(tri.c[0], tri.c[1], tri.c[2]);
                            let min = a.min(b).min(c);
                            let max = a.max(b).max(c);
                            local_bounds.extend(min);
                            local_bounds.extend(max);
                            *bounds_out = (min, max);
                            *centroid_out = (a + b + c) * (1.0 / 3.0);
                        }
                        Some(local_bounds)
                    }));
                }
                for handle in handles {
                    let joined = handle.join().expect("BVH bounds worker panicked");
                    let Some(worker_bounds) = joined else {
                        return None;
                    };
                    geometry.bounds.union(&worker_bounds);
                }
                Some(())
            })?;
        } else {
            for (i, tri) in geometry.triangles.iter().enumerate() {
                if i & 0x3ff == 0 && is_cancelled(cancel) {
                    return None;
                }
                let a = Vec3::new(tri.a[0], tri.a[1], tri.a[2]);
                let b = Vec3::new(tri.b[0], tri.b[1], tri.b[2]);
                let c = Vec3::new(tri.c[0], tri.c[1], tri.c[2]);
                let min = a.min(b).min(c);
                let max = a.max(b).max(c);
                geometry.bounds.extend(min);
                geometry.bounds.extend(max);
                tri_bounds[i] = (min, max);
                centroids[i] = (a + b + c) * (1.0 / 3.0);
            }
        }
        let mut index: Vec<u32> = (0..n as u32).collect();
        // Opt #26: Parallel four-way top-level BVH build for large scenes.
        //
        // The previous implementation exposed only the root's two children to
        // separate workers; each worker then recursively built half the world
        // on one thread. Split each half once more before launching workers so
        // four independent, spatially coherent subtrees can be built at once.
        // The resulting node layout is still the same binary BVH used by WGSL.
        if n <= 4096 {
            geometry.nodes.reserve((n / 2).max(1));
        }
        if n > 4096 {
            let root_bounds = geometry.bounds;
            // The SAH partitioner returns exact child bounds while it
            // classifies/swaps indices. This avoids rescanning the complete
            // index ranges just to recover bounds for the next top-level split.
            let root_split =
                partition_sah(&tri_bounds, &centroids, &mut index, root_bounds, cancel)?;
            let (left_half, right_half) = index.split_at_mut(root_split.mid);

            // These partitions mutate disjoint halves of the index array and
            // only read the shared bounds/centroid tables. Run them concurrently
            // before launching the four subtree builders below.
            let (left_split, right_split) = std::thread::scope(|scope| {
                let tb = &tri_bounds;
                let ct = &centroids;
                // Borrow the slice for the worker rather than moving the
                // mutable slice reference; after join, the parent scope still
                // needs both halves to split them into the four subtrees.
                let left_handle = scope.spawn(|| {
                    partition_sah(tb, ct, &mut *left_half, root_split.left_bounds, cancel)
                });
                let right_result =
                    partition_sah(tb, ct, right_half, root_split.right_bounds, cancel);
                (
                    left_handle.join().expect("BVH left SAH partition panicked"),
                    right_result,
                )
            });
            let left_split = left_split?;
            let right_split = right_split?;
            let (a_idx, b_idx) = left_half.split_at_mut(left_split.mid);
            let (c_idx, d_idx) = right_half.split_at_mut(right_split.mid);

            let a_bounds = left_split.left_bounds;
            let b_bounds = left_split.right_bounds;
            let c_bounds = right_split.left_bounds;
            let d_bounds = right_split.right_bounds;

            let (a_state, b_state, c_state, d_state) = std::thread::scope(|scope| {
                let tb = &tri_bounds;
                let ct = &centroids;
                let a_handle =
                    scope.spawn(move || build_parallel_partition(tb, ct, cancel, a_idx, a_bounds));
                let b_handle =
                    scope.spawn(move || build_parallel_partition(tb, ct, cancel, b_idx, b_bounds));
                let c_handle =
                    scope.spawn(move || build_parallel_partition(tb, ct, cancel, c_idx, c_bounds));
                let d_state = build_parallel_partition(tb, ct, cancel, d_idx, d_bounds);
                (
                    a_handle.join().expect("BVH worker A panicked"),
                    b_handle.join().expect("BVH worker B panicked"),
                    c_handle.join().expect("BVH worker C panicked"),
                    d_state,
                )
            });
            let a_state = a_state?;
            let b_state = b_state?;
            let c_state = c_state?;
            let d_state = d_state?;

            if is_cancelled(cancel) {
                return None;
            }

            let max_depth = a_state
                .depth
                .max(b_state.depth)
                .max(c_state.depth)
                .max(d_state.depth);
            let widest_leaf = a_state
                .widest
                .max(b_state.widest)
                .max(c_state.widest)
                .max(d_state.widest);
            let left_group_root = 1u32;
            let a_root = left_group_root + 1;
            let b_root = a_root + a_state.nodes.len() as u32;
            let right_group_root = b_root + b_state.nodes.len() as u32;
            let c_root = right_group_root + 1;
            let d_root = c_root + c_state.nodes.len() as u32;

            let mut left_bounds = a_bounds;
            left_bounds.union(&b_bounds);
            let mut right_bounds = c_bounds;
            right_bounds.union(&d_bounds);

            let mut nodes = Vec::with_capacity(
                1 + 1
                    + a_state.nodes.len()
                    + b_state.nodes.len()
                    + 1
                    + c_state.nodes.len()
                    + d_state.nodes.len(),
            );
            nodes.push(BvhNode {
                min: [
                    root_bounds.min.x,
                    root_bounds.min.y,
                    root_bounds.min.z,
                    -1.0,
                ],
                max: [
                    root_bounds.max.x,
                    root_bounds.max.y,
                    root_bounds.max.z,
                    right_group_root as f32,
                ],
            });
            nodes.push(BvhNode {
                min: [
                    left_bounds.min.x,
                    left_bounds.min.y,
                    left_bounds.min.z,
                    -1.0,
                ],
                max: [
                    left_bounds.max.x,
                    left_bounds.max.y,
                    left_bounds.max.z,
                    b_root as f32,
                ],
            });

            let mut order = Vec::with_capacity(n);
            append_parallel_subtree(&mut nodes, &mut order, a_state, a_root, 0, cancel)?;
            let b_order_offset = order.len() as u32;
            append_parallel_subtree(
                &mut nodes,
                &mut order,
                b_state,
                b_root,
                b_order_offset,
                cancel,
            )?;

            nodes.push(BvhNode {
                min: [
                    right_bounds.min.x,
                    right_bounds.min.y,
                    right_bounds.min.z,
                    -1.0,
                ],
                max: [
                    right_bounds.max.x,
                    right_bounds.max.y,
                    right_bounds.max.z,
                    d_root as f32,
                ],
            });
            let c_order_offset = order.len() as u32;
            append_parallel_subtree(
                &mut nodes,
                &mut order,
                c_state,
                c_root,
                c_order_offset,
                cancel,
            )?;
            let d_order_offset = order.len() as u32;
            append_parallel_subtree(
                &mut nodes,
                &mut order,
                d_state,
                d_root,
                d_order_offset,
                cancel,
            )?;

            geometry.nodes = nodes;
            geometry.order = order;
            geometry.depth = max_depth;
            geometry.widest_leaf = widest_leaf;
            return Some(geometry);
        }
        let mut state = BuildState {
            tri_bounds: &tri_bounds,
            centroids: &centroids,
            cancel,
            nodes: Vec::with_capacity(estimated_node_capacity(n)),
            order: Vec::with_capacity(n),
            depth: 0,
            widest: 0,
        };
        state.build_node(&mut index, 0, geometry.bounds)?;
        geometry.nodes = state.nodes;
        geometry.order = state.order;
        geometry.depth = state.depth;
        geometry.widest_leaf = state.widest;
        Some(geometry)
    }

    pub fn is_empty(&self) -> bool {
        self.triangles.is_empty()
    }

    /// Package harvested triangles and materials without building a CPU SAH BVH.
    /// Used when DXR hardware ray tracing is active and builds a GPU BLAS/TLAS
    /// directly on the RT cores, saving 30-80 ms of CPU time per rebuild.
    pub fn build_triangles_only(triangles: Vec<RayTriangle>, materials: Vec<RayMaterial>) -> Self {
        Self {
            triangles,
            materials,
            nodes: Vec::new(),
            order: Vec::new(),
            bounds: Bounds::EMPTY,
            depth: 0,
            widest_leaf: 0,
        }
    }

    /// Triangles in the tree.
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    /// The triangle soup, for a caller that wants to upload or inspect it.
    pub fn triangles(&self) -> &[RayTriangle] {
        &self.triangles
    }

    /// The material table the triangles index into.
    pub fn materials(&self) -> &[RayMaterial] {
        &self.materials
    }

    /// The flat node array, root first.
    pub fn nodes(&self) -> &[BvhNode] {
        &self.nodes
    }

    /// The leaf-ordered triangle index list.
    pub fn order(&self) -> &[u32] {
        &self.order
    }
    /// Traverse one ray. This is the reference implementation the compute
    /// shader mirrors signature for signature.
    ///
    /// The traversal is the standard explicit-stack form: a node is tested
    /// against the ray when it is *popped*, so the stack only ever holds nodes
    /// whose box the ray already hit. Children are pushed near-first so the
    /// near subtree is popped first, which tightens `best_t` before the far box
    /// is tested and prunes most of it.
    pub fn closest_hit(&self, origin: Vec3, dir: Vec3, t_min: f32, t_max: f32) -> Option<Hit> {
        if self.nodes.is_empty() {
            return None;
        }
        let slabs = RaySlabs::new(dir);
        let root_entry = self.nodes[0].hit_with_slabs(origin, slabs, t_min, t_max)?;
        let mut best: Option<Hit> = None;
        let mut best_t = t_max;
        // Stack entries retain the parent-tested AABB entry distance. This
        // avoids repeating the same slab test when a child is popped.
        let mut stack = [(0u32, 0.0f32); STACK_DEPTH];
        let mut sp = 1usize;
        stack[0] = (0, root_entry);
        while sp > 0 {
            sp -= 1;
            let (node_index, node_entry) = stack[sp];
            if node_entry > best_t {
                continue;
            }
            let node = &self.nodes[node_index as usize];
            if let Some(count) = node.leaf_count() {
                let first = node.max[3] as u32;
                for i in 0..count {
                    let tri_index = self.order[(first + i) as usize];
                    let tri = &self.triangles[tri_index as usize];
                    if let Some((t, bary)) = intersect_triangle(tri, origin, dir, t_min, best_t) {
                        best_t = t;
                        let geo = triangle_normal(tri).normalize_or_zero();
                        let normal = if geo.dot(dir) > 0. { -geo } else { geo };
                        best = Some(Hit {
                            t,
                            triangle: tri_index,
                            bary,
                            normal,
                        });
                    }
                }
            } else {
                let left = node_index + 1;
                let right = node.max[3] as u32;
                let lh = self.nodes[left as usize].hit_with_slabs(origin, slabs, t_min, best_t);
                let rh = self.nodes[right as usize].hit_with_slabs(origin, slabs, t_min, best_t);
                // Push the far child first so the near one is popped next;
                // preserve each already-tested entry distance on the stack.
                match (lh, rh) {
                    (None, None) => continue,
                    (Some(lt), None) => {
                        stack[sp] = (left, lt);
                        sp += 1;
                    }
                    (None, Some(rt)) => {
                        stack[sp] = (right, rt);
                        sp += 1;
                    }
                    (Some(lt), Some(rt)) if lt <= rt => {
                        stack[sp] = (right, rt);
                        stack[sp + 1] = (left, lt);
                        sp += 2;
                    }
                    (Some(lt), Some(rt)) => {
                        stack[sp] = (left, lt);
                        stack[sp + 1] = (right, rt);
                        sp += 2;
                    }
                }
            }
        }
        best
    }

    /// Any-hit traversal for shadow rays: returns as soon as one triangle is
    /// between `origin` and `t_max`.
    pub fn occluded(&self, origin: Vec3, dir: Vec3, t_min: f32, t_max: f32) -> bool {
        if self.nodes.is_empty() {
            return false;
        }
        let slabs = RaySlabs::new(dir);
        let Some(root_entry) = self.nodes[0].hit_with_slabs(origin, slabs, t_min, t_max) else {
            return false;
        };
        // Visit the nearer candidate subtree first so an opaque leaf can end
        // the boolean visibility query before the farther branch is traversed.
        let mut stack = [(0u32, 0.0f32); STACK_DEPTH];
        let mut sp = 1usize;
        stack[0] = (0, root_entry);
        while sp > 0 {
            sp -= 1;
            let (node_index, _node_entry) = stack[sp];
            let node = &self.nodes[node_index as usize];
            if let Some(count) = node.leaf_count() {
                let first = node.max[3] as u32;
                for i in 0..count {
                    let tri_index = self.order[(first + i) as usize];
                    let tri = &self.triangles[tri_index as usize];
                    if let Some((_t, bary)) = intersect_triangle(tri, origin, dir, t_min, t_max) {
                        if !accept_triangle_alpha_mask(tri, bary) {
                            continue;
                        }
                        let mat_idx =
                            (tri.material() as usize).min(self.materials.len().saturating_sub(1));
                        let opacity = self
                            .materials
                            .get(mat_idx)
                            .map(|m| m.surface[3])
                            .unwrap_or(1.0);
                        if opacity > 0.001 {
                            return true;
                        }
                    }
                }
            } else {
                let left = node_index + 1;
                let right = node.max[3] as u32;
                let lh = self.nodes[left as usize].hit_with_slabs(origin, slabs, t_min, t_max);
                let rh = self.nodes[right as usize].hit_with_slabs(origin, slabs, t_min, t_max);
                match (lh, rh) {
                    (None, None) => {}
                    (Some(lt), None) => {
                        stack[sp] = (left, lt);
                        sp += 1;
                    }
                    (None, Some(rt)) => {
                        stack[sp] = (right, rt);
                        sp += 1;
                    }
                    (Some(lt), Some(rt)) if lt <= rt => {
                        stack[sp] = (right, rt);
                        stack[sp + 1] = (left, lt);
                        sp += 2;
                    }
                    (Some(lt), Some(rt)) => {
                        stack[sp] = (left, lt);
                        stack[sp + 1] = (right, rt);
                        sp += 2;
                    }
                }
            }
        }
        false
    }
}

struct BuildState<'a> {
    tri_bounds: &'a [(Vec3, Vec3)],
    centroids: &'a [Vec3],
    cancel: Option<&'a AtomicBool>,
    nodes: Vec<BvhNode>,
    order: Vec<u32>,
    depth: u32,
    widest: u32,
}

impl<'a> BuildState<'a> {
    /// Build the subtree over `partition` and return the node index of its root.
    ///
    /// `partition` is `&mut [u32]` of triangle indices this subtree owns; the
    /// node is appended first and then its children are appended in order, so
    /// "left child = node + 1" holds.
    fn build_node(&mut self, partition: &mut [u32], depth: u32, bounds: Bounds) -> Option<u32> {
        if is_cancelled(self.cancel) {
            return None;
        }
        let node_index = self.nodes.len() as u32;
        self.depth = self.depth.max(depth);
        // Placeholder; the leaf branch fills it in and the interior branch
        // rewrites it once the right child's index is known.
        self.nodes.push(BvhNode {
            min: [
                bounds.min.x,
                bounds.min.y,
                bounds.min.z,
                partition.len() as f32,
            ],
            max: [bounds.max.x, bounds.max.y, bounds.max.z, 0.],
        });
        if partition.len() <= MAX_LEAF || depth >= MAX_DEPTH {
            let first = self.order.len() as u32;
            self.order.extend_from_slice(partition);
            self.widest = self.widest.max(partition.len() as u32);
            self.nodes[node_index as usize] = BvhNode {
                min: [
                    bounds.min.x,
                    bounds.min.y,
                    bounds.min.z,
                    partition.len() as f32,
                ],
                max: [bounds.max.x, bounds.max.y, bounds.max.z, first as f32],
            };
            return Some(node_index);
        }
        // Opt #27: Fast 8-bin Surface Area Heuristic (SAH) split for partitions > 64 tris.
        let (mid, left_bounds, right_bounds) = if partition.len() > 64 {
            let split = partition_sah(
                self.tri_bounds,
                self.centroids,
                partition,
                bounds,
                self.cancel,
            )?;
            (split.mid, split.left_bounds, split.right_bounds)
        } else {
            let mut axis = 0usize;
            let mut best = f32::NEG_INFINITY;
            for a in 0..3 {
                let spread = bounds.half_extent()[a];
                if spread > best {
                    best = spread;
                    axis = a;
                }
            }
            let mid = partition.len() / 2;
            partition.select_nth_unstable_by(mid, |&l, &r| {
                let lc = self.centroids[l as usize][axis];
                let rc = self.centroids[r as usize][axis];
                lc.partial_cmp(&rc).unwrap_or(std::cmp::Ordering::Equal)
            });
            // The median split needs exact child bounds too. Accumulate them
            // once here and pass them down instead of rescanning each child
            // when its node is entered.
            let mut left_bounds = Bounds::EMPTY;
            let mut right_bounds = Bounds::EMPTY;
            for (i, &tri_index) in partition.iter().enumerate() {
                if i & 0x3ff == 0 && is_cancelled(self.cancel) {
                    return None;
                }
                let (lo, hi) = self.tri_bounds[tri_index as usize];
                let child = if i < mid {
                    &mut left_bounds
                } else {
                    &mut right_bounds
                };
                child.extend(lo);
                child.extend(hi);
            }
            (mid, left_bounds, right_bounds)
        };
        if is_cancelled(self.cancel) {
            return None;
        }
        let (left, right) = partition.split_at_mut(mid);
        self.build_node(left, depth + 1, left_bounds)?;
        let right_child = self.build_node(right, depth + 1, right_bounds)?;
        self.nodes[node_index as usize] = BvhNode {
            min: [
                bounds.min.x,
                bounds.min.y,
                bounds.min.z,
                -1., // interior
            ],
            max: [bounds.max.x, bounds.max.y, bounds.max.z, right_child as f32],
        };
        Some(node_index)
    }
}

/// Build one independent subtree at the depth below the two synthetic
/// top-level grouping nodes used by the four-way parallel builder.
fn build_parallel_partition<'a>(
    tri_bounds: &'a [(Vec3, Vec3)],
    centroids: &'a [Vec3],
    cancel: Option<&'a AtomicBool>,
    partition: &mut [u32],
    bounds: Bounds,
) -> Option<BuildState<'a>> {
    let mut state = BuildState {
        tri_bounds,
        centroids,
        cancel,
        nodes: Vec::with_capacity(estimated_node_capacity(partition.len())),
        order: Vec::with_capacity(partition.len()),
        depth: 0,
        widest: 0,
    };
    state.build_node(partition, 2, bounds).map(|_| state)
}

/// Append an independently-built subtree and rebase its node and leaf-order
/// indices into the shared flat arrays. The leaf/interior encoding is unchanged.
fn append_parallel_subtree(
    nodes: &mut Vec<BvhNode>,
    order: &mut Vec<u32>,
    mut state: BuildState<'_>,
    node_base: u32,
    order_base: u32,
    cancel: Option<&AtomicBool>,
) -> Option<()> {
    // Rebase indices while the subtree still owns its allocation, then move
    // the complete buffers into the final arrays. Vec::append transfers the
    // initialized range in bulk instead of pushing every element separately.
    for (i, node) in state.nodes.iter_mut().enumerate() {
        if i & 0x3ff == 0 && is_cancelled(cancel) {
            return None;
        }
        if node.min[3] >= 0.0 {
            node.max[3] += order_base as f32;
        } else {
            node.max[3] += node_base as f32;
        }
    }
    if is_cancelled(cancel) {
        return None;
    }
    nodes.append(&mut state.nodes);
    order.append(&mut state.order);
    Some(())
}

fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

/// Opt #28: 16-bin Surface Area Heuristic (SAH) partitioner for finer split placement.
#[derive(Clone, Copy, Debug)]
struct PartitionResult {
    mid: usize,
    left_bounds: Bounds,
    right_bounds: Bounds,
}

fn partition_sah(
    tri_bounds: &[(Vec3, Vec3)],
    centroids: &[Vec3],
    partition: &mut [u32],
    bounds: Bounds,
    cancel: Option<&AtomicBool>,
) -> Option<PartitionResult> {
    if is_cancelled(cancel) {
        return None;
    }
    const BINS: usize = 16;
    let ext = bounds.max - bounds.min;
    let mut best_axis = 0usize;
    let mut best_split = 0usize;
    let mut best_cost = f32::INFINITY;

    // Accumulate all three axes while each triangle's bounds/centroid are hot.
    // The previous axis-outer loop walked the same partition three times at
    // every SAH node. Per-axis bin insertion order is unchanged, so the SAH
    // costs and split choice remain identical.
    let mut bin_min = [[Vec3::splat(f32::INFINITY); BINS]; 3];
    let mut bin_max = [[Vec3::splat(f32::NEG_INFINITY); BINS]; 3];
    let mut bin_cnt = [[0u32; BINS]; 3];
    let mut active_axis = [false; 3];
    let mut inv_len = [0.0f32; 3];
    let mut min_axis = [0.0f32; 3];
    for axis in 0..3 {
        let len = ext[axis];
        if len > 1e-5 {
            active_axis[axis] = true;
            inv_len[axis] = BINS as f32 / len;
            min_axis[axis] = bounds.min[axis];
        }
    }

    for (i, &tri_index) in partition.iter().enumerate() {
        if i & 0x3ff == 0 && is_cancelled(cancel) {
            return None;
        }
        let (lo, hi) = tri_bounds[tri_index as usize];
        let centroid = centroids[tri_index as usize];
        for axis in 0..3 {
            if !active_axis[axis] {
                continue;
            }
            let bin = (((centroid[axis] - min_axis[axis]) * inv_len[axis]) as usize).min(BINS - 1);
            bin_min[axis][bin] = bin_min[axis][bin].min(lo);
            bin_max[axis][bin] = bin_max[axis][bin].max(hi);
            bin_cnt[axis][bin] += 1;
        }
    }

    for axis in 0..3 {
        if !active_axis[axis] {
            continue;
        }
        if is_cancelled(cancel) {
            return None;
        }
        let axis_min = &bin_min[axis];
        let axis_max = &bin_max[axis];
        let axis_count = &bin_cnt[axis];

        let mut left_area = [0.0f32; BINS - 1];
        let mut left_cnt = [0u32; BINS - 1];
        let mut cur_min = Vec3::splat(f32::INFINITY);
        let mut cur_max = Vec3::splat(f32::NEG_INFINITY);
        let mut cur_cnt = 0u32;
        for i in 0..(BINS - 1) {
            if axis_count[i] > 0 {
                cur_min = cur_min.min(axis_min[i]);
                cur_max = cur_max.max(axis_max[i]);
                cur_cnt += axis_count[i];
            }
            left_cnt[i] = cur_cnt;
            let d = (cur_max - cur_min).max(Vec3::ZERO);
            left_area[i] = d.x * (d.y + d.z) + d.y * d.z;
        }

        cur_min = Vec3::splat(f32::INFINITY);
        cur_max = Vec3::splat(f32::NEG_INFINITY);
        cur_cnt = 0;
        for i in (1..BINS).rev() {
            if axis_count[i] > 0 {
                cur_min = cur_min.min(axis_min[i]);
                cur_max = cur_max.max(axis_max[i]);
                cur_cnt += axis_count[i];
            }
            let lc = left_cnt[i - 1];
            if lc == 0 || cur_cnt == 0 {
                continue;
            }
            let d = (cur_max - cur_min).max(Vec3::ZERO);
            let r_area = d.x * (d.y + d.z) + d.y * d.z;
            let cost = (lc as f32) * left_area[i - 1] + (cur_cnt as f32) * r_area;
            if cost < best_cost {
                best_cost = cost;
                best_axis = axis;
                best_split = i;
            }
        }
    }

    if best_cost.is_finite() && best_split > 0 {
        let split_pos = bounds.min[best_axis] + ext[best_axis] * (best_split as f32 / BINS as f32);
        let mut l = 0usize;
        let mut r = partition.len();
        let mut actual_left = Bounds::EMPTY;
        let mut actual_right = Bounds::EMPTY;
        while l < r {
            if l & 0x3ff == 0 && is_cancelled(cancel) {
                return None;
            }
            let tri_index = partition[l];
            if centroids[tri_index as usize][best_axis] < split_pos {
                let (lo, hi) = tri_bounds[tri_index as usize];
                actual_left.extend(lo);
                actual_left.extend(hi);
                l += 1;
            } else {
                // This triangle is definitively on the right. Accumulate its
                // bounds now rather than rescanning the completed right slice.
                // The item swapped in from the tail is classified on a later
                // iteration, so every triangle contributes exactly once.
                let (lo, hi) = tri_bounds[tri_index as usize];
                actual_right.extend(lo);
                actual_right.extend(hi);
                r -= 1;
                partition.swap(l, r);
            }
        }
        if l > 0 && l < partition.len() {
            return Some(PartitionResult {
                mid: l,
                left_bounds: actual_left,
                right_bounds: actual_right,
            });
        }
    }

    if is_cancelled(cancel) {
        return None;
    }
    let mut axis = 0usize;
    let mut best = f32::NEG_INFINITY;
    for a in 0..3 {
        if ext[a] > best {
            best = ext[a];
            axis = a;
        }
    }
    let mid = partition.len() / 2;
    partition.select_nth_unstable_by(mid, |&l, &r| {
        let lc = centroids[l as usize][axis];
        let rc = centroids[r as usize][axis];
        lc.partial_cmp(&rc).unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut left_bounds = Bounds::EMPTY;
    let mut right_bounds = Bounds::EMPTY;
    for (i, &tri_index) in partition.iter().enumerate() {
        if i & 0x3ff == 0 && is_cancelled(cancel) {
            return None;
        }
        let (lo, hi) = tri_bounds[tri_index as usize];
        if i < mid {
            left_bounds.extend(lo);
            left_bounds.extend(hi);
        } else {
            right_bounds.extend(lo);
            right_bounds.extend(hi);
        }
    }
    if is_cancelled(cancel) {
        None
    } else {
        Some(PartitionResult {
            mid,
            left_bounds,
            right_bounds,
        })
    }
}

/// Match the GPU's 7x7 alpha-cutout lookup for a ray hit's barycentrics.
fn accept_triangle_alpha_mask(tri: &RayTriangle, bary: [f32; 3]) -> bool {
    let raw_lo = tri.c[3].to_bits();
    let raw_hi = tri.normal[3].to_bits();
    if (raw_lo | raw_hi) == 0 {
        return true;
    }
    let unpack = |raw: u32| (raw & 0x00ff_ffff) | ((raw >> 7) & 0x0100_0000);
    let lo = unpack(raw_lo);
    let hi = unpack(raw_hi);
    let s = bary[1].clamp(0.0, 1.0);
    let t = (bary[2] / (1.0 - s).max(1e-4)).clamp(0.0, 1.0);
    let x = ((s * 7.0) as usize).min(6);
    let y = ((t * 7.0) as usize).min(6);
    let bit = y * 7 + x;
    if bit < 25 {
        ((lo >> bit) & 1) != 0
    } else {
        ((hi >> (bit - 25)) & 1) != 0
    }
}

/// Möller–Trumbore, returning the distance and the barycentrics.
pub fn intersect_triangle(
    tri: &RayTriangle,
    origin: Vec3,
    dir: Vec3,
    t_min: f32,
    t_max: f32,
) -> Option<(f32, [f32; 3])> {
    let a = Vec3::from_slice(&tri.a);
    let b = Vec3::new(tri.b[0], tri.b[1], tri.b[2]);
    let c = Vec3::new(tri.c[0], tri.c[1], tri.c[2]);
    let e1 = b - a;
    let e2 = c - a;
    let p = dir.cross(e2);
    let det = e1.dot(p);
    // Two-sided by construction: the world's pages and grass are single-sided
    // quads and must still occlude from behind.
    if det.abs() < 1e-9 {
        return None;
    }
    let inv = 1. / det;
    let tv = origin - a;
    let u = tv.dot(p) * inv;
    if !(-1e-6..=1.000_001).contains(&u) {
        return None;
    }
    let q = tv.cross(e1);
    let v = dir.dot(q) * inv;
    if v < -1e-6 || u + v > 1.000_001 {
        return None;
    }
    let t = e2.dot(q) * inv;
    if t < t_min || t > t_max {
        return None;
    }
    Some((t, [1. - u - v, u, v]))
}

pub fn triangle_normal(tri: &RayTriangle) -> Vec3 {
    let a = Vec3::from_slice(&tri.a);
    let b = Vec3::new(tri.b[0], tri.b[1], tri.b[2]);
    let c = Vec3::new(tri.c[0], tri.c[1], tri.c[2]);
    (b - a).cross(c - a)
}

#[cfg(test)]
mod tests {
    #[test]
    fn sah_partition_returns_conservative_bounds_for_its_exact_sides() {
        use super::*;

        let mut tri_bounds = Vec::new();
        let mut centroids = Vec::new();
        for i in 0..257u32 {
            let x = ((i * 37) % 257) as f32 * 0.37 - 40.0;
            let y = ((i * 71) % 113) as f32 * 0.19 - 8.0;
            let z = ((i * 97) % 191) as f32 * 0.23 - 20.0;
            let lo = Vec3::new(x - 0.3, y - 0.2, z - 0.1);
            let hi = Vec3::new(x + 0.4, y + 0.5, z + 0.6);
            tri_bounds.push((lo, hi));
            centroids.push((lo + hi) * 0.5);
        }
        let mut bounds = Bounds::EMPTY;
        for &(lo, hi) in &tri_bounds {
            bounds.extend(lo);
            bounds.extend(hi);
        }
        let mut indices: Vec<u32> = (0..tri_bounds.len() as u32).collect();
        let split =
            partition_sah(&tri_bounds, &centroids, &mut indices, bounds, None).expect("partition");
        assert!(split.mid > 0 && split.mid < indices.len());

        for (side, range, child_bounds) in [
            (0, &indices[..split.mid], split.left_bounds),
            (1, &indices[split.mid..], split.right_bounds),
        ] {
            assert!(!range.is_empty(), "side {side} must contain triangles");
            for &index in range {
                let (lo, hi) = tri_bounds[index as usize];
                for axis in 0..3 {
                    assert!(lo[axis] >= child_bounds.min[axis] - 1e-5);
                    assert!(hi[axis] <= child_bounds.max[axis] + 1e-5);
                }
            }
        }
    }

    use super::*;

    /// A deterministic scatter of triangles plus one big quad: an easy way to
    /// compare the tree against brute force without a real world.
    fn scattered(count: u32) -> Vec<RayTriangle> {
        let mut tris = Vec::new();
        let mut seed = 0x9e3779b9u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32 / u32::MAX as f32) * 2. - 1.
        };
        for i in 0..count {
            let centre = Vec3::new(next() * 40., next() * 8., next() * 40.);
            let scale = 0.2 + (i % 7) as f32 * 0.05;
            tris.push(RayTriangle::new(
                centre + Vec3::new(0., scale, 0.),
                centre + Vec3::new(scale, 0., scale * 0.5),
                centre + Vec3::new(-scale, 0., scale),
                Vec3::Y,
                i % 5,
            ));
        }
        // A ground quad, so a downward shadow ray always has something to hit.
        tris.push(RayTriangle::new(
            Vec3::new(-100., -1., -100.),
            Vec3::new(100., -1., -100.),
            Vec3::new(100., -1., 100.),
            Vec3::Y,
            0,
        ));
        tris.push(RayTriangle::new(
            Vec3::new(-100., -1., -100.),
            Vec3::new(100., -1., 100.),
            Vec3::new(-100., -1., 100.),
            Vec3::Y,
            0,
        ));
        tris
    }

    fn brute_force(
        tris: &[RayTriangle],
        origin: Vec3,
        dir: Vec3,
        t_min: f32,
        t_max: f32,
    ) -> Option<(f32, u32)> {
        let mut best: Option<(f32, u32)> = None;
        for (i, tri) in tris.iter().enumerate() {
            if let Some((t, _)) = intersect_triangle(tri, origin, dir, t_min, t_max) {
                if best.map_or(true, |(bt, _)| t < bt) {
                    best = Some((t, i as u32));
                }
            }
        }
        best
    }

    #[test]
    fn traversal_stack_covers_maximum_depth_with_one_deferred_sibling_per_level() {
        assert_eq!(STACK_DEPTH, MAX_DEPTH as usize + 2);
        assert_eq!(STACK_DEPTH, 42);
    }

    #[test]
    fn node_capacity_tracks_leaf_count_instead_of_triangle_count() {
        assert_eq!(estimated_node_capacity(0), 1);
        assert_eq!(estimated_node_capacity(1), 1);
        assert_eq!(estimated_node_capacity(MAX_LEAF), 1);
        assert_eq!(estimated_node_capacity(MAX_LEAF + 1), 3);
        assert_eq!(estimated_node_capacity(4096), 2047);
        // This is a reserve estimate, not a hard cap: pathological trees can
        // still grow the vector without changing the resulting BVH.
        assert!(estimated_node_capacity(1_000_000) < 1_000_000);
    }

    #[test]
    fn cancellable_build_stops_before_allocating_a_bvh() {
        let cancel = AtomicBool::new(true);
        assert!(SceneGeometry::build_cancellable(scattered(32), vec![], &cancel).is_none());
    }

    #[test]
    fn the_tree_agrees_with_brute_force_on_a_thousand_rays() {
        let tris = scattered(400);
        let scene = SceneGeometry::build(tris.clone(), vec![]);
        assert_eq!(scene.triangles.len(), tris.len());
        assert!(scene.nodes.len() >= 2);
        let mut seed = 12345u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32 / u32::MAX as f32) * 2. - 1.
        };
        let mut hits = 0;
        for _ in 0..1000 {
            let origin = Vec3::new(next() * 45., next() * 10. + 4., next() * 45.);
            let dir = Vec3::new(next(), next(), next()).normalize();
            let traced = scene.closest_hit(origin, dir, 0., 1e4);
            let reference = brute_force(&tris, origin, dir, 0., 1e4);
            match (traced, reference) {
                (None, None) => {}
                (Some(h), Some((t, i))) => {
                    hits += 1;
                    assert_eq!(h.triangle, i, "nearest triangle");
                    assert!((h.t - t).abs() < 1e-3, "distance {} vs {}", h.t, t);
                }
                (a, b) => panic!("tree and brute force disagree: {a:?} vs {b:?}"),
            }
        }
        assert!(hits > 100, "the test rays must actually hit ({hits})");
    }

    #[test]
    fn four_way_parallel_build_preserves_exact_nearest_hit_results() {
        // Cross the large-scene threshold so this exercises the four-worker
        // build and the rebasing of all four subtree node/order ranges.
        let tris = scattered(4_200);
        let scene = SceneGeometry::build(tris.clone(), vec![]);
        assert_eq!(scene.triangles.len(), tris.len());
        assert_eq!(scene.order.len(), tris.len());
        assert!(scene.nodes.len() > 4);

        let mut seed = 0x6d2b_79f5u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        let mut hits = 0;
        for _ in 0..256 {
            let origin = Vec3::new(next() * 45.0, next() * 10.0 + 4.0, next() * 45.0);
            let dir = Vec3::new(next(), next(), next()).normalize();
            let traced = scene.closest_hit(origin, dir, 0.0, 1e4);
            let reference = brute_force(&tris, origin, dir, 0.0, 1e4);
            match (traced, reference) {
                (None, None) => {}
                (Some(hit), Some((t, triangle))) => {
                    hits += 1;
                    assert_eq!(hit.triangle, triangle, "parallel BVH nearest triangle");
                    assert!(
                        (hit.t - t).abs() < 1e-3,
                        "parallel BVH distance {} vs {}",
                        hit.t,
                        t
                    );
                }
                (actual, expected) => {
                    panic!("parallel BVH and brute force disagree: {actual:?} vs {expected:?}")
                }
            }
        }
        assert!(
            hits > 20,
            "the test rays must exercise actual hits ({hits})"
        );
    }

    #[test]
    fn occlusion_matches_the_closest_hit_query() {
        let tris = scattered(200);
        let scene = SceneGeometry::build(tris.clone(), vec![]);
        let mut seed = 777u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32 / u32::MAX as f32) * 2. - 1.
        };
        for _ in 0..300 {
            let origin = Vec3::new(next() * 30., next() * 3. + 2., next() * 30.);
            let dir = Vec3::new(next() * 0.3, -1., next() * 0.3).normalize();
            let occluded = scene.occluded(origin, dir, 1e-3, 1e4);
            assert_eq!(
                occluded,
                scene.closest_hit(origin, dir, 1e-3, 1e4).is_some(),
                "shadow ray {origin:?} {dir:?}"
            );
        }
    }

    #[test]
    fn a_shadow_ray_through_a_gap_is_unoccluded() {
        // Two separate panels with a gap; a ray through the gap must miss both,
        // which is the case a broken traversal (one that tests the wrong leaf)
        // gets wrong.
        let panel = |x: f32| {
            vec![
                RayTriangle::new(
                    Vec3::new(x, 0., 0.),
                    Vec3::new(x, 4., 0.),
                    Vec3::new(x, 4., 4.),
                    Vec3::X,
                    0,
                ),
                RayTriangle::new(
                    Vec3::new(x, 0., 0.),
                    Vec3::new(x, 4., 4.),
                    Vec3::new(x, 0., 4.),
                    Vec3::X,
                    0,
                ),
            ]
        };
        let mut tris = panel(-1.);
        tris.extend(panel(10.));
        let scene = SceneGeometry::build(tris, vec![]);
        // Along the gap between the two panels: both panels face X, so a ray
        // travelling in Z through x = 5 cannot reach either.
        assert!(!scene.occluded(Vec3::new(5., 2., 2.), Vec3::Z, 1e-3, 100.));
        assert!(scene
            .closest_hit(Vec3::new(5., 2., 2.), Vec3::Z, 1e-3, 100.)
            .is_none());
        // Straight into a panel.
        assert!(scene.occluded(Vec3::new(-5., 2., 2.), Vec3::X, 1e-3, 100.));
        // A ray that stops short of the panel is not occluded, which is what
        // makes the light radius's soft shadows usable.
        assert!(!scene.occluded(Vec3::new(-5., 2., 2.), Vec3::X, 1e-3, 3.5));
    }

    #[test]
    fn the_tree_reports_its_own_shape_and_the_numbers_are_sane() {
        let scene = SceneGeometry::build(scattered(64), vec![]);
        assert!(
            scene.depth >= 2,
            "a 66-triangle scene needs multiple levels"
        );
        assert!(scene.depth <= MAX_DEPTH);
        assert!(scene.widest_leaf as usize <= MAX_LEAF);
        assert!(scene.widest_leaf >= 1);
        // Every triangle appears exactly once in the leaf order, which is what
        // the GPU upload relies on.
        let mut seen = scene.order.clone();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), scene.triangles.len());
        assert!(scene.nodes.len() > 1);
        // Every interior node points at a real right child and the left child is
        // the next node, per the layout contract.
        for (i, node) in scene.nodes.iter().enumerate() {
            if !node.is_leaf() {
                assert!((node.right_child() as usize) < scene.nodes.len());
                assert_ne!(node.right_child() as usize, i);
                assert!((i + 1) < scene.nodes.len());
            }
        }
    }

    #[test]
    fn material_opacity_zero_does_not_occlude_and_one_does() {
        let tri_transparent = RayTriangle::new(
            Vec3::new(-1.0, -1.0, 2.0),
            Vec3::new(1.0, -1.0, 2.0),
            Vec3::new(0.0, 1.0, 2.0),
            Vec3::NEG_Z,
            0,
        );
        let tri_opaque = RayTriangle::new(
            Vec3::new(-1.0, -1.0, 4.0),
            Vec3::new(1.0, -1.0, 4.0),
            Vec3::new(0.0, 1.0, 4.0),
            Vec3::NEG_Z,
            1,
        );
        let mats = vec![
            RayMaterial {
                albedo: [0.2, 0.6, 0.2, 1.0],
                surface: [0.8, 0.0, 0.0, 0.0],
            },
            RayMaterial {
                albedo: [0.5, 0.5, 0.5, 1.0],
                surface: [0.8, 0.0, 0.0, 1.0],
            },
        ];
        let scene = SceneGeometry::build(vec![tri_transparent, tri_opaque], mats);
        assert!(!scene.occluded(Vec3::ZERO, Vec3::Z, 0.01, 3.0));
        assert!(scene.occluded(Vec3::ZERO, Vec3::Z, 0.01, 5.0));
    }

    #[test]
    fn alpha_cutout_mask_controls_cpu_shadow_visibility_at_hit_barycentrics() {
        let tri = RayTriangle::with_kind_and_mask(
            Vec3::new(-1.0, -1.0, 2.0),
            Vec3::new(1.0, -1.0, 2.0),
            Vec3::new(0.0, 1.0, 2.0),
            Vec3::NEG_Z,
            0,
            3.0,
            1u64 << 15,
        );
        let scene = SceneGeometry::build(
            vec![tri],
            vec![RayMaterial {
                albedo: [0.2, 0.6, 0.2, 1.0],
                surface: [0.8, 0.0, 0.0, 0.8],
            }],
        );
        // Barycentrics (u=.20, v=.28) map to mask cell (1,2), bit 15: opaque foliage.
        let covered = Vec3::new(-0.32, -0.44, 0.0);
        assert!(scene.occluded(covered, Vec3::Z, 0.01, 3.0));
        // (u=.80, v=.10) maps to a clear cell: the ray must pass through.
        let cutout = Vec3::new(0.6, -0.8, 0.0);
        assert!(!scene.occluded(cutout, Vec3::Z, 0.01, 3.0));
    }

    #[test]
    fn gpu_struct_layouts_match_wgsl_and_hlsl_stride() {
        assert_eq!(std::mem::size_of::<RayTriangle>(), 64);
        assert_eq!(std::mem::size_of::<BvhNode>(), 32);
        assert_eq!(std::mem::size_of::<RayMaterial>(), 32);
    }

    #[test]
    fn an_empty_scene_traces_nothing_instead_of_panicking() {
        let scene = SceneGeometry::build(vec![], vec![]);
        assert!(scene.is_empty());
        assert!(scene.nodes.is_empty());
        assert!(!scene.occluded(Vec3::ZERO, Vec3::Y, 0., 10.));
        assert!(scene.closest_hit(Vec3::ZERO, Vec3::Y, 0., 10.).is_none());
        assert!(scene.bounds.is_empty());
    }

    #[test]
    fn coincident_triangles_stop_splitting_at_the_depth_cap() {
        // Every centroid identical: a median split makes no progress, so the
        // depth cap has to end the recursion or the build never returns.
        let tris: Vec<_> = (0..64)
            .map(|_| {
                RayTriangle::new(
                    Vec3::new(0., 0., 0.),
                    Vec3::new(1., 0., 0.),
                    Vec3::new(0., 1., 0.),
                    Vec3::Z,
                    0,
                )
            })
            .collect();
        let scene = SceneGeometry::build(tris, vec![]);
        assert_eq!(scene.order.len(), 64);
        assert!(scene.depth >= 1);
        // The hit is still found.
        let hit = scene
            .closest_hit(Vec3::new(0.25, 0.25, 5.), -Vec3::Z, 0., 100.)
            .expect("hit");
        assert!((hit.t - 5.).abs() < 1e-3);
    }

    #[test]
    fn barycentrics_reconstruct_the_hit_point() {
        let tri = RayTriangle::new(
            Vec3::new(0., 0., 0.),
            Vec3::new(2., 0., 0.),
            Vec3::new(0., 2., 0.),
            Vec3::Z,
            3,
        );
        let (t, bary) =
            intersect_triangle(&tri, Vec3::new(0.25, 0.25, 4.), -Vec3::Z, 0., 100.).expect("hit");
        assert!((t - 4.).abs() < 1e-5);
        let a = Vec3::ZERO;
        let b = Vec3::new(2., 0., 0.);
        let c = Vec3::new(0., 2., 0.);
        let point = a * bary[0] + b * bary[1] + c * bary[2];
        assert!((point - Vec3::new(0.25, 0.25, 0.)).length() < 1e-4);
        assert_eq!(tri.material(), 3);
        // And the helper agrees with the intersection's answer.
        let direct = tri.barycentric(Vec3::new(0.25, 0.25, 0.));
        for i in 0..3 {
            assert!((direct[i] - bary[i]).abs() < 1e-4);
        }
    }

    #[test]
    fn the_normal_is_flipped_towards_the_ray_so_shading_never_sees_a_backface() {
        let tri = RayTriangle::new(
            Vec3::new(0., 0., 0.),
            Vec3::new(1., 0., 0.),
            Vec3::new(0., 0., 1.),
            Vec3::Y,
            0,
        );
        let scene = SceneGeometry::build(vec![tri], vec![]);
        // Downward ray hits the top face.
        let hit = scene
            .closest_hit(Vec3::new(0.2, 5., 0.2), -Vec3::Y, 0., 100.)
            .expect("top hit");
        assert!(hit.normal.y > 0.9, "normal {:?}", hit.normal);
        // Upward ray from below hits the same triangle and must see it flipped.
        let hit = scene
            .closest_hit(Vec3::new(0.2, -5., 0.2), Vec3::Y, 0., 100.)
            .expect("bottom hit");
        assert!(hit.normal.y < -0.9, "normal {:?}", hit.normal);
    }

    #[test]
    fn bounds_reject_rays_that_miss_and_accept_ones_that_hit() {
        let b = Bounds {
            min: Vec3::new(-1., -1., -1.),
            max: Vec3::new(1., 1., 1.),
        };
        assert!(b.hit(Vec3::new(0., 0., 5.), -Vec3::Z, 0., 100.).is_some());
        assert!(b.hit(Vec3::new(5., 5., 5.), -Vec3::Z, 0., 100.).is_none());
        // A ray parallel to a slab outside it misses; parallel inside it hits.
        assert!(b.hit(Vec3::new(0., 5., 5.), -Vec3::Z, 0., 100.).is_none());
        assert!(b.hit(Vec3::new(0., 0., 5.), -Vec3::Z, 0., 100.).is_some());
        // And the returned distance is the entry point, not the exit.
        let t = b
            .hit(Vec3::new(0., 0., 5.), -Vec3::Z, 0., 100.)
            .expect("hit");
        assert!((t - 4.).abs() < 1e-5, "t {t}");
    }

    #[test]
    fn cached_ray_slabs_match_parallel_and_negative_direction_reference() {
        let bounds = Bounds {
            min: Vec3::new(-2.0, -1.0, -3.0),
            max: Vec3::new(4.0, 5.0, 2.0),
        };
        let cases = [
            (Vec3::new(0.0, 0.0, 8.0), Vec3::new(0.0, 0.0, -1.0)),
            (Vec3::new(0.0, 8.0, 0.0), Vec3::new(0.0, -1.0, 0.0)),
            (Vec3::new(8.0, 0.0, 0.0), Vec3::new(-1.0, 0.0, 0.0)),
            (Vec3::new(8.0, 8.0, 8.0), Vec3::new(-1.0, -1.0, -1.0)),
            (Vec3::new(0.0, 0.0, 8.0), Vec3::new(1e-14, 0.0, -1.0)),
            (Vec3::new(8.0, 0.0, 8.0), Vec3::new(0.0, 0.0, -1.0)),
        ];
        for (origin, dir) in cases {
            let mut expected_near = 0.0f32;
            let mut expected_far = 100.0f32;
            let mut expected_hit = true;
            for axis in 0..3 {
                let o = origin[axis];
                let d = dir[axis];
                let lo = bounds.min[axis];
                let hi = bounds.max[axis];
                if d.abs() < 1e-12 {
                    if o < lo || o > hi {
                        expected_hit = false;
                        break;
                    }
                    continue;
                }
                let mut near = (lo - o) / d;
                let mut far = (hi - o) / d;
                if near > far {
                    std::mem::swap(&mut near, &mut far);
                }
                expected_near = expected_near.max(near);
                expected_far = expected_far.min(far);
                if expected_near > expected_far {
                    expected_hit = false;
                    break;
                }
            }
            let actual = bounds.hit(origin, dir, 0.0, 100.0);
            assert_eq!(
                actual.is_some(),
                expected_hit,
                "origin={origin:?} dir={dir:?}"
            );
            if let Some(actual) = actual {
                assert!((actual - expected_near).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn material_indices_survive_the_tree_reordering() {
        // Every triangle carries its index as its material, so a traversal that
        // returns a triangle also tells us which slot it came from.
        let tris: Vec<_> = (0..40)
            .map(|i| {
                let x = i as f32;
                RayTriangle::new(
                    Vec3::new(x, 0., 0.),
                    Vec3::new(x + 0.9, 0., 0.),
                    Vec3::new(x, 0., 1.),
                    Vec3::Y,
                    i,
                )
            })
            .collect();
        let scene = SceneGeometry::build(tris, vec![]);
        for i in 0..40u32 {
            let hit = scene
                .closest_hit(Vec3::new(i as f32 + 0.2, 5., 0.2), -Vec3::Y, 0., 100.)
                .expect("hit");
            assert_eq!(scene.triangles[hit.triangle as usize].material(), i);
        }
    }
}
