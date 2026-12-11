//! Terrain block residency and per-view visibility (`0x77e250`).
//!
//! The client walks the camera block window every frame (`0x77ecf0`, see
//! [`crate::terrain_lod`]). For each slot it skips blocks whose data is not
//! loaded (`block+0x18`), asks the view whether the block's bounds
//! (`block+0x54`, `block+0x60`) are visible, stores the answer in `block+0x74`,
//! builds the full-resolution mesh on entry (`0x7c1140`) and counts the visible
//! blocks in `terrain+0x324`; the level rule `0x77e360` then coarsens the mesh
//! already built. Blocks that leave the window are dropped by the loader.
//!
//! This module keeps the same lifecycle for the viewer:
//!
//! * a block enters the resident set when the window first covers it, and its
//!   mesh is built exactly once at the level the rule picked;
//! * it is re-meshed only when its level or edge stitching changes;
//! * it is evicted when the window moves off it, freeing its geometry;
//! * the submitted set is the resident set filtered per view by the same
//!   bounds test the client stores in `block+0x74`.
//!
//! Malformed or missing block data is reported as an error naming the block.

use crate::gpu::Vertex;
use glam::{Mat4, Vec3};

type StitchTask = Box<dyn FnOnce() + Send + 'static>;

struct StitchQueue {
    tasks: std::collections::VecDeque<StitchTask>,
    capacity: usize,
}

/// Process-wide workers for terrain block stitching. Camera-window updates
/// submit small owned jobs to these workers instead of creating and joining a
/// fresh set of OS threads on every crossing.
struct StitchPool {
    shared: std::sync::Arc<(
        std::sync::Mutex<StitchQueue>,
        std::sync::Condvar,
        std::sync::Condvar,
    )>,
}

impl StitchPool {
    fn global() -> &'static Self {
        static POOL: std::sync::OnceLock<StitchPool> = std::sync::OnceLock::new();
        POOL.get_or_init(Self::new)
    }

    fn new() -> Self {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1)
            .min(16);
        let shared = std::sync::Arc::new((
            std::sync::Mutex::new(StitchQueue {
                tasks: std::collections::VecDeque::new(),
                capacity: workers * 2,
            }),
            std::sync::Condvar::new(),
            std::sync::Condvar::new(),
        ));

        let mut started = 0usize;
        for worker in 0..workers {
            let worker_shared = std::sync::Arc::clone(&shared);
            let result = std::thread::Builder::new()
                .name(format!("pwe-terrain-stitch-{worker}"))
                .spawn(move || loop {
                    let task = {
                        let (queue, ready, space) = &*worker_shared;
                        let mut queue = queue.lock().unwrap_or_else(|error| error.into_inner());
                        while queue.tasks.is_empty() {
                            queue = ready.wait(queue).unwrap_or_else(|error| error.into_inner());
                        }
                        let task = queue.tasks.pop_front().expect("ready queue was non-empty");
                        space.notify_one();
                        task
                    };
                    task();
                });
            if result.is_ok() {
                started += 1;
            } else {
                break;
            }
        }

        // A process that cannot create even one worker cannot use the pooled
        // path. Keep this invariant explicit rather than silently deadlocking.
        assert!(started > 0, "could not start a terrain stitching worker");
        Self { shared }
    }

    fn submit(&self, task: StitchTask) {
        let (queue, ready, space) = &*self.shared;
        let mut queue = queue.lock().unwrap_or_else(|error| error.into_inner());
        while queue.tasks.len() >= queue.capacity {
            queue = space.wait(queue).unwrap_or_else(|error| error.into_inner());
        }
        queue.tasks.push_back(task);
        ready.notify_one();
    }
}

fn stitch_panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| {
            payload
                .downcast_ref::<&str>()
                .map(|message| (*message).to_string())
        })
        .unwrap_or_else(|| "unknown panic in terrain stitching worker".to_string())
}

/// One resident block: the geometry built for its level plus the bounds the
/// per-view visibility test needs.
pub struct Block {
    level: u8,
    cases: [u8; 4],
    vertices: std::sync::Arc<[Vertex]>,
    indices: std::sync::Arc<[u32]>,
    /// Computed once when geometry enters residency; reused for GPU slot updates.
    fingerprint: u64,
    /// Largest local index, validated once when the block is inserted.
    max_index: u32,
    /// World-space `[x0, y0, z0, x1, y1, z1]` of the block surface.
    bounds: [f32; 6],
}

/// Result of one residency pass, the viewer's equivalent of the block walk in
/// `0x77e250` and its visible-block counter at `terrain+0x324`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Census {
    /// Blocks holding geometry after the pass.
    pub resident: usize,
    /// Blocks that entered this pass (their mesh was built).
    pub loaded: usize,
    /// Blocks the window moved off, whose geometry was released.
    pub evicted: usize,
    /// Resident blocks re-meshed because their level or stitching changed.
    pub remeshed: usize,
    /// Previously built level/stitch variants restored without rebuilding geometry.
    pub reused: usize,
    /// Triangles held by the resident blocks.
    pub triangles: u32,
}

/// One resident block inside the assembled terrain buffers.
#[derive(Clone, Copy, Debug)]
pub struct Span {
    /// Block coordinates, kept for diagnostics and the tests.
    #[allow(dead_code)]
    pub block: (usize, usize),
    /// Index-buffer range of this block's triangles in the assembled CPU mesh.
    /// The renderer rewrites this to the stable GPU-arena slot before drawing.
    pub start: u32,
    pub count: u32,
    /// Vertex range of this block in the assembled CPU mesh, used only while
    /// populating or refreshing its persistent GPU arena slot.
    pub vertex_start: u32,
    pub vertex_count: u32,
    pub bounds: [f32; 6],
}

/// Lightweight row-major snapshots for the renderer. Geometry stays shared
/// with the residency cache instead of being copied into temporary mesh arrays.
#[derive(Clone)]
pub struct BlockSnapshot {
    pub block: (usize, usize),
    pub fingerprint: u64,
    pub max_index: u32,
    pub vertices: std::sync::Arc<[Vertex]>,
    pub indices: std::sync::Arc<[u32]>,
    pub bounds: [f32; 6],
}

/// Resident block geometry, owned across rebuilds so that entering blocks are
/// the only ones meshed and evicted blocks release their vertices.
type VariantKey = ((usize, usize), u8, [u8; 4]);

/// Keep recently used detail/stitch variants for quick LOD-boundary re-entry.
const MAX_VARIANT_CACHE_ENTRIES: usize = 512;
const MAX_VARIANT_CACHE_BYTES: usize = 64 * 1024 * 1024;

#[derive(Default)]
pub struct Residency {
    blocks: std::collections::HashMap<(usize, usize), Block>,
    variants: std::collections::HashMap<VariantKey, Block>,
    variant_order: std::collections::VecDeque<VariantKey>,
    variant_bytes: usize,
    // Maintained incrementally so the diagnostic is O(1) between rebuilds.
    triangles: u32,
}

fn geometry_fingerprint(vertices: &[Vertex], indices: &[u32]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    bytemuck::cast_slice::<Vertex, u8>(vertices).hash(&mut hasher);
    indices.hash(&mut hasher);
    hasher.finish()
}

impl Residency {
    /// Resident block count; the draw path uses the assembled buffers, this is
    /// the standalone census used by tests.
    #[allow(dead_code)]
    pub fn resident(&self) -> usize {
        self.blocks.len()
    }

    pub fn triangles(&self) -> u32 {
        self.triangles
    }

    fn block_variant_bytes(block: &Block) -> usize {
        std::mem::size_of_val(block.vertices.as_ref())
            .saturating_add(std::mem::size_of_val(block.indices.as_ref()))
    }

    fn cache_variant(&mut self, key: (usize, usize), block: Block) {
        let variant = (key, block.level, block.cases);
        if let Some(previous) = self.variants.remove(&variant) {
            self.variant_bytes = self
                .variant_bytes
                .saturating_sub(Self::block_variant_bytes(&previous));
            self.variant_order.retain(|entry| *entry != variant);
        }
        self.variant_bytes = self
            .variant_bytes
            .saturating_add(Self::block_variant_bytes(&block));
        self.variants.insert(variant, block);
        self.variant_order.push_back(variant);
        while self.variants.len() > MAX_VARIANT_CACHE_ENTRIES
            || self.variant_bytes > MAX_VARIANT_CACHE_BYTES
        {
            let Some(oldest) = self.variant_order.pop_front() else {
                break;
            };
            if let Some(previous) = self.variants.remove(&oldest) {
                self.variant_bytes = self
                    .variant_bytes
                    .saturating_sub(Self::block_variant_bytes(&previous));
            }
        }
    }

    fn take_cached_variant(
        &mut self,
        key: (usize, usize),
        level: u8,
        cases: [u8; 4],
    ) -> Option<Block> {
        let variant = (key, level, cases);
        let block = self.variants.remove(&variant)?;
        self.variant_order.retain(|entry| *entry != variant);
        self.variant_bytes = self
            .variant_bytes
            .saturating_sub(Self::block_variant_bytes(&block));
        Some(block)
    }

    /// Remove active geometry but retain its exact LOD/stitch variant.
    fn remove_block(&mut self, key: (usize, usize)) -> bool {
        let Some(block) = self.blocks.remove(&key) else {
            return false;
        };
        self.triangles = self
            .triangles
            .saturating_sub((block.indices.len() / 3) as u32);
        self.cache_variant(key, block);
        true
    }

    fn insert_block(&mut self, key: (usize, usize), mut block: Block) {
        // Worker-built geometry has no fingerprint yet. Cached blocks retain
        // their validated hash/index bounds and can be restored without a scan.
        if block.fingerprint == 0 {
            block.fingerprint = geometry_fingerprint(&block.vertices, &block.indices);
            block.max_index = block.indices.iter().copied().max().unwrap_or(0);
        }
        let new_triangles = (block.indices.len() / 3) as u32;
        if let Some(previous) = self.blocks.insert(key, block) {
            self.triangles = self
                .triangles
                .saturating_sub((previous.indices.len() / 3) as u32);
        }
        self.triangles = self.triangles.saturating_add(new_triangles);
    }

    /// Apply one window to the resident set: evict blocks outside it, build the
    /// blocks that entered and re-mesh the ones whose level changed. `level_of`
    /// returns `0` for a block the rule does not draw.
    pub fn update<L, B, I>(
        &mut self,
        window: &crate::terrain_lod::Window,
        level_of: L,
        build: B,
    ) -> Result<Census, String>
    where
        L: Fn(usize, usize) -> u8,
        B: FnMut(usize, usize, u8) -> Result<(Vec<Vertex>, I, [f32; 6]), String>,
        I: Into<std::sync::Arc<[u32]>>,
    {
        self.update_stitched(window, |x, y| (level_of(x, y), [0; 4]), build)
    }

    /// Stitching is geometry: a neighbor can change our boundary without
    /// changing our own resolution. Include all four cases in the cache key.
    pub fn update_stitched<L, B, I>(
        &mut self,
        window: &crate::terrain_lod::Window,
        state_of: L,
        mut build: B,
    ) -> Result<Census, String>
    where
        L: Fn(usize, usize) -> (u8, [u8; 4]),
        B: FnMut(usize, usize, u8) -> Result<(Vec<Vertex>, I, [f32; 6]), String>,
        I: Into<std::sync::Arc<[u32]>>,
    {
        let mut census = Census::default();
        // Keep recently evicted blocks as bounded LOD variants so a quick
        // camera return can restore their geometry without rebuilding.
        let outside: Vec<_> = self
            .blocks
            .keys()
            .filter(|&&(x, y)| !window.contains(x, y))
            .copied()
            .collect();
        for key in outside {
            census.evicted += usize::from(self.remove_block(key));
        }
        for y in window.y0..window.y1 {
            for x in window.x0..window.x1 {
                let key = (x, y);
                let (level, cases) = state_of(x, y);
                if level == 0 {
                    // No mesh for this block (`block+0x70 == 0`).
                    census.evicted += usize::from(self.remove_block(key));
                    continue;
                }
                let stale = match self.blocks.get(&key) {
                    Some(block) => block.level != level || block.cases != cases,
                    None => true,
                };
                if !stale {
                    continue;
                }
                if let Some(cached) = self.take_cached_variant(key, level, cases) {
                    if self.blocks.contains_key(&key) {
                        self.remove_block(key);
                    }
                    self.insert_block(key, cached);
                    census.reused += 1;
                    continue;
                }

                // Build before replacing the active variant so a failed builder
                // cannot discard the last valid terrain geometry.
                let (vertices, indices, bounds) = build(x, y, level)
                    .map_err(|e| format!("terrain block ({x},{y}) level {level}: {e}"))?;
                let was_present = self.blocks.contains_key(&key);
                if was_present {
                    self.remove_block(key);
                    census.remeshed += 1;
                } else {
                    census.loaded += 1;
                }
                self.insert_block(
                    key,
                    Block {
                        level,
                        cases,
                        vertices: vertices.into(),
                        indices: indices.into(),
                        fingerprint: 0,
                        max_index: 0,
                        bounds,
                    },
                );
            }
        }
        census.resident = self.blocks.len();
        census.triangles = self.triangles;
        Ok(census)
    }

    /// Parallel variant of [`Self::update_stitched`] for fast camera
    /// flythroughs: collects all entering or re-meshed blocks and builds their
    /// stitched surfaces concurrently across CPU cores when 4 or more blocks
    /// are stale in the same crossing.
    pub fn update_stitched_parallel<L, B, I>(
        &mut self,
        window: &crate::terrain_lod::Window,
        state_of: L,
        build: B,
    ) -> Result<Census, String>
    where
        L: Fn(usize, usize) -> (u8, [u8; 4]),
        B: Fn(usize, usize, u8, [u8; 4]) -> Result<(Vec<Vertex>, I, [f32; 6]), String>
            + Send
            + Sync
            + 'static,
        I: Into<std::sync::Arc<[u32]>> + Send + 'static,
    {
        let mut census = Census::default();
        let outside: Vec<_> = self
            .blocks
            .keys()
            .filter(|&&(x, y)| !window.contains(x, y))
            .copied()
            .collect();
        for key in outside {
            census.evicted += usize::from(self.remove_block(key));
        }
        let mut stale: Vec<(usize, usize, u8, [u8; 4], bool)> = Vec::new();
        for y in window.y0..window.y1 {
            for x in window.x0..window.x1 {
                let key = (x, y);
                let (level, cases) = state_of(x, y);
                if level == 0 {
                    census.evicted += usize::from(self.remove_block(key));
                    continue;
                }
                let current = self
                    .blocks
                    .get(&key)
                    .map(|block| (block.level, block.cases));
                if current == Some((level, cases)) {
                    continue;
                }
                if let Some(cached) = self.take_cached_variant(key, level, cases) {
                    if current.is_some() {
                        self.remove_block(key);
                    }
                    self.insert_block(key, cached);
                    census.reused += 1;
                } else {
                    stale.push((x, y, level, cases, current.is_some()));
                }
            }
        }

        if stale.len() >= 4 {
            let build = std::sync::Arc::new(build);
            let (tx, rx) = std::sync::mpsc::channel();
            let pool = StitchPool::global();

            // Each job owns its callback reference and its input tuple. The
            // queue is bounded to two jobs per worker, so a large camera jump
            // cannot turn the persistent pool into an unbounded geometry queue.
            for (order, (x, y, level, cases, was_present)) in stale.iter().copied().enumerate() {
                let build = std::sync::Arc::clone(&build);
                let tx = tx.clone();
                pool.submit(Box::new(move || {
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        build(x, y, level, cases)
                    }))
                    .map_err(stitch_panic_message)
                    .and_then(|result| result)
                    .map_err(|error| {
                        format!("terrain block ({x},{y}) level {level}: {error}")
                    });
                    if tx
                        .send((order, x, y, level, cases, was_present, result))
                        .is_err()
                    {
                        eprintln!(
                            "[TerrainStitch] result receiver closed while delivering block ({x},{y})"
                        );
                    }
                }));
            }
            drop(tx);

            // Workers complete out of order. Reassemble by the original
            // row-major stale list so vertex/index append order remains stable.
            let mut built: Vec<
                Option<(usize, usize, u8, [u8; 4], bool, Vec<Vertex>, I, [f32; 6])>,
            > = (0..stale.len()).map(|_| None).collect();
            let mut first_error = None;
            for _ in 0..stale.len() {
                let (order, x, y, level, cases, was_present, result) = rx
                    .recv()
                    .map_err(|_| "terrain stitching worker pool stopped unexpectedly")?;
                match result {
                    Ok((vertices, indices, bounds)) => {
                        built[order] =
                            Some((x, y, level, cases, was_present, vertices, indices, bounds));
                    }
                    Err(error) if first_error.is_none() => first_error = Some(error),
                    Err(_) => {}
                }
            }
            if let Some(error) = first_error {
                return Err(error);
            }

            for item in built {
                let (x, y, level, cases, was_present, vertices, indices, bounds) =
                    item.ok_or("terrain stitching worker omitted a block result")?;
                if was_present {
                    self.remove_block((x, y));
                    census.remeshed += 1;
                } else {
                    census.loaded += 1;
                }
                self.insert_block(
                    (x, y),
                    Block {
                        level,
                        cases,
                        vertices: vertices.into(),
                        indices: indices.into(),
                        fingerprint: 0,
                        max_index: 0,
                        bounds,
                    },
                );
            }
        } else {
            for (x, y, level, cases, was_present) in stale {
                let (vertices, indices, bounds) = build(x, y, level, cases)
                    .map_err(|e| format!("terrain block ({x},{y}) level {level}: {e}"))?;
                if was_present {
                    self.remove_block((x, y));
                    census.remeshed += 1;
                } else {
                    census.loaded += 1;
                }
                self.insert_block(
                    (x, y),
                    Block {
                        level,
                        cases,
                        vertices: vertices.into(),
                        indices: indices.into(),
                        fingerprint: 0,
                        max_index: 0,
                        bounds,
                    },
                );
            }
        }
        census.resident = self.blocks.len();
        census.triangles = self.triangles();
        Ok(census)
    }

    /// Snapshot resident blocks in deterministic row-major order without
    /// concatenating their geometry into temporary CPU vertex/index buffers.
    pub fn snapshot(&self, window: &crate::terrain_lod::Window) -> Vec<BlockSnapshot> {
        let mut blocks = Vec::with_capacity(self.blocks.len());
        for y in window.y0..window.y1 {
            for x in window.x0..window.x1 {
                let Some(block) = self.blocks.get(&(x, y)) else {
                    continue;
                };
                if block.indices.is_empty() {
                    continue;
                }
                blocks.push(BlockSnapshot {
                    block: (x, y),
                    fingerprint: block.fingerprint,
                    max_index: block.max_index,
                    vertices: std::sync::Arc::clone(&block.vertices),
                    indices: std::sync::Arc::clone(&block.indices),
                    bounds: block.bounds,
                });
            }
        }
        blocks
    }

    /// Append the resident blocks of `window` to the terrain buffers in window
    /// order and report the index range each one occupies. Kept for CPU-only
    /// callers and tests; production rendering uses `snapshot`.
    pub fn append(
        &self,
        window: &crate::terrain_lod::Window,
        vertices: &mut Vec<Vertex>,
        indices: &mut Vec<u32>,
    ) -> Vec<Span> {
        // Count first, then append directly in window order. Keeping a
        // temporary Vec of (coordinate, &Block) used to allocate and retain a
        // second list on every terrain-window rebuild even though the resident
        // HashMap already provides all the data needed for both passes.
        let (mut total_v, mut total_i, mut span_count) = (0, 0, 0);
        for y in window.y0..window.y1 {
            for x in window.x0..window.x1 {
                if let Some(block) = self.blocks.get(&(x, y)) {
                    if !block.indices.is_empty() {
                        total_v += block.vertices.len();
                        total_i += block.indices.len();
                        span_count += 1;
                    }
                }
            }
        }
        vertices.reserve_exact(total_v);
        indices.reserve_exact(total_i);
        let mut spans = Vec::with_capacity(span_count);
        for y in window.y0..window.y1 {
            for x in window.x0..window.x1 {
                let Some(block) = self.blocks.get(&(x, y)) else {
                    continue;
                };
                if block.indices.is_empty() {
                    continue;
                }
                let base = vertices.len() as u32;
                let start = indices.len() as u32;
                vertices.extend_from_slice(&block.vertices);
                indices.extend(block.indices.iter().map(|i| base + *i));
                spans.push(Span {
                    block: (x, y),
                    start,
                    count: block.indices.len() as u32,
                    vertex_start: base,
                    vertex_count: block.vertices.len() as u32,
                    bounds: block.bounds,
                });
            }
        }

        spans
    }
}

/// Conservative bounding-box/frustum test, the viewer's stand-in for the view
/// call that fills `block+0x74`: a box is culled only when all eight corners
/// fall outside the same clip plane, so nothing that could be on screen is
/// dropped.
pub fn in_frustum(matrix: Mat4, bounds: [f32; 6]) -> bool {
    intersects(&planes(matrix), bounds)
}

fn planes(matrix: Mat4) -> [[f32; 4]; 6] {
    let m = matrix.to_cols_array();
    [
        [m[3] + m[0], m[7] + m[4], m[11] + m[8], m[15] + m[12]],
        [m[3] - m[0], m[7] - m[4], m[11] - m[8], m[15] - m[12]],
        [m[3] + m[1], m[7] + m[5], m[11] + m[9], m[15] + m[13]],
        [m[3] - m[1], m[7] - m[5], m[11] - m[9], m[15] - m[13]],
        [m[2], m[6], m[10], m[14]],
        [m[3] - m[2], m[7] - m[6], m[11] - m[10], m[15] - m[14]],
    ]
}

fn planes_rect(matrix: Mat4, rect: [f32; 4]) -> [[f32; 4]; 6] {
    let m = matrix.to_cols_array();
    let r0 = [m[0], m[4], m[8], m[12]];
    let r1 = [m[1], m[5], m[9], m[13]];
    let r2 = [m[2], m[6], m[10], m[14]];
    let r3 = [m[3], m[7], m[11], m[15]];
    let [left, right, bottom, top] = rect;
    [
        std::array::from_fn(|i| r0[i] - left * r3[i]),
        std::array::from_fn(|i| right * r3[i] - r0[i]),
        std::array::from_fn(|i| r1[i] - bottom * r3[i]),
        std::array::from_fn(|i| top * r3[i] - r1[i]),
        r2,
        std::array::from_fn(|i| r3[i] - r2[i]),
    ]
}

fn intersects(planes: &[[f32; 4]; 6], bounds: [f32; 6]) -> bool {
    for &[a, b, c, d] in planes {
        let px = if a >= 0.0 { bounds[3] } else { bounds[0] };
        let py = if b >= 0.0 { bounds[4] } else { bounds[1] };
        let pz = if c >= 0.0 { bounds[5] } else { bounds[2] };
        if a * px + b * py + c * pz + d < 0.0 {
            return false;
        }
    }
    true
}

/// Merge the visible blocks of one view into contiguous index ranges, so a
/// frame is submitted as a handful of draw calls instead of one per block.
pub fn visible_runs(spans: &[Span], matrix: Mat4) -> Vec<(u32, u32)> {
    let mut runs: Vec<(u32, u32)> = Vec::with_capacity(spans.len().min(64));
    visible_runs_into(spans, matrix, &mut runs);
    runs
}

/// [`visible_runs`] into a caller-owned buffer.
///
/// The draw path runs this once per view (main, reflection, above-water, minimap)
/// on every frame, so it keeps one buffer per view and clears it instead of
/// handing out a fresh `Vec` each time. The result is identical: `runs` is
/// emptied first and refilled in span order.
pub fn visible_runs_into(spans: &[Span], matrix: Mat4, runs: &mut Vec<(u32, u32)>) {
    visible_runs_with_planes_into(spans, &planes(matrix), runs, true);
}

/// Near terrain uses one draw record per resident block because each block's
/// local index buffer is based at a different vertex slot. Far meshes keep the
/// adjacent-run merge used by their single shared vertex buffer.
pub fn visible_block_runs_into(spans: &[Span], matrix: Mat4, runs: &mut Vec<(u32, u32)>) {
    visible_runs_with_planes_into(spans, &planes(matrix), runs, false);
}

/// Restrict a view's terrain runs to a scissor rectangle in NDC
/// (left, right, bottom, top). Used by far-water views.
pub fn visible_runs_rect_into(
    spans: &[Span],
    matrix: Mat4,
    rect: [f32; 4],
    runs: &mut Vec<(u32, u32)>,
) {
    visible_runs_with_planes_into(spans, &planes_rect(matrix, rect), runs, true);
}

/// Near-terrain variant of visible_runs_rect_into, retaining one command per
/// block so each command can carry its own base vertex.
pub fn visible_block_runs_rect_into(
    spans: &[Span],
    matrix: Mat4,
    rect: [f32; 4],
    runs: &mut Vec<(u32, u32)>,
) {
    visible_runs_with_planes_into(spans, &planes_rect(matrix, rect), runs, false);
}

fn visible_runs_with_planes_into(
    spans: &[Span],
    planes: &[[f32; 4]; 6],
    runs: &mut Vec<(u32, u32)>,
    merge_adjacent: bool,
) {
    runs.clear();
    runs.reserve(spans.len().min(256));
    for span in spans {
        if span.count == 0 || !intersects(planes, span.bounds) {
            continue;
        }
        if merge_adjacent {
            if let Some(last) = runs.last_mut() {
                if last.0 + last.1 == span.start {
                    last.1 += span.count;
                    continue;
                }
            }
        }
        runs.push((span.start, span.count));
    }
}

/// Visible block count for one view (`terrain+0x324`). The draw path submits
/// `visible_runs`; this stays as the standalone census.
#[allow(dead_code)]
pub fn visible_blocks(spans: &[Span], matrix: Mat4) -> usize {
    let planes = planes(matrix);
    spans
        .iter()
        .filter(|s| s.count != 0 && intersects(&planes, s.bounds))
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain_lod::Window;

    fn vertex(x: f32) -> Vertex {
        Vertex {
            pos: [x, 0., 0.],
            normal: [0., 1., 0.],
            uv: [0.; 2],
            color: [1.; 4],
            kind: 0.,
            diffuse: 0xffff_ffff,
            night_diffuse: 0xffff_ffff,
        }
    }

    /// A two-cell-wide block whose bounds stay in front of the camera.
    fn block(x: f32) -> (Vec<Vertex>, Vec<u32>, [f32; 6]) {
        (
            vec![vertex(x), vertex(x + 1.)],
            vec![0, 1, 0],
            [x, 0., 0., x + 1., 0., 1.],
        )
    }

    fn window(x0: usize, y0: usize, x1: usize, y1: usize) -> Window {
        Window { x0, y0, x1, y1 }
    }

    #[test]
    fn block_local_index_runs_do_not_merge_across_vertex_slots() {
        let span = |start, vertex_start| Span {
            block: (start as usize, 0),
            start,
            count: 3,
            vertex_start,
            vertex_count: 3,
            bounds: [-0.5, -0.5, 0.0, 0.5, 0.5, 0.5],
        };
        let spans = [span(0, 0), span(3, 4096)];
        let mut local_runs = Vec::new();
        visible_block_runs_into(&spans, Mat4::IDENTITY, &mut local_runs);
        assert_eq!(local_runs, [(0, 3), (3, 3)]);

        // The far mesh has one shared vertex buffer and retains the cheaper
        // adjacent-index merge.
        let mut shared_runs = Vec::new();
        visible_runs_into(&spans, Mat4::IDENTITY, &mut shared_runs);
        assert_eq!(shared_runs, [(0, 6)]);
    }

    #[test]
    fn append_exposes_each_blocks_source_vertex_range() {
        let mut residency = Residency::default();
        let win = window(0, 0, 2, 1);
        residency
            .update_stitched(&win, |_, _| (3, [0; 4]), |x, _, _| Ok(block(x as f32)))
            .unwrap();

        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let spans = residency.append(&win, &mut vertices, &mut indices);

        assert_eq!(spans.len(), 2);
        assert_eq!((spans[0].vertex_start, spans[0].vertex_count), (0, 2));
        assert_eq!((spans[1].vertex_start, spans[1].vertex_count), (2, 2));
        assert_eq!((spans[0].start, spans[0].count), (0, 3));
        assert_eq!((spans[1].start, spans[1].count), (3, 3));
        assert_eq!(indices, vec![0, 1, 0, 2, 3, 2]);
    }

    #[test]
    fn snapshots_share_resident_geometry_and_keep_a_stable_fingerprint() {
        let mut residency = Residency::default();
        let win = window(0, 0, 2, 1);
        residency
            .update_stitched(&win, |_, _| (3, [0; 4]), |x, _, _| Ok(block(x as f32)))
            .unwrap();

        let first = residency.snapshot(&win);
        assert_eq!(first.len(), 2);
        for snapshot in &first {
            let resident = &residency.blocks[&snapshot.block];
            assert!(std::sync::Arc::ptr_eq(
                &snapshot.vertices,
                &resident.vertices
            ));
            assert!(std::sync::Arc::ptr_eq(&snapshot.indices, &resident.indices));
            assert_eq!(snapshot.fingerprint, resident.fingerprint);
            assert_eq!(
                snapshot.max_index as usize,
                resident.indices.iter().copied().max().unwrap_or(0) as usize
            );
        }

        let unchanged = residency
            .update_stitched(
                &win,
                |_, _| (3, [0; 4]),
                |_, _, _| -> Result<(Vec<Vertex>, Vec<u32>, [f32; 6]), String> {
                    panic!("unchanged blocks must not be rebuilt")
                },
            )
            .unwrap();
        assert_eq!(unchanged.loaded + unchanged.remeshed, 0);
        let second = residency.snapshot(&win);
        assert_eq!(second[0].fingerprint, first[0].fingerprint);
        assert!(std::sync::Arc::ptr_eq(
            &second[0].vertices,
            &first[0].vertices
        ));
    }

    #[test]
    fn parallel_residency_shares_immutable_index_topology() {
        let topology: std::sync::Arc<[u32]> = vec![0, 1, 0].into();
        let shared = std::sync::Arc::clone(&topology);
        let mut residency = Residency::default();
        let win = window(0, 0, 4, 1);
        residency
            .update_stitched_parallel(
                &win,
                |_, _| (3, [0; 4]),
                move |x, _, _, _| {
                    Ok((
                        vec![vertex(x as f32), vertex(x as f32 + 1.)],
                        std::sync::Arc::clone(&shared),
                        [x as f32, 0., 0., x as f32 + 1., 0., 1.],
                    ))
                },
            )
            .unwrap();

        let first = &residency.blocks[&(0, 0)].indices;
        for x in 1..4 {
            assert!(
                std::sync::Arc::ptr_eq(first, &residency.blocks[&(x, 0)].indices),
                "resident block {x} duplicated an immutable terrain index topology"
            );
        }
    }

    #[test]
    fn parallel_updates_keep_the_triangle_census_incremental() {
        let mut residency = Residency::default();
        let first = window(0, 0, 3, 2);
        let census = residency
            .update_stitched_parallel(&first, |_, _| (3, [0; 4]), |x, _, _, _| Ok(block(x as f32)))
            .unwrap();
        assert_eq!(census.loaded, 6);
        assert_eq!(census.triangles, 6);
        assert_eq!(residency.triangles(), 6);

        let unchanged = residency
            .update_stitched_parallel(
                &first,
                |_, _| (3, [0; 4]),
                |_, _, _, _| -> Result<(Vec<Vertex>, Vec<u32>, [f32; 6]), String> {
                    panic!("unchanged terrain blocks must not be rebuilt")
                },
            )
            .unwrap();
        assert_eq!(unchanged.loaded, 0);
        assert_eq!(unchanged.remeshed, 0);
        assert_eq!(unchanged.triangles, 6);

        let shifted = window(1, 0, 4, 2);
        let moved = residency
            .update_stitched_parallel(
                &shifted,
                |_, _| (3, [0; 4]),
                |x, _, _, _| Ok(block(x as f32)),
            )
            .unwrap();
        assert_eq!(moved.evicted, 2);
        assert_eq!(moved.loaded, 2);
        assert_eq!(moved.triangles, 6);

        let disabled = residency
            .update_stitched_parallel(
                &shifted,
                |x, y| (if x == 1 && y == 0 { 0 } else { 3 }, [0; 4]),
                |_, _, _, _| -> Result<(Vec<Vertex>, Vec<u32>, [f32; 6]), String> {
                    panic!("level-zero blocks must not be built")
                },
            )
            .unwrap();
        assert_eq!(disabled.evicted, 1);
        assert_eq!(disabled.triangles, 5);
        assert_eq!(residency.triangles(), 5);
    }

    #[test]
    fn persistent_stitch_workers_survive_a_panicking_block_builder() {
        let mut residency = Residency::default();
        let win = window(0, 0, 4, 1);
        let failed = residency
            .update_stitched_parallel(
                &win,
                |_, _| (3, [0; 4]),
                |_, _, _, _| -> Result<(Vec<Vertex>, Vec<u32>, [f32; 6]), String> {
                    panic!("fixture stitching panic")
                },
            )
            .unwrap_err();
        assert!(failed.contains("fixture stitching panic"), "{failed}");

        let built = residency
            .update_stitched_parallel(&win, |_, _| (3, [0; 4]), |x, _, _, _| Ok(block(x as f32)))
            .unwrap();
        assert_eq!(built.loaded, 4);
        assert_eq!(built.triangles, 4);
    }

    #[test]
    fn serial_and_parallel_stitching_produce_identical_geometry_bytes() {
        let win = window(0, 0, 5, 3);
        let state = |_, _| (3, [0, 0, 0, 0]);
        let mut serial = Residency::default();
        let mut parallel = Residency::default();

        serial
            .update_stitched(&win, state, |x, _, _| Ok(block(x as f32)))
            .unwrap();
        parallel
            .update_stitched_parallel(&win, state, |x, _, _, _| Ok(block(x as f32)))
            .unwrap();

        let serial_blocks = serial.snapshot(&win);
        let parallel_blocks = parallel.snapshot(&win);
        assert_eq!(serial_blocks.len(), parallel_blocks.len());
        for (serial, parallel) in serial_blocks.iter().zip(&parallel_blocks) {
            assert_eq!(serial.block, parallel.block);
            assert_eq!(serial.fingerprint, parallel.fingerprint);
            assert_eq!(
                bytemuck::cast_slice::<Vertex, u8>(serial.vertices.as_ref()),
                bytemuck::cast_slice::<Vertex, u8>(parallel.vertices.as_ref()),
                "vertex payload differs for block {:?}",
                serial.block
            );
            assert_eq!(
                serial.indices.as_ref(),
                parallel.indices.as_ref(),
                "index payload differs for block {:?}",
                serial.block
            );
            assert_eq!(serial.bounds, parallel.bounds);
        }
    }

    #[test]
    fn neighbor_stitch_changes_invalidate_an_unchanged_level() {
        let mut r = Residency::default();
        let win = window(0, 0, 2, 1);
        r.update_stitched(&win, |_, _| (3, [0; 4]), |x, _, _| Ok(block(x as f32)))
            .unwrap();
        let c = r
            .update_stitched(
                &win,
                |x, _| (3, if x == 0 { [0, 0, 0, 1] } else { [0; 4] }),
                |x, _, level| {
                    assert_eq!((x, level), (0, 3));
                    Ok(block(x as f32))
                },
            )
            .unwrap();
        assert_eq!(c.remeshed, 1);
        let c = r
            .update_stitched(
                &win,
                |x, _| (3, if x == 0 { [0, 0, 0, 1] } else { [0; 4] }),
                |_, _, _| -> Result<(Vec<Vertex>, Vec<u32>, [f32; 6]), String> {
                    panic!("unchanged stitched mesh must be reused")
                },
            )
            .unwrap();
        assert_eq!(c.remeshed, 0);
    }

    #[test]
    fn level_zero_removes_previously_resident_geometry() {
        let mut r = Residency::default();
        let win = window(0, 0, 1, 1);
        r.update(&win, |_, _| 3, |_, _, _| Ok(block(0.))).unwrap();
        let c = r
            .update(
                &win,
                |_, _| 0,
                |_, _, _| -> Result<(Vec<Vertex>, Vec<u32>, [f32; 6]), String> {
                    panic!("disabled")
                },
            )
            .unwrap();
        assert_eq!(c.resident, 0);
        assert_eq!(c.triangles, 0);
    }

    #[test]
    fn blocks_enter_with_the_window_and_are_evicted_when_it_leaves() {
        let mut residency = Residency::default();
        let first = window(0, 0, 2, 2);
        let census = residency
            .update(&first, |_, _| 3, |x, y, _| Ok(block(x as f32)))
            .expect("builds");
        assert_eq!(
            census,
            Census {
                resident: 4,
                loaded: 4,
                evicted: 0,
                remeshed: 0,
                reused: 0,
                triangles: 4
            }
        );
        // Slide one block east: the west column leaves, the east column enters.
        let second = window(1, 0, 3, 2);
        let census = residency
            .update(&second, |_, _| 3, |x, y, _| Ok(block(x as f32)))
            .expect("builds");
        assert_eq!(census.loaded, 2);
        assert_eq!(census.evicted, 2);
        assert_eq!(census.remeshed, 0);
        assert_eq!(residency.resident(), 4);
        // Only the blocks the window still covers are drawn.
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let spans = residency.append(&second, &mut vertices, &mut indices);
        assert_eq!(spans.len(), 4);
        assert!(spans.iter().all(|s| s.block.0 >= 1));
        assert_eq!(indices.len(), 12);
    }

    #[test]
    fn returning_to_a_recent_lod_level_reuses_the_exact_cached_mesh() {
        let mut residency = Residency::default();
        let win = window(0, 0, 1, 1);
        residency
            .update_stitched(&win, |_, _| (3, [0; 4]), |_, _, _| Ok(block(1.0)))
            .unwrap();
        let original = residency.snapshot(&win).remove(0);

        let coarser = residency
            .update_stitched(&win, |_, _| (2, [0; 4]), |_, _, _| Ok(block(2.0)))
            .unwrap();
        assert_eq!(coarser.remeshed, 1);
        assert_eq!(coarser.reused, 0);

        let restored = residency
            .update_stitched(
                &win,
                |_, _| (3, [0; 4]),
                |_, _, _| -> Result<(Vec<Vertex>, Vec<u32>, [f32; 6]), String> {
                    panic!("recently used detailed terrain must be restored from the variant cache")
                },
            )
            .unwrap();
        assert_eq!(restored.reused, 1);
        assert_eq!(restored.loaded, 0);
        assert_eq!(restored.remeshed, 0);
        assert_eq!(restored.triangles, 1);

        let now = residency.snapshot(&win).remove(0);
        assert_eq!(now.fingerprint, original.fingerprint);
        assert!(std::sync::Arc::ptr_eq(&now.vertices, &original.vertices));
        assert!(std::sync::Arc::ptr_eq(&now.indices, &original.indices));

        let restored_coarser = residency
            .update_stitched(
                &win,
                |_, _| (2, [0; 4]),
                |_, _, _| -> Result<(Vec<Vertex>, Vec<u32>, [f32; 6]), String> {
                    panic!("the previous coarser variant must also remain cached")
                },
            )
            .unwrap();
        assert_eq!(restored_coarser.reused, 1);
    }

    #[test]
    fn parallel_residency_restores_cached_lod_variants_without_worker_jobs() {
        let win = window(0, 0, 4, 1);
        let mut residency = Residency::default();
        residency
            .update_stitched_parallel(&win, |_, _| (3, [0; 4]), |x, _, _, _| Ok(block(x as f32)))
            .unwrap();
        let original = residency.snapshot(&win);

        residency
            .update_stitched_parallel(
                &win,
                |_, _| (2, [0; 4]),
                |x, _, _, _| Ok(block(x as f32 + 10.0)),
            )
            .unwrap();

        let restored = residency
            .update_stitched_parallel(
                &win,
                |_, _| (3, [0; 4]),
                |_, _, _, _| -> Result<(Vec<Vertex>, Vec<u32>, [f32; 6]), String> {
                    panic!("all requested variants are cached; no worker should be scheduled")
                },
            )
            .unwrap();
        assert_eq!(restored.reused, 4);
        assert_eq!(restored.loaded, 0);
        assert_eq!(restored.remeshed, 0);
        let current = residency.snapshot(&win);
        for (before, after) in original.iter().zip(&current) {
            assert_eq!(before.fingerprint, after.fingerprint);
            assert!(std::sync::Arc::ptr_eq(&before.vertices, &after.vertices));
            assert!(std::sync::Arc::ptr_eq(&before.indices, &after.indices));
        }
    }

    #[test]
    fn stitch_edge_cases_are_part_of_the_cached_variant_key() {
        let mut residency = Residency::default();
        let win = window(0, 0, 1, 1);
        residency
            .update_stitched(&win, |_, _| (3, [0; 4]), |_, _, _| Ok(block(1.0)))
            .unwrap();
        residency
            .update_stitched(&win, |_, _| (3, [0, 0, 0, 1]), |_, _, _| Ok(block(2.0)))
            .unwrap();

        let calls = std::cell::Cell::new(0);
        let restored = residency
            .update_stitched(
                &win,
                |_, _| (3, [0; 4]),
                |_, _, _| {
                    calls.set(calls.get() + 1);
                    Err::<(Vec<Vertex>, Vec<u32>, [f32; 6]), String>("unexpected rebuild".into())
                },
            )
            .unwrap();
        assert_eq!(calls.get(), 0);
        assert_eq!(restored.reused, 1);
        assert_eq!(residency.blocks[&(0, 0)].cases, [0; 4]);
    }

    #[test]
    fn cached_lod_variants_stay_within_entry_and_byte_budgets() {
        let mut residency = Residency::default();
        let count = MAX_VARIANT_CACHE_ENTRIES + 1;
        let win = window(0, 0, count, 1);
        residency
            .update_stitched(&win, |_, _| (3, [0; 4]), |x, _, _| Ok(block(x as f32)))
            .unwrap();
        let disabled = residency
            .update_stitched(
                &win,
                |_, _| (0, [0; 4]),
                |_, _, _| -> Result<(Vec<Vertex>, Vec<u32>, [f32; 6]), String> {
                    panic!("level-zero terrain must not be rebuilt")
                },
            )
            .unwrap();
        assert_eq!(disabled.evicted, count);
        assert!(residency.variants.len() <= MAX_VARIANT_CACHE_ENTRIES);
        assert!(residency.variant_bytes <= MAX_VARIANT_CACHE_BYTES);
        assert!(!residency.variants.contains_key(&((0, 0), 3, [0; 4])));
        assert!(residency
            .variants
            .contains_key(&((count - 1, 0), 3, [0; 4])));
    }

    #[test]
    fn a_level_change_re_meshes_only_that_block() {
        let mut residency = Residency::default();
        let win = window(0, 0, 2, 1);
        residency
            .update(&win, |_, _| 3, |x, y, _| Ok(block(x as f32)))
            .expect("builds");
        let census = residency
            .update(
                &win,
                |x, _| if x == 1 { 2 } else { 3 },
                |x, y, level| {
                    assert_eq!(level, 2, "only block 1 changed level");
                    Ok(block(x as f32 + 0.5))
                },
            )
            .expect("builds");
        assert_eq!(census.remeshed, 1);
        assert_eq!(census.loaded, 0);
        assert_eq!(census.evicted, 0);
        assert_eq!(census.resident, 2);
    }

    #[test]
    fn a_block_that_cannot_be_built_is_named() {
        let mut residency = Residency::default();
        let err = residency
            .update(
                &window(0, 0, 2, 1),
                |_, _| 3,
                |x, y, _| {
                    if (x, y) == (1, 0) {
                        Err("truncated height data".into())
                    } else {
                        Ok(block(x as f32))
                    }
                },
            )
            .expect_err("must fail");
        assert!(err.contains("(1,0)"), "{err}");
        assert!(err.contains("truncated height data"), "{err}");
    }

    #[test]
    fn a_level_zero_block_is_not_built() {
        let mut residency = Residency::default();
        let census = residency
            .update(
                &window(0, 0, 3, 1),
                |x, _| if x == 1 { 0 } else { 3 },
                |x, _, _| Ok(block(x as f32)),
            )
            .expect("builds");
        assert_eq!(census.resident, 2);
        assert_eq!(census.loaded, 2);
    }

    #[test]
    fn frustum_test_keeps_what_is_on_screen_and_drops_what_is_behind() {
        let identity = Mat4::IDENTITY;
        // In front of the camera, inside the unit cube.
        assert!(in_frustum(identity, [-0.5, -0.5, 0.25, 0.5, 0.5, 0.75]));
        // Entirely behind the near plane.
        assert!(!in_frustum(identity, [-0.5, -0.5, -2., 0.5, 0.5, -1.]));
        // Entirely to the right of the view.
        assert!(!in_frustum(identity, [2., -0.5, 0.25, 3., 0.5, 0.75]));
        // Straddling the right plane is still drawn.
        assert!(in_frustum(identity, [0.5, -0.5, 0.25, 1.5, 0.5, 0.75]));
    }

    #[test]
    fn scissored_visible_runs_drop_terrain_outside_the_water_rectangle() {
        let spans = [
            Span {
                block: (0, 0),
                start: 0,
                count: 6,
                vertex_start: 0,
                vertex_count: 0,
                bounds: [-0.1, -0.1, 0.1, 0.1, 0.1, 0.9],
            },
            Span {
                block: (1, 0),
                start: 6,
                count: 6,
                vertex_start: 0,
                vertex_count: 0,
                bounds: [0.6, -0.1, 0.1, 0.8, 0.1, 0.9],
            },
        ];
        let mut runs = Vec::new();
        visible_runs_rect_into(&spans, Mat4::IDENTITY, [-0.5, 0.5, -0.25, 0.75], &mut runs);
        assert_eq!(runs, vec![(0, 6)]);
    }

    #[test]
    fn visible_runs_merge_neighbours_and_skip_the_culled_ones() {
        let spans = vec![
            Span {
                block: (0, 0),
                start: 0,
                count: 6,
                vertex_start: 0,
                vertex_count: 0,
                bounds: [-0.5, -0.5, 0.25, 0.5, 0.5, 0.75],
            },
            Span {
                block: (1, 0),
                start: 6,
                count: 6,
                vertex_start: 0,
                vertex_count: 0,
                bounds: [-0.5, -0.5, 0.25, 0.5, 0.5, 0.75],
            },
            Span {
                block: (2, 0),
                start: 12,
                count: 6,
                // Behind the camera: this block is not submitted.
                vertex_start: 0,
                vertex_count: 0,
                bounds: [-0.5, -0.5, -2., 0.5, 0.5, -1.],
            },
            Span {
                block: (3, 0),
                start: 18,
                count: 6,
                vertex_start: 0,
                vertex_count: 0,
                bounds: [-0.5, -0.5, 0.25, 0.5, 0.5, 0.75],
            },
        ];
        assert_eq!(
            visible_runs(&spans, Mat4::IDENTITY),
            vec![(0, 12), (18, 6)],
            "contiguous visible blocks share one draw call"
        );
        assert_eq!(visible_blocks(&spans, Mat4::IDENTITY), 3);
    }

    #[test]
    fn visible_runs_into_reuses_the_buffer_without_keeping_the_old_answer() {
        let visible = Span {
            block: (0, 0),
            start: 0,
            count: 6,
            vertex_start: 0,
            vertex_count: 0,
            bounds: [-0.5, -0.5, 0.25, 0.5, 0.5, 0.75],
        };
        let behind = Span {
            block: (1, 0),
            start: 6,
            count: 6,
            vertex_start: 0,
            vertex_count: 0,
            bounds: [-0.5, -0.5, -2., 0.5, 0.5, -1.],
        };
        let spans = [visible, behind, visible];
        let mut runs = vec![(99, 99)];
        // A camera looking at everything keeps the first and third span.
        visible_runs_into(&spans, Mat4::IDENTITY, &mut runs);
        assert_eq!(runs, vec![(0, 6), (0, 6)]);
        // Nothing visible must leave an empty buffer, not the previous frame.
        visible_runs_into(&[behind], Mat4::IDENTITY, &mut runs);
        assert!(runs.is_empty());
        assert!(
            runs.capacity() >= 2,
            "the buffer is reused, not reallocated"
        );
        // The owned wrapper still returns the same answer.
        assert_eq!(visible_runs(&spans, Mat4::IDENTITY), vec![(0, 6), (0, 6)]);
    }

    /// The water reflection draws through `matrix * flip`, so its block set is
    /// the mirrored view's, not the main view's. A camera looking across a lake
    /// from `y = 10` sees the high bank above the water and the deep basin only
    /// in the mirror image, so the two runs must differ.
    #[test]
    fn the_reflection_view_culls_through_the_mirrored_matrix() {
        let span = |start: u32, y0: f32, y1: f32| Span {
            block: (start as usize, 0),
            start,
            count: 6,
            vertex_start: 0,
            vertex_count: 0,
            bounds: [-1., y0, -30., 1., y1, -25.],
        };
        let spans = [
            span(0, -12., -8.), // deep basin: only the mirror keeps it
            span(6, 8., 12.),   // high bank: only the direct view keeps it
            span(12, 9., 11.),  // straddles the eye line
        ];
        // 10 degrees of vertical field at 25 units is +-2.19 around `y = 10`.
        let matrix =
            ::glam::camera::rh::proj::directx::perspective(10f32.to_radians(), 1., 0.1, 200.)
                * Mat4::from_translation(Vec3::new(0., -10., 0.));
        // The lake surface is the `y = 0` plane, so the mirror is a plain flip.
        let flip = Mat4::from_scale(Vec3::new(1., -1., 1.));
        assert_eq!(
            visible_runs(&spans, matrix),
            vec![(6, 12)],
            "the direct view keeps the bank and drops the basin"
        );
        assert_eq!(
            visible_runs(&spans, matrix * flip),
            vec![(0, 6)],
            "the mirror keeps the basin and drops the bank"
        );
    }

    /// The realistic minimap is the same `minimap_matrix` orthographic window
    /// (a `range`-sized square around the eye, seen from `y = 10000`), so the
    /// block under the eye survives and everything outside the square drops.
    #[test]
    fn the_minimap_window_keeps_only_the_blocks_under_it() {
        let span = |start: u32, x: f32| Span {
            block: (start as usize, 0),
            start,
            count: 6,
            vertex_start: 0,
            vertex_count: 0,
            bounds: [x - 32., -500., -32., x + 32., 2000., 32.],
        };
        let spans = [span(0, 0.), span(6, 5000.)];
        let map =
            ::glam::camera::rh::proj::directx::orthographic(256., -256., -256., 256., 20000., 1.)
                * ::glam::camera::rh::view::look_to_mat4(
                    Vec3::new(0., 10000., 0.),
                    Vec3::NEG_Y,
                    Vec3::Z,
                );
        assert_eq!(
            visible_runs(&spans, map),
            vec![(0, 6)],
            "only the block inside the map window is submitted"
        );
    }
}
