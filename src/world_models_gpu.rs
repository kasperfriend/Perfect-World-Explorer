//! Ordinary world receiving-model submission in main and clipped water passes.
//! Owns the real scene/model effect light producers (ECWLD effects and ECM
//! EventType-100 roots, including hook-attached ones) and the receiving queues
//! they publish into.
//! Never sends baked terrain/BMD/tree vertices through receiving-model lighting.
use crate::{
    gfx_effect_gpu, gfx_owner, model_attachment,
    model_draw_gpu::{Draw, Frame},
    model_queue,
    scene_lights::{DynamicLight, LightPublications, SceneLights, StaticGrid},
    world_models::Assets,
};
use sha2::Digest;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs::File,
    path::Path,
    sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
};
static ANISOTROPY: AtomicU32 = AtomicU32::new(16);

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct UpdatePassTiming {
    pub(crate) pose_advance_ms: f64,
    pub(crate) effect_simulation_ms: f64,
    pub(crate) effect_upload_ms: f64,
    pub(crate) model_draw_encode_ms: f64,
    /// Per-model CPU preparation, excluding time spent assembling staged uploads.
    pub(crate) model_prepare_ms: f64,
    /// CPU time assembling and recording staged buffer uploads.
    pub(crate) model_staged_upload_ms: f64,
    /// CPU time recording the view-wide animation, hierarchy and skin compute passes.
    pub(crate) model_skin_compute_record_ms: f64,
    /// CPU time recording model and effect draws inside the render pass.
    pub(crate) model_render_pass_encode_ms: f64,
    pub(crate) pose_owners_visited: usize,
    pub(crate) pose_workers_used: usize,
    pub(crate) effect_owners_advanced: usize,
    pub(crate) effect_workers_used: usize,
    pub(crate) effect_quads_produced: usize,
}

#[derive(Clone, Copy, Debug, Default)]
struct EffectUpdateTiming {
    simulation_ms: f64,
    upload_ms: f64,
    owners_advanced: usize,
    workers_used: usize,
    quads_produced: usize,
}
pub(crate) fn set_anisotropy(level: u8) {
    let value = if [1, 2, 4, 8, 16].contains(&level) {
        level
    } else {
        16
    };
    ANISOTROPY.store(u32::from(value), Ordering::Relaxed);
}

#[path = "terrain_cutoff.rs"]
mod cutoff_residency;

/// Identity space for ECM model-event owners, kept disjoint from scene effects.
const MODEL_EVENT_IDENTITY: u64 = 1 << 40;
/// On-demand catalogue spawns. Scene effects take the low identities and model
/// events take `1 << 40`, so a gallery spawn cannot collide with either.
const CATALOG_EFFECT_IDENTITY: u64 = 3 << 40;

/// One light-producing owner installed from the scene or from a model event.
struct Producer {
    identity: u64,
    /// ECWLD effect time eligibility; `None` for model events and all-day roots.
    valid_time: Option<i32>,
    position: [f32; 3],
    /// Skeleton hook this root is attached to (ECM `HookName`).
    hook: Option<HookBinding>,
    /// The record's `bAttenuation` byte (`ECWDFILEEFFECT12.bAttenuation`,
    /// EC_WorldFile.h:248). ECM model events carry no such record and stay at
    /// full alpha.
    attenuation: bool,
    /// Last published visibility state; owner-index writes are needed only on edges.
    active: bool,
    /// Current distance fade, 0..1, ramped toward the target at 1/3000 per ms.
    fade: f32,
}
/// Small workloads are cheaper on the caller than waking render workers.
const MIN_PARALLEL_WORK_ITEMS: usize = 64;
/// Dynamic scheduling keeps uneven GFX/pose costs from stranding one worker.
pub(crate) const PERSISTENT_WORK_CHUNK: usize = 8;
const MAX_POSE_WORKERS: usize = 16;

pub(crate) type PersistentTask = unsafe fn(usize, usize);

struct PersistentJob {
    context: usize,
    worker_index: usize,
    task: PersistentTask,
    completed: std::sync::mpsc::SyncSender<Result<(), Box<dyn std::any::Any + Send + 'static>>>,
}

struct CompletionChannel {
    sender: std::sync::mpsc::SyncSender<Result<(), Box<dyn std::any::Any + Send + 'static>>>,
    receiver: std::sync::mpsc::Receiver<Result<(), Box<dyn std::any::Any + Send + 'static>>>,
}

struct PersistentWorkerPool {
    senders: Vec<std::sync::mpsc::Sender<PersistentJob>>,
    /// One bounded acknowledgement channel reused across sequential frame jobs.
    /// The lock covers dispatch and receive so concurrent callers cannot mix
    /// completion messages belonging to different stack-backed contexts.
    completion: std::sync::Mutex<CompletionChannel>,
}

impl PersistentWorkerPool {
    fn shared() -> &'static Self {
        static POOL: std::sync::OnceLock<PersistentWorkerPool> = std::sync::OnceLock::new();
        POOL.get_or_init(|| {
            let available = std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1)
                .min(MAX_POSE_WORKERS);
            let mut senders = Vec::with_capacity(available);
            for worker_index in 0..available {
                let (sender, receiver) = std::sync::mpsc::channel::<PersistentJob>();
                if std::thread::Builder::new()
                    .name(format!("pwe-render-worker-{worker_index}"))
                    .spawn(move || {
                        while let Ok(job) = receiver.recv() {
                            let result =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                                    (job.task)(job.context, job.worker_index)
                                }));
                            if job.completed.send(result).is_err() {
                                break;
                            }
                        }
                    })
                    .is_ok()
                {
                    senders.push(sender);
                }
            }
            let (completed_tx, completed_rx) = std::sync::mpsc::sync_channel(MAX_POSE_WORKERS);
            PersistentWorkerPool {
                senders,
                completion: std::sync::Mutex::new(CompletionChannel {
                    sender: completed_tx,
                    receiver: completed_rx,
                }),
            }
        })
    }
}

/// Run disjoint work on persistent process-lifetime workers. The caller-owned
/// context remains alive until every worker acknowledges completion.
pub(crate) fn persistent_worker_count(work_items: usize) -> usize {
    if work_items < MIN_PARALLEL_WORK_ITEMS {
        return 1;
    }
    let pool_size = PersistentWorkerPool::shared().senders.len();
    work_items
        .div_ceil(PERSISTENT_WORK_CHUNK)
        .min(pool_size)
        .max(1)
}

/// Effect emitters are often few in number (e.g. 4-16 active roots) while
/// producing tens of thousands of quads; use finer scheduling so heavy scenes
/// spread across workers instead of stalling on one core.
pub(crate) fn effect_worker_count(work_items: usize) -> usize {
    if work_items < 2 {
        return 1;
    }
    let pool_size = PersistentWorkerPool::shared().senders.len();
    if pool_size <= 1 {
        return 1;
    }
    let chunk = if work_items <= 32 {
        1
    } else {
        PERSISTENT_WORK_CHUNK
    };
    work_items.div_ceil(chunk).min(pool_size).max(1)
}

pub(crate) fn run_persistent_tasks(context: usize, task: PersistentTask, workers: usize) {
    let pool = PersistentWorkerPool::shared();
    let workers = workers.min(pool.senders.len());
    if workers <= 1 {
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { task(context, 0) }));
        if let Err(payload) = result {
            std::panic::resume_unwind(payload);
        }
        return;
    }

    let mut completion = pool
        .completion
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut submitted = 0usize;
    let mut panic_payload = None;
    for worker_index in 0..workers {
        let job = PersistentJob {
            context,
            worker_index,
            task,
            completed: completion.sender.clone(),
        };
        if pool.senders[worker_index].send(job).is_ok() {
            submitted += 1;
        } else {
            // A worker that failed to start (or was externally stopped) must
            // not leave the stack-backed task context in use after this call.
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                task(context, worker_index)
            }));
            if let Err(payload) = result {
                if panic_payload.is_none() {
                    panic_payload = Some(payload);
                }
            }
        }
    }
    for _ in 0..submitted {
        match completion.receiver.recv() {
            Ok(Ok(())) => {}
            Ok(Err(payload)) if panic_payload.is_none() => panic_payload = Some(payload),
            Ok(Err(_)) => {}
            Err(_) => panic!("persistent render worker did not acknowledge its task"),
        }
    }
    drop(completion);
    if let Some(payload) = panic_payload {
        std::panic::resume_unwind(payload);
    }
}

struct PairTaskContext<'a> {
    first: std::sync::Mutex<Option<Box<dyn FnOnce() + Send + 'a>>>,
    second: std::sync::Mutex<Option<Box<dyn FnOnce() + Send + 'a>>>,
}

unsafe fn run_pair_task(context: usize, worker_index: usize) {
    let pair = &*(context as *const PairTaskContext<'_>);
    let task = match worker_index {
        0 => pair.first.lock().unwrap().take(),
        1 => pair.second.lock().unwrap().take(),
        _ => None,
    };
    if let Some(task) = task {
        task();
    }
}

/// Execute two independent fallback passes without creating OS threads per view.
pub(crate) fn run_persistent_pair<F, G>(first: F, second: G)
where
    F: FnOnce() + Send,
    G: FnOnce() + Send,
{
    if PersistentWorkerPool::shared().senders.len() < 2 {
        first();
        second();
        return;
    }
    let context = PairTaskContext {
        first: std::sync::Mutex::new(Some(Box::new(first))),
        second: std::sync::Mutex::new(Some(Box::new(second))),
    };
    run_persistent_tasks(&context as *const _ as usize, run_pair_task, 2);
}

fn pose_worker_count_for(models: usize, available: usize) -> usize {
    if models < MIN_PARALLEL_WORK_ITEMS || available == 0 {
        return 1;
    }
    models
        .div_ceil(PERSISTENT_WORK_CHUNK)
        .min(available)
        .min(MAX_POSE_WORKERS)
        .max(1)
}

fn mark_hooked_pose_slot(slots: &mut [bool], slot_index: usize) {
    if let Some(required) = slots.get_mut(slot_index) {
        *required = true;
    }
}

fn insert_pose_update_index(indices: &mut Vec<usize>, index: usize) {
    if let Err(position) = indices.binary_search(&index) {
        indices.insert(position, index);
    }
}

/// Advance per-pass slot markers without clearing arrays proportional to the
/// complete world-model count. Zero remains the never-marked sentinel.
fn next_draw_marker_generation(
    generation: &mut u32,
    instanced: &mut [u32],
    preupdated: &mut [u32],
) -> u32 {
    let next = generation.wrapping_add(1);
    if next == 0 {
        instanced.fill(0);
        preupdated.fill(0);
        *generation = 1;
    } else {
        *generation = next;
    }
    *generation
}

#[cfg(test)]
mod hook_pose_culling_tests {
    use super::mark_hooked_pose_slot;

    #[test]
    fn only_hook_parents_are_kept_outside_the_visible_views() {
        let mut required = vec![false; 6];
        for index in [1, 4, 9] {
            mark_hooked_pose_slot(&mut required, index);
        }
        assert_eq!(required, vec![false, true, false, false, true, false]);
    }
}

fn pose_worker_count(models: usize) -> usize {
    pose_worker_count_for(models, PersistentWorkerPool::shared().senders.len())
}

#[cfg(test)]
mod persistent_worker_count_tests {
    use super::*;

    #[test]
    fn tiny_batches_stay_on_the_calling_thread_and_large_batches_use_eight_item_chunks() {
        assert_eq!(pose_worker_count_for(0, 16), 1);
        assert_eq!(pose_worker_count_for(63, 16), 1);
        assert_eq!(pose_worker_count_for(64, 16), 8);
        assert_eq!(pose_worker_count_for(128, 4), 4);
        assert_eq!(pose_worker_count_for(129, 16), 17.min(16));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ProducerActivationKey {
    view: [u32; 3],
    resident_bounds: Option<[u32; 4]>,
    night: u32,
    producers: usize,
    show_all_effects: bool,
}

impl ProducerActivationKey {
    fn new(
        view: Option<(f32, f32, f32)>,
        resident_bounds: Option<[f32; 4]>,
        night: f32,
        producers: usize,
        show_all_effects: bool,
    ) -> Self {
        let (x, z, radius) = view.unwrap_or((0., 0., -1.));
        Self {
            view: [x.to_bits(), z.to_bits(), radius.to_bits()],
            resident_bounds: resident_bounds.map(|bounds| bounds.map(f32::to_bits)),
            night: night.to_bits(),
            producers,
            show_all_effects,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ProducerAttenuationKey {
    eye_xz: [u32; 2],
    distance: u32,
    producers: usize,
}

impl ProducerAttenuationKey {
    fn new(eye: [f32; 3], distance: f32, producers: usize) -> Self {
        Self {
            // Retail distance fade is horizontal; altitude cannot affect it.
            eye_xz: [eye[0].to_bits(), eye[2].to_bits()],
            distance: distance.to_bits(),
            producers,
        }
    }
}

/// `FadeGFX`'s transition length: `SetAlphaTransition(max_alpha * fAlpha, 3000)`
/// over three seconds, `EC_ManOrnament.cpp:961-966`.
const FADE_MS: f32 = 3000.;

/// One frame of a `FadeGFX` transition: linear in elapsed time, so a full
/// 0 -> 1 ramp takes exactly `FADE_MS` no matter the frame rate, and a shorter
/// frame never overshoots the target.
fn attenuation_step(fade: f32, target: f32, delta_ms: u32) -> f32 {
    let step = (delta_ms as f32 / FADE_MS).clamp(0., 1.);
    (fade + (target - fade).clamp(-step, step)).clamp(0., 1.)
}

/// The fade a root asks for: full alpha when the fade is switched off, else
/// `CECOrnamentMan::Update`'s ground-plane distance test against
/// `SCNRES_EFFECT`. `eye` is the camera; its height is skipped on purpose.
fn attenuation_target(effect_distance: f32, position: [f32; 3], eye: [f32; 3]) -> f32 {
    if effect_distance <= 0. {
        return 1.;
    }
    let dx = position[0] - eye[0];
    let dz = position[2] - eye[2];
    if dx * dx + dz * dz >= effect_distance * effect_distance {
        0.
    } else {
        1.
    }
}

/// A root bound to a hook of one of this world's models.
struct HookBinding {
    /// Index into `assets.instances` of the parent model.
    instance: usize,
    /// `HookName` plus the authored hook-local transform.
    record: model_attachment::Attachment,
    /// Resolved once at installation; avoids scanning hook names every frame.
    hook_index: usize,
    /// Authored hook-local matrix, resolved once at install time.
    local: glam::Mat4,
}

/// This frame's pose and lazily materialized deformed meshes. Secondary views
/// reuse both so reflections/refractions never advance playback or re-sample a hook.
struct SlotPose {
    sample: Option<(usize, f32)>,
    pose: crate::skeleton_pose::Pose,
    meshes: Vec<crate::model_asset::PosedMesh>,
    meshes_ready: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct DrawVisibilityKey {
    bounds: Option<[f32; 4]>,
    frustum: Option<[[f32; 4]; 6]>,
    keep_unbounded: bool,
}

/// Per-view model candidates. A stationary view keeps this small index list and
/// its cull counts, rather than walking every loaded model in every water pass.
struct DrawVisibilityCache {
    key: DrawVisibilityKey,
    candidates: Vec<usize>,
    outside_bounds: usize,
    frustum_culled: usize,
    /// Slot::visible is consumed by main-view alpha ordering. A cache first
    /// encountered by a secondary view has not populated that flag yet.
    main_visibility_ready: bool,
}

const STATIC_BVH_LEAF_SIZE: usize = 8;

#[derive(Clone, Copy, Default)]
struct StaticBvhNode {
    min: [f32; 3],
    max: [f32; 3],
    placement_min: [f32; 2],
    placement_max: [f32; 2],
    left: Option<usize>,
    right: Option<usize>,
    start: usize,
    count: usize,
}

/// Immutable acceleration structure for non-animated model placements.
/// Animated/invalid bounds are kept in a separate conservative list.
struct StaticBvh {
    nodes: Vec<StaticBvhNode>,
    indices: Vec<usize>,
    fallback: Vec<usize>,
    failed: Vec<bool>,
    in_fallback: Vec<bool>,
    placement_positions: Vec<[f32; 3]>,
}

impl StaticBvh {
    fn build(bounds: &[Option<([f32; 3], f32)>], placement_positions: &[[f32; 3]]) -> Self {
        let mut indices = Vec::new();
        let mut fallback = Vec::new();
        let mut in_fallback = vec![false; placement_positions.len()];
        for (index, bound) in bounds.iter().enumerate() {
            if bound.is_some() {
                indices.push(index);
            } else {
                fallback.push(index);
                in_fallback[index] = true;
            }
        }
        let mut result = Self {
            nodes: Vec::with_capacity(
                indices.len().saturating_mul(2) / STATIC_BVH_LEAF_SIZE.max(1) + 1,
            ),
            indices,
            fallback,
            failed: vec![false; placement_positions.len()],
            in_fallback,
            placement_positions: placement_positions.to_vec(),
        };
        if !result.indices.is_empty() {
            let len = result.indices.len();
            result.build_node(bounds, 0, len);
        }
        result
    }

    fn build_node(
        &mut self,
        bounds: &[Option<([f32; 3], f32)>],
        start: usize,
        end: usize,
    ) -> usize {
        let mut min = glam::Vec3::splat(f32::INFINITY);
        let mut max = glam::Vec3::splat(f32::NEG_INFINITY);
        let mut centroid_min = glam::Vec3::splat(f32::INFINITY);
        let mut centroid_max = glam::Vec3::splat(f32::NEG_INFINITY);
        let mut placement_min = glam::Vec2::splat(f32::INFINITY);
        let mut placement_max = glam::Vec2::splat(f32::NEG_INFINITY);
        for &index in &self.indices[start..end] {
            let (center, radius) = bounds[index].expect("BVH index has a finite bound");
            let center = glam::Vec3::from_array(center);
            let extent = glam::Vec3::splat(radius);
            min = min.min(center - extent);
            max = max.max(center + extent);
            centroid_min = centroid_min.min(center);
            centroid_max = centroid_max.max(center);
            let placement = glam::Vec2::new(
                self.placement_positions[index][0],
                self.placement_positions[index][2],
            );
            placement_min = placement_min.min(placement);
            placement_max = placement_max.max(placement);
        }
        let node_index = self.nodes.len();
        self.nodes.push(StaticBvhNode {
            min: min.to_array(),
            max: max.to_array(),
            placement_min: placement_min.to_array(),
            placement_max: placement_max.to_array(),
            ..Default::default()
        });
        if end - start <= STATIC_BVH_LEAF_SIZE {
            self.nodes[node_index].start = start;
            self.nodes[node_index].count = end - start;
            return node_index;
        }
        let extent = centroid_max - centroid_min;
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };
        let middle = start + (end - start) / 2;
        self.indices[start..end].select_nth_unstable_by(middle - start, |a, b| {
            let ca = bounds[*a].expect("BVH bound").0[axis];
            let cb = bounds[*b].expect("BVH bound").0[axis];
            ca.total_cmp(&cb)
        });
        let left = self.build_node(bounds, start, middle);
        let right = self.build_node(bounds, middle, end);
        self.nodes[node_index].left = Some(left);
        self.nodes[node_index].right = Some(right);
        node_index
    }

    fn query_resident(&self, bounds: Option<[f32; 4]>, output: &mut Vec<usize>) {
        let Some([x0, x1, z0, z1]) = bounds else {
            output.extend(0..self.placement_positions.len());
            return;
        };
        if !self.nodes.is_empty() {
            let mut stack = [0usize; 128];
            let mut stack_len = 1usize;
            while stack_len != 0 {
                stack_len -= 1;
                let node = &self.nodes[stack[stack_len]];
                if node.placement_max[0] < x0
                    || node.placement_min[0] >= x1
                    || node.placement_max[1] < z0
                    || node.placement_min[1] >= z1
                {
                    continue;
                }
                if node.count != 0 {
                    for &index in &self.indices[node.start..node.start + node.count] {
                        if !self.failed[index]
                            && cutoff_residency::contains(bounds, self.placement_positions[index])
                        {
                            output.push(index);
                        }
                    }
                } else {
                    if let Some(left) = node.left {
                        stack[stack_len] = left;
                        stack_len += 1;
                    }
                    if let Some(right) = node.right {
                        stack[stack_len] = right;
                        stack_len += 1;
                    }
                }
            }
        }
        for &index in &self.fallback {
            if cutoff_residency::contains(bounds, self.placement_positions[index]) {
                output.push(index);
            }
        }
    }

    fn query(&self, planes: &[[f32; 4]; 6], output: &mut Vec<usize>) {
        if self.nodes.is_empty() {
            return;
        }
        // The tree is median-split and balanced, so a depth-first traversal
        // needs at most one pending sibling per level. A fixed stack avoids a
        // heap allocation every time the camera frustum changes.
        let mut stack = [0usize; 128];
        let mut stack_len = 1usize;
        while stack_len != 0 {
            stack_len -= 1;
            let node = &self.nodes[stack[stack_len]];
            if !aabb_in_frustum(planes, node.min, node.max) {
                continue;
            }
            if node.count != 0 {
                output.extend(
                    self.indices[node.start..node.start + node.count]
                        .iter()
                        .copied()
                        .filter(|&index| !self.failed[index]),
                );
            } else {
                if let Some(left) = node.left {
                    stack[stack_len] = left;
                    stack_len += 1;
                }
                if let Some(right) = node.right {
                    stack[stack_len] = right;
                    stack_len += 1;
                }
            }
        }
    }
}

fn mark_resident_indices(indices: &[usize], markers: &mut [u32], generation: &mut u32) -> u32 {
    let mut next = (*generation).wrapping_add(1);
    if next == 0 {
        markers.fill(0);
        next = 1;
    }
    for &index in indices {
        if let Some(marker) = markers.get_mut(index) {
            *marker = next;
        }
    }
    *generation = next;
    next
}

fn resident_frustum_candidate(
    index: usize,
    resident_markers: &[u32],
    resident_generation: u32,
    bounds: &[Option<([f32; 3], f32)>],
    planes: &[[f32; 4]; 6],
) -> bool {
    if resident_markers.get(index) != Some(&resident_generation) {
        return false;
    }
    // Missing static bounds are intentional for animated models and failed
    // placements. They were already admitted through the conservative
    // fallback test above; do not accidentally discard them here.
    bounds
        .get(index)
        .copied()
        .flatten()
        .map_or(true, |(center, radius)| {
            sphere_in_frustum(planes, center, radius)
        })
}

fn promote_failed_model_to_visibility_fallback(
    index: usize,
    bounds: &mut [Option<([f32; 3], f32)>],
    bvh: &mut StaticBvh,
) {
    let Some(bound) = bounds.get_mut(index) else {
        return;
    };
    if bvh.failed.get(index).copied().unwrap_or(false)
        || bvh.in_fallback.get(index).copied().unwrap_or(false)
    {
        return;
    }
    *bound = None;

    // Removing an item from the index permutation without rebuilding its
    // parent node ranges can leave the failed placement reachable through the
    // tree. Failures are rare, so rebuild once and keep every unbounded item in
    // the explicit conservative fallback list.
    let placement_positions = bvh.placement_positions.clone();
    *bvh = StaticBvh::build(bounds, &placement_positions);
    if let Some(failed) = bvh.failed.get_mut(index) {
        *failed = true;
    }
}

fn aabb_in_frustum(planes: &[[f32; 4]; 6], min: [f32; 3], max: [f32; 3]) -> bool {
    planes.iter().all(|&[a, b, c, d]| {
        let x = if a >= 0.0 { max[0] } else { min[0] };
        let y = if b >= 0.0 { max[1] } else { min[1] };
        let z = if c >= 0.0 { max[2] } else { min[2] };
        a * x + b * y + c * z + d >= 0.0
    })
}

const DRAW_VISIBILITY_CACHE_LIMIT: usize = 16;

fn set_slot_visible(slot: &mut Slot, visible: bool, changed: &mut bool) {
    if slot.visible != visible {
        slot.visible = visible;
        *changed = true;
    }
}

fn draw_visibility_cache_index(
    caches: &[DrawVisibilityCache],
    key: DrawVisibilityKey,
) -> Option<usize> {
    caches.iter().position(|cache| cache.key == key)
}

fn retain_current_main_visibility_cache(
    caches: &mut Vec<DrawVisibilityCache>,
    key: DrawVisibilityKey,
) {
    // Slot::visible is the advancing main view's alpha-order input. Once a
    // different advancing view replaces it, an old main cache cannot restore
    // those flags without a scan, so retain only that latest key.
    caches.retain(|cache| cache.key == key || !cache.main_visibility_ready);
}

fn cached_visibility_frustum(planes: [[f32; 4]; 6]) -> [[f32; 4]; 6] {
    const NORMAL_STEP: f32 = 1.0 / 16_384.0;
    const DISTANCE_STEP: f32 = 2.0;
    const GUARD_BAND: f32 = 6.0;
    let mut cached = normalize_frustum_planes(planes);
    for plane in &mut cached {
        let [x, y, z, distance] = *plane;
        let quantized = [
            (x / NORMAL_STEP).round() * NORMAL_STEP,
            (y / NORMAL_STEP).round() * NORMAL_STEP,
            (z / NORMAL_STEP).round() * NORMAL_STEP,
        ];
        let length = (quantized[0] * quantized[0]
            + quantized[1] * quantized[1]
            + quantized[2] * quantized[2])
            .sqrt();
        if !length.is_finite() || length <= 1.0e-6 {
            *plane = [0.0; 4];
            continue;
        }
        let coarse_distance = (distance / DISTANCE_STEP).round() * DISTANCE_STEP;
        *plane = [
            quantized[0] / length,
            quantized[1] / length,
            quantized[2] / length,
            coarse_distance / length + GUARD_BAND,
        ];
    }
    cached
}

fn alpha_eye_cell(eye: [f32; 3]) -> [i32; 3] {
    eye.map(|coordinate| coordinate.floor() as i32)
}

fn alpha_cache_is_current(
    cached_eye: Option<[i32; 3]>,
    cached_revision: u64,
    cached_visibility_revision: u64,
    eye: [f32; 3],
    revision: u64,
    visibility_revision: u64,
) -> bool {
    cached_eye == Some(alpha_eye_cell(eye))
        && cached_revision == revision
        && cached_visibility_revision == visibility_revision
}

#[cfg(test)]
mod draw_visibility_cache_tests {
    use super::*;

    fn key(
        bounds: Option<[f32; 4]>,
        frustum: Option<[[f32; 4]; 6]>,
        keep_unbounded: bool,
    ) -> DrawVisibilityKey {
        DrawVisibilityKey {
            bounds,
            frustum,
            keep_unbounded,
        }
    }

    #[test]
    fn advancing_view_discards_only_old_alpha_visibility_cache_entries() {
        let main = key(None, Some([[1.; 4]; 6]), false);
        let next_main = key(None, Some([[2.; 4]; 6]), false);
        let secondary = key(None, Some([[3.; 4]; 6]), false);
        let mut caches = vec![
            DrawVisibilityCache {
                key: main,
                candidates: Vec::new(),
                outside_bounds: 0,
                frustum_culled: 0,
                main_visibility_ready: true,
            },
            DrawVisibilityCache {
                key: secondary,
                candidates: Vec::new(),
                outside_bounds: 0,
                frustum_culled: 0,
                main_visibility_ready: false,
            },
        ];
        retain_current_main_visibility_cache(&mut caches, next_main);
        assert_eq!(caches.len(), 1);
        assert_eq!(caches[0].key, secondary);
    }

    #[test]
    fn pose_visibility_uses_the_union_of_active_views() {
        let visible = [[0.0, 0.0, 0.0, 1.0]; 6];
        let rejected = [[0.0, 0.0, 0.0, -1000.0]; 6];
        let center = [12.0, 5.0, -8.0];

        assert!(sphere_visible_in_any_frustum(
            &[rejected, visible],
            None,
            center,
            128.0
        ));
        assert!(!sphere_visible_in_any_frustum(
            &[rejected],
            None,
            center,
            128.0
        ));
        assert!(sphere_visible_in_any_frustum(&[], None, center, 128.0));
        assert!(sphere_visible_in_any_frustum(
            &[],
            Some(visible),
            center,
            128.0
        ));
    }

    #[test]
    fn draw_marker_generations_avoid_clearing_until_wraparound() {
        let mut generation = 7;
        let mut instanced = vec![7, 0, 7];
        let mut preupdated = vec![0, 7, 0];
        assert_eq!(
            next_draw_marker_generation(&mut generation, &mut instanced, &mut preupdated),
            8
        );
        assert_eq!(instanced, vec![7, 0, 7]);
        assert_eq!(preupdated, vec![0, 7, 0]);

        generation = u32::MAX;
        assert_eq!(
            next_draw_marker_generation(&mut generation, &mut instanced, &mut preupdated),
            1
        );
        assert_eq!(instanced, vec![0, 0, 0]);
        assert_eq!(preupdated, vec![0, 0, 0]);
    }

    #[test]
    fn pose_update_indices_remain_sorted_and_unique() {
        let mut indices = vec![1, 4, 9];
        insert_pose_update_index(&mut indices, 4);
        insert_pose_update_index(&mut indices, 7);
        insert_pose_update_index(&mut indices, 0);
        assert_eq!(indices, vec![0, 1, 4, 7, 9]);
    }

    #[test]
    fn pose_workers_are_bounded_by_small_workload_threshold_and_dynamic_chunk_size() {
        assert_eq!(pose_worker_count_for(0, 16), 1);
        assert_eq!(pose_worker_count_for(63, 16), 1);
        assert_eq!(pose_worker_count_for(64, 16), 8);
        assert_eq!(pose_worker_count_for(255, 16), 16);
        assert_eq!(pose_worker_count_for(256, 16), 16);
        assert_eq!(pose_worker_count_for(1024, 4), 4);
        assert_eq!(pose_worker_count_for(4096, 64), MAX_POSE_WORKERS);
        assert_eq!(pose_worker_count_for(4096, 0), 1);
    }

    #[test]
    fn producer_activation_cache_key_tracks_all_activation_inputs() {
        let view = Some((10.0, 20.0, 120.0));
        let bounds = Some([-50.0, 50.0, -50.0, 50.0]);
        let key = ProducerActivationKey::new(view, bounds, 0.25, 128, false);
        assert_eq!(
            key,
            ProducerActivationKey::new(view, bounds, 0.25, 128, false)
        );
        assert_ne!(
            key,
            ProducerActivationKey::new(Some((11.0, 20.0, 120.0)), bounds, 0.25, 128, false)
        );
        assert_ne!(
            key,
            ProducerActivationKey::new(Some((10.0, 20.0, 121.0)), bounds, 0.25, 128, false)
        );
        assert_ne!(
            key,
            ProducerActivationKey::new(view, None, 0.25, 128, false)
        );
        assert_ne!(
            key,
            ProducerActivationKey::new(view, bounds, 0.75, 128, false)
        );
        assert_ne!(
            key,
            ProducerActivationKey::new(view, bounds, 0.25, 129, false)
        );
        assert_ne!(
            key,
            ProducerActivationKey::new(view, bounds, 0.25, 128, true)
        );
    }

    #[test]
    fn producer_attenuation_cache_key_tracks_eye_distance_and_producer_count() {
        let eye = [1.0, 2.0, 3.0];
        let key = ProducerAttenuationKey::new(eye, 60.0, 40);
        assert_eq!(key, ProducerAttenuationKey::new(eye, 60.0, 40));
        assert_eq!(
            key,
            ProducerAttenuationKey::new([1.0, 999.0, 3.0], 60.0, 40)
        );
        assert_ne!(key, ProducerAttenuationKey::new([1.0, 2.0, 4.0], 60.0, 40));
        assert_ne!(key, ProducerAttenuationKey::new(eye, 120.0, 40));
        assert_ne!(key, ProducerAttenuationKey::new(eye, 60.0, 41));
    }

    #[test]
    fn alpha_order_cache_requires_matching_eye_and_slot_revision() {
        let eye = [1.0, 2.0, 3.0];
        let cached_eye = Some(alpha_eye_cell(eye));
        assert!(alpha_cache_is_current(cached_eye, 7, 3, eye, 7, 3));
        assert!(alpha_cache_is_current(
            cached_eye,
            7,
            3,
            [1.8, 2.2, 3.9],
            7,
            3
        ));
        assert!(!alpha_cache_is_current(cached_eye, 6, 3, eye, 7, 3));
        assert!(!alpha_cache_is_current(
            cached_eye,
            7,
            3,
            [2.0, 2.0, 3.0],
            7,
            3
        ));
        assert!(!alpha_cache_is_current(cached_eye, 7, 2, eye, 7, 3));
        assert!(!alpha_cache_is_current(None, 7, 3, eye, 7, 3));
    }

    #[test]
    fn cached_model_candidates_are_scoped_to_exact_view_inputs() {
        let main = key(Some([-10., 10., -10., 10.]), Some([[1.; 4]; 6]), false);
        let reflection = key(Some([-10., 10., -10., 10.]), Some([[2.; 4]; 6]), false);
        let unbounded = key(Some([-10., 10., -10., 10.]), Some([[1.; 4]; 6]), true);
        let caches = vec![DrawVisibilityCache {
            key: main,
            candidates: vec![1, 4, 7],
            outside_bounds: 2,
            frustum_culled: 5,
            main_visibility_ready: true,
        }];

        assert_eq!(draw_visibility_cache_index(&caches, main), Some(0));
        assert_eq!(draw_visibility_cache_index(&caches, reflection), None);
        assert_eq!(draw_visibility_cache_index(&caches, unbounded), None);
    }
}

#[derive(Clone, Copy)]
struct CachedPointLight {
    ambient: [f32; 4],
    diffuse: [f32; 4],
    position: [f32; 3],
    range: f32,
    attenuation: [f32; 3],
}

fn cached_point_light_batch_hash(point: Option<CachedPointLight>) -> Option<u64> {
    point.map(|point| {
        let mut hash = 0xcbf29ce484222325_u64;
        for value in point
            .ambient
            .into_iter()
            .chain(point.diffuse)
            .chain(point.position)
            .chain([point.range])
            .chain(point.attenuation)
        {
            hash = (hash ^ u64::from(value.to_bits())).wrapping_mul(0x100000001b3);
        }
        hash
    })
}

fn cached_cluster_light_batch_hash(
    point: Option<CachedPointLight>,
    cluster: &[crate::model_frame_gpu::ClusterLight],
) -> Option<u64> {
    if point.is_none() && cluster.is_empty() {
        return None;
    }
    let mut hash = 0xcbf29ce484222325_u64;
    if let Some(point) = point {
        for value in point
            .ambient
            .into_iter()
            .chain(point.diffuse)
            .chain(point.position)
            .chain(point.attenuation)
        {
            hash = (hash ^ u64::from(value.to_bits())).wrapping_mul(0x100000001b3);
        }
    }
    for byte in bytemuck::cast_slice::<crate::model_frame_gpu::ClusterLight, u8>(cluster) {
        hash = (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3);
    }
    Some(hash)
}

fn same_cached_point_light(a: Option<CachedPointLight>, b: Option<CachedPointLight>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            a.ambient.map(f32::to_bits) == b.ambient.map(f32::to_bits)
                && a.diffuse.map(f32::to_bits) == b.diffuse.map(f32::to_bits)
                && a.position.map(f32::to_bits) == b.position.map(f32::to_bits)
                && a.range.to_bits() == b.range.to_bits()
                && a.attenuation.map(f32::to_bits) == b.attenuation.map(f32::to_bits)
        }
        _ => false,
    }
}

#[cfg(test)]
mod cached_point_light_batch_tests {
    use super::{cached_point_light_batch_hash, same_cached_point_light, CachedPointLight};

    fn light(ambient_red: f32) -> CachedPointLight {
        CachedPointLight {
            ambient: [ambient_red, 0.2, 0.3, 1.0],
            diffuse: [0.4, 0.5, 0.6, 1.0],
            position: [7.0, 8.0, 9.0],
            range: 10.0,
            attenuation: [0.0, 0.4, 0.0],
        }
    }

    #[test]
    fn equal_light_uniforms_share_a_batch_key() {
        let a = Some(light(0.5));
        let b = Some(light(0.5));
        assert_eq!(
            cached_point_light_batch_hash(a),
            cached_point_light_batch_hash(b)
        );
        assert!(same_cached_point_light(a, b));
    }

    #[test]
    fn any_different_light_uniform_prevents_instancing() {
        let a = Some(light(0.5));
        let mut changed = light(0.5);
        changed.position[0] = 10.0;
        let b = Some(changed);
        assert_ne!(
            cached_point_light_batch_hash(a),
            cached_point_light_batch_hash(b)
        );
        assert!(!same_cached_point_light(a, b));
        assert!(!same_cached_point_light(None, a));
        assert!(same_cached_point_light(None, None));
    }
}

#[derive(Clone, Copy, Default)]
struct PoseUpdateStats {
    outside_bounds: usize,
    failed: usize,
    playback_errors: usize,
    unchanged: usize,
}

impl PoseUpdateStats {
    fn accumulate(&mut self, other: Self) {
        self.outside_bounds += other.outside_bounds;
        self.failed += other.failed;
        self.playback_errors += other.playback_errors;
        self.unchanged += other.unchanged;
    }
}

/// Reduce distant non-hook animation sampling without slowing playback
/// clocks. The 40-100 m band samples at 30 Hz; beyond 100 m it samples at
/// 15 Hz. Hook parents stay at display rate because attached effects consume
/// their transforms.
fn distance_sample(
    sample: Option<(usize, f32)>,
    position: [f32; 3],
    eye: [f32; 3],
    hooked_parent: bool,
) -> Option<(usize, f32)> {
    let (action, time) = sample?;
    if hooked_parent {
        return Some((action, time));
    }
    let dx = position[0] - eye[0];
    let dy = position[1] - eye[1];
    let dz = position[2] - eye[2];
    let distance_squared = dx * dx + dy * dy + dz * dz;
    let quantum_seconds = if distance_squared > 100.0 * 100.0 {
        1.0 / 15.0
    } else if distance_squared > 40.0 * 40.0 {
        1.0 / 30.0
    } else {
        return Some((action, time));
    };
    Some((
        action,
        (time.max(0.0) / quantum_seconds).floor() * quantum_seconds,
    ))
}

#[cfg(test)]
mod distant_animation_tests {
    use super::distance_sample;

    #[test]
    fn distant_pose_samples_are_limited_to_thirty_and_fifteen_hz() {
        let near = distance_sample(Some((2, 0.047)), [40.0, 0.0, 0.0], [0.0; 3], false);
        assert_eq!(near, Some((2, 0.047)));

        let mid = distance_sample(Some((2, 0.047)), [50.0, 0.0, 0.0], [0.0; 3], false).unwrap();
        assert!((mid.1 - 0.033_333_332).abs() < 0.000_001);

        let far = distance_sample(Some((2, 0.100)), [120.0, 0.0, 0.0], [0.0; 3], false).unwrap();
        assert!((far.1 - 0.066_666_664).abs() < 0.000_001);
    }

    #[test]
    fn hooked_parents_keep_full_rate_and_empty_actions_stay_empty() {
        assert_eq!(
            distance_sample(Some((1, 0.047)), [500.0, 0.0, 0.0], [0.0; 3], true),
            Some((1, 0.047))
        );
        assert_eq!(
            distance_sample(None, [500.0, 0.0, 0.0], [0.0; 3], false),
            None
        );
    }
}

fn advance_pose_index(
    instance: &mut crate::world_models::Instance,
    slot: &mut Slot,
    asset: &crate::model_asset::ModelAsset,
    hooked_parent: bool,
    bounds: Option<[f32; 4]>,
    eye: [f32; 3],
    fixed_steps: u32,
    interpolation: f32,
    defer_non_hook_poses: bool,
) -> PoseUpdateStats {
    let mut stats = PoseUpdateStats::default();
    if !cutoff_residency::contains(bounds, instance.placement.position) {
        stats.outside_bounds += 1;
        return stats;
    }
    if slot.failed {
        stats.failed += 1;
        return stats;
    }
    let sample = match instance.playback.as_mut() {
        Ok(clock) => match clock.advance_fixed_interpolated(
            &mut slot.previous_playback_sample,
            fixed_steps,
            interpolation,
        ) {
            Ok(sample) => sample,
            Err(error) => {
                stats.playback_errors += 1;
                slot.interpolated_sample = None;
                slot.interpolated_sample_valid = true;
                slot.pose_stale = false;
                slot.posed = Some(Err(error));
                return stats;
            }
        },
        Err(error) => {
            stats.playback_errors += 1;
            slot.interpolated_sample = None;
            slot.interpolated_sample_valid = true;
            slot.pose_stale = false;
            slot.posed = Some(Err(error.clone()));
            return stats;
        }
    };
    let sample = distance_sample(sample, instance.placement.position, eye, hooked_parent);
    slot.interpolated_sample = sample.map(|(action, time)| (action, time.to_bits()));
    slot.interpolated_sample_valid = true;
    if !slot.pose_stale
        && matches!(
            &slot.posed,
            Some(Ok(previous))
                if previous.sample == sample
                    && (!hooked_parent || previous.pose.has_cpu_composed_matrices())
        )
    {
        stats.unchanged += 1;
        return stats;
    }
    if defer_non_hook_poses && !hooked_parent {
        slot.pose_stale = true;
        return stats;
    }
    let (mut pose, mut meshes) = match slot.posed.take() {
        Some(Ok(previous)) => (previous.pose, previous.meshes),
        _ => (crate::skeleton_pose::Pose::default(), Vec::new()),
    };
    meshes.clear();
    let result = (|| -> Result<SlotPose, String> {
        let transform = *slot.transform.as_ref().map_err(Clone::clone)?;
        match (sample, hooked_parent) {
            (Some((action, time)), true) => {
                asset.action_pose_into(action, time, transform, &mut pose)?
            }
            (Some((action, time)), false) => {
                asset.gpu_action_pose_into(action, time, transform, &mut pose)?
            }
            (None, true) => asset.bind_pose_into(transform, &mut pose)?,
            (None, false) => asset.gpu_bind_pose_into(transform, &mut pose)?,
        }
        Ok(SlotPose {
            sample,
            pose,
            meshes,
            meshes_ready: false,
        })
    })();
    slot.geometry_dirty = true;
    slot.pose_stale = false;
    slot.posed = Some(result);
    stats
}

#[derive(Clone, Copy)]
struct PoseBatchContext {
    instances: *mut crate::world_models::Instance,
    slots: *mut Slot,
    assets: *const std::sync::Arc<crate::model_asset::ModelAsset>,
    hooked_pose_slots: *const bool,
    indices: *const usize,
    index_count: usize,
    next_chunk: *const AtomicUsize,
    bounds: Option<[f32; 4]>,
    eye: [f32; 3],
    fixed_steps: u32,
    interpolation: f32,
    defer_non_hook_poses: bool,
    stats: *mut PoseUpdateStats,
}

unsafe fn run_pose_batch_worker(context: usize, worker_index: usize) {
    let batch = *(context as *const PoseBatchContext);
    let next_chunk = &*batch.next_chunk;
    let mut stats = PoseUpdateStats::default();
    loop {
        let start = next_chunk.fetch_add(PERSISTENT_WORK_CHUNK, Ordering::Relaxed);
        if start >= batch.index_count {
            break;
        }
        let end = (start + PERSISTENT_WORK_CHUNK).min(batch.index_count);
        for position in start..end {
            let index = *batch.indices.add(position);
            let instance = &mut *batch.instances.add(index);
            let slot = &mut *batch.slots.add(index);
            let hooked_parent = *batch.hooked_pose_slots.add(index);
            let asset = &*batch.assets.add(instance.asset);
            stats.accumulate(advance_pose_index(
                instance,
                slot,
                asset.as_ref(),
                hooked_parent,
                batch.bounds,
                batch.eye,
                batch.fixed_steps,
                batch.interpolation,
                batch.defer_non_hook_poses,
            ));
        }
    }
    *batch.stats.add(worker_index) = stats;
}

/// Pure CPU pose refresh and mesh palette extraction for one visible model slot.
/// Safe to execute on persistent render workers for disjoint slot indices.
fn prepare_slot_pose_and_meshes(
    slot: &mut Slot,
    asset: &crate::model_asset::ModelAsset,
    gpu_skin: bool,
) {
    if slot.failed {
        return;
    }
    let sample = slot
        .interpolated_sample
        .map(|(action, time)| (action, f32::from_bits(time)));
    let needs_cpu_pose = !gpu_skin
        && matches!(&slot.posed, Some(Ok(posed)) if !posed.pose.has_cpu_composed_matrices());
    if slot.pose_stale || slot.posed.is_none() || needs_cpu_pose {
        let (mut pose, mut meshes) = match slot.posed.take() {
            Some(Ok(previous)) => (previous.pose, previous.meshes),
            _ => (crate::skeleton_pose::Pose::default(), Vec::new()),
        };
        meshes.clear();
        let refreshed = (|| -> Result<SlotPose, String> {
            let transform = *slot.transform.as_ref().map_err(Clone::clone)?;
            match (sample, gpu_skin) {
                (Some((action, time)), true) => {
                    asset.gpu_action_pose_into(action, time, transform, &mut pose)?
                }
                (Some((action, time)), false) => {
                    asset.action_pose_into(action, time, transform, &mut pose)?
                }
                (None, true) => asset.gpu_bind_pose_into(transform, &mut pose)?,
                (None, false) => asset.bind_pose_into(transform, &mut pose)?,
            }
            Ok(SlotPose {
                sample,
                pose,
                meshes,
                meshes_ready: false,
            })
        })();
        slot.posed = Some(refreshed);
        slot.pose_stale = false;
        slot.geometry_dirty = true;
    }
    let mesh_err = if let Some(Ok(posed)) = slot.posed.as_mut() {
        if !posed.meshes_ready {
            let result = if gpu_skin {
                asset.gpu_meshes_from_pose_into(&posed.pose, &mut posed.meshes)
            } else {
                asset.meshes_from_pose_into(&posed.pose, &mut posed.meshes)
            };
            match result {
                Ok(()) => {
                    posed.meshes_ready = true;
                    None
                }
                Err(error) => Some(error),
            }
        } else {
            None
        }
    } else {
        None
    };
    if let Some(error) = mesh_err {
        slot.posed = Some(Err(error));
    }
}

#[derive(Clone, Copy)]
struct DrawPrepBatchContext {
    instances: *const crate::world_models::Instance,
    slots: *mut Slot,
    assets: *const std::sync::Arc<crate::model_asset::ModelAsset>,
    indices: *const usize,
    index_count: usize,
    next_chunk: *const AtomicUsize,
    gpu_skin: bool,
}

unsafe fn run_draw_prep_batch_worker(context: usize, _worker_index: usize) {
    let batch = *(context as *const DrawPrepBatchContext);
    let next_chunk = &*batch.next_chunk;
    loop {
        let start = next_chunk.fetch_add(PERSISTENT_WORK_CHUNK, Ordering::Relaxed);
        if start >= batch.index_count {
            break;
        }
        let end = (start + PERSISTENT_WORK_CHUNK).min(batch.index_count);
        for position in start..end {
            let index = *batch.indices.add(position);
            let instance = &*batch.instances.add(index);
            let slot = &mut *batch.slots.add(index);
            let asset = &*batch.assets.add(instance.asset);
            prepare_slot_pose_and_meshes(slot, asset.as_ref(), batch.gpu_skin);
        }
    }
}

fn draw_prep_worker_count(models: usize) -> usize {
    let available = PersistentWorkerPool::shared().senders.len();
    if models < 16 || available <= 1 {
        1
    } else {
        models.div_ceil(PERSISTENT_WORK_CHUNK).min(available).max(1)
    }
}

struct Slot {
    draw: Option<Draw>,
    /// Previous fixed-step playhead state, retained for display interpolation.
    previous_playback_sample: Option<(usize, u64)>,
    /// Exact display-rate sample returned by the fixed-step interpolator.
    /// The packed time bits keep the value sortable for instance batch keys.
    interpolated_sample: Option<(usize, u32)>,
    interpolated_sample_valid: bool,
    /// Changes when an alpha-bound-bearing Draw is installed or replaced.
    draw_generation: u64,
    failed: bool,
    transform: Result<glam::Mat4, String>,
    /// Immutable placement inverse and inverse-transpose, prepared once for
    /// relative instance batches instead of inverting every member per frame.
    transform_inverse: Option<glam::Mat4>,
    normal_transform: Option<glam::Mat4>,
    /// Last evaluated pose, reused by every pass of the same frame.
    posed: Option<Result<SlotPose, String>>,
    geometry_dirty: bool,
    /// Playback may advance while an off-frustum model defers skinning. The
    /// next visible frame must rebuild its pose even if its sampled time repeats.
    pose_stale: bool,
    vertex_fog: Option<f32>,
    visible: bool,
    /// Nearest point light only changes when the light grid, model location or
    /// night factor changes. Static world models otherwise repeated the same
    /// cell search on every frame.
    light_cache_valid: bool,
    light_cache_revision: u64,
    light_cache_night: u32,
    light_cache_position: [u32; 3],
    light_cache: Option<CachedPointLight>,
    /// Candidate point lights in this placement's native grid cell, excluding
    /// the nearest light already supplied through the ordinary model constants.
    cluster_lights: Vec<crate::model_frame_gpu::ClusterLight>,
    /// Cached once per source-light revision/position and reused by every view pass.
    light_cache_batch_hash: Option<u64>,
}

/// Per-frame alpha-pass diagnostics; see [`World::alpha_status`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AlphaStatus {
    /// Models in this frame's alpha insertion order.
    pub ordered: usize,
    /// Alpha meshes the loaded models actually declare.
    pub alpha_meshes: usize,
    /// Alpha meshes skipped because their model published no bounds.
    pub without_bounds: usize,
    /// Slots with a live draw.
    pub drawable: usize,
    /// Slots that failed to load.
    pub failed: usize,
    /// Slots tracked in total.
    pub slots: usize,
}

/// Named counters for world-model loading, posing, culling, and drawing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorldModelStatus {
    pub placements_in_map: usize,
    pub selected: usize,
    pub drawn: usize,
    pub names_not_resolved: usize,
    pub versions_refused: Vec<(String, usize)>,
    pub archives_not_indexed: Vec<(String, String)>,
    pub lossy_gbk_names: usize,
    pub scene_effect_transform_errors: usize,
    pub scene_effect_insert_errors: usize,
    pub model_transform_errors: usize,
    pub model_event_without_gfx: usize,
    pub model_event_attachment_errors: usize,
    pub model_event_timing_errors: usize,
    pub model_event_insert_errors: usize,
    pub producer_attenuation_off_skips: usize,
    pub effect_runtime_errors: usize,
    pub pose_outside_bounds_skips: usize,
    pub pose_failed_skips: usize,
    pub pose_playback_errors: usize,
    pub pose_unchanged_skips: usize,
    pub producer_unhooked_skips: usize,
    pub draw_outside_bounds_skips: usize,
    pub draw_failed_skips: usize,
    pub draw_frustum_culls: usize,
    pub draw_errors: usize,
    pub draw_invisible_skips: usize,
    pub alpha_invisible_skips: usize,
    pub alpha_unready_skips: usize,
    pub alpha_missing_bounds_skips: usize,
    pub alpha_errors: usize,
}

impl WorldModelStatus {
    /// Format a status line naming placements, selected, drawn, unresolved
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
        let total_skips = self.model_event_without_gfx
            + self.producer_attenuation_off_skips
            + self.pose_outside_bounds_skips
            + self.pose_failed_skips
            + self.pose_unchanged_skips
            + self.producer_unhooked_skips
            + self.draw_outside_bounds_skips
            + self.draw_failed_skips
            + self.draw_frustum_culls
            + self.draw_invisible_skips
            + self.alpha_invisible_skips
            + self.alpha_unready_skips
            + self.alpha_missing_bounds_skips;
        let total_errors = self.scene_effect_transform_errors
            + self.scene_effect_insert_errors
            + self.model_transform_errors
            + self.model_event_attachment_errors
            + self.model_event_timing_errors
            + self.model_event_insert_errors
            + self.effect_runtime_errors
            + self.pose_playback_errors
            + self.draw_errors
            + self.alpha_errors;
        format!(
            "World models — placements in map: {}, selected: {}, drawn: {}, names not resolved: {}, versions refused: {}, archives not indexed: {}, lossy gbk names: {}, skips: {}, reported errors: {}",
            self.placements_in_map,
            self.selected,
            self.drawn,
            self.names_not_resolved,
            versions,
            archives,
            self.lossy_gbk_names,
            total_skips,
            total_errors,
        )
    }
}

#[derive(Default)]
struct AtomicWorldCounters {
    scene_effect_transform_errors: AtomicUsize,
    scene_effect_insert_errors: AtomicUsize,
    model_transform_errors: AtomicUsize,
    model_event_without_gfx: AtomicUsize,
    model_event_attachment_errors: AtomicUsize,
    model_event_timing_errors: AtomicUsize,
    model_event_insert_errors: AtomicUsize,
    producer_attenuation_off_skips: AtomicUsize,
    effect_runtime_errors: AtomicUsize,
    pose_outside_bounds_skips: AtomicUsize,
    pose_failed_skips: AtomicUsize,
    pose_playback_errors: AtomicUsize,
    pose_unchanged_skips: AtomicUsize,
    producer_unhooked_skips: AtomicUsize,
    draw_outside_bounds_skips: AtomicUsize,
    draw_failed_skips: AtomicUsize,
    draw_frustum_culls: AtomicUsize,
    draw_errors: AtomicUsize,
    draw_invisible_skips: AtomicUsize,
    alpha_invisible_skips: AtomicUsize,
    alpha_unready_skips: AtomicUsize,
    alpha_missing_bounds_skips: AtomicUsize,
    alpha_errors: AtomicUsize,
}

fn extract_refused_versions(messages: &[String]) -> Vec<(String, usize)> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for msg in messages {
        if !msg.to_ascii_lowercase().contains("version") {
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

/// Reuses the open models.pck directory and file handles between maps in the
/// same client installation. The Package is mutex-protected because its read
/// API is mutable; the archive remains open until the renderer's shared pool is
/// dropped or a different client archive identity is requested.
struct ModelArchive {
    path: std::path::PathBuf,
    len: u64,
    modified: Option<std::time::SystemTime>,
    package: std::sync::Mutex<crate::pck::Package>,
    entries: HashMap<String, crate::pck::Entry>,
}

impl ModelArchive {
    fn read(&self, path: &str) -> Result<Vec<u8>, String> {
        let entry = self
            .entries
            .get(path)
            .ok_or_else(|| format!("missing model texture: {path}"))?;
        self.package
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .read(entry)
    }
}

#[derive(Default)]
pub struct ModelArchivePool {
    current: std::sync::Mutex<Option<std::sync::Arc<ModelArchive>>>,
}

impl ModelArchivePool {
    fn open(&self, element: &Path) -> Result<std::sync::Arc<ModelArchive>, String> {
        let path = element.join("models.pck");
        let path = std::fs::canonicalize(&path).map_err(|error| error.to_string())?;
        let metadata = std::fs::metadata(&path).map_err(|error| error.to_string())?;
        let len = metadata.len();
        let modified = metadata.modified().ok();
        let mut current = self
            .current
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(archive) = current.as_ref() {
            if archive.path == path && archive.len == len && archive.modified == modified {
                return Ok(std::sync::Arc::clone(archive));
            }
        }
        let mut package = crate::pck::Package::open(&path)?;
        let entries = package
            .directory()?
            .into_iter()
            .map(|entry| (crate::ecmodel::normalize(&entry.name), entry))
            .collect();
        let archive = std::sync::Arc::new(ModelArchive {
            path,
            len,
            modified,
            package: std::sync::Mutex::new(package),
            entries,
        });
        *current = Some(std::sync::Arc::clone(&archive));
        Ok(archive)
    }
}

/// Device-scoped, bounded GPU texture residency. Strong references keep a
/// recently used texture available after the old World is dropped, so the next
/// map can reuse it instead of uploading identical model texture bytes again.
const MODEL_TEXTURE_POOL_BUDGET: u64 = 256 * 1024 * 1024;

struct TexturePoolEntry {
    texture: std::sync::Arc<crate::model_texture_gpu::TrackedTexture>,
    alpha: bool,
    bytes: u64,
    last_used: u64,
}

#[derive(Default)]
struct TexturePoolState {
    entries: HashMap<[u8; 32], TexturePoolEntry>,
    lru: BTreeSet<(u64, [u8; 32])>,
    bytes: u64,
    clock: u64,
}

#[derive(Default)]
pub struct TexturePool {
    state: std::sync::Mutex<TexturePoolState>,
}

impl TexturePool {
    fn get(
        &self,
        digest: &[u8; 32],
    ) -> Option<(
        std::sync::Arc<crate::model_texture_gpu::TrackedTexture>,
        bool,
    )> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.clock = state.clock.wrapping_add(1);
        let clock = state.clock;
        let (previous, texture, alpha) = {
            let entry = state.entries.get(digest)?;
            (
                entry.last_used,
                std::sync::Arc::clone(&entry.texture),
                entry.alpha,
            )
        };
        state.lru.remove(&(previous, *digest));
        if let Some(entry) = state.entries.get_mut(digest) {
            entry.last_used = clock;
        }
        state.lru.insert((clock, *digest));
        Some((texture, alpha))
    }

    fn owns(&self, texture: &std::sync::Arc<crate::model_texture_gpu::TrackedTexture>) -> bool {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .values()
            .any(|entry| std::sync::Arc::ptr_eq(&entry.texture, texture))
    }

    fn insert(
        &self,
        digest: [u8; 32],
        texture: &std::sync::Arc<crate::model_texture_gpu::TrackedTexture>,
        alpha: bool,
    ) {
        let size = texture.size();
        // Account for actual GPU format (BC1/BC2/BC3 vs RGBA8) and mip chain
        // instead of assuming uncompressed 4 B/px RGBA8, which overcounted
        // BC1 by ~8x and BC2/BC3 by ~4x and evicted deduplicated textures early.
        let bytes = crate::mem_stats::texture_allocation_bytes(
            texture.format(),
            size.width,
            size.height,
            size.depth_or_array_layers,
            texture.mip_level_count(),
            texture.sample_count(),
        );
        if bytes == 0 || bytes > MODEL_TEXTURE_POOL_BUDGET {
            return;
        }
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(previous) = state.entries.get(&digest).map(|entry| entry.last_used) {
            state.lru.remove(&(previous, digest));
            state.clock = state.clock.wrapping_add(1);
            let clock = state.clock;
            if let Some(entry) = state.entries.get_mut(&digest) {
                entry.last_used = clock;
            }
            state.lru.insert((clock, digest));
            return;
        }
        while state.bytes.saturating_add(bytes) > MODEL_TEXTURE_POOL_BUDGET {
            let Some((last_used, oldest)) = state.lru.iter().next().copied() else {
                break;
            };
            state.lru.remove(&(last_used, oldest));
            if let Some(entry) = state.entries.remove(&oldest) {
                state.bytes = state.bytes.saturating_sub(entry.bytes);
            }
        }
        state.clock = state.clock.wrapping_add(1);
        let last_used = state.clock;
        state.bytes = state.bytes.saturating_add(bytes);
        state.lru.insert((last_used, digest));
        state.entries.insert(
            digest,
            TexturePoolEntry {
                texture: std::sync::Arc::clone(texture),
                alpha,
                bytes,
                last_used,
            },
        );
    }
}

pub struct World {
    assets: Assets,
    /// Static placements' world-space bounds, computed once when the world loads.
    /// Animated rigs retain the conservative legacy sphere because bind bounds
    /// do not cover motion.
    static_world_bounds: Vec<Option<([f32; 3], f32)>>,
    /// Model-local spheres are retained for static-pose instances that still
    /// carry playback metadata; they can be transformed into world bounds on demand.
    asset_local_bounds: Vec<Option<([f32; 3], f32)>>,
    static_bvh: StaticBvh,
    /// Placements resident in the last queried XZ window, independent of frustum.
    resident_indices: Vec<usize>,
    resident_membership_markers: Vec<u32>,
    resident_membership_generation: u32,
    keep_unbounded: bool,
    slots: Vec<Slot>,
    read: Box<dyn FnMut(&str) -> Result<Vec<u8>, String> + Send>,
    /// Per-frame model texture lookup; Fx-style hashing keeps hot path probes cheap.
    textures: ahash::AHashMap<
        String,
        (
            std::sync::Arc<crate::model_texture_gpu::TrackedTexture>,
            bool,
        ),
    >,
    /// Bounded device-scoped content pool lets different archive paths and
    /// maps share an identical GPU texture without unbounded residency.
    content_textures: std::sync::Arc<TexturePool>,
    receivers: crate::model_draw_gpu::ReceiverCache,
    /// Reused across main/reflection/refraction model submissions.
    upload_belt: wgpu::util::StagingBelt,
    sampler: wgpu::Sampler,
    format: wgpu::TextureFormat,
    grid: StaticGrid,
    publications: LightPublications,
    owners: gfx_owner::Manager,
    /// The map's height grid, when the renderer installed one. It is the only
    /// terrain the effect pass can see, and it is what lets a `MatchGrnd` decal
    /// be draped over the surface (`A3DDecalEx`'s ground branch) rather than
    /// drawn as one flat card at the record's own height.
    /// Surface height under a world X/Z, when the renderer installed the map's
    /// height grid. Boxed rather than typed on `navigation::MapSpace` because
    /// this module is also compiled into binaries whose crate root has no
    /// `navigation` (the shipped survey tools), and the query is all the effect
    /// pass needs anyway.
    terrain: Option<Box<dyn Fn(f32, f32) -> Option<f32> + Send + Sync>>,
    producers: Vec<Producer>,
    /// Model-event hooks can move producer positions after every pose update.
    /// Hook-free scene placements keep their activation result until the view,
    /// resident window, day/night state or producer set changes.
    has_hooked_producers: bool,
    /// Stable producer indices; resolving hooks never scans unrelated scene effects.
    hooked_producer_indices: Vec<usize>,
    /// Only these parent models need off-screen poses for hook-attached effects.
    hooked_pose_slots: Vec<bool>,
    /// Ordered set of models whose playback clock or effect hook needs per-frame work.
    pose_update_indices: Vec<usize>,
    producer_activation_key: Option<ProducerActivationKey>,
    /// Only scene effects currently carry attenuation; model-event producers
    /// keep authored alpha. Indices avoid scanning every non-attenuating event.
    attenuating_producers: Vec<usize>,
    attenuation_key: Option<ProducerAttenuationKey>,
    attenuation_settled: bool,
    /// The animated half of the world's effects. Created on the first update that
    /// needs it, because `with_reader` has no queue to build a draw object with.
    effects: Option<gfx_effect_gpu::Draw>,
    /// Constant ring slot of the view pass currently being recorded. Updated by
    /// `update_pass_gpu` before the matching `draw`, so each deferred pass binds
    /// its own effect frame constants.
    effect_view_slot: usize,
    /// The one-line effect trace has been printed for this world.
    effect_trace_printed: bool,
    /// Every `.gfx` member of the attached archive, grouped by its authored name
    /// so a module can ask for "a waterfall" instead of a path.
    catalog: crate::gfx_catalog::Catalog,
    /// Identities handed out to on-demand catalogue spawns.
    catalog_spawns: u64,
    /// Explorer position and effect activation radius in world units.
    view: Option<(f32, f32, f32)>,
    /// Retail `SCNRES_EFFECT` distance in world units; 0 disables the fade and
    /// leaves every root at its authored alpha (the explorer default).
    effect_distance: f32,
    /// When true, ignores activation radius, terrain cutoff bounds, and
    /// distance fade so every installed world effect renders at any distance.
    show_all_effects: bool,
    /// Why the last activation pass left producers out, so a zone that draws
    /// nothing can say which gate closed on it: beyond the activation radius,
    /// outside the resident terrain window, or outside its day/night window.
    /// Effect activation census, a partition of every registered producer:
    /// `[playing, beyond the radius, outside the resident window, outside the
    /// day/night window]`. The three refusal buckets are disjoint and checked in
    /// that order, so the four numbers add up to the producer count.
    census: [usize; 4],
    /// Cached census for hook-free producers; only their gates can change on a key edge.
    producer_static_census: [usize; 4],
    resident_bounds: Option<[f32; 4]>,
    /// Retail alpha insertion order as (slot, mesh) pairs.
    alpha: Vec<model_queue::AlphaCandidate>,
    reported: Vec<String>,
    frustum: Option<[[f32; 4]; 6]>,
    /// Conservative union of views that consume this frame's pose: main plus
    /// every visible reflected view. Refraction shares the main frustum.
    /// Incremented once when the normalized main-view frustum changes.
    frustum_revision: u64,
    scratch_candidates: Vec<model_queue::AlphaCandidate>,
    scratch_failures: Vec<(usize, String)>,
    /// A few exact main/reflection/refraction frusta retain compact candidate
    /// lists. The cache is bounded because individual water planes add views.
    draw_visibility: Vec<DrawVisibilityCache>,
    /// Exact visible model indices for the render pass currently being encoded.
    /// This is sourced from the per-view culling cache, not main-view flags.
    current_draw_indices: Vec<usize>,
    current_visibility_revision: u64,
    main_visibility_initialized: bool,
    /// Candidate set whose Slot::visible flags currently represent the advancing main view.
    main_visibility_indices: Vec<usize>,
    /// Reused candidate/order/transform storage for opaque static-model batches.
    instance_candidates: Vec<(usize, Option<(usize, u32)>, Option<u64>, usize)>,
    instance_transforms: Vec<crate::model_receiver_gpu::InstanceData>,
    instance_cull_bounds_scratch: Vec<crate::model_receiver_gpu::InstanceCullBounds>,
    /// Non-representative slots are skipped while their representative issues
    /// one instanced draw for the complete same-asset batch.
    instanced_members: Vec<u32>,
    /// Marker value identifying the latest draw pass without clearing every slot.
    draw_marker_generation: u32,
    /// Batch representatives already had their draw updated before instance binding.
    preupdated_slots: Vec<u32>,
    /// Exact inputs that determine alpha ordering; retained so a static view
    /// does not repeat the insertion-sort walk across every alpha mesh.
    alpha_cached_missing_bounds: usize,
    /// Slot draw/visibility state only changes at explicit update points. A
    /// revision avoids rebuilding a full per-model alpha key on static frames.
    alpha_revision: u64,
    alpha_cached_revision: u64,
    alpha_cached_visibility_revision: u64,
    alpha_cached_eye: Option<[i32; 3]>,
    alpha_cached_invisible: usize,
    alpha_cached_unready: usize,
    /// Defer non-hook poses until a view submits them. Hook parents remain exempt.
    pose_culling: bool,
    /// Fixed 125-Hz model simulation; poses are sampled at display rate.
    simulation_clock: crate::model_playback::FixedStepClock,
    counters: AtomicWorldCounters,
    archives_not_indexed: Vec<(String, String)>,
}

impl World {
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        assets: Assets,
        element: &Path,
    ) -> Result<Self, String> {
        Self::new_with_resources(
            device,
            format,
            assets,
            element,
            std::sync::Arc::new(TexturePool::default()),
            std::sync::Arc::new(ModelArchivePool::default()),
        )
    }

    pub fn new_with_texture_pool(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        assets: Assets,
        element: &Path,
        content_textures: std::sync::Arc<TexturePool>,
    ) -> Result<Self, String> {
        Self::new_with_resources(
            device,
            format,
            assets,
            element,
            content_textures,
            std::sync::Arc::new(ModelArchivePool::default()),
        )
    }

    pub fn new_with_resources(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        assets: Assets,
        element: &Path,
        content_textures: std::sync::Arc<TexturePool>,
        archive_pool: std::sync::Arc<ModelArchivePool>,
    ) -> Result<Self, String> {
        let archive = archive_pool.open(element)?;
        Self::with_reader_and_texture_pool(
            device,
            format,
            assets,
            move |path| archive.read(path),
            content_textures,
        )
    }

    pub fn with_reader(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        assets: Assets,
        read: impl FnMut(&str) -> Result<Vec<u8>, String> + Send + 'static,
    ) -> Result<Self, String> {
        Self::with_reader_and_texture_pool(
            device,
            format,
            assets,
            read,
            std::sync::Arc::new(TexturePool::default()),
        )
    }

    fn with_reader_and_texture_pool(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        mut assets: Assets,
        read: impl FnMut(&str) -> Result<Vec<u8>, String> + Send + 'static,
        content_textures: std::sync::Arc<TexturePool>,
    ) -> Result<Self, String> {
        if assets
            .instances
            .iter()
            .any(|i| i.asset >= assets.assets.len())
        {
            return Err("world model instance asset index out of range".into());
        }
        let seed = match std::env::var("PW_MODEL_RANDOM_SEED") {
            Ok(value) => value
                .parse::<u32>()
                .map_err(|_| "invalid PW_MODEL_RANDOM_SEED")?,
            Err(_) => 1,
        };
        let mut random = crate::model_playback::SceneRandom::new(seed);
        for instance in &mut assets.instances {
            let initial = random.initial_tick();
            if let Ok(clock) = &mut instance.playback {
                clock.tick(initial)?;
            }
        }
        let mut slots: Vec<Slot> = assets
            .instances
            .iter()
            .map(|i| Slot {
                draw: None,
                previous_playback_sample: None,
                interpolated_sample: None,
                interpolated_sample_valid: false,
                draw_generation: 0,
                failed: false,
                transform: crate::world_models::transform(&i.placement),
                transform_inverse: None,
                normal_transform: None,
                posed: None,
                geometry_dirty: true,
                pose_stale: false,
                vertex_fog: None,
                visible: true,
                light_cache_valid: false,
                light_cache_revision: 0,
                light_cache_night: 0,
                light_cache_position: [0; 3],
                light_cache: None,
                cluster_lights: Vec::with_capacity(16),
                light_cache_batch_hash: None,
            })
            .collect();
        for slot in &mut slots {
            if let Some(transform) = slot.transform.as_ref().ok().copied() {
                let determinant = transform.determinant();
                if determinant.is_finite() && determinant.abs() >= 1.0e-8 {
                    let inverse = transform.inverse();
                    let normal = inverse.transpose();
                    if inverse.is_finite() && normal.is_finite() {
                        slot.transform_inverse = Some(inverse);
                        slot.normal_transform = Some(normal);
                    }
                }
            }
        }
        let hooked_pose_slots = vec![false; slots.len()];
        let pose_update_indices = assets
            .instances
            .iter()
            .enumerate()
            .filter_map(|(index, instance)| {
                (instance.playback.is_err()
                    || instance
                        .playback
                        .as_ref()
                        .ok()
                        .and_then(crate::model_playback::Playback::sample)
                        .is_some())
                .then_some(index)
            })
            .collect();
        let asset_bounds: Vec<_> = assets
            .assets
            .iter()
            .map(|asset| model_local_sphere(asset.as_ref()))
            .collect();
        let static_world_bounds: Vec<Option<([f32; 3], f32)>> = assets
            .instances
            .iter()
            .zip(&slots)
            .map(|(instance, slot)| {
                if instance.playback.is_ok() {
                    return None;
                }
                let (center, radius) = asset_bounds.get(instance.asset).copied().flatten()?;
                let transform = *slot.transform.as_ref().ok()?;
                transform_sphere(transform, center, radius)
            })
            .collect();
        let placement_positions: Vec<_> = assets
            .instances
            .iter()
            .map(|instance| instance.placement.position)
            .collect();
        let static_bvh = StaticBvh::build(&static_world_bounds, &placement_positions);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ordinary model wrap sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: ANISOTROPY.load(Ordering::Relaxed).clamp(1, 16) as u16,
            ..Default::default()
        });
        let resident_membership_markers = vec![0; slots.len()];
        Ok(Self {
            assets,
            static_world_bounds,
            asset_local_bounds: asset_bounds,
            static_bvh,
            resident_indices: Vec::new(),
            resident_membership_markers,
            resident_membership_generation: 0,
            keep_unbounded: false,
            slots,
            read: Box::new(read),
            textures: ahash::AHashMap::new(),
            content_textures,
            receivers: Default::default(),
            upload_belt: wgpu::util::StagingBelt::new((*device).clone(), 256 * 1024),
            sampler,
            format: format.remove_srgb_suffix(),
            grid: StaticGrid::default(),
            publications: LightPublications::default(),
            owners: {
                let mut owners = gfx_owner::Manager::new();
                owners.set_admit_budget(8, 2.0);
                owners
            },
            terrain: None,
            producers: Vec::new(),
            has_hooked_producers: false,
            hooked_producer_indices: Vec::new(),
            hooked_pose_slots,
            pose_update_indices,

            producer_activation_key: None,
            attenuating_producers: Vec::new(),
            attenuation_key: None,
            attenuation_settled: false,
            effects: None,
            effect_view_slot: 0,
            effect_trace_printed: false,
            catalog: crate::gfx_catalog::Catalog::default(),
            catalog_spawns: 0,
            view: None,
            effect_distance: 0.,
            show_all_effects: false,
            census: [0; 4],
            producer_static_census: [0; 4],
            resident_bounds: None,
            alpha: Vec::new(),
            reported: Vec::new(),
            frustum: None,
            frustum_revision: 0,
            draw_visibility: Vec::with_capacity(DRAW_VISIBILITY_CACHE_LIMIT),
            current_draw_indices: Vec::new(),
            current_visibility_revision: 0,
            main_visibility_initialized: false,
            main_visibility_indices: Vec::new(),
            instance_candidates: Vec::new(),
            instance_transforms: Vec::with_capacity(
                crate::model_receiver_gpu::InstanceData::CAPACITY,
            ),
            instance_cull_bounds_scratch: Vec::with_capacity(
                crate::model_receiver_gpu::InstanceData::CAPACITY,
            ),
            instanced_members: Vec::new(),
            draw_marker_generation: 0,
            preupdated_slots: Vec::new(),
            scratch_candidates: Vec::new(),
            scratch_failures: Vec::new(),
            alpha_cached_missing_bounds: 0,
            alpha_revision: 0,
            alpha_cached_revision: 0,
            alpha_cached_visibility_revision: 0,
            alpha_cached_eye: None,
            alpha_cached_invisible: 0,
            alpha_cached_unready: 0,
            pose_culling: true,
            simulation_clock: crate::model_playback::FixedStepClock::default(),
            counters: AtomicWorldCounters::default(),
            archives_not_indexed: Vec::new(),
        })
    }
    /// A world with no model assets of its own.
    ///
    /// The animated effect half of this object does not need `models.pck` or a
    /// single EC model instance: every root it plays comes from `gfx.pck` and
    /// every placement from the map. This exists so a map whose model archive
    /// the viewer cannot open still shows its waterfalls, fire and glows instead
    /// of losing them with the models, which is what nesting both behind one
    /// archive used to do.
    pub fn without_models(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        Self::with_reader(device, format, Assets::default(), |path: &str| {
            Err(format!("no model archive attached: {path}"))
        })
        .expect("an empty world model set cannot be invalid")
    }
    pub fn set_keep_unbounded(&mut self, keep: bool) {
        if self.keep_unbounded != keep {
            self.keep_unbounded = keep;
            // A previously cached secondary view may have the same frustum but
            // a different retention policy. Force the next draw to reconcile it.
            self.draw_visibility.clear();
        }
    }

    pub fn set_frustum(&mut self, frustum: Option<[[f32; 4]; 6]>) {
        // Normalize and compare once per view. Every resident slot can then
        // validate its cached pose visibility with one integer comparison.
        let frustum = frustum.map(normalize_frustum_planes);
        if self.frustum != frustum {
            self.frustum_revision = self.frustum_revision.wrapping_add(1).max(1);
            self.frustum = frustum;
        }
    }

    /// Defer non-hook skeleton evaluation until a model is submitted to a view.
    pub fn set_pose_culling(&mut self, enabled: bool) {
        self.pose_culling = enabled;
    }
    /// Attach the real GFX archive so installed producers can load their roots.
    /// Root text is GBK-decoded here; the owner manager never guesses an
    /// encoding and refuses binary containers explicitly.
    ///
    /// The same archive carries the effects' **textures**. A root's elements name
    /// `TexFile` values that resolve to `gfx/textures/...`, and those members
    /// ship in `gfx.pck` — not in the `models.pck` this object was constructed
    /// with. Handing the effect draw the model reader therefore made every
    /// texture lookup miss, and `gfx_effect_gpu::Draw::update` drops a whole
    /// bucket whose texture will not load, so a world with thousands of
    /// correctly placed roots still drew nothing at all. One handle over
    /// `gfx.pck` now answers both questions, which is what the client's own
    /// `Gfx\` root means by a relative path.
    pub fn attach_gfx_archive(&mut self, element: &Path) -> Result<(), String> {
        let mut pack = match File::open(element.join("gfx.pck")) {
            Ok(pack) => pack,
            Err(e) => {
                let reason = format!("gfx.pck: {e}");
                self.archives_not_indexed
                    .push(("gfx.pck".into(), reason.clone()));
                return Err(reason);
            }
        };
        let directory = match crate::pck::directory(&mut pack) {
            Ok(directory) => directory,
            Err(e) => {
                self.archives_not_indexed
                    .push(("gfx.pck".into(), e.clone()));
                return Err(e);
            }
        };
        // The catalogue is the directory read once: names and sizes only, so
        // opening it costs nothing per member until somebody asks to play one.
        self.catalog = crate::gfx_catalog::Catalog::from_directory(
            directory
                .iter()
                .map(|e| (e.name.as_str(), e.size))
                .collect(),
        );
        // Keyed on `normalize`, which lowercases: the pack stores its members in
        // lower case and the roots name them the way the artist typed them, and
        // this map has always resolved the pair.
        let entries: HashMap<String, crate::pck::Entry> = directory
            .iter()
            .map(|e| (crate::ecmodel::normalize(&e.name), e.clone()))
            .collect();
        // Asset reads: everything inside `gfx.pck`, textures included. The
        // model reader this object was built with keeps its own archive and is
        // still tried second, so a model texture that a root happens to name
        // still resolves.
        let gfx_entries = entries.clone();
        let mut gfx_pack = pack;
        let mut previous = std::mem::replace(
            &mut self.read,
            Box::new(move |path: &str| Err(format!("unset reader: {path}"))),
        );
        self.read = Box::new(move |path: &str| match gfx_entries.get(path) {
            Some(entry) => crate::pck::read_entry(&mut gfx_pack, entry),
            None => previous(path),
        });
        // Root text is a separate handle so a root load and a texture load can
        // never interleave their file positions.
        let root_entries = entries.clone();
        let mut pack = File::open(element.join("gfx.pck")).map_err(|e| format!("gfx.pck: {e}"))?;
        self.owners.set_reader(move |path: &str| {
            let entry = root_entries
                .get(path)
                .ok_or_else(|| format!("missing gfx.pck entry: {path}"))?;
            let bytes = crate::pck::read_entry(&mut pack, entry)?;
            if !bytes.starts_with(b"MOXT") {
                return Err("binary GFX container is not implemented".into());
            }
            let (text, _, bad) = encoding_rs::GBK.decode(&bytes);
            if bad {
                return Err("invalid GBK GFX text".into());
            }
            Ok(text.into_owned())
        });
        // Effect-archive models are binary and live in the same package, under
        // `gfx/models/`. Element 160 names them relative to its own folder, so
        // the key here is the archive's own path, prefix included.
        let model_entries = entries.clone();
        let mut model_pack =
            File::open(element.join("gfx.pck")).map_err(|e| format!("gfx.pck: {e}"))?;
        self.owners.set_model_reader(move |path: &str| {
            let key = crate::ecmodel::normalize(path);
            let name = if key.starts_with("gfx/models/") {
                key.clone()
            } else {
                format!("gfx/models/{key}")
            };
            let entry = model_entries
                .get(&name)
                .or_else(|| model_entries.get(&key))
                .ok_or_else(|| format!("{name}: missing gfx.pck entry"))?;
            crate::pck::read_entry(&mut model_pack, entry)
        });
        Ok(())
    }
    /// Attach an arbitrary root reader (diagnostics and GPU regressions).
    pub fn attach_gfx_reader(
        &mut self,
        read: impl FnMut(&str) -> Result<String, String> + Send + 'static,
    ) {
        self.owners.set_reader(read);
    }
    /// The attached archive's effect catalogue: every `.gfx` member, grouped by
    /// the name its author gave it. Empty until `attach_gfx_archive` runs.
    pub fn effect_catalog(&self) -> &crate::gfx_catalog::Catalog {
        &self.catalog
    }

    /// How many members fall in each catalogue group, for a status line.
    pub fn effect_census(&self) -> Vec<(crate::gfx_catalog::Group, usize)> {
        self.catalog.census()
    }

    /// Play one catalogue member on demand, at a world transform, through the
    /// same owner queue the scene and model effects use: one root loads per
    /// frame, the priority gate and the light publications are shared, and a
    /// root neither reader accepts is a named failure rather than an
    /// approximation. The returned identity is the one to `set_active` or
    /// `remove` later.
    pub fn spawn_catalog_effect(
        &mut self,
        path: &str,
        transform: [f32; 16],
        origin: &str,
    ) -> Result<u64, String> {
        let request = self.catalog.request(
            CATALOG_EFFECT_IDENTITY + self.catalog_spawns,
            path,
            transform,
            origin,
        )?;
        let identity = request.identity;
        self.owners.insert(request)?;
        self.catalog_spawns += 1;
        Ok(identity)
    }

    /// Install the actual ECWLD effect placements as scene-light producers.
    /// The owners stay pending and are loaded one root per update, as 0x5b1a00.
    pub fn install_scene_effects(&mut self, scene: &crate::scene::Scene) -> usize {
        let mut installed = 0;
        for block in &scene.blocks {
            for effect in &block.effects {
                let origin = format!(
                    "world.ecwld ({},{}) effect {}",
                    block.row, block.col, effect.index
                );
                // One malformed placement is a reported absence, never a
                // refused world: the client loads the map and plays what it
                // can, and so does the viewer.
                let transform = match gfx_owner::placement_transform(
                    effect.position,
                    effect.direction,
                    effect.up,
                    effect.scale,
                ) {
                    Ok(transform) => transform,
                    Err(error) => {
                        self.counters
                            .scene_effect_transform_errors
                            .fetch_add(1, Ordering::Relaxed);
                        self.reported.push(format!("{origin}: {error}"));
                        continue;
                    }
                };
                let identity = self.producers.len() as u64;
                let request = gfx_owner::Request {
                    identity,
                    path: gfx_owner::root_path(&effect.path),
                    transform,
                    speed: effect.speed,
                    start_ms: 0,
                    span_ms: None,
                    // 0x5b33f3 copies the record's alpha into the GFX node; the
                    // player folds it into every element's colour.
                    outer: gfx_owner::scene_alpha(effect.alpha),
                    attachment: None,
                    active: false,
                    origin: origin.clone(),
                };
                if let Err(error) = self.owners.insert(request) {
                    self.counters
                        .scene_effect_insert_errors
                        .fetch_add(1, Ordering::Relaxed);
                    self.reported.push(format!("{origin}: {error}"));
                    continue;
                }
                // A fresh root starts where `LoadGFXFromFile` + `FadeGFX(true)`
                // leave it: at zero alpha, three seconds from full, or at full
                // alpha when the record says it never attenuates.
                let producer_index = self.producers.len();
                self.producers.push(Producer {
                    identity,
                    valid_time: Some(effect.valid_time),
                    position: effect.position,
                    hook: None,
                    attenuation: effect.attenuation,
                    active: false,
                    fade: if effect.attenuation { 0. } else { 1. },
                });
                if effect.attenuation {
                    self.attenuating_producers.push(producer_index);
                }
                self.producer_activation_key = None;
                installed += 1;
            }
        }
        installed
    }
    /// Install ECM EventType-100 roots, including hook-attached ones.
    ///
    /// A hooked root keeps its authored hook-local transform and receives the
    /// parent's posed hook matrix every frame
    /// (`gfx_owner::Request::attachment`); a hook-free root is placed by the
    /// model transform the event inherits. An unknown hook name or a malformed
    /// hook record is an explicit failure, never the model origin.
    pub fn install_model_events(&mut self) -> usize {
        let mut installed = 0;
        for (index, instance) in self.assets.instances.iter().enumerate() {
            let asset = &self.assets.assets[instance.asset];
            let transform = match self.slots[index].transform.as_ref() {
                Ok(transform) => *transform,
                Err(error) => {
                    self.counters
                        .model_transform_errors
                        .fetch_add(1, Ordering::Relaxed);
                    self.reported
                        .push(format!("{}: {error}", instance.placement.path));
                    continue;
                }
            };
            for (event_index, event) in asset.descriptor.events.iter().enumerate() {
                let Some(path) = event.gfx_path() else {
                    self.counters
                        .model_event_without_gfx
                        .fetch_add(1, Ordering::Relaxed);
                    continue;
                };
                let described = format!(
                    "{} export {} event {event_index}",
                    instance.placement.path, instance.placement.export_id
                );
                let record = match model_attachment::from_fields(&event.fields) {
                    Ok(record) => record,
                    Err(error) => {
                        self.counters
                            .model_event_attachment_errors
                            .fetch_add(1, Ordering::Relaxed);
                        self.reported.push(format!("{described}: {error}"));
                        continue;
                    }
                };
                let local = match &record {
                    Some(record) => match record.local() {
                        Ok(local) => local,
                        Err(error) => {
                            self.counters
                                .model_event_attachment_errors
                                .fetch_add(1, Ordering::Relaxed);
                            self.reported.push(format!("{described}: {error}"));
                            continue;
                        }
                    },
                    None => glam::Mat4::IDENTITY,
                };
                let hook_index = match &record {
                    Some(record) => match asset
                        .skeleton
                        .hooks
                        .iter()
                        .position(|hook| hook.name == record.hook)
                    {
                        Some(index) => Some(index),
                        None => {
                            self.counters
                                .model_event_attachment_errors
                                .fetch_add(1, Ordering::Relaxed);
                            self.reported.push(format!(
                                "{described}: model has no hook named {:?}",
                                record.hook
                            ));
                            continue;
                        }
                    },
                    None => None,
                };
                let start_ms = match event_milliseconds(event, "StartTime") {
                    Ok(value) => value.max(0.),
                    Err(error) => {
                        self.counters
                            .model_event_timing_errors
                            .fetch_add(1, Ordering::Relaxed);
                        self.reported.push(format!("{described}: {error}"));
                        continue;
                    }
                };
                let span_ms = match event_milliseconds(event, "TimeSpan") {
                    Ok(value) if value < 0. => None,
                    Ok(value) => Some(value.trunc() as u32),
                    Err(error) => {
                        self.counters
                            .model_event_timing_errors
                            .fetch_add(1, Ordering::Relaxed);
                        self.reported.push(format!("{described}: {error}"));
                        continue;
                    }
                };
                let identity = MODEL_EVENT_IDENTITY + self.producers.len() as u64;
                let request = gfx_owner::Request {
                    identity,
                    path: gfx_owner::root_path(&path),
                    // A hooked root's local frame is the hook record and its
                    // parent is installed per frame; a hook-free root is placed
                    // by the model transform the native event inherits.
                    transform: match &record {
                        Some(_) => local.to_cols_array(),
                        None => transform.to_cols_array(),
                    },
                    speed: asset.descriptor.render_settings().default_speed,
                    start_ms: start_ms as u32,
                    span_ms,
                    outer: None,
                    attachment: None,
                    active: false,
                    origin: described.clone(),
                };
                if let Err(error) = self.owners.insert(request) {
                    self.counters
                        .model_event_insert_errors
                        .fetch_add(1, Ordering::Relaxed);
                    self.reported.push(format!("{described}: {error}"));
                    continue;
                }
                if hook_index.is_some() {
                    self.has_hooked_producers = true;
                    self.hooked_producer_indices.push(self.producers.len());
                    mark_hooked_pose_slot(&mut self.hooked_pose_slots, index);
                    insert_pose_update_index(&mut self.pose_update_indices, index);
                }
                self.producers.push(Producer {
                    identity,
                    valid_time: None,
                    position: instance.placement.position,
                    attenuation: false,
                    active: false,
                    fade: 1.,
                    hook: match (record, hook_index) {
                        (Some(record), Some(hook_index)) => Some(HookBinding {
                            instance: index,
                            record,
                            hook_index,
                            local,
                        }),
                        _ => None,
                    },
                });
                self.producer_activation_key = None;
                installed += 1;
            }
        }
        installed
    }
    /// Release receiving-model geometry and poses outside the installed terrain
    /// window, rather than merely disabling their effect-light producers.
    pub fn set_resident_bounds(&mut self, bounds: Option<[f32; 4]>) {
        if self.resident_bounds == bounds {
            return;
        }
        self.resident_bounds = bounds;
        let mut alpha_changed = false;
        // Draws are created only from visible placements in the previous
        // resident set. Releasing that compact set avoids scanning the entire
        // world whenever the streaming window moves.
        for &index in &self.resident_indices {
            if !cutoff_residency::contains(bounds, self.assets.instances[index].placement.position)
            {
                let slot = &mut self.slots[index];
                if slot.draw.take().is_some() {
                    alpha_changed = true;
                }
                slot.posed = None;
                slot.geometry_dirty = true;
            }
        }
        let mut resident = Vec::with_capacity(self.resident_indices.len().max(256));
        self.static_bvh.query_resident(bounds, &mut resident);
        self.resident_indices.clone_from(&resident);
        self.draw_visibility.clear();
        if alpha_changed {
            self.alpha_revision = self.alpha_revision.wrapping_add(1);
        }
        if bounds.is_some() {
            // A texture may have one strong reference in the device-scoped
            // content pool as well as one for every path in this world's cache.
            // Count those cache-owned references separately: only references
            // beyond both caches indicate a live draw (or another live world).
            let mut local_refs = ahash::AHashMap::<usize, usize>::new();
            for (texture, _) in self.textures.values() {
                *local_refs
                    .entry(std::sync::Arc::as_ptr(texture) as usize)
                    .or_default() += 1;
            }
            let content_textures = std::sync::Arc::clone(&self.content_textures);
            self.textures.retain(|_, (texture, _)| {
                let pointer = std::sync::Arc::as_ptr(texture) as usize;
                let local = local_refs.get(&pointer).copied().unwrap_or(1);
                let shared_pool = if content_textures.owns(texture) { 1 } else { 0 };
                std::sync::Arc::strong_count(texture) > local + shared_pool
            });
            self.receivers.trim_unreferenced();
        }
    }
    /// Effect activation radius (independent of resident geometry bounds).
    pub fn set_view_center(&mut self, x: f32, z: f32, radius: f32) {
        self.view = Some((x, z, radius.max(0.)));
    }
    /// Every registered producer, bucketed by what the last activation pass did
    /// with it: `[playing, beyond the radius, outside the resident window,
    /// outside the day/night window]`.
    ///
    /// This is a **partition**: the buckets are disjoint and sum to the number of
    /// producers. It used to be three overlapping counters, which meant the
    /// status line's numbers could not be added up and a root missing for two
    /// reasons was counted twice -- the exact question the line exists to answer
    /// ("where did the rest go?") could not be answered from it.
    pub fn activation_census(&self) -> [usize; 4] {
        self.census
    }
    /// Total producers the census covers.
    pub fn effect_producer_count(&self) -> usize {
        self.producers.len()
    }
    /// Whether this frame's model world can contribute moving geometry to
    /// the depth buffer. Static models remain valid Hi-Z occluders; animated
    /// poses and emitted effect sheets invalidate temporal occlusion history.
    pub fn has_dynamic_occluders(&self) -> bool {
        !self.pose_update_indices.is_empty()
            || !self.owners.quads().is_empty()
            || self.effects.is_some()
    }
    /// Radius of the client's effect distance fade, in world units.
    ///
    /// `CECSceneBlock::SetResLoadDists` sets `SCNRES_EFFECT` to 60 units in its
    /// near scheme and 120 in its far one (`EC_SceneBlock.cpp:1109`, `:1133`),
    /// and `CECOrnamentMan::Update` fades any `bAttenuation` node outside that
    /// radius of the host player to zero over three seconds. The explorer has no
    /// player, so the camera stands in for one and the test is horizontal, as the
    /// client's ground positions make it. `0` turns the fade off: every root is
    /// restored to full alpha, including one an earlier distance had dimmed.
    pub fn set_effect_distance(&mut self, distance: f32) {
        self.effect_distance = if distance.is_finite() {
            distance.max(0.)
        } else {
            0.
        };
    }
    /// Show every installed world effect regardless of distance, activation
    /// radius, or terrain cutoff bounds, disabling distance fade while active.
    pub fn set_show_all_effects(&mut self, show_all: bool) {
        if self.show_all_effects == show_all {
            return;
        }
        self.show_all_effects = show_all;
        self.producer_activation_key = None;
        self.attenuation_settled = false;
        if show_all {
            self.owners.set_admit_budget(32, 4.0);
        } else {
            self.owners.set_admit_budget(8, 2.0);
        }
    }
    pub fn show_all_effects(&self) -> bool {
        self.show_all_effects
    }
    /// Manager light-priority limit (native `[[0x9b3eec]+0x28]+0x134`, written
    /// from an authored scene/environment byte at `0x40dc97`/`0x40e394`).
    /// Elements above the limit stop publishing but keep their keypoint clocks,
    /// `0x70ba3c..0x70ba44`. This reader does not decode the authored record, so
    /// the default is "no suppression" (the client at its highest light setting)
    /// rather than an invented threshold that would silently drop lights.
    pub fn set_light_priority_limit(&mut self, limit: i32) {
        self.owners.set_priority_limit(limit);
    }
    pub fn light_priority_limit(&self) -> i32 {
        self.owners.priority_limit()
    }
    pub fn gfx_status(&self) -> gfx_owner::Status {
        self.owners.status()
    }
    /// Direct publication entry point for an already-resolved producer.
    /// Production uses the owner manager below; this stays public because the
    /// publication bridge regressions drive it with explicit identities.
    pub fn publish_dynamic_light(&mut self, identity: u64, light: DynamicLight) {
        self.publications.publish(identity, light);
    }
    /// Execute one decoded retail light element and publish its current params.
    /// The caller owns the scaled tick, resolved parent, visibility/priority and
    /// destruction (`unregister_dynamic_light`).
    pub fn tick_gfx_light(
        &mut self,
        identity: u64,
        emitter: &mut crate::gfx_light::Emitter,
        scaled_delta_ms: u32,
        visible: bool,
        priority: i32,
        parent: [f32; 16],
        outer: Option<[f32; 4]>,
    ) -> Result<bool, String> {
        if let Some(light) = emitter.tick(scaled_delta_ms, visible, priority, parent, outer)? {
            self.publish_dynamic_light(identity, light);
            Ok(true)
        } else {
            Ok(false)
        }
    }
    pub fn unregister_dynamic_light(&mut self, identity: u64) {
        self.publications.unregister(identity);
    }
    /// Roots that could not be read because their container format is not
    /// implemented. Kept out of [`Self::gfx_failures`] so a known-unread format
    /// is not reported as a broken asset.
    pub fn gfx_unsupported(&self) -> Vec<String> {
        self.owners.unsupported().to_vec()
    }
    /// Load problems that are this reader's fault or the asset's: unreadable
    /// roots, failed world models and rejected alpha queues.
    pub fn gfx_failures(&self) -> Vec<String> {
        let mut failures = self.owners.failures().to_vec();
        failures.extend(self.reported.iter().cloned());
        failures
    }
    fn apply_activation(&mut self, night: f32, delta_ms: u32, eye: [f32; 3]) {
        if self.producers.is_empty() {
            return;
        }
        let show_all = self.show_all_effects;
        let key = ProducerActivationKey::new(
            self.view,
            self.resident_bounds,
            night,
            self.producers.len(),
            show_all,
        );
        let (x, z, radius) = self.view.unwrap_or((0., 0., -1.));
        let bounds = self.resident_bounds;
        let Self {
            producers,
            hooked_producer_indices,
            owners,
            producer_activation_key,
            producer_static_census,
            census: current_census,
            ..
        } = self;

        // Hook-free roots have fixed world positions. Cache their complete
        // activation pass until the view, resident window, day/night state or
        // producer set changes, even when unrelated hooked roots are present.
        if *producer_activation_key != Some(key) {
            let mut static_census = [0usize; 4];
            for producer in producers
                .iter_mut()
                .filter(|producer| producer.hook.is_none())
            {
                let dx = producer.position[0] - x;
                let dz = producer.position[2] - z;
                let near = show_all || (dx * dx + dz * dz <= radius * radius);
                let resident = show_all || cutoff_residency::contains(bounds, producer.position);
                let visible = match producer.valid_time {
                    Some(mode) => crate::scene::effect_visible(mode, night),
                    None => true,
                };
                crate::effect_census::record(&mut static_census, near, resident, visible);
                let active = near && resident && visible;
                if producer.active != active {
                    producer.active = active;
                    owners.set_active(producer.identity, active);
                }
            }
            *producer_static_census = static_census;
            *producer_activation_key = Some(key);
        }

        // Hook-attached roots are the only producers whose activation must be
        // reconsidered every frame. Do not rescan the much larger static set.
        let mut census = *producer_static_census;
        for &index in hooked_producer_indices.iter() {
            let producer = &mut producers[index];
            let dx = producer.position[0] - x;
            let dz = producer.position[2] - z;
            let near = show_all || (dx * dx + dz * dz <= radius * radius);
            let resident = show_all || cutoff_residency::contains(bounds, producer.position);
            let visible = match producer.valid_time {
                Some(mode) => crate::scene::effect_visible(mode, night),
                None => true,
            };
            crate::effect_census::record(&mut census, near, resident, visible);
            let active = near && resident && visible;
            if producer.active != active {
                producer.active = active;
                owners.set_active(producer.identity, active);
            }
        }
        *current_census = census;
        self.apply_attenuation(delta_ms, eye);
    }
    /// Ramp every attenuating root's alpha toward "visible inside the retail
    /// effect distance, transparent outside it".
    ///
    /// `CECOrnamentMan::Update` (EC_ManOrnament.cpp:279-292) tests
    /// `a3d_Magnitude(pNode->vPos - vHostPos) >= SCNRES_EFFECT` and calls
    /// `FadeGFX(node, true/false)` accordingly; the transition is 3,000 ms
    /// either way, so a root crossing the radius takes three seconds to appear
    /// or vanish instead of popping. The step is linear in elapsed time, which
    /// is what `SetAlphaTransition` interpolates.
    ///
    /// The test is horizontal. `vHostPos` is the character's position and both
    /// it and `vPos` sit on the map's ground, so the recovered magnitude is a
    /// ground-plane distance; the explorer's camera stands in for the character
    /// and only its X and Z are used. Reading the camera's height into the
    /// distance would empty a whole city the moment the camera rose above it,
    /// which is not what the client's fade does to a player standing there.
    ///
    /// A distance of zero means the fade is off, and off must leave every root
    /// at the alpha the map authored. That is a restore, not an early return: a
    /// root faded out under a previous distance keeps the alpha the owner
    /// stored, and nothing else in the frame writes it back, so returning early
    /// here would hold that root invisible for the rest of the session.
    fn apply_attenuation(&mut self, delta_ms: u32, eye: [f32; 3]) {
        let distance = if self.show_all_effects {
            0.
        } else {
            self.effect_distance
        };
        let key = ProducerAttenuationKey::new(eye, distance, self.attenuating_producers.len());
        let off = distance <= 0.;
        if self.attenuation_settled && self.attenuation_key == Some(key) {
            if off {
                self.counters
                    .producer_attenuation_off_skips
                    .fetch_add(self.attenuating_producers.len(), Ordering::Relaxed);
            }
            return;
        }

        let owners = &mut self.owners;
        let mut settled = true;
        for &index in &self.attenuating_producers {
            let producer = &mut self.producers[index];
            let target = if off {
                1.
            } else {
                attenuation_target(distance, producer.position, eye)
            };
            let next = attenuation_step(producer.fade, target, delta_ms);
            if producer.fade != next {
                producer.fade = next;
                owners.set_attenuation(producer.identity, next);
            }
            if producer.fade != target {
                settled = false;
            }
            if off {
                self.counters
                    .producer_attenuation_off_skips
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        self.attenuation_key = Some(key);
        self.attenuation_settled = settled;
    }
    pub fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: Frame,
        center: [f32; 3],
        lights: &SceneLights,
        night: f32,
        delta_ms: u32,
    ) {
        self.update_pass(device, queue, frame, center, lights, night, delta_ms, true);
    }
    /// The first/main pass advances the frame, ticks producers and consumes
    /// publications. Reflection/refraction only update pass-dependent
    /// matrices/fog/clip; they must reuse the same lighting snapshot, playback
    /// time and alpha order.
    pub fn update_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: Frame,
        center: [f32; 3],
        lights: &SceneLights,
        night: f32,
        delta_ms: u32,
        advance: bool,
    ) {
        self.update_pass_inner(
            device, queue, frame, center, lights, night, delta_ms, advance, None, 0,
        );
    }

    /// Production renderer path: skin vertices in compute passes recorded before
    /// the receiver draws in the same frame command encoder.
    pub fn update_pass_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame: Frame,
        center: [f32; 3],
        lights: &SceneLights,
        night: f32,
        delta_ms: u32,
        advance: bool,
        view_slot: usize,
    ) -> UpdatePassTiming {
        self.update_pass_inner(
            device,
            queue,
            frame,
            center,
            lights,
            night,
            delta_ms,
            advance,
            Some(encoder),
            view_slot,
        )
    }

    fn update_pass_inner(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: Frame,
        center: [f32; 3],
        lights: &SceneLights,
        night: f32,
        delta_ms: u32,
        advance: bool,
        encoder: Option<&mut wgpu::CommandEncoder>,
        view_slot: usize,
    ) -> UpdatePassTiming {
        let mut timing = UpdatePassTiming::default();
        self.effect_view_slot = view_slot;
        if advance {
            // Determine attachment work once; a hook-free world can skip both
            // the extra pose-culling scan and the attachment-resolution walk.
            let has_hooked_producers = self.has_hooked_producers;
            // 1. Playback advances once per frame and each model is posed once.
            let pose_started = std::time::Instant::now();
            let (pose_owners, pose_workers) = self.advance_poses(delta_ms, center);
            timing.pose_advance_ms = pose_started.elapsed().as_secs_f64() * 1000.0;
            timing.pose_owners_visited = pose_owners;
            timing.pose_workers_used = pose_workers;
            // 2. Hook-attached producers resolve their parent from those poses
            //    (0x7b2520), then publish before the grid consumes, so a light
            //    created or moved on this tick already lights this frame.
            self.resolve_attachments(has_hooked_producers);
            self.apply_activation(night, delta_ms, center);
            self.owners.update(delta_ms, &mut self.publications);
            let inverse_matrix = glam::Mat4::from_cols_array_2d(&frame.matrix).inverse();
            let effect_timing =
                self.update_effects(device, queue, frame, inverse_matrix, delta_ms, view_slot);
            timing.effect_simulation_ms = effect_timing.simulation_ms;
            timing.effect_upload_ms = effect_timing.upload_ms;
            timing.effect_owners_advanced = effect_timing.owners_advanced;
            timing.effect_workers_used = effect_timing.workers_used;
            timing.effect_quads_produced = effect_timing.quads_produced;
            self.grid.update(lights, center);
            self.publications.consume_into(&mut self.grid);
        } else {
            // Reflection/refraction reuse the current effect geometry and clocks,
            // but must bind this view's matrix, clip and water-absorption state.
            self.update_effect_frame(queue, frame, view_slot);
        }
        let model_draw_started = std::time::Instant::now();
        self.draw_models(device, queue, frame, night, advance, encoder, &mut timing);
        timing.model_draw_encode_ms = model_draw_started.elapsed().as_secs_f64() * 1000.0;
        // Alpha sorting is view-dependent too: reflection/refraction must use
        // their own visible candidate set and eye, not the main-view queue.
        self.rebuild_alpha_order(center);
        timing
    }
    /// Install the surface query the effect pass needs to drape a
    /// ground-matched decal over the terrain.
    ///
    /// The renderer owns the map's height grid and builds it once per world, so
    /// it hands a query over after the world is constructed; the heights
    /// themselves sit behind an `Arc`, so the closure costs a refcount bump
    /// rather than a second copy of the map. Without this the ground branch of
    /// `A3DDecalEx::Fill_Verts_3D` cannot run and every ground sheet stays one
    /// flat quad.
    ///
    /// The height function is wrapped here rather than at the call site: a
    /// `navigation::MapSpace::ground` call goes through `Heights::height`,
    /// which `expect`s on a damaged backing block, and the drape reaches it
    /// every frame where the minimap teleport only reached it on a click. One
    /// panic is caught, the sheet stays flat, and the grid is dropped for the
    /// rest of the run — a corrupt terrain cache must not turn into a crash on
    /// the first frame.
    pub fn set_terrain<F>(&mut self, height: F)
    where
        F: Fn(f32, f32) -> Option<f32> + Send + Sync + 'static,
    {
        let broken = AtomicBool::new(false);
        self.terrain = Some(Box::new(move |x: f32, z: f32| {
            if broken.load(Ordering::Acquire) {
                return None;
            }
            let read = || height(x, z);
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(read)) {
                Ok(value) => value,
                Err(_) => {
                    broken.store(true, Ordering::Release);
                    None
                }
            }
        }));
    }

    /// Advance the world's animated effects and upload this frame's quads.
    ///
    /// Main pass only, straight after the light producers, so the geometry and the
    /// lights read the same owner clocks and cannot disagree about which effects
    /// are alive. The placements are the world's own: every ECWLD effect record
    /// and every ECM model event this world installed, which is where the retail
    /// waterfalls, torch fire and glows already are — nothing here is positioned
    /// by an add-on module or by the explorer's own body.
    fn update_effects(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: Frame,
        inverse_matrix: glam::Mat4,
        delta_ms: u32,
        view_slot: usize,
    ) -> EffectUpdateTiming {
        if !self.owners.effects_enabled() {
            return EffectUpdateTiming::default();
        }
        // The billboards need a camera basis and `Frame` carries only the
        // view-projection, so the eye comes back out of its inverse. A frame
        // whose matrix cannot be undone is reported rather than replaced with a
        // default view: the default puts the eye at the world origin, which
        // turns every billboard away from a player standing in a waterfall and
        // looks exactly like "the map has no effects".
        let view = match crate::gfx_player::View::try_from_inverse_view_projection(inverse_matrix) {
            Ok(view) => view,
            Err(error) => {
                self.counters
                    .effect_runtime_errors
                    .fetch_add(1, Ordering::Relaxed);
                if !self.reported.contains(&error) {
                    self.reported.push(error);
                }
                self.owners.clear_quads();
                return EffectUpdateTiming::default();
            }
        };
        // Capture diagnostic metadata before borrowing the reusable frame slice
        // from the owner manager. The slice remains borrowed through GPU upload.
        let trace = if !self.effect_trace_printed {
            let status = self.owners.status();
            let warning_count = self.owners.effect_warnings().len();
            let load_failures = self
                .owners
                .failures()
                .iter()
                .take(3)
                .cloned()
                .collect::<Vec<_>>();
            let graph_failures = self
                .owners
                .effect_failures()
                .iter()
                .take(3)
                .cloned()
                .collect::<Vec<_>>();
            self.effect_trace_printed = true;
            Some((status, warning_count, load_failures, graph_failures))
        } else {
            None
        };
        // The field and the owner manager are separate places, so the sampler
        // borrows one and the pass advances the other.
        let sampler: Option<crate::gfx_player::GroundHeightQuery<'_>> = self.terrain.as_deref();
        let simulation_started = std::time::Instant::now();
        let (quads, meshes, (owners_advanced, workers_used)) = self
            .owners
            .effect_geometry_with_ground(delta_ms, &view, sampler);
        let simulation_ms = simulation_started.elapsed().as_secs_f64() * 1000.0;
        let quads_produced = quads.len();
        // Say once, on stderr, what the invisible pipeline is doing. Nothing in
        // the world told a user *which* stage was empty when no effect appeared:
        // the roots could be unloaded, out of radius, failed to parse, or drawing
        // off screen, and all four look identical from the outside. This costs
        // one line per run.
        if let Some((status, warning_count, load_failures, graph_failures)) = trace {
            eprintln!(
                "World effects: {} installed, {} loaded, {} pending, {} playing, \
                 {} frames ticked, {} quads this frame, eye ({:.0},{:.0},{:.0}); \
                 {} load failures, {} graph failures, {} warnings",
                self.producers.len(),
                status.live,
                status.pending,
                status.players,
                status.frames,
                quads.len(),
                view.position.x,
                view.position.y,
                view.position.z,
                status.failures,
                status.player_failures,
                warning_count,
            );
            for line in load_failures {
                eprintln!("World effects: load failure: {line}");
            }
            for line in graph_failures {
                eprintln!("World effects: graph failure: {line}");
            }
        }
        let Self {
            effects,
            read,
            format,
            reported,
            counters,
            ..
        } = self;
        let upload_started = std::time::Instant::now();
        if effects.is_none() {
            // The same reverse-Z depth buffer the world's models use, so an
            // effect in front of a wall is occluded by nothing and one behind it
            // is hidden — but with `LESSEQUAL`'s tie rule, not `LESS`.
            //
            // The client's effect path never writes `D3DRS_ZFUNC`: the slot
            // record in `A3DGFXRenderSlot.h` carries `m_bZTestEnable` (the
            // ZENABLE byte) and no Z-func field, so every effect slot runs on the
            // D3D8 device default, `D3DCMP_LESSEQUAL`. Under the reversed
            // projection that is `GreaterEqual`. The strict `Greater` this pass
            // used to ask for dropped every sheet drawn at the same depth as one
            // before it — a decal and its overlay glow, the two halves of a card
            // pair, the coplanar layers of a portal — and because those depths
            // are computed per vertex in floating point, the loser swapped with
            // each hair of camera movement: the flicker. Two blended draws at
            // equal depth both pass in the client, and both must pass here.
            match gfx_effect_gpu::Draw::new(
                device,
                queue,
                *format,
                Some((
                    wgpu::TextureFormat::Depth32Float,
                    wgpu::CompareFunction::GreaterEqual,
                )),
            ) {
                Ok(mut draw) => {
                    draw.set_texture_upload_budget(1, std::time::Duration::from_micros(1500));
                    *effects = Some(draw);
                }
                Err(error) => {
                    counters
                        .effect_runtime_errors
                        .fetch_add(1, Ordering::Relaxed);
                    reported.push(format!("world effects: {error}"));
                    return EffectUpdateTiming {
                        simulation_ms,
                        upload_ms: upload_started.elapsed().as_secs_f64() * 1000.0,
                        owners_advanced,
                        workers_used,
                        quads_produced,
                    };
                }
            }
        }
        let Some(draw) = effects.as_mut() else {
            return EffectUpdateTiming {
                simulation_ms,
                upload_ms: upload_started.elapsed().as_secs_f64() * 1000.0,
                owners_advanced,
                workers_used,
                quads_produced,
            };
        };
        // Element 160 is the same `A3DSkinModel` a scenery model is, so it takes
        // the same `LIGHTINFO`: this frame's ambient and directional colour, and
        // its direction. `bPtLight` is forced off inside the pass, as
        // `A3DGFXModel::UpdateModel` does for every model it builds.
        let light = gfx_effect_gpu::EffectLight {
            lighting: frame.lighting,
            direction: frame.direction,
            fog_range: frame.fog_range,
            fog_color: frame.fog_color,
            water_fog: frame.water_fog,
            // `A3DGFXModel::ChangeModel` enables specular on every effect model,
            // so the pass needs the light's specular colour and the eye the
            // Blinn half-vector is built from.
            directional_specular: frame.directional_specular,
            eye_direction: frame.eye_direction,
        };
        if let Err(error) = draw.update_with_meshes_in_slot(
            device,
            queue,
            view_slot,
            quads,
            meshes,
            frame.matrix,
            frame.clip_plane,
            [view.position.x, view.position.y, view.position.z, 0.],
            Some(light),
            &mut **read,
        ) {
            counters
                .effect_runtime_errors
                .fetch_add(1, Ordering::Relaxed);
            reported.push(format!("world effects: {error}"));
        }
        EffectUpdateTiming {
            simulation_ms,
            upload_ms: upload_started.elapsed().as_secs_f64() * 1000.0,
            owners_advanced,
            workers_used,
            quads_produced,
        }
    }

    /// Update only the current view's constants for already-advanced effects.
    /// Secondary views never tick particles or rebuild their world-space geometry.
    fn update_effect_frame(&mut self, queue: &wgpu::Queue, frame: Frame, view_slot: usize) {
        let Some(draw) = self.effects.as_mut() else {
            return;
        };
        let light = gfx_effect_gpu::EffectLight {
            lighting: frame.lighting,
            direction: frame.direction,
            fog_range: frame.fog_range,
            fog_color: frame.fog_color,
            water_fog: frame.water_fog,
            directional_specular: frame.directional_specular,
            eye_direction: frame.eye_direction,
        };
        if let Err(error) = draw.update_view_frame_in_slot(
            queue,
            view_slot,
            frame.matrix,
            frame.clip_plane,
            [
                frame.eye_position[0],
                frame.eye_position[1],
                frame.eye_position[2],
                0.,
            ],
            Some(light),
        ) {
            self.reported.push(format!("world effects frame: {error}"));
        }
    }

    /// Switch the world's animated effects on or off: the sprites, particles,
    /// ribbons, trails and fractals inside every installed root. The light
    /// producers are untouched either way, so a torch whose flame is switched off
    /// still lights the wall around it. Off releases every player the owners hold;
    /// on rebuilds them one root per frame.
    pub fn set_effects_enabled(&mut self, enabled: bool) {
        self.owners.set_effects_enabled(enabled);
        if !enabled {
            self.owners.clear_quads();
        }
    }

    pub fn effects_enabled(&self) -> bool {
        self.owners.effects_enabled()
    }

    /// `(path, clock ms, live play speed, authored PlaySpeed)` for every root this
    /// world has admitted. The headless preview prints it so a "900 ms" shot can
    /// quote the clock the effect actually reached, and a report can say whether
    /// the map's `fSpeed` overrode the file's `PlaySpeed`.
    pub fn effect_clocks(&self) -> Vec<(String, f32, f32, f32)> {
        self.owners.player_clocks()
    }

    /// Quads the world's animated effects produced this frame.
    /// Active dynamic GFX point lights published into the scene light grid this frame.
    pub fn dynamic_lights(&self) -> &[DynamicLight] {
        self.grid.dynamic_lights()
    }
    pub fn effect_quad_count(&self) -> usize {
        self.owners.quads().len()
    }

    /// Textures the effect pass could not decode, newest first. A bucket whose
    /// map will not load is drawn with a transparent stand-in, so a preview that
    /// submitted quads and covered no pixels is exactly this list being non-empty.
    pub fn effect_texture_failures(&self) -> &[String] {
        match &self.effects {
            Some(draw) => draw.failures(),
            None => &[],
        }
    }

    /// This frame's submitted effect quads. The headless preview in
    /// `effect_preview` frames its shot from these, and a test can measure what
    /// a root actually draws instead of trusting its authored numbers.
    pub fn effect_quads(&self) -> &[crate::gfx_player::EffectQuad] {
        self.owners.quads()
    }

    /// Shared model meshes referenced by the current frame's effect quads.
    pub fn effect_meshes(&self) -> &[crate::gfx_player::EffectMesh] {
        self.owners.mesh_table()
    }

    /// Cached dominant linear emissive RGB colour of a loaded effect texture.
    pub fn effect_texture_emissive(&self, texture: &str) -> [f32; 3] {
        match &self.effects {
            Some(draw) => draw.texture_emissive_color(texture),
            None => [1.0, 1.0, 1.0],
        }
    }

    pub fn effect_texture_emissive_id(&self, texture_id: u32) -> [f32; 3] {
        match &self.effects {
            Some(draw) => draw.texture_emissive_color_id(texture_id),
            None => [1.0, 1.0, 1.0],
        }
    }

    pub fn effect_texture_emissive_palette_id(&self, texture_id: u32) -> crate::model_texture_gpu::EmissivePalette {
        match &self.effects {
            Some(draw) => draw
                .texture_emissive_palette_id(texture_id)
                .unwrap_or(crate::model_texture_gpu::EmissivePalette::DEFAULT_WHITE),
            None => crate::model_texture_gpu::EmissivePalette::DEFAULT_WHITE,
        }
    }

    /// Roots whose animated graph would not build, as `origin: error`. Their
    /// lights still run, so these are kept apart from [`Self::gfx_failures`].
    pub fn effect_failures(&self) -> Vec<String> {
        self.owners.effect_failures().to_vec()
    }

    /// Warnings the animated roots reported, nearly all of them a nested `GfxPath`
    /// the archive does not ship. The parent plays without the child, which is
    /// what the client does, so these are not failures.
    pub fn effect_warnings(&self) -> Vec<String> {
        self.owners.effect_warnings().to_vec()
    }

    /// Advance fixed-rate clocks. Hook parents are posed immediately for effect
    /// attachments; other poses are deferred until a view actually submits them.
    fn advance_poses(&mut self, delta_ms: u32, eye: [f32; 3]) -> (usize, usize) {
        let Self {
            assets,
            slots,
            hooked_pose_slots,
            pose_update_indices,
            simulation_clock,
            resident_bounds,
            pose_culling,
            counters,
            ..
        } = self;
        let fixed_steps = simulation_clock.advance(delta_ms);
        let interpolation = simulation_clock.alpha();
        let bounds = *resident_bounds;
        let defer_non_hook_poses = *pose_culling;

        // Static slots never enter this sorted vector. Its order is maintained
        // only when an animated/hooked model is inserted, avoiding a tree walk and
        // a copied snapshot on every frame.
        let animated = pose_update_indices.len();
        let mut total = PoseUpdateStats::default();
        let workers = pose_worker_count(animated);

        if workers > 1 {
            let mut worker_stats = [PoseUpdateStats::default(); MAX_POSE_WORKERS];
            let next_chunk = AtomicUsize::new(0);
            let batch = PoseBatchContext {
                instances: assets.instances.as_mut_ptr(),
                slots: slots.as_mut_ptr(),
                assets: assets.assets.as_ptr(),
                hooked_pose_slots: hooked_pose_slots.as_ptr(),
                indices: pose_update_indices.as_ptr(),
                index_count: animated,
                next_chunk: &next_chunk,
                bounds,
                eye,
                fixed_steps,
                interpolation,
                defer_non_hook_poses,
                stats: worker_stats.as_mut_ptr(),
            };
            run_persistent_tasks(
                &batch as *const PoseBatchContext as usize,
                run_pose_batch_worker,
                workers,
            );
            for stats in worker_stats.iter().take(workers) {
                total.accumulate(*stats);
            }
        } else {
            for &index in pose_update_indices.iter() {
                let asset_index = assets.instances[index].asset;
                total.accumulate(advance_pose_index(
                    &mut assets.instances[index],
                    &mut slots[index],
                    assets.assets[asset_index].as_ref(),
                    hooked_pose_slots[index],
                    bounds,
                    eye,
                    fixed_steps,
                    interpolation,
                    defer_non_hook_poses,
                ));
            }
        }

        counters
            .pose_outside_bounds_skips
            .fetch_add(total.outside_bounds, Ordering::Relaxed);
        counters
            .pose_failed_skips
            .fetch_add(total.failed, Ordering::Relaxed);
        counters
            .pose_playback_errors
            .fetch_add(total.playback_errors, Ordering::Relaxed);
        counters
            .pose_unchanged_skips
            .fetch_add(total.unchanged, Ordering::Relaxed);
        (animated, workers)
    }
    /// Resolve every hook-attached producer against its parent's posed hook.
    /// A model that failed to pose, a model that does not own the named hook and
    /// a destroyed parent all surface as recorded failures instead of leaving a
    /// light attached to a stale or invented transform.
    fn resolve_attachments(&mut self, has_hooked_producers: bool) {
        if !has_hooked_producers || self.hooked_producer_indices.is_empty() {
            self.counters
                .producer_unhooked_skips
                .fetch_add(self.producers.len(), Ordering::Relaxed);
            self.has_hooked_producers = false;
            return;
        }
        // Scene effects make up most producer lists and have no attachment.
        // Visit only the stable indices installed for hooked model events.
        // Keeping producer slots stable also preserves attenuation indices.
        let Self {
            producers,
            hooked_producer_indices,
            slots,
            assets,
            owners,
            publications,
            counters,
            reported,
            has_hooked_producers,
            producer_activation_key,
            ..
        } = self;
        counters.producer_unhooked_skips.fetch_add(
            producers
                .len()
                .saturating_sub(hooked_producer_indices.len()),
            Ordering::Relaxed,
        );
        hooked_producer_indices.retain(|&index| {
            let producer = &mut producers[index];
            let binding = producer
                .hook
                .as_ref()
                .expect("hook index must name a hooked producer");
            let outcome = (|| -> Result<[f32; 16], String> {
                let slot = slots
                    .get(binding.instance)
                    .ok_or_else(|| "parent slot is gone".to_string())?;
                let parent = assets
                    .instances
                    .get(binding.instance)
                    .ok_or_else(|| "parent instance is gone".to_string())?;
                let posed = match &slot.posed {
                    Some(Ok(posed)) => posed,
                    Some(Err(error)) => return Err(format!("parent pose failed: {error}")),
                    None => return Err("parent has no pose".into()),
                };
                let asset = assets
                    .assets
                    .get(parent.asset)
                    .ok_or_else(|| "parent asset is gone".to_string())?;
                let hook = asset.hook_matrix_at(&posed.pose, binding.hook_index)?;
                let composed = model_attachment::world(hook, binding.local)?;
                Ok(composed.to_cols_array())
            })();
            match outcome {
                Ok(parent) => {
                    owners.set_attachment(producer.identity, Some(parent));
                    true
                }
                Err(error) => {
                    counters
                        .effect_runtime_errors
                        .fetch_add(1, Ordering::Relaxed);
                    reported.push(format!("producer {}: {error}", producer.identity));
                    owners.remove(producer.identity, publications);
                    producer.hook = None;
                    producer.active = false;
                    *producer_activation_key = None;
                    false
                }
            }
        });
        if hooked_producer_indices.is_empty() {
            *has_hooked_producers = false;
            *producer_activation_key = None;
        }
    }
    /// Upload this frame's already-evaluated poses. Runs for every pass without
    /// touching playback, producer clocks or publications.
    fn draw_models(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: Frame,
        night: f32,
        advance: bool,
        mut encoder: Option<&mut wgpu::CommandEncoder>,
        timing: &mut UpdatePassTiming,
    ) {
        let gpu_uploads = encoder.is_some();
        if gpu_uploads {
            // The previous view has submitted its encoder before this World is
            // updated again, so recalling here is safely past the submit boundary.
            self.upload_belt.recall();
        }
        let visibility_key = DrawVisibilityKey {
            bounds: self.resident_bounds,
            frustum: self.frustum.map(cached_visibility_frustum),
            keep_unbounded: self.keep_unbounded,
        };
        let Self {
            assets,
            static_world_bounds,
            asset_local_bounds,
            static_bvh,
            resident_indices,
            resident_membership_markers,
            resident_membership_generation,
            slots,
            read,
            textures,
            content_textures,
            receivers,
            upload_belt,
            sampler,
            format,
            grid,
            reported,
            counters,
            draw_visibility,
            current_draw_indices,
            main_visibility_initialized,
            main_visibility_indices,
            current_visibility_revision,
            instance_candidates,
            instance_transforms,
            instance_cull_bounds_scratch,
            frustum,
            instanced_members,
            draw_marker_generation,
            preupdated_slots,
            alpha_revision,
            ..
        } = self;
        let mut upload = encoder.as_deref_mut().map(|encoder| {
            crate::model_receiver_gpu::UploadContext::new(device, encoder, upload_belt)
        });
        let frustum = *frustum;
        let mut alpha_changed = false;

        // Retain the common main/reflection/refraction views. In a static world,
        // the complete model census is built once per distinct frustum; later
        // passes visit only models that can actually be drawn.
        if advance {
            retain_current_main_visibility_cache(draw_visibility, visibility_key);
        }
        if let Some(index) = draw_visibility_cache_index(draw_visibility, visibility_key) {
            if index + 1 != draw_visibility.len() {
                let cache = draw_visibility.remove(index);
                draw_visibility.push(cache);
            }
        } else {
            let mut candidates = Vec::with_capacity(assets.instances.len().min(4096));
            let mut resident = Vec::with_capacity(assets.instances.len().min(4096));
            static_bvh.query_resident(visibility_key.bounds, &mut resident);
            let resident_generation = mark_resident_indices(
                &resident,
                resident_membership_markers,
                resident_membership_generation,
            );
            let outside_bounds = assets.instances.len().saturating_sub(resident.len());
            if let Some(planes) = visibility_key.frustum {
                static_bvh.query(&planes, &mut candidates);
                for &index in &static_bvh.fallback {
                    if resident_membership_markers.get(index) != Some(&resident_generation) {
                        continue;
                    }
                    let slot = &slots[index];
                    let instance = &assets.instances[index];
                    if slot.failed || sphere_in_frustum(&planes, instance.placement.position, 128.0)
                    {
                        candidates.push(index);
                    }
                }
                candidates.sort_unstable();
                candidates.retain(|index| {
                    resident_frustum_candidate(
                        *index,
                        resident_membership_markers,
                        resident_generation,
                        static_world_bounds,
                        &planes,
                    )
                });
            } else {
                candidates.extend_from_slice(&resident);
            }
            let frustum_culled = resident.len().saturating_sub(candidates.len());

            // A residency-window move releases only the previous resident set,
            // rather than walking every placement. keep_unbounded deliberately
            // retains all prior residents; its index is therefore widened to
            // the complete placement set for a later transition back to bounded.
            if !visibility_key.keep_unbounded {
                for &index in resident_indices.iter() {
                    if !cutoff_residency::contains(
                        visibility_key.bounds,
                        assets.instances[index].placement.position,
                    ) {
                        let slot = &mut slots[index];
                        if slot.draw.take().is_some() {
                            alpha_changed = true;
                        }
                        slot.posed = None;
                    }
                }
            }
            if visibility_key.keep_unbounded {
                resident_indices.clear();
                resident_indices.extend(0..assets.instances.len());
            } else {
                resident_indices.clone_from(&resident);
            }
            if advance {
                if !*main_visibility_initialized {
                    for slot in slots.iter_mut() {
                        set_slot_visible(slot, false, &mut alpha_changed);
                    }
                    *main_visibility_initialized = true;
                } else {
                    for &index in main_visibility_indices.iter() {
                        if let Some(slot) = slots.get_mut(index) {
                            set_slot_visible(slot, false, &mut alpha_changed);
                        }
                    }
                }
                for &index in &candidates {
                    if let Some(slot) = slots.get_mut(index) {
                        set_slot_visible(slot, !slot.failed, &mut alpha_changed);
                    }
                }
            }
            if advance {
                main_visibility_indices.clear();
                main_visibility_indices.extend_from_slice(&candidates);
            }
            if draw_visibility.len() == DRAW_VISIBILITY_CACHE_LIMIT {
                draw_visibility.remove(0);
            }
            draw_visibility.push(DrawVisibilityCache {
                key: visibility_key,
                candidates,
                outside_bounds,
                frustum_culled,
                main_visibility_ready: advance,
            });
        }

        let cache = draw_visibility
            .last_mut()
            .expect("visibility cache was inserted");
        if advance && !cache.main_visibility_ready {
            // A cache can first be built by a secondary view. Restore the main
            // view's alpha-order flags once when it becomes the advancing view.
            if !*main_visibility_initialized {
                for slot in slots.iter_mut() {
                    set_slot_visible(slot, false, &mut alpha_changed);
                }
                *main_visibility_initialized = true;
            } else {
                for &index in main_visibility_indices.iter() {
                    if let Some(slot) = slots.get_mut(index) {
                        set_slot_visible(slot, false, &mut alpha_changed);
                    }
                }
            }
            for &index in &cache.candidates {
                if !slots[index].failed {
                    set_slot_visible(&mut slots[index], true, &mut alpha_changed);
                }
            }
            main_visibility_indices.clear();
            main_visibility_indices.extend_from_slice(&cache.candidates);
            cache.main_visibility_ready = true;
        }
        counters
            .draw_outside_bounds_skips
            .fetch_add(cache.outside_bounds, Ordering::Relaxed);
        counters
            .draw_frustum_culls
            .fetch_add(cache.frustum_culled, Ordering::Relaxed);
        if current_draw_indices.as_slice() != cache.candidates.as_slice() {
            current_draw_indices.clear();
            current_draw_indices.extend_from_slice(&cache.candidates);
            *current_visibility_revision = (*current_visibility_revision).wrapping_add(1).max(1);
        }

        // Resolve point-light keys and playback samples before batching. Hook
        // parents already have poses for attachments; ordinary poses stay lazy
        // until a model is actually submitted to a view.
        instance_candidates.clear();
        for &index in current_draw_indices.iter() {
            let instance = &assets.instances[index];
            let slot = &mut slots[index];
            if slot.failed {
                continue;
            }
            if let Some(draw) = &slot.draw {
                draw.reset_instance_count();
            }
            refresh_cached_point_light(slot, instance.placement.position, grid, night);
            if !slot.interpolated_sample_valid {
                slot.interpolated_sample = instance
                    .playback
                    .as_ref()
                    .ok()
                    .and_then(crate::model_playback::Playback::sample)
                    .map(|(action, time)| (action, time.to_bits()));
                slot.interpolated_sample_valid = true;
            }
            let sample_key = slot.interpolated_sample;
            if instance.playback.is_ok()
                && (slot.pose_stale || !matches!(&slot.posed, Some(Err(_))))
                && slot.light_cache_valid
                && slot.transform.is_ok()
            {
                instance_candidates.push((
                    instance.asset,
                    sample_key,
                    slot.light_cache_batch_hash,
                    index,
                ));
            }
        }
        // Pre-compute CPU pose refresh and mesh palette extraction for all
        // visible draw candidates across persistent workers before draw_one
        // performs GPU buffer uploads and constant updates on the render thread.
        let prep_workers = draw_prep_worker_count(current_draw_indices.len());
        if prep_workers > 1 {
            let next_chunk = AtomicUsize::new(0);
            let prep_batch = DrawPrepBatchContext {
                instances: assets.instances.as_ptr(),
                slots: slots.as_mut_ptr(),
                assets: assets.assets.as_ptr(),
                indices: current_draw_indices.as_ptr(),
                index_count: current_draw_indices.len(),
                next_chunk: &next_chunk,
                gpu_skin: upload.is_some(),
            };
            run_persistent_tasks(
                &prep_batch as *const DrawPrepBatchContext as usize,
                run_draw_prep_batch_worker,
                prep_workers,
            );
        }
        // Group opaque placements that share the same asset, interpolated
        // animation sample, and point-light uniforms. The hash narrows candidates;
        // exact uniform equality below is required before a batch is submitted.
        // Their base vertices contain the representative's world transform, and
        // each instance applies the relative transform to recover its own placement.
        instanced_members.resize(slots.len(), 0);
        preupdated_slots.resize(slots.len(), 0);
        let marker_generation = next_draw_marker_generation(
            draw_marker_generation,
            instanced_members,
            preupdated_slots,
        );
        if instance_candidates.len() >= 2 {
            instance_candidates.sort_unstable();
        }
        let mut start = 0;
        while start < instance_candidates.len() {
            let batch_key = (
                instance_candidates[start].0,
                instance_candidates[start].1,
                instance_candidates[start].2,
            );
            let first_slot = instance_candidates[start].3;
            let mut end = start + 1;
            while end < instance_candidates.len()
                && (
                    instance_candidates[end].0,
                    instance_candidates[end].1,
                    instance_candidates[end].2,
                ) == batch_key
                && same_cached_point_light(
                    slots[first_slot].light_cache,
                    slots[instance_candidates[end].3].light_cache,
                )
            {
                end += 1;
            }
            for batch in instance_candidates[start..end]
                .chunks(crate::model_receiver_gpu::InstanceData::CAPACITY)
            {
                if batch.len() < 2 {
                    continue;
                }
                let representative = batch[0].3;
                let Some(base_transform) = slots[representative].transform.as_ref().ok().copied()
                else {
                    continue;
                };
                let Some(base_inverse) = slots[representative].transform_inverse else {
                    continue;
                };
                instance_transforms.clear();
                let mut valid = true;
                for &(_, _, _, index) in batch {
                    let Some(transform) = slots[index].transform.as_ref().ok().copied() else {
                        valid = false;
                        break;
                    };
                    let (relative, normal) = if index == representative {
                        (glam::Mat4::IDENTITY, glam::Mat4::IDENTITY)
                    } else {
                        let Some(target_normal) = slots[index].normal_transform else {
                            valid = false;
                            break;
                        };
                        let Some(pair) = relative_instance_transforms(
                            transform,
                            target_normal,
                            base_transform,
                            base_inverse,
                        ) else {
                            valid = false;
                            break;
                        };
                        pair
                    };
                    if !relative.is_finite() || !normal.is_finite() {
                        valid = false;
                        break;
                    }
                    instance_transforms.push(crate::model_receiver_gpu::InstanceData {
                        model: relative.to_cols_array_2d(),
                        normal: normal.to_cols_array_2d(),
                    });
                }
                if !valid || instance_transforms.len() != batch.len() {
                    continue;
                }
                // Update/create the representative's draw before binding the
                // batch. Member draws and mesh palettes are never materialized.
                let instance = &assets.instances[representative];
                let asset = &assets.assets[instance.asset];
                let previous_generation = slots[representative].draw_generation;
                let sample = slots[representative]
                    .interpolated_sample
                    .map(|(action, time)| (action, f32::from_bits(time)));
                let timing_enabled =
                    crate::diagnostics::enabled(crate::diagnostics::Channel::TimingFrame);
                let staged_before = timing.model_staged_upload_ms;
                let prepare_started = timing_enabled.then(std::time::Instant::now);
                let outcome = draw_one(
                    device,
                    queue,
                    frame,
                    instance.placement.position,
                    sample,
                    asset,
                    &mut slots[representative],
                    sampler,
                    *format,
                    read,
                    textures,
                    content_textures.as_ref(),
                    receivers,
                    upload.as_mut(),
                    &mut timing.model_staged_upload_ms,
                );
                if let Some(started) = prepare_started {
                    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
                    let staged_ms = timing.model_staged_upload_ms - staged_before;
                    timing.model_prepare_ms += (elapsed_ms - staged_ms).max(0.0);
                }
                if slots[representative].draw_generation != previous_generation {
                    alpha_changed = true;
                }
                if let Err(error) = outcome {
                    counters.draw_errors.fetch_add(1, Ordering::Relaxed);
                    reported.push(format!(
                        "world model {} ({}): {error}",
                        instance.placement.export_id, instance.placement.path
                    ));
                    slots[representative].failed = true;
                    promote_failed_model_to_visibility_fallback(
                        representative,
                        static_world_bounds,
                        static_bvh,
                    );
                    draw_visibility.clear();
                    preupdated_slots[representative] = marker_generation;
                    if slots[representative].draw.take().is_some() {
                        alpha_changed = true;
                    }
                    if advance {
                        set_slot_visible(&mut slots[representative], false, &mut alpha_changed);
                    }
                    continue;
                }
                preupdated_slots[representative] = marker_generation;
                if !slots[representative]
                    .draw
                    .as_ref()
                    .is_some_and(|draw| draw.supports_instancing())
                {
                    continue;
                }
                let batched = slots[representative].draw.as_mut().is_some_and(|draw| {
                    draw.set_instances(device, queue, instance_transforms)
                        .is_ok()
                });
                if batched {
                    // Static opaque groups upload one compacted instance stream.
                    // Animated poses and placements without authored/conservative
                    // world bounds retain the original direct/instanced path.
                    if batch_key.1.is_none() {
                        if let (Some(planes), Some(upload)) = (frustum, upload.as_mut()) {
                            let view_encoder = upload.encoder_mut();
                            instance_cull_bounds_scratch.clear();
                            let mut complete_bounds = true;
                            for &(_, _, _, index) in batch {
                                let bound =
                                    static_world_bounds.get(index).copied().flatten().or_else(
                                        || {
                                            let instance = assets.instances.get(index)?;
                                            let (center, radius) = asset_local_bounds
                                                .get(instance.asset)
                                                .copied()
                                                .flatten()?;
                                            let transform =
                                                *slots.get(index)?.transform.as_ref().ok()?;
                                            transform_sphere(transform, center, radius)
                                        },
                                    );
                                match bound {
                                    Some((center, radius))
                                        if radius.is_finite()
                                            && radius >= 0.0
                                            && center.iter().all(|value| value.is_finite()) =>
                                    {
                                        instance_cull_bounds_scratch.push(
                                            crate::model_receiver_gpu::InstanceCullBounds {
                                                sphere: [center[0], center[1], center[2], radius],
                                            },
                                        );
                                    }
                                    _ => {
                                        complete_bounds = false;
                                        break;
                                    }
                                }
                            }
                            if complete_bounds && instance_cull_bounds_scratch.len() == batch.len()
                            {
                                if let Some(draw) = slots[representative].draw.as_ref() {
                                    // Failure only disables this optimization; the
                                    // regular retained instanced draw remains valid.
                                    let _ = draw.prepare_instance_culling(
                                        device,
                                        queue,
                                        view_encoder,
                                        &planes,
                                        instance_cull_bounds_scratch,
                                    );
                                }
                            }
                        }
                    }
                    for &(_, _, _, index) in &batch[1..] {
                        instanced_members[index] = marker_generation;
                        // Keep any existing Draw retained in VRAM so instances
                        // that leave a batch next frame don't rebuild GPU
                        // buffers, bind groups, and textures from scratch.
                        slots[index].geometry_dirty = true;
                        if slots[index].draw.is_some() {
                            alpha_changed = true;
                        }
                    }
                }
            }
            start = end;
        }
        for &index in current_draw_indices.iter() {
            if instanced_members.get(index).copied().unwrap_or(0) == marker_generation
                || preupdated_slots.get(index).copied().unwrap_or(0) == marker_generation
            {
                continue;
            }
            let instance = &assets.instances[index];
            let slot = &mut slots[index];
            if slot.failed {
                if advance {
                    set_slot_visible(slot, false, &mut alpha_changed);
                }
                counters.draw_failed_skips.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            let previous_generation = slot.draw_generation;
            let asset = &assets.assets[instance.asset];
            let sample = slot
                .interpolated_sample
                .map(|(action, time)| (action, f32::from_bits(time)));
            let timing_enabled =
                crate::diagnostics::enabled(crate::diagnostics::Channel::TimingFrame);
            let staged_before = timing.model_staged_upload_ms;
            let prepare_started = timing_enabled.then(std::time::Instant::now);
            let outcome = draw_one(
                device,
                queue,
                frame,
                instance.placement.position,
                sample,
                asset,
                slot,
                sampler,
                *format,
                read,
                textures,
                content_textures.as_ref(),
                receivers,
                upload.as_mut(),
                &mut timing.model_staged_upload_ms,
            );
            if let Some(started) = prepare_started {
                let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
                let staged_ms = timing.model_staged_upload_ms - staged_before;
                timing.model_prepare_ms += (elapsed_ms - staged_ms).max(0.0);
            }
            if slot.draw_generation != previous_generation {
                alpha_changed = true;
            }
            if let Err(e) = outcome {
                counters.draw_errors.fetch_add(1, Ordering::Relaxed);
                reported.push(format!(
                    "world model {} ({}): {e}",
                    instance.placement.export_id, instance.placement.path
                ));
                slot.failed = true;
                promote_failed_model_to_visibility_fallback(index, static_world_bounds, static_bvh);
                draw_visibility.clear();
                if slot.draw.take().is_some() {
                    alpha_changed = true;
                }
                if advance {
                    set_slot_visible(slot, false, &mut alpha_changed);
                }
            }
        }
        if let Some(upload) = upload.as_mut() {
            let compute_started = std::time::Instant::now();
            let dispatch_result =
                dispatch_pending_model_skinning(slots, current_draw_indices, upload.encoder_mut());
            timing.model_skin_compute_record_ms += compute_started.elapsed().as_secs_f64() * 1000.0;
            if let Err(error) = dispatch_result {
                counters.draw_errors.fetch_add(1, Ordering::Relaxed);
                reported.push(format!("batched model skinning: {error}"));
                for &index in current_draw_indices.iter() {
                    if let Some(draw) = slots.get_mut(index).and_then(|slot| slot.draw.as_mut()) {
                        draw.clear_pending_gpu_skin();
                    }
                }
            }
        }
        drop(upload);
        if gpu_uploads {
            upload_belt.finish();
        }
        if alpha_changed {
            *alpha_revision = alpha_revision.wrapping_add(1);
        }
    }
    /// Retail alpha insertion walk over this frame's alpha meshes. Ordering uses
    /// the eight transformed initial-AABB-corner distance; the per-mesh
    /// priority weights of the original insertion routine were not recovered, so
    /// they stay zero and the comparison falls through to distance.
    fn rebuild_alpha_order(&mut self, eye: [f32; 3]) {
        let eye_key = alpha_eye_cell(eye);
        if alpha_cache_is_current(
            self.alpha_cached_eye,
            self.alpha_cached_revision,
            self.alpha_cached_visibility_revision,
            eye,
            self.alpha_revision,
            self.current_visibility_revision,
        ) {
            self.counters
                .alpha_invisible_skips
                .fetch_add(self.alpha_cached_invisible, Ordering::Relaxed);
            self.counters
                .alpha_unready_skips
                .fetch_add(self.alpha_cached_unready, Ordering::Relaxed);
            self.counters
                .alpha_missing_bounds_skips
                .fetch_add(self.alpha_cached_missing_bounds, Ordering::Relaxed);
            return;
        }
        self.scratch_candidates.clear();
        self.scratch_failures.clear();
        let invisible = self
            .slots
            .len()
            .saturating_sub(self.current_draw_indices.len());
        let mut unready = 0usize;
        let mut missing_bounds = 0usize;
        for &slot in &self.current_draw_indices {
            if self.draw_marker_generation != 0
                && self.instanced_members.get(slot).copied().unwrap_or(0)
                    == self.draw_marker_generation
            {
                continue;
            }
            let entry = &self.slots[slot];
            let Some(draw) = &entry.draw else {
                unready += 1;
                continue;
            };
            let Ok(transform) = &entry.transform else {
                unready += 1;
                continue;
            };
            for &mesh in draw.alpha_meshes() {
                let Some((min, max)) = draw.mesh_bounds(mesh) else {
                    missing_bounds += 1;
                    continue;
                };
                match model_queue::alpha_corner_distance(
                    min,
                    max,
                    transform.to_cols_array_2d(),
                    eye,
                ) {
                    Ok(distance) => self.scratch_candidates.push(model_queue::AlphaCandidate {
                        slot,
                        mesh,
                        node: model_queue::AlphaNode {
                            model: slot,
                            mesh_weight: 0,
                            skin_weight: 0,
                            group: 0,
                            group_weight: 0,
                            min,
                            max,
                            distance,
                        },
                    }),
                    Err(e) => self.scratch_failures.push((slot, e)),
                }
            }
        }
        self.counters
            .alpha_invisible_skips
            .fetch_add(invisible, Ordering::Relaxed);
        self.counters
            .alpha_unready_skips
            .fetch_add(unready, Ordering::Relaxed);
        self.alpha_cached_invisible = invisible;
        self.alpha_cached_unready = unready;
        match model_queue::alpha_order(&self.scratch_candidates) {
            Ok(order) => self.alpha = order,
            Err(e) => {
                self.alpha.clear();
                self.counters.alpha_errors.fetch_add(1, Ordering::Relaxed);
                self.reported.push(format!("alpha queue: {e}"));
            }
        }
        for (slot, error) in &self.scratch_failures {
            self.counters.alpha_errors.fetch_add(1, Ordering::Relaxed);
            self.reported
                .push(format!("alpha queue slot {slot}: {error}"));
            if let Some(entry) = self.slots.get_mut(*slot) {
                entry.failed = true;
                entry.draw = None;
            }
            promote_failed_model_to_visibility_fallback(
                *slot,
                &mut self.static_world_bounds,
                &mut self.static_bvh,
            );
            self.draw_visibility.clear();
            self.alpha.retain(|candidate| candidate.slot != *slot);
        }
        self.alpha_cached_missing_bounds = missing_bounds;
        self.counters
            .alpha_missing_bounds_skips
            .fetch_add(missing_bounds, Ordering::Relaxed);
        if self.scratch_failures.is_empty() {
            self.alpha_cached_eye = Some(eye_key);
            self.alpha_cached_revision = self.alpha_revision;
            self.alpha_cached_visibility_revision = self.current_visibility_revision;
        } else {
            // A failed slot was removed during this pass; rebuild against the
            // updated slot state on the next call instead of caching stale input.
            self.alpha_revision = self.alpha_revision.wrapping_add(1);
            self.alpha_cached_eye = None;
        }
    }
    /// Include dependency failures in the UI; never count a skipped asset ready.
    /// Entries owned by the world cache, excluding live draw references.
    #[allow(dead_code)]
    pub fn residency_cache_counts(&self) -> (usize, usize) {
        (self.textures.len(), self.receivers.len())
    }
    pub fn status(&self) -> (usize, usize, usize) {
        let ready = self
            .slots
            .iter()
            .enumerate()
            .filter(|(index, slot)| {
                slot.draw.is_some()
                    || (self.draw_marker_generation != 0
                        && self.instanced_members.get(*index).copied().unwrap_or(0)
                            == self.draw_marker_generation)
            })
            .count();
        let failed = self.slots.iter().filter(|s| s.failed).count() + self.assets.unloaded.len();
        (ready, failed, self.slots.len() + self.assets.unloaded.len())
    }

    pub fn detailed_status(&self) -> WorldModelStatus {
        let selected = self.slots.iter().filter(|s| s.visible).count();
        let drawn = self
            .slots
            .iter()
            .enumerate()
            .filter(|(index, slot)| {
                slot.visible
                    && (slot.draw.is_some()
                        || (self.draw_marker_generation != 0
                            && self.instanced_members.get(*index).copied().unwrap_or(0)
                                == self.draw_marker_generation))
            })
            .count();
        WorldModelStatus {
            placements_in_map: self.slots.len() + self.assets.unloaded.len(),
            selected,
            drawn,
            names_not_resolved: self.assets.unloaded.len(),
            versions_refused: extract_refused_versions(&self.reported),
            archives_not_indexed: self.archives_not_indexed.clone(),
            lossy_gbk_names: 0,
            scene_effect_transform_errors: self
                .counters
                .scene_effect_transform_errors
                .load(Ordering::Relaxed),
            scene_effect_insert_errors: self
                .counters
                .scene_effect_insert_errors
                .load(Ordering::Relaxed),
            model_transform_errors: self.counters.model_transform_errors.load(Ordering::Relaxed),
            model_event_without_gfx: self
                .counters
                .model_event_without_gfx
                .load(Ordering::Relaxed),
            model_event_attachment_errors: self
                .counters
                .model_event_attachment_errors
                .load(Ordering::Relaxed),
            model_event_timing_errors: self
                .counters
                .model_event_timing_errors
                .load(Ordering::Relaxed),
            model_event_insert_errors: self
                .counters
                .model_event_insert_errors
                .load(Ordering::Relaxed),
            producer_attenuation_off_skips: self
                .counters
                .producer_attenuation_off_skips
                .load(Ordering::Relaxed),
            effect_runtime_errors: self.counters.effect_runtime_errors.load(Ordering::Relaxed),
            pose_outside_bounds_skips: self
                .counters
                .pose_outside_bounds_skips
                .load(Ordering::Relaxed),
            pose_failed_skips: self.counters.pose_failed_skips.load(Ordering::Relaxed),
            pose_playback_errors: self.counters.pose_playback_errors.load(Ordering::Relaxed),
            pose_unchanged_skips: self.counters.pose_unchanged_skips.load(Ordering::Relaxed),
            producer_unhooked_skips: self
                .counters
                .producer_unhooked_skips
                .load(Ordering::Relaxed),
            draw_outside_bounds_skips: self
                .counters
                .draw_outside_bounds_skips
                .load(Ordering::Relaxed),
            draw_failed_skips: self.counters.draw_failed_skips.load(Ordering::Relaxed),
            draw_frustum_culls: self.counters.draw_frustum_culls.load(Ordering::Relaxed),
            draw_errors: self.counters.draw_errors.load(Ordering::Relaxed),
            draw_invisible_skips: self.counters.draw_invisible_skips.load(Ordering::Relaxed),
            alpha_invisible_skips: self.counters.alpha_invisible_skips.load(Ordering::Relaxed),
            alpha_unready_skips: self.counters.alpha_unready_skips.load(Ordering::Relaxed),
            alpha_missing_bounds_skips: self
                .counters
                .alpha_missing_bounds_skips
                .load(Ordering::Relaxed),
            alpha_errors: self.counters.alpha_errors.load(Ordering::Relaxed),
        }
    }

    pub fn status_line(&self) -> String {
        self.detailed_status().status_line()
    }
    /// Opaque meshes first, then the retail alpha list in its insertion order.
    ///
    /// The blended effect sheets close the pass. Their motion is published by
    /// `draw_effect_motion` afterwards, in a pass of its own, and belongs to the
    /// main view alone: the mirror and refraction depth feeds the water, and the
    /// motion vectors never read it.
    pub fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        self.draw_models_only(pass);
        self.draw_effects(pass);
    }

    /// Draw opaque and alpha world models without blended GFX effects so the
    /// main view can render water (and write water depth) before blending
    /// world effects cleanly over the water surface.
    pub fn draw_models_only<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        self.counters.draw_invisible_skips.fetch_add(
            self.slots
                .len()
                .saturating_sub(self.current_draw_indices.len()),
            Ordering::Relaxed,
        );
        for &index in &self.current_draw_indices {
            if self.instanced_members.get(index).copied().unwrap_or(0)
                == self.draw_marker_generation
            {
                continue;
            }
            if let Some(draw) = &self.slots[index].draw {
                if draw.instance_count() > 1 {
                    draw.draw_opaque_instanced(pass);
                } else {
                    draw.draw_opaque(pass);
                }
            }
        }
        for candidate in &self.alpha {
            if let Some(draw) = self.slots.get(candidate.slot).and_then(|s| s.draw.as_ref()) {
                draw.draw_alpha_mesh(pass, candidate.mesh);
            }
        }
    }

    /// Draw the blended effect quads and effect meshes.
    pub fn draw_effects<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        if let Some(effects) = &self.effects {
            effects.draw(pass);
        }
    }

    /// Restore main-view uniform constants on the effect renderer after
    /// secondary water reflection/refraction views have drawn.
    pub fn restore_main_effect_frame(&self, queue: &wgpu::Queue) {
        if let Some(effects) = &self.effects {
            effects.restore_main_frame(queue);
        }
    }

    /// Publish the blended sheets' own motion into the object-motion attachment.
    ///
    /// Called in its own pass right after the colour pass of the main view — the
    /// attachment it writes is not the scene colour — and before any other view
    /// rewrites the frame block or the bucket order. Everything drawn after the
    /// sheets (the water surface, the add-ons) therefore sees the depth buffer the
    /// way the sheets found it: blended content that occludes nothing
    /// (`docs/blockers.md` B-26).
    pub fn draw_effect_motion<'a>(
        &'a mut self,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'a>,
        current_vp: [[f32; 4]; 4],
        extent: (u32, u32),
    ) {
        if let Some(effects) = self.effects.as_mut() {
            effects.draw_motion(queue, pass, current_vp, extent);
        }
    }
    pub fn alpha_order(&self) -> Vec<(usize, usize)> {
        self.alpha.iter().map(|c| (c.slot, c.mesh)).collect()
    }

    /// Why the alpha pass does or does not have anything to order.
    ///
    /// An alpha queue of zero is a *plausible* steady state in this build: the
    /// pass only orders meshes a model declares as alpha-blended, and retail
    /// monsters/props are mostly opaque. The line was unreadable because it
    /// printed the ordered count alone, so "0" could mean "no alpha meshes",
    /// "no model meshes have bounds" or "every slot failed to load" — all
    /// visibly different problems. These counters separate them without
    /// inventing geometry.
    pub fn alpha_status(&self) -> AlphaStatus {
        let mut status = AlphaStatus {
            ordered: self.alpha.len(),
            slots: self.slots.len(),
            ..Default::default()
        };
        for entry in &self.slots {
            if entry.draw.is_some() {
                status.drawable += 1;
            }
            if entry.failed {
                status.failed += 1;
            }
            let Some(draw) = &entry.draw else {
                self.counters
                    .alpha_unready_skips
                    .fetch_add(1, Ordering::Relaxed);
                continue;
            };
            for &mesh in draw.alpha_meshes() {
                status.alpha_meshes += 1;
                if draw.mesh_bounds(mesh).is_none() {
                    status.without_bounds += 1;
                }
            }
        }
        status
    }
}

fn relative_instance_transforms(
    target: glam::Mat4,
    target_normal: glam::Mat4,
    base: glam::Mat4,
    base_inverse: glam::Mat4,
) -> Option<(glam::Mat4, glam::Mat4)> {
    let model = target * base_inverse;
    let normal = target_normal * base.transpose();
    (model.is_finite() && normal.is_finite()).then_some((model, normal))
}

fn model_local_sphere(asset: &crate::model_asset::ModelAsset) -> Option<([f32; 3], f32)> {
    let mut min = glam::Vec3::splat(f32::INFINITY);
    let mut max = glam::Vec3::splat(f32::NEG_INFINITY);
    let mut found = false;
    for vertex in asset
        .skins
        .iter()
        .flat_map(|skin| &skin.data.meshes)
        .flat_map(|mesh| &mesh.vertices)
    {
        let point = glam::Vec3::from_array(vertex.position);
        if !point.is_finite() {
            continue;
        }
        min = min.min(point);
        max = max.max(point);
        found = true;
    }
    if !found {
        return None;
    }
    let center = (min + max) * 0.5;
    // The AABB's half-diagonal encloses every finite vertex. It is slightly
    // looser than a minimum enclosing sphere, but needs only one vertex pass.
    let radius = (max - center).length();
    (center.is_finite() && radius.is_finite()).then_some((center.to_array(), radius))
}

fn transform_sphere(
    transform: glam::Mat4,
    center: [f32; 3],
    radius: f32,
) -> Option<([f32; 3], f32)> {
    if !transform.is_finite() || !radius.is_finite() || radius < 0.0 {
        return None;
    }
    let center = transform.transform_point3(glam::Vec3::from_array(center));
    // The placement basis may be non-orthogonal (the source reader preserves
    // authored up/direction skew), so max-axis scale alone can underestimate
    // the transformed sphere. The Frobenius norm is a conservative bound on
    // the 3x3 linear transform's largest singular value.
    let scale = (transform.x_axis.truncate().length_squared()
        + transform.y_axis.truncate().length_squared()
        + transform.z_axis.truncate().length_squared())
    .sqrt();
    let radius = radius * scale + 1.0;
    (center.is_finite() && radius.is_finite()).then_some((center.to_array(), radius))
}

#[cfg(test)]
mod model_bounds_tests {
    use super::*;

    #[test]
    fn transformed_asset_sphere_accounts_for_translation_and_scale() {
        let transform = glam::Mat4::from_scale_rotation_translation(
            glam::Vec3::splat(2.0),
            glam::Quat::IDENTITY,
            glam::Vec3::new(10.0, 3.0, -4.0),
        );
        let (center, radius) = transform_sphere(transform, [1.0, 0.0, 0.0], 2.0).unwrap();
        assert_eq!(center, [12.0, 3.0, -4.0]);
        assert!((radius - (2.0 * 12.0f32.sqrt() + 1.0)).abs() < 1.0e-5);
    }

    #[test]
    fn non_orthogonal_basis_uses_a_conservative_scale_bound() {
        let transform = glam::Mat4::from_cols(
            glam::Vec4::new(1.0, 0.0, 0.0, 0.0),
            glam::Vec4::new(0.5, 1.0, 0.0, 0.0),
            glam::Vec4::new(0.0, 0.0, 1.0, 0.0),
            glam::Vec4::W,
        );
        let (_, radius) = transform_sphere(transform, [0.0; 3], 1.0).unwrap();
        for direction in [
            glam::Vec3::X,
            glam::Vec3::Y,
            glam::Vec3::Z,
            glam::Vec3::ONE.normalize(),
        ] {
            assert!(radius - 1.0 >= transform.transform_vector3(direction).length());
        }
    }

    #[test]
    fn cached_relative_normal_matches_inverse_transpose_of_relative_model() {
        let base = glam::Mat4::from_scale_rotation_translation(
            glam::Vec3::new(2.0, 3.0, 0.5),
            glam::Quat::from_rotation_y(0.4),
            glam::Vec3::new(5.0, 2.0, -1.0),
        );
        let target = glam::Mat4::from_scale_rotation_translation(
            glam::Vec3::new(0.75, 1.5, 2.0),
            glam::Quat::from_rotation_x(-0.2),
            glam::Vec3::new(-3.0, 8.0, 4.0),
        );
        let (relative, normal) = relative_instance_transforms(
            target,
            target.inverse().transpose(),
            base,
            base.inverse(),
        )
        .unwrap();
        let expected = relative.inverse().transpose();
        for (a, b) in normal.to_cols_array().iter().zip(expected.to_cols_array()) {
            assert!((a - b).abs() < 1.0e-4);
        }
    }

    #[test]
    fn invalid_transform_falls_back_to_the_conservative_visibility_path() {
        assert!(
            transform_sphere(glam::Mat4::from_cols_array(&[f32::NAN; 16]), [0.0; 3], 1.0).is_none()
        );
    }
}

fn normalize_frustum_planes(mut planes: [[f32; 4]; 6]) -> [[f32; 4]; 6] {
    for plane in &mut planes {
        let [a, b, c, d] = *plane;
        let len_squared = a * a + b * b + c * c;
        if len_squared.is_finite() && len_squared > 1.0e-12 {
            let inverse_len = len_squared.sqrt().recip();
            *plane = [
                a * inverse_len,
                b * inverse_len,
                c * inverse_len,
                d * inverse_len,
            ];
        } else {
            // A degenerate/non-finite plane must not reject scene geometry.
            *plane = [0.0; 4];
        }
    }
    planes
}

#[cfg(test)]
mod static_bvh_tests {
    use super::*;

    fn box_frustum() -> [[f32; 4]; 6] {
        [
            [1.0, 0.0, 0.0, 10.0],
            [-1.0, 0.0, 0.0, 10.0],
            [0.0, 1.0, 0.0, 10.0],
            [0.0, -1.0, 0.0, 10.0],
            [0.0, 0.0, 1.0, 10.0],
            [0.0, 0.0, -1.0, 10.0],
        ]
    }

    #[test]
    fn bvh_query_never_drops_a_sphere_that_intersects_the_frustum() {
        let bounds: Vec<_> = (0..257)
            .map(|index| {
                let x = (index as f32 * 17.0).sin() * 35.0;
                let y = (index as f32 * 7.0).cos() * 28.0;
                let z = (index as f32 * 3.0).sin() * 40.0;
                Some(([x, y, z], 0.5 + (index % 9) as f32))
            })
            .collect();
        let positions: Vec<_> = (0..bounds.len())
            .map(|index| [index as f32, 0.0, 0.0])
            .collect();
        let bvh = StaticBvh::build(&bounds, &positions);
        let planes = box_frustum();
        let mut candidates = Vec::new();
        bvh.query(&planes, &mut candidates);
        let candidates: ahash::AHashSet<_> = candidates.into_iter().collect();
        for (index, bound) in bounds.iter().enumerate() {
            let Some((center, radius)) = bound else {
                continue;
            };
            if sphere_in_frustum(&planes, *center, *radius) {
                assert!(
                    candidates.contains(&index),
                    "BVH omitted intersecting sphere {index}"
                );
            }
        }
    }

    #[test]
    fn invalid_and_animated_bounds_remain_in_the_conservative_fallback() {
        let bounds = vec![
            Some(([0.0, 0.0, 0.0], 2.0)),
            None,
            Some(([50.0, 0.0, 0.0], 1.0)),
            None,
        ];
        let positions: Vec<_> = (0..bounds.len())
            .map(|index| [index as f32, 0.0, 0.0])
            .collect();
        let bvh = StaticBvh::build(&bounds, &positions);
        assert_eq!(bvh.fallback, vec![1, 3]);
        assert_eq!(bvh.indices.len(), 2);
    }

    #[test]
    fn resident_query_keeps_fallback_only_worlds() {
        let bounds = vec![None, None, None];
        let positions = vec![[0.0, 0.0, 0.0], [50.0, 0.0, 0.0], [-5.0, 0.0, 2.0]];
        let bvh = StaticBvh::build(&bounds, &positions);
        let mut resident = Vec::new();
        bvh.query_resident(Some([-10.0, 10.0, -10.0, 10.0]), &mut resident);
        resident.sort_unstable();
        assert_eq!(resident, vec![0, 2]);
    }

    #[test]
    fn resident_query_matches_the_half_open_placement_window() {
        let bounds: Vec<_> = (0..128)
            .map(|index| Some(([index as f32, 0.0, 0.0], 1.0)))
            .collect();
        let positions: Vec<_> = (0..128)
            .map(|index| [index as f32 - 64.0, 0.0, (index % 7) as f32 - 3.0])
            .collect();
        let bvh = StaticBvh::build(&bounds, &positions);
        let window = Some([-12.0, 18.0, -2.0, 3.0]);
        let mut actual = Vec::new();
        bvh.query_resident(window, &mut actual);
        let mut expected: Vec<_> = positions
            .iter()
            .enumerate()
            .filter_map(|(index, position)| {
                cutoff_residency::contains(window, *position).then_some(index)
            })
            .collect();
        actual.sort_unstable();
        expected.sort_unstable();
        assert_eq!(actual, expected);
    }

    #[test]
    fn failed_static_models_are_promoted_to_the_fallback_list() {
        let mut bounds = vec![Some(([100.0, 0.0, 0.0], 2.0)), Some(([0.0, 0.0, 0.0], 2.0))];
        let positions: Vec<_> = (0..bounds.len())
            .map(|index| [index as f32, 0.0, 0.0])
            .collect();
        let mut bvh = StaticBvh::build(&bounds, &positions);
        promote_failed_model_to_visibility_fallback(0, &mut bounds, &mut bvh);
        assert!(bounds[0].is_none());
        assert_eq!(bvh.fallback, vec![0]);
        assert_eq!(bvh.indices, vec![1]);
    }

    #[test]
    fn failing_a_static_model_is_removed_from_the_tree_and_kept_in_fallback() {
        let mut bounds = vec![Some(([100.0, 0.0, 0.0], 2.0)), Some(([0.0, 0.0, 0.0], 2.0))];
        let positions = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let mut bvh = StaticBvh::build(&bounds, &positions);
        promote_failed_model_to_visibility_fallback(0, &mut bounds, &mut bvh);
        assert_eq!(bvh.indices, vec![1]);
        assert_eq!(bvh.fallback, vec![0]);
        assert!(bvh.failed[0]);
        assert!(bvh.in_fallback[0]);

        let mut visible = Vec::new();
        bvh.query_resident(Some([-1.0, 3.0, -1.0, 1.0]), &mut visible);
        visible.sort_unstable();
        assert_eq!(visible, vec![0, 1]);
        // Repeated promotion is idempotent and does not rebuild or duplicate
        // the fallback entry.
        promote_failed_model_to_visibility_fallback(0, &mut bounds, &mut bvh);
        assert_eq!(bvh.fallback, vec![0]);
    }

    #[test]
    fn bvh_leaf_and_internal_node_bounds_are_conservative() {
        let bounds: Vec<_> = (0..129)
            .map(|index| Some(([index as f32 * 3.0, 0.0, 0.0], 2.0)))
            .collect();
        let positions: Vec<_> = (0..bounds.len())
            .map(|index| [index as f32, 0.0, 0.0])
            .collect();
        let bvh = StaticBvh::build(&bounds, &positions);
        assert!(bvh.nodes.len() > 1);
        for node in &bvh.nodes {
            assert!(node.min[0] <= node.max[0]);
            assert!(node.min[1] <= node.max[1]);
            assert!(node.min[2] <= node.max[2]);
        }
    }
}

fn sphere_in_frustum(planes: &[[f32; 4]; 6], center: [f32; 3], radius: f32) -> bool {
    for &[a, b, c, d] in planes {
        // Planes are normalized by set_frustum; the hot loop is just a dot
        // product and radius comparison.
        if a * center[0] + b * center[1] + c * center[2] + d < -radius {
            return false;
        }
    }
    true
}

/// A pose may be deferred only when every active view rejects its conservative
/// sphere. An empty supplied union falls back to the current pass's frustum.
#[cfg(test)]
fn sphere_visible_in_any_frustum(
    frusta: &[[[f32; 4]; 6]],
    fallback: Option<[[f32; 4]; 6]>,
    center: [f32; 3],
    radius: f32,
) -> bool {
    if frusta.is_empty() {
        return fallback.map_or(true, |planes| sphere_in_frustum(&planes, center, radius));
    }
    frusta
        .iter()
        .any(|planes| sphere_in_frustum(planes, center, radius))
}

fn refresh_cached_point_light(
    slot: &mut Slot,
    position: [f32; 3],
    grid: &StaticGrid,
    night: f32,
) -> Option<CachedPointLight> {
    let point_position = position.map(f32::to_bits);
    let grid_revision = grid.revision();
    let night_bits = night.to_bits();
    let point = if slot.light_cache_valid
        && slot.light_cache_revision == grid_revision
        && slot.light_cache_night == night_bits
        && slot.light_cache_position == point_position
    {
        slot.light_cache
    } else {
        let point = grid.query(position, night).map(|point| CachedPointLight {
            ambient: point.ambient,
            diffuse: point.diffuse,
            position: point.position,
            range: point.range,
            attenuation: point.stored_attenuation,
        });
        slot.light_cache_valid = true;
        slot.light_cache_revision = grid_revision;
        slot.light_cache_night = night_bits;
        slot.light_cache_position = point_position;
        slot.light_cache = point;
        grid.cluster_candidates_into(
            position,
            night,
            point.map(|light| {
                (
                    light.position,
                    light.range,
                    light.diffuse,
                    light.ambient,
                    light.attenuation,
                )
            }),
            &mut slot.cluster_lights,
        );
        slot.light_cache_batch_hash = cached_cluster_light_batch_hash(point, &slot.cluster_lights);
        point
    };
    point
}

/// Prepare and upload one slot. Pose and mesh data are materialized lazily at
/// submission; hook parents may already have a pose for attachment resolution.
#[allow(clippy::too_many_arguments)]
fn draw_one(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    frame: Frame,
    position: [f32; 3],
    sample: Option<(usize, f32)>,
    asset: &crate::model_asset::ModelAsset,
    slot: &mut Slot,
    sampler: &wgpu::Sampler,
    format: wgpu::TextureFormat,
    read: &mut Box<dyn FnMut(&str) -> Result<Vec<u8>, String> + Send>,
    textures: &mut ahash::AHashMap<
        String,
        (
            std::sync::Arc<crate::model_texture_gpu::TrackedTexture>,
            bool,
        ),
    >,
    content_textures: &TexturePool,
    receivers: &mut crate::model_draw_gpu::ReceiverCache,
    mut upload: Option<&mut crate::model_receiver_gpu::UploadContext<'_>>,
    staged_upload_ms: &mut f64,
) -> Result<(), String> {
    debug_assert!(slot.light_cache_valid);
    let point = slot.light_cache;
    let needs_cpu_pose = upload.is_none()
        && matches!(&slot.posed, Some(Ok(posed)) if !posed.pose.has_cpu_composed_matrices());
    let posed_refreshed = slot.pose_stale || slot.posed.is_none() || needs_cpu_pose;
    if posed_refreshed {
        let (mut pose, mut meshes) = match slot.posed.take() {
            Some(Ok(previous)) => (previous.pose, previous.meshes),
            _ => (crate::skeleton_pose::Pose::default(), Vec::new()),
        };
        meshes.clear();
        let refreshed = (|| -> Result<SlotPose, String> {
            let transform = *slot.transform.as_ref().map_err(Clone::clone)?;
            match (sample, upload.is_some()) {
                (Some((action, time)), true) => {
                    asset.gpu_action_pose_into(action, time, transform, &mut pose)?
                }
                (Some((action, time)), false) => {
                    asset.action_pose_into(action, time, transform, &mut pose)?
                }
                (None, true) => asset.gpu_bind_pose_into(transform, &mut pose)?,
                (None, false) => asset.bind_pose_into(transform, &mut pose)?,
            }
            Ok(SlotPose {
                sample,
                pose,
                meshes,
                meshes_ready: false,
            })
        })();
        slot.posed = Some(refreshed);
        slot.pose_stale = false;
        slot.geometry_dirty = true;
    }
    if let Some(Ok(posed)) = slot.posed.as_mut() {
        if !posed.meshes_ready {
            if upload.is_some() {
                asset.gpu_meshes_from_pose_into(&posed.pose, &mut posed.meshes)?;
            } else {
                asset.meshes_from_pose_into(&posed.pose, &mut posed.meshes)?;
            }
            posed.meshes_ready = true;
        }
    }
    let posed = match &slot.posed {
        Some(Ok(posed)) => posed,
        Some(Err(e)) => return Err(e.clone()),
        None => return Err("model has no pose for this pass".into()),
    };
    let mut f = frame;
    // Ordinary loaded ECMs enable the specular selector through
    // 0x6cfa64 -> 0x7924b0/0x7924c1; the point constants depend on whether the
    // scene query returned a candidate.
    let assignment = crate::model_receiver_class::assign(
        crate::model_receiver_class::MeshKind::Weighted,
        true,
        point.is_some(),
    )?;
    f.specular_variant = assignment.directional_specular;
    f.lighting.point_enabled = assignment.point_constants;
    if let Some(point) = point {
        f.lighting.point_ambient = point.ambient;
        f.lighting.point_diffuse = point.diffuse;
        f.point_position = point.position;
        f.attenuation = point.attenuation;
    }
    let animation_changed = if posed_refreshed {
        slot.draw
            .as_ref()
            .map(|draw| draw.requires_rebuild_for_pose_animations(&posed.meshes))
            .transpose()?
            .unwrap_or(false)
    } else {
        false
    };
    if animation_changed {
        // Changing from one action clip to another changes the immutable GPU
        // keyframe stream and its SKI binding. Recreate this one retained draw;
        // the receiver and texture caches keep shader/material resources shared.
        slot.draw = None;
        slot.geometry_dirty = true;
        slot.vertex_fog = None;
    }
    let cluster_bounds = crate::model_frame_gpu::ClusterBounds {
        min: [position[0] - 24.0, position[1] - 24.0, position[2] - 24.0],
        max: [position[0] + 24.0, position[1] + 24.0, position[2] + 24.0],
    };
    if let Some(draw) = &mut slot.draw {
        draw.update_clustered_lighting(queue, cluster_bounds, &slot.cluster_lights)?;
        if slot.geometry_dirty || slot.vertex_fog != Some(f.vertex_fog) {
            if let Some(upload) = upload.as_deref_mut() {
                *staged_upload_ms += draw.prepare_posed_staged(upload, asset, &posed.meshes, f)?;
            } else {
                draw.update_posed(queue, asset, &posed.meshes, f)?;
            }
            slot.geometry_dirty = false;
            slot.vertex_fog = Some(f.vertex_fog);
        } else if let Some(upload) = upload.as_deref_mut() {
            if crate::diagnostics::enabled(crate::diagnostics::Channel::TimingFrame) {
                let upload_started = std::time::Instant::now();
                draw.update_constants_staged(upload, asset, f)?;
                *staged_upload_ms += upload_started.elapsed().as_secs_f64() * 1000.0;
            } else {
                draw.update_constants_staged(upload, asset, f)?;
            }
        } else {
            draw.update_constants(queue, asset, f)?;
        }
        return Ok(());
    }
    let mut created = Draw::with_textures(
        device,
        queue,
        format,
        Some((
            wgpu::TextureFormat::Depth32Float,
            wgpu::CompareFunction::Greater,
        )),
        true,
        sampler,
        asset,
        &posed.meshes,
        f,
        receivers,
        |path| {
            if let Some(texture) = textures.get(path) {
                return Ok(texture.clone());
            }
            let data = read(path)?;
            // Exact source bytes imply the same GPU format, mip contents and
            // alpha metadata. Share an existing allocation across alias paths
            // rather than uploading an identical texture a second time. The
            // device pool is bounded and owns its own reference for map reuse.
            let digest: [u8; 32] = sha2::Sha256::digest(&data).into();
            if let Some((texture, alpha)) = content_textures.get(&digest) {
                textures.insert(path.into(), (texture.clone(), alpha));
                return Ok((texture, alpha));
            }
            let (texture, alpha) = crate::model_texture_gpu::upload_with_alpha(
                device,
                queue,
                &data,
                crate::model_texture_gpu::UploadMode::Auto,
            )?;
            let texture = std::sync::Arc::new(texture);
            content_textures.insert(digest, &texture, alpha);
            textures.insert(path.into(), (texture.clone(), alpha));
            Ok((texture, alpha))
        },
    )?;
    created.update_clustered_lighting(queue, cluster_bounds, &slot.cluster_lights)?;
    if let Some(upload) = upload.as_deref_mut() {
        *staged_upload_ms += created.prepare_posed_staged(upload, asset, &posed.meshes, f)?;
    }
    slot.geometry_dirty = false;
    slot.vertex_fog = Some(f.vertex_fog);
    slot.draw = Some(created);
    slot.draw_generation = slot.draw_generation.wrapping_add(1);
    Ok(())
}

/// Dispatch all pending GPU-skinned model meshes in view-wide stage passes.
/// Every Draw for one world view uses the same cached receiver, so its compute
/// pipeline and bind-group layouts are compatible across the model set.
fn dispatch_pending_model_skinning(
    slots: &mut [Slot],
    draw_indices: &[usize],
    encoder: &mut wgpu::CommandEncoder,
) -> Result<(), String> {
    let first_index = draw_indices.iter().copied().find(|&index| {
        slots
            .get(index)
            .and_then(|slot| slot.draw.as_ref())
            .is_some_and(Draw::has_pending_gpu_skin)
    });
    let Some(first_index) = first_index else {
        return Ok(());
    };
    let receiver_id = slots[first_index]
        .draw
        .as_ref()
        .expect("pending skinning draw disappeared")
        .skin_receiver_id();
    let compatible = draw_indices.iter().copied().all(|index| {
        slots
            .get(index)
            .and_then(|slot| slot.draw.as_ref())
            .filter(|draw| draw.has_pending_gpu_skin())
            .is_none_or(|draw| draw.skin_receiver_id() == receiver_id)
    });

    if !compatible {
        // Defensive path for a future receiver variant. The common world path
        // has one receiver key, so this does not split its three frame passes.
        for &index in draw_indices {
            if let Some(draw) = slots.get_mut(index).and_then(|slot| slot.draw.as_mut()) {
                if draw.has_pending_gpu_skin() {
                    draw.dispatch_pending_gpu_skin(encoder)?;
                }
            }
        }
        return Ok(());
    }

    {
        let first = slots[first_index]
            .draw
            .as_ref()
            .expect("pending skinning draw disappeared");
        let mut pass = first.begin_animation_batch(encoder);
        for &index in draw_indices {
            if let Some(draw) = slots.get(index).and_then(|slot| slot.draw.as_ref()) {
                if draw.has_pending_gpu_skin() {
                    draw.dispatch_animation_batch(&mut pass)?;
                }
            }
        }
    }
    {
        let first = slots[first_index]
            .draw
            .as_ref()
            .expect("pending skinning draw disappeared");
        let mut pass = first.begin_pose_batch(encoder);
        for &index in draw_indices {
            if let Some(draw) = slots.get(index).and_then(|slot| slot.draw.as_ref()) {
                if draw.has_pending_gpu_skin() {
                    draw.dispatch_pose_batch(&mut pass)?;
                }
            }
        }
    }
    {
        let first = slots[first_index]
            .draw
            .as_ref()
            .expect("pending skinning draw disappeared");
        let mut pass = first.begin_skin_batch(encoder);
        for &index in draw_indices {
            if let Some(draw) = slots.get(index).and_then(|slot| slot.draw.as_ref()) {
                if draw.has_pending_gpu_skin() {
                    draw.dispatch_skin_batch(&mut pass)?;
                }
            }
        }
    }
    for &index in draw_indices {
        if let Some(draw) = slots.get_mut(index).and_then(|slot| slot.draw.as_mut()) {
            draw.clear_pending_gpu_skin();
        }
    }
    Ok(())
}

/// Event milliseconds from an ECM event field. Missing fields are explicit
/// failures: the light owner must not invent a start time or a lifetime.
fn event_milliseconds(event: &crate::ecmodel::EcmEvent, key: &str) -> Result<f32, String> {
    let Some((_, value)) = event.fields.iter().find(|(name, _)| name == key) else {
        return Err(format!("GFX event is missing {key}"));
    };
    let value: f32 = value
        .parse()
        .map_err(|_| format!("invalid GFX event {key}: {value}"))?;
    if !value.is_finite() {
        return Err(format!("nonfinite GFX event {key}"));
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conservative_visibility_fallback_keeps_unbounded_candidates() {
        let planes = [[0.0; 4]; 6];
        let resident = [0, 1];
        let bounds = [None, Some(([1000.0, 0.0, 0.0], 1.0))];
        let mut markers = [0; 3];
        let mut generation = 0;
        let resident_generation = mark_resident_indices(&resident, &mut markers, &mut generation);
        assert!(resident_frustum_candidate(
            0,
            &markers,
            resident_generation,
            &bounds,
            &planes
        ));
        assert!(resident_frustum_candidate(
            1,
            &markers,
            resident_generation,
            &bounds,
            &planes
        ));
        assert!(!resident_frustum_candidate(
            2,
            &markers,
            resident_generation,
            &bounds,
            &planes
        ));
        let rejecting_planes = [
            [1.0, 0.0, 0.0, -100.0],
            [-1.0, 0.0, 0.0, 100.0],
            [0.0; 4],
            [0.0; 4],
            [0.0; 4],
            [0.0; 4],
        ];
        assert!(!resident_frustum_candidate(
            1,
            &markers,
            resident_generation,
            &bounds,
            &rejecting_planes
        ));
        // A fallback candidate with no static sphere is retained after its
        // conservative broad-phase admission, even when the static list has
        // no bound to test.
        assert!(resident_frustum_candidate(
            0,
            &markers,
            resident_generation,
            &bounds,
            &rejecting_planes
        ));
    }

    #[test]
    fn cached_visibility_frustum_is_stable_within_a_small_camera_motion() {
        let base = [
            [1.0, 0.0, 0.0, -10.0],
            [-1.0, 0.0, 0.0, 10.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
        ];
        let mut slightly_moved = base;
        slightly_moved[0][3] -= 0.6;
        slightly_moved[1][3] += 0.6;
        slightly_moved[2][3] -= 0.6;
        slightly_moved[3][3] += 0.6;
        assert_eq!(
            cached_visibility_frustum(base),
            cached_visibility_frustum(slightly_moved)
        );
        let broad = cached_visibility_frustum(base);
        assert!(sphere_in_frustum(&broad, [4.5, 0.0, 0.0], 0.0));
        assert!(!sphere_in_frustum(
            &normalize_frustum_planes(base),
            [4.5, 0.0, 0.0],
            0.0
        ));
    }

    #[test]
    fn resident_generation_marks_wrap_without_leaving_stale_indices() {
        let mut markers = [0; 4];
        let mut generation = u32::MAX;
        assert_eq!(
            mark_resident_indices(&[1, 3], &mut markers, &mut generation),
            1
        );
        assert_eq!(markers, [0, 1, 0, 1]);
        assert_eq!(
            mark_resident_indices(&[2], &mut markers, &mut generation),
            2
        );
        assert_eq!(markers, [0, 1, 2, 1]);
    }

    #[test]
    fn texture_digest_aliases_only_identical_source_bytes() {
        let dds = b"DDS \x01\x02\x03";
        let alias = b"DDS \x01\x02\x03";
        let distinct = b"DDS \x01\x02\x04";
        let digest = |bytes: &[u8]| -> [u8; 32] { sha2::Sha256::digest(bytes).into() };
        assert_eq!(digest(dds), digest(alias));
        assert_ne!(digest(dds), digest(distinct));
    }

    #[test]
    fn normalized_frustum_planes_preserve_sphere_visibility() {
        let planes = [
            [2.0, 0.0, 0.0, 10.0],
            [-3.0, 0.0, 0.0, 30.0],
            [0.0, 4.0, 0.0, 20.0],
            [0.0, -5.0, 0.0, 50.0],
            [0.0, 0.0, 6.0, 60.0],
            [0.0, 0.0, -7.0, 70.0],
        ];
        let normalized = normalize_frustum_planes(planes);
        assert!(sphere_in_frustum(&normalized, [0.0; 3], 9.9));
        assert!(!sphere_in_frustum(&normalized, [-20.0, 0.0, 0.0], 1.0));
        assert_eq!(normalize_frustum_planes([[0.0; 4]; 6]), [[0.0; 4]; 6]);
        assert!(sphere_in_frustum(
            &normalize_frustum_planes([[0.0; 4]; 6]),
            [1.0e9; 3],
            0.0
        ));
    }

    /// `FadeGFX` is `SetAlphaTransition(alpha, 3000)`: a full ramp takes three
    /// seconds at any frame rate, and the step never overshoots.
    #[test]
    fn the_distance_fade_takes_three_seconds_either_way() {
        let mut fade = 1.;
        for _ in 0..30 {
            fade = attenuation_step(fade, 0., 100);
        }
        assert!(fade < 1e-6);
        let mut fade = 0.;
        for _ in 0..60 {
            fade = attenuation_step(fade, 1., 50);
        }
        assert!(fade > 1. - 1e-6);
        assert_eq!(attenuation_step(0.25, 1., 3000), 1.);
        assert_eq!(attenuation_step(0.25, 0., 3000), 0.);
        // A stalled clock steps nothing; one huge frame lands on the target.
        assert_eq!(attenuation_step(0.5, 1., 0), 0.5);
        assert_eq!(attenuation_step(0.5, 1., 100_000), 1.);
    }

    /// The fade follows `vHostPos`, a ground position, so the camera's height is
    /// not part of the distance, and a distance of zero is the fade switched
    /// off: every root it had dimmed comes back to the alpha the map authored.
    #[test]
    fn the_fade_is_horizontal_and_zero_restores_full_alpha() {
        let ground = [100., 200., -4000.];
        assert_eq!(attenuation_target(60., ground, [100., 700., -4000.]), 1.);
        assert_eq!(attenuation_target(60., ground, [1000., 200., -4000.]), 0.);
        assert_eq!(attenuation_target(0., ground, [9000., 0., 9000.]), 1.);
        assert_eq!(attenuation_target(60., ground, [159.9, 200., -4000.]), 1.);
        assert_eq!(attenuation_target(60., ground, [160.1, 200., -4000.]), 0.);
    }

    #[test]
    fn world_model_status_line_reports_all_named_counters() {
        let reported = vec![
            "world model 7 (a.ecm): unsupported model version 0x00000010".to_string(),
            "world model 8 (b.ecm): unsupported model version 0x00000010".to_string(),
        ];
        let status = WorldModelStatus {
            placements_in_map: 50,
            selected: 40,
            drawn: 35,
            names_not_resolved: 5,
            versions_refused: extract_refused_versions(&reported),
            archives_not_indexed: vec![("gfx.pck".into(), "missing trailer".into())],
            draw_frustum_culls: 10,
            lossy_gbk_names: 1,
            draw_errors: 2,
            ..Default::default()
        };
        let line = status.status_line();
        assert!(line.contains("placements in map: 50"), "{line}");
        assert!(line.contains("selected: 40"), "{line}");
        assert!(line.contains("drawn: 35"), "{line}");
        assert!(line.contains("names not resolved: 5"), "{line}");
        assert!(line.contains("lossy gbk names: 1"), "{line}");
        assert!(line.contains("0x00000010 (2)"), "{line}");
        assert!(line.contains("gfx.pck: missing trailer"), "{line}");
        assert!(line.contains("skips: 10"), "{line}");
        assert!(line.contains("reported errors: 2"), "{line}");
    }
}
