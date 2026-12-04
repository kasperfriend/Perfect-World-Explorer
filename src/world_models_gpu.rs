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
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::File,
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc, Arc, Barrier, Mutex,
    },
    thread::JoinHandle,
};
#[path = "terrain_cutoff.rs"]
mod cutoff_residency;

/// Identity space for ECM model-event owners, kept disjoint from scene effects.
const MODEL_EVENT_IDENTITY: u64 = 1 << 40;
/// On-demand catalogue spawns. Scene effects take the low identities and model
/// events take `1 << 40`, so a gallery spawn cannot collide with either.
const CATALOG_EFFECT_IDENTITY: u64 = 3 << 40;
/// Maximum first-time receiving-model draws initialized across all views in a frame.
const MAX_NEW_MODEL_DRAWS_PER_FRAME: usize = 4;
/// Small batches let workers balance models with different mesh/rig costs.
const POSE_WORK_CHUNK: usize = 4;
const MAX_MODEL_TEXTURE_UPLOADS_PER_FRAME: usize = 8;
const MAX_MODEL_TEXTURE_UPLOAD_BYTES_PER_FRAME: u64 = 16 * 1024 * 1024;
const MAX_READY_MODEL_TEXTURES: usize = 8;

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
    /// Current distance fade, 0..1, ramped toward the target at 1/3000 per ms.
    fade: f32,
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
    /// Authored hook-local matrix, resolved once at install time.
    local: glam::Mat4,
}

/// This frame's evaluated skeleton pose and GPU pose records for one slot.
/// Secondary views reuse the same palette so reflection/refraction never
/// advance playback, re-sample a hook or repeat vertex skinning.
struct SlotPose {
    sample: Option<(usize, f32)>,
    pose: crate::skeleton_pose::Pose,
    meshes: Vec<crate::model_asset::PosedMesh>,
    /// Exact posed world-space bounds cached once for static-model batching.
    world_bounds: Option<([f32; 3], [f32; 3])>,
}

/// Conservative spatial group for broad-phase model frustum culling.
/// The exact per-model sphere test remains authoritative after a cell passes.
struct ModelCell {
    min: [f32; 3],
    max: [f32; 3],
    slots: Vec<usize>,
}

/// Exact view inputs for the frame-local visibility cache. Each render view
/// owns a distinct visible-slot result; an identical refraction frustum may
/// reuse the immutable result without sharing the mutable active draw list.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct ModelVisibilityKey {
    planes: [u32; 24],
    has_frustum: bool,
    bounds: [u32; 4],
    has_bounds: bool,
    keep_unbounded: bool,
}

fn model_visibility_key(
    frustum: Option<[[f32; 4]; 6]>,
    bounds: Option<[f32; 4]>,
    keep_unbounded: bool,
) -> ModelVisibilityKey {
    let mut planes = [0; 24];
    if let Some(frustum) = frustum {
        for (destination, source) in planes.iter_mut().zip(frustum.iter().flatten()) {
            *destination = source.to_bits();
        }
    }
    let mut bounds_bits = [0; 4];
    if let Some(bounds) = bounds {
        for (destination, source) in bounds_bits.iter_mut().zip(bounds) {
            *destination = source.to_bits();
        }
    }
    ModelVisibilityKey {
        planes,
        has_frustum: frustum.is_some(),
        bounds: bounds_bits,
        has_bounds: bounds.is_some(),
        keep_unbounded,
    }
}

struct Slot {
    draw: Option<Draw>,
    failed: bool,
    /// Prevents another first-time creation attempt in a secondary view this frame.
    draw_attempt_frame: u64,
    transform: Result<glam::Mat4, String>,
    /// Last evaluated pose, reused by every pass of the same frame.
    posed: Option<Result<SlotPose, String>>,
    geometry_dirty: bool,
    /// Playback may advance while an off-frustum model defers skinning. The
    /// next visible frame must rebuild its pose even if its sampled time repeats.
    pose_stale: bool,
    vertex_fog: Option<f32>,
    /// Cache the point-light lookup across this frame's main/reflection/refraction views.
    light_cache_revision: u64,
    light_cache_night: u32,
    light_cache_valid: bool,
    light_cache: Option<crate::scene_lights::SceneLight>,
    visible: bool,
    /// A later member of an adjacent opaque static-model instance batch.
    instanced_member: bool,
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
    pub draw_frustum_cell_culls: usize,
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
            + self.draw_frustum_cell_culls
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
    draw_frustum_cell_culls: AtomicUsize,
    draw_errors: AtomicUsize,
    draw_invisible_skips: AtomicUsize,
    alpha_invisible_skips: AtomicUsize,
    alpha_unready_skips: AtomicUsize,
    alpha_missing_bounds_skips: AtomicUsize,
    alpha_errors: AtomicUsize,
}

type TextureReadFn = Box<dyn FnMut(&str) -> Result<Vec<u8>, String> + Send>;

#[derive(Default)]
struct TextureReaders {
    readers: Vec<TextureReadFn>,
}

impl TextureReaders {
    fn read(&mut self, path: &str) -> Result<Vec<u8>, String> {
        let mut missing = None;
        for reader in &mut self.readers {
            match reader(path) {
                Ok(bytes) => return Ok(bytes),
                Err(error) if error.starts_with("missing model texture:") => missing = Some(error),
                Err(error) => return Err(error),
            }
        }
        Err(missing.unwrap_or_else(|| format!("missing model texture: {path}")))
    }
}

struct AsyncTextureReader {
    requests: Option<mpsc::SyncSender<String>>,
    results: Option<
        mpsc::Receiver<(
            String,
            Result<crate::model_texture_gpu::DecodedTexture, String>,
        )>,
    >,
    pending: HashSet<String>,
    ready: HashMap<String, Result<crate::model_texture_gpu::DecodedTexture, String>>,
    handle: Option<JoinHandle<()>>,
}

/// Owns archive texture readers and a persistent CPU decoder. Synthetic readers
/// remain synchronous for deterministic offscreen GPU tests.
struct TextureLoader {
    readers: Arc<Mutex<TextureReaders>>,
    async_reader: Option<AsyncTextureReader>,
    supports_bc: bool,
    max_texture_dimension: u32,
}

impl TextureLoader {
    fn new(
        device: &wgpu::Device,
        read: impl FnMut(&str) -> Result<Vec<u8>, String> + Send + 'static,
        asynchronous: bool,
    ) -> Self {
        let readers = Arc::new(Mutex::new(TextureReaders {
            readers: vec![Box::new(read)],
        }));
        let supports_bc = device
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
        let max_texture_dimension = device.limits().max_texture_dimension_2d;
        let async_reader = if asynchronous {
            let (request_tx, request_rx) = mpsc::sync_channel::<String>(4);
            let (result_tx, result_rx) = mpsc::sync_channel::<(
                String,
                Result<crate::model_texture_gpu::DecodedTexture, String>,
            )>(2);
            let worker_readers = readers.clone();
            let handle = std::thread::Builder::new()
                .name("pw-model-texture-loader".into())
                .spawn(move || {
                    while let Ok(path) = request_rx.recv() {
                        let bytes = match worker_readers.lock() {
                            Ok(mut readers) => readers.read(&path),
                            Err(_) => Err("model texture reader lock was poisoned".into()),
                        };
                        let decoded = match bytes {
                            Ok(bytes) => crate::model_texture_gpu::decode_for_gpu(
                                &bytes,
                                crate::model_texture_gpu::UploadMode::Auto,
                                supports_bc,
                                max_texture_dimension,
                            )
                            .map_err(|error| format!("model texture decode: {error}")),
                            Err(error) if error.starts_with("missing model texture:") => Err(error),
                            Err(error) => Err(format!("retryable texture read: {error}")),
                        };
                        if result_tx.send((path, decoded)).is_err() {
                            break;
                        }
                    }
                });
            match handle {
                Ok(handle) => Some(AsyncTextureReader {
                    requests: Some(request_tx),
                    results: Some(result_rx),
                    pending: HashSet::new(),
                    ready: HashMap::new(),
                    handle: Some(handle),
                }),
                Err(error) => {
                    eprintln!(
                        "could not start model texture decoder; using synchronous loads: {error}"
                    );
                    None
                }
            }
        } else {
            None
        };
        Self {
            readers,
            async_reader,
            supports_bc,
            max_texture_dimension,
        }
    }

    fn prepend_reader(&mut self, reader: TextureReadFn) -> Result<(), String> {
        self.readers
            .lock()
            .map_err(|_| "model texture reader lock was poisoned".to_string())?
            .readers
            .insert(0, reader);
        Ok(())
    }

    fn read_bytes(&mut self, path: &str) -> Result<Vec<u8>, String> {
        self.readers
            .lock()
            .map_err(|_| "model texture reader lock was poisoned".to_string())?
            .read(path)
    }

    fn poll(&mut self) {
        let Some(async_reader) = self.async_reader.as_mut() else {
            return;
        };
        let Some(results) = async_reader.results.as_ref() else {
            return;
        };
        while async_reader.ready.len() < MAX_READY_MODEL_TEXTURES {
            match results.try_recv() {
                Ok((path, result)) => {
                    async_reader.pending.remove(&path);
                    async_reader.ready.insert(path, result);
                }
                Err(mpsc::TryRecvError::Empty | mpsc::TryRecvError::Disconnected) => break,
            }
        }
    }

    fn read_decoded(
        &mut self,
        path: &str,
    ) -> Result<crate::model_texture_gpu::DecodedTexture, String> {
        self.poll();
        if let Some(async_reader) = self.async_reader.as_mut() {
            if let Some(result) = async_reader.ready.remove(path) {
                return result;
            }
            if !async_reader.pending.contains(path) {
                let Some(requests) = async_reader.requests.as_ref() else {
                    return Err("model texture worker is unavailable".into());
                };
                match requests.try_send(path.to_owned()) {
                    Ok(()) => {
                        async_reader.pending.insert(path.to_owned());
                    }
                    Err(mpsc::TrySendError::Full(_)) => {
                        return Err("retryable texture read: decoder queue is full".into());
                    }
                    Err(mpsc::TrySendError::Disconnected(_)) => {
                        return Err("model texture decoder stopped unexpectedly".into());
                    }
                }
            }
            return Err("retryable texture read: decode pending".into());
        }
        let bytes = self.read_bytes(path).map_err(|error| {
            if error.starts_with("missing model texture:") {
                error
            } else {
                format!("retryable texture read: {error}")
            }
        })?;
        crate::model_texture_gpu::decode_for_gpu(
            &bytes,
            crate::model_texture_gpu::UploadMode::Auto,
            self.supports_bc,
            self.max_texture_dimension,
        )
        .map_err(|error| format!("model texture decode: {error}"))
    }

    fn put_back(&mut self, path: &str, decoded: crate::model_texture_gpu::DecodedTexture) {
        if let Some(async_reader) = self.async_reader.as_mut() {
            async_reader.ready.insert(path.to_owned(), Ok(decoded));
        }
    }
}

impl Drop for TextureLoader {
    fn drop(&mut self) {
        if let Some(async_reader) = self.async_reader.as_mut() {
            drop(async_reader.results.take());
            drop(async_reader.requests.take());
            if let Some(handle) = async_reader.handle.take() {
                drop(handle.join());
            }
        }
    }
}

/// Borrowed per-frame pose inputs. Mutable arrays are addressed only at disjoint
/// model indices and remain alive until every worker reaches the completion barrier.
struct PoseWork<'a> {
    assets: &'a [crate::model_asset::ModelAsset],
    instances: *mut crate::world_models::Instance,
    slots: *mut Slot,
    counters: &'a AtomicWorldCounters,
    bounds: Option<[f32; 4]>,
    frustum: Option<[[f32; 4]; 6]>,
    defer_offscreen_poses: bool,
    delta_ms: u32,
    eye: [f32; 3],
    frame_index: u64,
}

type PoseTask = unsafe fn(usize, usize);

struct PosePoolJob {
    context: usize,
    len: usize,
    next: AtomicUsize,
    panicked: AtomicBool,
    done: Barrier,
    run: PoseTask,
}

struct PoseWorker {
    sender: mpsc::Sender<Option<Arc<PosePoolJob>>>,
    handle: Option<JoinHandle<()>>,
}

/// Fixed workers live for a world's lifetime. Workers and the render thread
/// claim small ranges from one atomic cursor, balancing uneven model costs.
struct PoseWorkerPool {
    workers: Vec<PoseWorker>,
}

impl PoseWorkerPool {
    fn new(worker_count: usize) -> Self {
        let mut workers = Vec::with_capacity(worker_count);
        for worker_index in 0..worker_count {
            let (sender, receiver) = mpsc::channel::<Option<Arc<PosePoolJob>>>();
            let handle = std::thread::Builder::new()
                .name(format!("pw-model-pose-{worker_index}"))
                .spawn(move || {
                    while let Ok(message) = receiver.recv() {
                        let Some(job) = message else { break };
                        let result =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| loop {
                                let first = job.next.fetch_add(POSE_WORK_CHUNK, Ordering::Relaxed);
                                if first >= job.len {
                                    break;
                                }
                                for index in first..(first + POSE_WORK_CHUNK).min(job.len) {
                                    unsafe { (job.run)(job.context, index) };
                                }
                            }));
                        if result.is_err() {
                            job.panicked.store(true, Ordering::Relaxed);
                        }
                        job.done.wait();
                    }
                });
            let handle = match handle {
                Ok(handle) => handle,
                Err(error) => {
                    eprintln!(
                        "could not start world-model pose worker; using {} workers: {error}",
                        workers.len()
                    );
                    break;
                }
            };
            workers.push(PoseWorker {
                sender,
                handle: Some(handle),
            });
        }
        Self { workers }
    }

    fn worker_count(&self) -> usize {
        self.workers.len()
    }

    fn run(&self, context: usize, len: usize, run: PoseTask) {
        if self.workers.is_empty() {
            for index in 0..len {
                unsafe { run(context, index) };
            }
            return;
        }
        let job = Arc::new(PosePoolJob {
            context,
            len,
            next: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            done: Barrier::new(self.workers.len() + 1),
            run,
        });
        for worker in &self.workers {
            worker
                .sender
                .send(Some(job.clone()))
                .expect("persistent world-model pose worker stopped unexpectedly");
        }
        // The render thread participates in the same queue. The barrier ensures
        // all workers have stopped borrowing the stack-owned PoseWork on return.
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| loop {
            let first = job.next.fetch_add(POSE_WORK_CHUNK, Ordering::Relaxed);
            if first >= job.len {
                break;
            }
            for index in first..(first + POSE_WORK_CHUNK).min(job.len) {
                unsafe { (job.run)(job.context, index) };
            }
        }));
        if result.is_err() {
            job.panicked.store(true, Ordering::Relaxed);
        }
        job.done.wait();
        assert!(
            !job.panicked.load(Ordering::Relaxed),
            "world-model pose worker panicked"
        );
    }
}

impl Default for PoseWorkerPool {
    fn default() -> Self {
        Self {
            workers: Vec::new(),
        }
    }
}

impl Drop for PoseWorkerPool {
    fn drop(&mut self) {
        for worker in &self.workers {
            drop(worker.sender.send(None));
        }
        for worker in &mut self.workers {
            if let Some(handle) = worker.handle.take() {
                drop(handle.join());
            }
        }
    }
}

fn evaluate_pose_index(work: &PoseWork<'_>, index: usize) {
    // SAFETY: atomic range claiming gives each index to exactly one participant.
    // The caller waits for the pool barrier before either backing Vec can move.
    let instance = unsafe { &mut *work.instances.add(index) };
    let slot = unsafe { &mut *work.slots.add(index) };
    if !cutoff_residency::contains(work.bounds, instance.placement.position) {
        work.counters
            .pose_outside_bounds_skips
            .fetch_add(1, Ordering::Relaxed);
        return;
    }
    if slot.failed {
        work.counters
            .pose_failed_skips
            .fetch_add(1, Ordering::Relaxed);
        return;
    }
    let asset = &work.assets[instance.asset];
    let sample = match instance.playback.as_mut() {
        Ok(clock) => {
            if work.delta_ms != 0 {
                if let Err(error) = clock.tick(work.delta_ms) {
                    work.counters
                        .pose_playback_errors
                        .fetch_add(1, Ordering::Relaxed);
                    slot.posed = Some(Err(error));
                    return;
                }
            }
            clock.sample()
        }
        Err(error) => {
            work.counters
                .pose_playback_errors
                .fetch_add(1, Ordering::Relaxed);
            slot.posed = Some(Err(error.clone()));
            return;
        }
    };
    if work.defer_offscreen_poses
        && work
            .frustum
            .is_some_and(|planes| !sphere_in_frustum(&planes, instance.placement.position, 128.0))
    {
        slot.pose_stale = true;
        return;
    }
    if work.defer_offscreen_poses
        && matches!(&slot.posed, Some(Ok(_)))
        && !slot.pose_stale
        && pose_update_deferred(instance.placement.position, work.eye, work.frame_index)
    {
        return;
    }
    if !slot.pose_stale && matches!(&slot.posed, Some(Ok(previous)) if previous.sample == sample) {
        work.counters
            .pose_unchanged_skips
            .fetch_add(1, Ordering::Relaxed);
        return;
    }
    let result = (|| -> Result<SlotPose, String> {
        let transform = *slot.transform.as_ref().map_err(Clone::clone)?;
        let pose = match sample {
            Some((action, time)) => asset.action_pose(action, time, transform)?,
            None => asset.bind_pose(transform)?,
        };
        let meshes = asset.gpu_meshes_from_pose(&pose)?;
        // Compute conservative bind-pose bounds from the source AABBs and posed
        // matrices; no deformed vertex data is read back from the GPU.
        let world_bounds = if sample.is_none() {
            gpu_pose_bounds(asset, &pose)
        } else {
            None
        };
        Ok(SlotPose {
            sample,
            pose,
            meshes,
            world_bounds,
        })
    })();
    slot.geometry_dirty = true;
    slot.pose_stale = false;
    slot.posed = Some(result);
}

unsafe fn run_pose_task(context: usize, index: usize) {
    // advance_poses keeps this stack context valid until every worker reaches the barrier.
    let work = unsafe { &*(context as *const PoseWork<'_>) };
    evaluate_pose_index(work, index);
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

pub struct World {
    assets: Assets,
    keep_unbounded: bool,
    slots: Vec<Slot>,
    /// Dense draw list rebuilt with the current view's culling result.
    /// Secondary passes iterate only visible slots instead of rescanning every
    /// resident.
    visible_slots: Vec<usize>,
    /// Stable spatial groups used to reject entire model clusters per view.
    model_cells: Vec<ModelCell>,
    /// Reused candidate indices; sorted to preserve the source instance order.
    candidate_slots: Vec<usize>,
    /// Immutable per-frustum culling results retained for this frame only.
    /// The active draw list remains separate and is rebuilt for each pass.
    visibility_cache: HashMap<ModelVisibilityKey, std::sync::Arc<Vec<usize>>>,
    texture_loader: TextureLoader,
    textures: HashMap<
        String,
        (
            std::sync::Arc<crate::model_texture_gpu::TrackedTexture>,
            bool,
        ),
    >,
    receivers: crate::model_draw_gpu::ReceiverCache,
    /// Reused staging allocations for retained vertex/uniform uploads.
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
    terrain: Option<Box<dyn Fn(f32, f32) -> Option<f32>>>,
    producers: Vec<Producer>,
    /// The animated half of the world's effects. Created on the first update that
    /// needs it, because `with_reader` has no queue to build a draw object with.
    effects: Option<gfx_effect_gpu::Draw>,
    /// The one-line effect trace has been printed for this world.
    effect_trace_printed: bool,
    /// Quads the installed roots drew this frame, uploaded to [`Self::effects`].
    effect_quads: Vec<crate::gfx_player::EffectQuad>,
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
    /// Why the last activation pass left producers out, so a zone that draws
    /// nothing can say which gate closed on it: beyond the activation radius,
    /// outside the resident terrain window, or outside its day/night window.
    /// Effect activation census, a partition of every registered producer:
    /// `[playing, beyond the radius, outside the resident window, outside the
    /// day/night window]`. The three refusal buckets are disjoint and checked in
    /// that order, so the four numbers add up to the producer count.
    census: [usize; 4],
    resident_bounds: Option<[f32; 4]>,
    /// Retail alpha insertion order as (slot, mesh) pairs.
    alpha: Vec<model_queue::AlphaCandidate>,
    reported: Vec<String>,
    frustum: Option<[[f32; 4]; 6]>,
    scratch_candidates: Vec<model_queue::AlphaCandidate>,
    scratch_failures: Vec<(usize, String)>,
    /// Pose culling is safe only when the main view is the only model view this
    /// frame; mirrors/refraction may see objects outside its frustum.
    pose_culling: bool,
    /// Main-view frame number used to stagger distant skeletal pose evaluation.
    pose_frame_index: u64,
    pose_pool: PoseWorkerPool,
    /// Count first-time draw constructions shared by the frame's main/water views.
    model_creations_this_frame: usize,
    model_texture_uploads_this_frame: usize,
    model_texture_upload_bytes_this_frame: u64,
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
        let mut pack = crate::pck::Package::open(&element.join("models.pck"))?;
        let entries: HashMap<String, crate::pck::Entry> = pack
            .directory()?
            .into_iter()
            .map(|e| (crate::ecmodel::normalize(&e.name), e))
            .collect();
        Self::with_async_reader(device, format, assets, move |path| {
            let entry = entries
                .get(path)
                .ok_or_else(|| format!("missing model texture: {path}"))?;
            pack.read(entry)
        })
    }
    pub fn with_reader(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        assets: Assets,
        read: impl FnMut(&str) -> Result<Vec<u8>, String> + Send + 'static,
    ) -> Result<Self, String> {
        Self::with_reader_mode(device, format, assets, read, false)
    }

    fn with_async_reader(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        assets: Assets,
        read: impl FnMut(&str) -> Result<Vec<u8>, String> + Send + 'static,
    ) -> Result<Self, String> {
        Self::with_reader_mode(device, format, assets, read, true)
    }

    fn with_reader_mode(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        mut assets: Assets,
        read: impl FnMut(&str) -> Result<Vec<u8>, String> + Send + 'static,
        asynchronous: bool,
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
        let model_cells = build_model_cells(&assets.instances);
        let pose_pool = if assets.instances.len() >= 64 {
            PoseWorkerPool::new(pose_worker_count().saturating_sub(1))
        } else {
            PoseWorkerPool::default()
        };
        let slots = assets
            .instances
            .iter()
            .map(|i| Slot {
                draw: None,
                failed: false,
                draw_attempt_frame: u64::MAX,
                transform: crate::world_models::transform(&i.placement),
                posed: None,
                geometry_dirty: true,
                pose_stale: false,
                vertex_fog: None,
                light_cache_revision: u64::MAX,
                light_cache_night: 0,
                light_cache_valid: false,
                light_cache: None,
                visible: true,
                instanced_member: false,
            })
            .collect();
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ordinary model wrap sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Ok(Self {
            assets,
            keep_unbounded: false,
            slots,
            visible_slots: Vec::new(),
            model_cells,
            candidate_slots: Vec::new(),
            visibility_cache: HashMap::new(),
            texture_loader: TextureLoader::new(device, read, asynchronous),
            textures: HashMap::new(),
            receivers: Default::default(),
            upload_belt: wgpu::util::StagingBelt::new(1024 * 1024),
            sampler,
            format: format.remove_srgb_suffix(),
            grid: StaticGrid::default(),
            publications: LightPublications::default(),
            owners: gfx_owner::Manager::new(),
            terrain: None,
            producers: Vec::new(),
            effects: None,
            effect_trace_printed: false,
            effect_quads: Vec::new(),
            catalog: crate::gfx_catalog::Catalog::default(),
            catalog_spawns: 0,
            view: None,
            effect_distance: 0.,
            census: [0; 4],
            resident_bounds: None,
            alpha: Vec::new(),
            reported: Vec::new(),
            frustum: None,
            scratch_candidates: Vec::new(),
            scratch_failures: Vec::new(),
            pose_culling: false,
            pose_frame_index: 0,
            pose_pool,
            model_creations_this_frame: 0,
            model_texture_uploads_this_frame: 0,
            model_texture_upload_bytes_this_frame: 0,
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
    /// Recycle staging allocations after the renderer has submitted every
    /// command buffer that references them.
    pub fn recall_uploads(&mut self) {
        self.upload_belt.recall();
    }
    pub fn set_keep_unbounded(&mut self, keep: bool) {
        self.keep_unbounded = keep;
    }

    pub fn set_frustum(&mut self, frustum: Option<[[f32; 4]; 6]>) {
        // Normalize once per view rather than taking six square roots for
        // every retained model slot on every main/reflection/refraction pass.
        self.frustum = frustum.map(normalize_frustum_planes);
    }

    /// Enable expensive-pose deferral only when no secondary model view will
    /// consume objects outside the main camera frustum.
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
        self.texture_loader
            .prepend_reader(Box::new(move |path: &str| match gfx_entries.get(path) {
                Some(entry) => crate::pck::read_entry(&mut gfx_pack, entry),
                None => Err(format!("missing model texture: {path}")),
            }))?;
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
        read: impl FnMut(&str) -> Result<String, String> + 'static,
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
                self.producers.push(Producer {
                    identity,
                    valid_time: Some(effect.valid_time),
                    position: effect.position,
                    hook: None,
                    attenuation: effect.attenuation,
                    fade: if effect.attenuation { 0. } else { 1. },
                });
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
                self.producers.push(Producer {
                    identity,
                    valid_time: None,
                    position: instance.placement.position,
                    attenuation: false,
                    fade: 1.,
                    hook: record.map(|record| HookBinding {
                        instance: index,
                        record,
                        local,
                    }),
                });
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
        for (instance, slot) in self.assets.instances.iter().zip(&mut self.slots) {
            if !cutoff_residency::contains(bounds, instance.placement.position) {
                slot.draw = None;
                slot.posed = None;
                slot.geometry_dirty = true;
            }
        }
        if bounds.is_some() {
            // Draw-owned Arcs pin active/shared textures; do not keep every
            // texture and pipeline ever visited after its last draw is evicted.
            self.textures
                .retain(|_, (texture, _)| std::sync::Arc::strong_count(texture) > 1);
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
        let (x, z, radius) = self.view.unwrap_or((0., 0., -1.));
        let mut census = [0usize; 4];
        let updates: Vec<(u64, bool)> = self
            .producers
            .iter()
            .map(|producer| {
                let dx = producer.position[0] - x;
                let dz = producer.position[2] - z;
                let near = dx * dx + dz * dz <= radius * radius;
                let resident = cutoff_residency::contains(self.resident_bounds, producer.position);
                let visible = match producer.valid_time {
                    Some(mode) => crate::scene::effect_visible(mode, night),
                    None => true,
                };
                crate::effect_census::record(&mut census, near, resident, visible);
                (producer.identity, near && resident && visible)
            })
            .collect();
        self.census = census;
        for (identity, active) in updates {
            self.owners.set_active(identity, active);
        }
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
        let off = self.effect_distance <= 0.;
        let mut updates: Vec<(u64, f32)> = Vec::new();
        for producer in self.producers.iter_mut().filter(|p| p.attenuation) {
            if off {
                if producer.fade != 1. {
                    producer.fade = 1.;
                    updates.push((producer.identity, 1.));
                }
                self.counters
                    .producer_attenuation_off_skips
                    .fetch_add(1, Ordering::Relaxed);
                continue;
            }
            let target = attenuation_target(self.effect_distance, producer.position, eye);
            producer.fade = attenuation_step(producer.fade, target, delta_ms);
            updates.push((producer.identity, producer.fade));
        }
        for (identity, fade) in updates {
            self.owners.set_attenuation(identity, fade);
        }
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
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("world model update and upload"),
        });
        self.update_pass_with_encoder(
            device,
            queue,
            &mut encoder,
            frame,
            center,
            lights,
            night,
            delta_ms,
            advance,
        );
        queue.submit(Some(encoder.finish()));
        self.upload_belt.recall();
    }
    /// Renderer-owned variant: upload copies are appended to the view's command
    /// encoder and therefore share its submission with the render pass.
    pub fn update_pass_with_encoder(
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
    ) {
        if advance {
            self.model_creations_this_frame = 0;
            self.model_texture_uploads_this_frame = 0;
            self.model_texture_upload_bytes_this_frame = 0;
            // Visibility outputs are valid for one scene frame only. Keep them
            // across that frame's reflection/refraction passes, then discard them
            // before poses, residency and scene-light publications advance.
            self.visibility_cache.clear();
            // 1. Playback advances once per frame and each model is posed once.
            self.advance_poses(delta_ms, center);
            // 2. Hook-attached producers resolve their parent from those poses
            //    (0x7b2520), then publish before the grid consumes, so a light
            //    created or moved on this tick already lights this frame.
            self.resolve_attachments();
            self.apply_activation(night, delta_ms, center);
            self.owners.update(delta_ms, &mut self.publications);
            self.update_effects(device, queue, frame, delta_ms);
            self.grid.update(lights, center);
            self.publications.consume_into(&mut self.grid);
        } else {
            // Reflection/refraction reuse the current effect geometry and clocks,
            // but must bind this view's matrix, clip and water-absorption state.
            self.update_effect_frame(queue, frame);
        }
        self.draw_models(device, queue, encoder, frame, night);
        if advance {
            self.rebuild_alpha_order(center);
        }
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
        F: Fn(f32, f32) -> Option<f32> + 'static,
    {
        let broken = std::cell::Cell::new(false);
        self.terrain = Some(Box::new(move |x: f32, z: f32| {
            if broken.get() {
                return None;
            }
            let read = || height(x, z);
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(read)) {
                Ok(value) => value,
                Err(_) => {
                    broken.set(true);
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
        delta_ms: u32,
    ) {
        if !self.owners.effects_enabled() {
            self.effect_quads.clear();
            return;
        }
        // The billboards need a camera basis and `Frame` carries only the
        // view-projection, so the eye comes back out of its inverse. A frame
        // whose matrix cannot be undone is reported rather than replaced with a
        // default view: the default puts the eye at the world origin, which
        // turns every billboard away from a player standing in a waterfall and
        // looks exactly like "the map has no effects".
        let view = match crate::gfx_player::View::try_from_inverse_view_projection(
            glam::Mat4::from_cols_array_2d(&frame.matrix).inverse(),
        ) {
            Ok(view) => view,
            Err(error) => {
                self.counters
                    .effect_runtime_errors
                    .fetch_add(1, Ordering::Relaxed);
                if !self.reported.contains(&error) {
                    self.reported.push(error);
                }
                self.effect_quads.clear();
                return;
            }
        };
        // The field and the owner manager are separate places, so the sampler
        // borrows one and the pass advances the other.
        let sampler: Option<crate::gfx_player::GroundHeightQuery<'_>> = self.terrain.as_deref();
        let quads = self
            .owners
            .effect_quads_with_ground(delta_ms, &view, sampler);
        // Say once, on stderr, what the invisible pipeline is doing. Nothing in
        // the world told a user *which* stage was empty when no effect appeared:
        // the roots could be unloaded, out of radius, failed to parse, or drawing
        // off screen, and all four look identical from the outside. This costs
        // one line per run.
        if !self.effect_trace_printed {
            let status = self.owners.status();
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
                self.owners.effect_warnings().len(),
            );
            for line in self.owners.failures().iter().take(3) {
                eprintln!("World effects: load failure: {line}");
            }
            for line in self.owners.effect_failures().iter().take(3) {
                eprintln!("World effects: graph failure: {line}");
            }
            self.effect_trace_printed = true;
        }
        let Self {
            effects,
            effect_quads,
            texture_loader,
            format,
            reported,
            counters,
            ..
        } = self;
        *effect_quads = quads;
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
                Ok(draw) => *effects = Some(draw),
                Err(error) => {
                    counters
                        .effect_runtime_errors
                        .fetch_add(1, Ordering::Relaxed);
                    reported.push(format!("world effects: {error}"));
                    return;
                }
            }
        }
        let Some(draw) = effects.as_mut() else {
            return;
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
        if let Err(error) = draw.update(
            device,
            queue,
            effect_quads,
            frame.matrix,
            frame.clip_plane,
            [view.position.x, view.position.y, view.position.z, 0.],
            Some(light),
            &mut |path| texture_loader.read_bytes(path),
        ) {
            counters
                .effect_runtime_errors
                .fetch_add(1, Ordering::Relaxed);
            reported.push(format!("world effects: {error}"));
        }
    }

    /// Update only the current view's constants for already-advanced effects.
    /// Secondary views never tick particles or rebuild their world-space geometry.
    fn update_effect_frame(&mut self, queue: &wgpu::Queue, frame: Frame) {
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
        if let Err(error) = draw.update_view_frame(
            queue,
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
            self.effect_quads.clear();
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

    /// Camera displacement requested by active world GFX roots on the last
    /// advanced main view. It is consumed by the host on the next frame.
    pub fn camera_shake(&self) -> glam::Vec3 {
        self.owners.camera_shake()
    }

    /// Quads the world's animated effects produced this frame.
    /// Active dynamic GFX point lights published into the scene light grid this frame.
    pub fn dynamic_lights(&self) -> &[DynamicLight] {
        self.grid.dynamic_lights()
    }
    pub fn effect_quad_count(&self) -> usize {
        self.effect_quads.len()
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
        &self.effect_quads
    }

    /// Cached dominant linear emissive RGB colour of a loaded effect texture.
    pub fn effect_texture_emissive(&self, texture: &str) -> [f32; 3] {
        match &self.effects {
            Some(draw) => draw.texture_emissive_color(texture),
            None => [1.0, 1.0, 1.0],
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

    /// Tick every resident playback clock once and evaluate poses needed by
    /// the current view. Dynamic small batches balance models with uneven costs.
    fn advance_poses(&mut self, delta_ms: u32, eye: [f32; 3]) {
        self.pose_frame_index = self.pose_frame_index.wrapping_add(1);
        let defer_offscreen_poses = self.pose_culling
            && !self
                .producers
                .iter()
                .any(|producer| producer.hook.is_some());
        let len = self.slots.len();
        let work = PoseWork {
            assets: &self.assets.assets,
            instances: self.assets.instances.as_mut_ptr(),
            slots: self.slots.as_mut_ptr(),
            counters: &self.counters,
            bounds: self.resident_bounds,
            frustum: self.frustum,
            defer_offscreen_poses,
            delta_ms,
            eye,
            frame_index: self.pose_frame_index,
        };
        if len >= 64 && self.pose_pool.worker_count() > 0 {
            let context = &work as *const PoseWork<'_> as usize;
            self.pose_pool.run(context, len, run_pose_task);
        } else {
            for index in 0..len {
                evaluate_pose_index(&work, index);
            }
        }
    }
    /// Resolve every hook-attached producer against its parent's posed hook.
    /// A model that failed to pose, a model that does not own the named hook and
    /// a destroyed parent all surface as recorded failures instead of leaving a
    /// light attached to a stale or invented transform.
    fn resolve_attachments(&mut self) {
        let mut resolved: Vec<(u64, Result<Option<[f32; 16]>, String>)> = Vec::new();
        for producer in &self.producers {
            let Some(binding) = &producer.hook else {
                self.counters
                    .producer_unhooked_skips
                    .fetch_add(1, Ordering::Relaxed);
                continue;
            };
            let origin = format!("producer {}", producer.identity);
            let outcome = (|| -> Result<Option<[f32; 16]>, String> {
                let slot = self
                    .slots
                    .get(binding.instance)
                    .ok_or_else(|| format!("{origin}: parent slot is gone"))?;
                let parent = self
                    .assets
                    .instances
                    .get(binding.instance)
                    .ok_or_else(|| format!("{origin}: parent instance is gone"))?;
                let posed = match &slot.posed {
                    Some(Ok(posed)) => posed,
                    Some(Err(e)) => return Err(format!("{origin}: parent pose failed: {e}")),
                    None => return Err(format!("{origin}: parent has no pose")),
                };
                let asset = self
                    .assets
                    .assets
                    .get(parent.asset)
                    .ok_or_else(|| format!("{origin}: parent asset is gone"))?;
                let hook = asset.hook_matrix(&posed.pose, &binding.record.hook)?;
                let composed = model_attachment::world(hook, binding.local)?;
                Ok(Some(composed.to_cols_array()))
            })();
            resolved.push((producer.identity, outcome));
        }
        let mut detached = Vec::new();
        for (identity, outcome) in resolved {
            match outcome {
                Ok(parent) => {
                    if !self.owners.set_attachment(identity, parent) {
                        detached.push(identity);
                    }
                }
                Err(e) => {
                    self.counters
                        .effect_runtime_errors
                        .fetch_add(1, Ordering::Relaxed);
                    self.reported.push(e);
                    self.owners.remove(identity, &mut self.publications);
                    detached.push(identity);
                }
            }
        }
        // A producer whose owner is gone or whose hook cannot be resolved is
        // dropped instead of retrying against a stale parent every frame.
        self.producers.retain(|p| !detached.contains(&p.identity));
    }
    /// Upload this frame's already-evaluated poses. Runs for every pass without
    /// touching playback, producer clocks or publications.
    fn draw_models(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame: Frame,
        night: f32,
    ) {
        let bounds = self.resident_bounds;
        let frustum = self.frustum;
        let frame_index = self.pose_frame_index;
        let keep_unbounded = self.keep_unbounded;
        let visibility_key = model_visibility_key(frustum, bounds, keep_unbounded);
        let cached_visibility = self.visibility_cache.get(&visibility_key).cloned();

        // Retire only the previous pass's active list. This avoids clearing and
        // resetting every resident slot when another water plane reuses a view.
        for &slot_index in &self.visible_slots {
            let slot = &mut self.slots[slot_index];
            slot.visible = false;
            slot.instanced_member = false;
            if let Some(draw) = &slot.draw {
                draw.reset_instance_count();
            }
        }

        let Self {
            assets,
            slots,
            visible_slots,
            model_cells,
            candidate_slots,
            visibility_cache,
            texture_loader,
            textures,
            receivers,
            model_creations_this_frame,
            model_texture_uploads_this_frame,
            model_texture_upload_bytes_this_frame,
            upload_belt,
            sampler,
            format,
            grid,
            reported,
            counters,
            ..
        } = self;
        let mut upload =
            crate::model_receiver_gpu::UploadContext::new(device, encoder, upload_belt);
        visible_slots.clear();
        candidate_slots.clear();

        if cached_visibility.is_none() {
            for cell in model_cells.iter() {
                if frustum.is_some_and(|planes| !aabb_in_frustum(&planes, cell.min, cell.max)) {
                    // Preserve per-instance residency/failure effects on a cache
                    // miss even when the conservative cell rejects the group.
                    let mut culled = 0usize;
                    for &slot_index in &cell.slots {
                        let instance = &assets.instances[slot_index];
                        let slot = &mut slots[slot_index];
                        if !cutoff_residency::contains(bounds, instance.placement.position) {
                            slot.visible = false;
                            if !keep_unbounded {
                                slot.draw = None;
                                slot.posed = None;
                            }
                            counters
                                .draw_outside_bounds_skips
                                .fetch_add(1, Ordering::Relaxed);
                        } else if slot.failed {
                            slot.visible = false;
                            counters.draw_failed_skips.fetch_add(1, Ordering::Relaxed);
                        } else {
                            slot.visible = false;
                            culled += 1;
                        }
                    }
                    counters
                        .draw_frustum_cell_culls
                        .fetch_add(culled, Ordering::Relaxed);
                    continue;
                }
                candidate_slots.extend_from_slice(&cell.slots);
            }
            // Cells are spatially ordered; restore original placement order so
            // texture residency, diagnostics and alpha tie-breaks stay deterministic.
            candidate_slots.sort_unstable();
        }

        // The broad-phase cell and exact sphere tests run once for each unique
        // view frustum. A later refraction plane with identical inputs reuses
        // these survivors, but still performs its own view-dependent draw update.
        let candidates: &[usize] = match cached_visibility.as_ref() {
            Some(cached) => cached.as_slice(),
            None => candidate_slots.as_slice(),
        };
        for slot_index in candidates.iter().copied() {
            let instance = &assets.instances[slot_index];
            let slot = &mut slots[slot_index];
            if cached_visibility.is_none() {
                if !cutoff_residency::contains(bounds, instance.placement.position) {
                    slot.visible = false;
                    if !keep_unbounded {
                        slot.draw = None;
                        slot.posed = None;
                    }
                    counters
                        .draw_outside_bounds_skips
                        .fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                if slot.failed {
                    slot.visible = false;
                    counters.draw_failed_skips.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                if let Some(planes) = frustum {
                    if !sphere_in_frustum(&planes, instance.placement.position, 128.0) {
                        slot.visible = false;
                        counters.draw_frustum_culls.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                }
            } else if slot.failed {
                slot.visible = false;
                counters.draw_failed_skips.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            slot.visible = true;
            visible_slots.push(slot_index);
        }

        if cached_visibility.is_none() {
            visibility_cache.insert(visibility_key, std::sync::Arc::new(visible_slots.clone()));
        }

        // Culling is finished before any draw preparation. Keeping this second
        // walk also means a failed asset is removed from later cached passes
        // without invalidating the geometric visibility result.
        for slot_index in visible_slots.iter().copied() {
            let instance = &assets.instances[slot_index];
            let slot = &mut slots[slot_index];
            let asset = &assets.assets[instance.asset];
            if slot.draw.is_none() {
                if slot.draw_attempt_frame == frame_index
                    || *model_creations_this_frame >= MAX_NEW_MODEL_DRAWS_PER_FRAME
                {
                    continue;
                }
                slot.draw_attempt_frame = frame_index;
                *model_creations_this_frame += 1;
            }
            let outcome = draw_one(
                device,
                queue,
                frame,
                night,
                instance.placement.position,
                asset,
                slot,
                grid,
                &mut upload,
                sampler,
                *format,
                texture_loader,
                textures,
                model_texture_uploads_this_frame,
                model_texture_upload_bytes_this_frame,
                receivers,
            );
            if let Err(e) = outcome {
                counters.draw_errors.fetch_add(1, Ordering::Relaxed);
                if !is_retryable_texture_error(&e) {
                    reported.push(format!(
                        "world model {} ({}): {e}",
                        instance.placement.export_id, instance.placement.path
                    ));
                    slot.failed = true;
                }
                // Transient archive errors remain eligible for the next frame.
                slot.draw = None;
            }
        }
        // Only combine adjacent placements of the same static asset. This
        // preserves the authored opaque submission order; animated, lit-by-
        // point-light, blended and alpha-queue models retain individual draws.
        let mut cursor = 0usize;
        while cursor < visible_slots.len() {
            let leader_index = visible_slots[cursor];
            let leader_instance = &assets.instances[leader_index];
            let leader_slot = &slots[leader_index];
            if !instancing_eligible(leader_instance, leader_slot) {
                cursor += 1;
                continue;
            }
            let asset_index = leader_instance.asset;
            let fog = leader_slot.vertex_fog;
            let Some(base) = leader_slot.transform.as_ref().ok().copied() else {
                cursor += 1;
                continue;
            };
            let base_bounds = match leader_slot
                .posed
                .as_ref()
                .and_then(|result| result.as_ref().ok())
                .and_then(|posed| posed.world_bounds)
            {
                Some(bounds) => bounds,
                None => {
                    cursor += 1;
                    continue;
                }
            };
            let mut batch_bounds = vec![base_bounds];
            let end_limit = (cursor + crate::model_receiver_gpu::InstanceData::CAPACITY)
                .min(visible_slots.len());
            let mut end = cursor + 1;
            while end < end_limit {
                let member_index = visible_slots[end];
                let member_instance = &assets.instances[member_index];
                let member_slot = &slots[member_index];
                if member_instance.asset != asset_index
                    || member_slot.vertex_fog != fog
                    || !instancing_eligible(member_instance, member_slot)
                {
                    break;
                }
                let Some(member_bounds) = member_slot
                    .posed
                    .as_ref()
                    .and_then(|result| result.as_ref().ok())
                    .and_then(|posed| posed.world_bounds)
                else {
                    break;
                };
                // Require disjoint conservative world AABBs before batching.
                // Together with placement-ordered instance indices this avoids
                // changing the authored opaque order or merging overlapping
                // placements that could have equal-depth fragments.
                if batch_bounds
                    .iter()
                    .any(|bounds| !world_bounds_disjoint(*bounds, member_bounds))
                {
                    break;
                }
                batch_bounds.push(member_bounds);
                end += 1;
            }
            if end - cursor < 2 {
                cursor += 1;
                continue;
            }
            let inverse = base.inverse();
            if !inverse.is_finite() {
                cursor += 1;
                continue;
            }
            let mut instances = Vec::with_capacity(end - cursor);
            let mut valid = true;
            for &member_index in &visible_slots[cursor..end] {
                let Some(model) = slots[member_index].transform.as_ref().ok().copied() else {
                    valid = false;
                    break;
                };
                match crate::model_receiver_gpu::InstanceData::from_model(model * inverse) {
                    Ok(instance) => instances.push(instance),
                    Err(_) => {
                        valid = false;
                        break;
                    }
                }
            }
            if valid {
                let installed = slots[leader_index]
                    .draw
                    .as_ref()
                    .is_some_and(|draw| draw.set_instances_staged(&mut upload, &instances).is_ok());
                if installed {
                    for &member_index in &visible_slots[cursor + 1..end] {
                        slots[member_index].instanced_member = true;
                    }
                    cursor = end;
                    continue;
                }
            }
            cursor += 1;
        }
        drop(upload);
        upload_belt.finish();
    }
    /// Retail alpha insertion walk over this frame's alpha meshes. Ordering uses
    /// the eight transformed initial-AABB-corner distance; the per-mesh
    /// priority weights of the original insertion routine were not recovered, so
    /// they stay zero and the comparison falls through to distance.
    fn rebuild_alpha_order(&mut self, eye: [f32; 3]) {
        self.scratch_candidates.clear();
        self.scratch_failures.clear();
        // Reuse the dense list produced by draw_models; alpha ordering
        // needs only visible models and no longer scans every resident slot.
        for &slot in &self.visible_slots {
            let entry = &self.slots[slot];
            let Some(draw) = &entry.draw else {
                self.counters
                    .alpha_unready_skips
                    .fetch_add(1, Ordering::Relaxed);
                continue;
            };
            let Ok(transform) = &entry.transform else {
                self.counters
                    .alpha_unready_skips
                    .fetch_add(1, Ordering::Relaxed);
                continue;
            };
            for &mesh in draw.alpha_meshes() {
                let Some((min, max)) = draw.mesh_bounds(mesh) else {
                    self.counters
                        .alpha_missing_bounds_skips
                        .fetch_add(1, Ordering::Relaxed);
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
            self.alpha.retain(|candidate| candidate.slot != *slot);
        }
    }
    /// Include dependency failures in the UI; never count a skipped asset ready.
    /// Entries owned by the world cache, excluding live draw references.
    #[allow(dead_code)]
    pub fn residency_cache_counts(&self) -> (usize, usize) {
        (self.textures.len(), self.receivers.len())
    }
    pub fn status(&self) -> (usize, usize, usize) {
        let ready = self.slots.iter().filter(|s| s.draw.is_some()).count();
        let failed = self.slots.iter().filter(|s| s.failed).count() + self.assets.unloaded.len();
        (ready, failed, self.slots.len() + self.assets.unloaded.len())
    }

    pub fn detailed_status(&self) -> WorldModelStatus {
        if std::env::var_os("PW_MODEL_DIAGNOSTICS").is_none() {
            return WorldModelStatus::default();
        }
        let selected = self.slots.iter().filter(|s| s.visible).count();
        let drawn = self
            .slots
            .iter()
            .filter(|s| s.visible && s.draw.is_some())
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
            draw_frustum_cell_culls: self
                .counters
                .draw_frustum_cell_culls
                .load(Ordering::Relaxed),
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
        // `draw_models` already performed bounds/frustum/failure checks and
        // rebuilt this dense list for the current view. Avoid walking every
        // resident slot again in each colour pass.
        let mut last_opaque_receiver = None;
        for &slot_index in &self.visible_slots {
            let slot = &self.slots[slot_index];
            if slot.instanced_member {
                continue;
            }
            if let Some(draw) = slot.draw.as_ref() {
                if draw.instance_count() > 1 {
                    draw.draw_opaque_instanced(pass);
                    last_opaque_receiver = None;
                } else {
                    let receiver = draw.opaque_receiver_key();
                    draw.draw_opaque_with_pipeline(pass, last_opaque_receiver != Some(receiver));
                    last_opaque_receiver = Some(receiver);
                }
            }
        }
        let mut last_alpha_receiver = None;
        for candidate in &self.alpha {
            let slot = &self.slots[candidate.slot];
            if !slot.visible {
                self.counters
                    .alpha_invisible_skips
                    .fetch_add(1, Ordering::Relaxed);
                continue;
            }
            if let Some(draw) = slot.draw.as_ref() {
                if let Some(receiver) = draw.alpha_receiver_key() {
                    draw.draw_alpha_mesh_with_pipeline(
                        pass,
                        candidate.mesh,
                        last_alpha_receiver != Some(receiver),
                    );
                    last_alpha_receiver = Some(receiver);
                }
            }
        }
        // Blended effect quads last, after the opaque models and the alpha meshes,
        // with their own render-layer sort inside the draw object.
        if let Some(effects) = &self.effects {
            effects.draw(pass);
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
        if std::env::var_os("PW_MODEL_DIAGNOSTICS").is_none() {
            return AlphaStatus::default();
        }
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

const MODEL_CULL_CELL_SIZE: f32 = 256.0;
const MODEL_CULL_RADIUS: f32 = 128.0;

fn build_model_cells(instances: &[crate::world_models::Instance]) -> Vec<ModelCell> {
    let mut lookup = HashMap::<(i32, i32), usize>::new();
    let mut cells = Vec::<ModelCell>::new();
    for (slot, instance) in instances.iter().enumerate() {
        let p = instance.placement.position;
        let key = (
            (p[0] / MODEL_CULL_CELL_SIZE).floor() as i32,
            (p[2] / MODEL_CULL_CELL_SIZE).floor() as i32,
        );
        let index = *lookup.entry(key).or_insert_with(|| {
            cells.push(ModelCell {
                min: p,
                max: p,
                slots: Vec::new(),
            });
            cells.len() - 1
        });
        let cell = &mut cells[index];
        for axis in 0..3 {
            cell.min[axis] = cell.min[axis].min(p[axis]);
            cell.max[axis] = cell.max[axis].max(p[axis]);
        }
        cell.slots.push(slot);
    }
    // Match the exact per-instance sphere culling with a conservative AABB
    // superset. A cell is rejected only when even this expanded box is outside.
    for cell in &mut cells {
        for axis in 0..3 {
            cell.min[axis] -= MODEL_CULL_RADIUS;
            cell.max[axis] += MODEL_CULL_RADIUS;
        }
    }
    cells
}

fn aabb_in_frustum(planes: &[[f32; 4]; 6], min: [f32; 3], max: [f32; 3]) -> bool {
    for &[a, b, c, d] in planes {
        let p = [
            if a >= 0.0 { max[0] } else { min[0] },
            if b >= 0.0 { max[1] } else { min[1] },
            if c >= 0.0 { max[2] } else { min[2] },
        ];
        if a * p[0] + b * p[1] + c * p[2] + d < 0.0 {
            return false;
        }
    }
    true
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

/// Distance-tiered pose cadence for visible, unattached world models.
/// Playback clocks still advance every frame; only expensive skeleton/mesh
/// evaluation is staggered. Thresholds are intentionally conservative so
/// nearby and hook-dependent models retain full-rate animation.
fn is_retryable_texture_error(error: &str) -> bool {
    // Draw::with_textures includes the attempted archive path before the
    // loader's error, so the retry marker is not necessarily at byte zero.
    error.contains("retryable texture read:")
}

fn pose_worker_count() -> usize {
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(16)
    })
}

fn pose_update_deferred(position: [f32; 3], eye: [f32; 3], frame_index: u64) -> bool {
    let dx = position[0] - eye[0];
    let dy = position[1] - eye[1];
    let dz = position[2] - eye[2];
    let distance_sq = dx * dx + dy * dy + dz * dz;
    let interval = if distance_sq >= 600.0 * 600.0 {
        4
    } else if distance_sq >= 300.0 * 300.0 {
        2
    } else {
        1
    };
    interval > 1 && frame_index % interval != 0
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

fn gpu_pose_bounds(
    asset: &crate::model_asset::ModelAsset,
    pose: &crate::skeleton_pose::Pose,
) -> Option<([f32; 3], [f32; 3])> {
    let mut world_min = glam::Vec3::splat(f32::INFINITY);
    let mut world_max = glam::Vec3::splat(f32::NEG_INFINITY);
    let mut found = false;

    for skin in &asset.skins {
        let palette = match crate::skeleton_pose::palette(&skin.data, &asset.skeleton, pose) {
            Ok(palette) => palette,
            Err(error) => {
                eprintln!("GPU pose bounds unavailable for {}: {error}", skin.path);
                return None;
            }
        };
        for mesh in &skin.data.meshes {
            let rigid = match mesh.rigid_bone {
                Some(bone) => match crate::skeleton_pose::rigid_matrix(pose, bone) {
                    Ok(matrix) => Some(matrix),
                    Err(error) => {
                        eprintln!(
                            "GPU rigid pose bounds unavailable for {} mesh {}: {error}",
                            skin.path, mesh.name
                        );
                        return None;
                    }
                },
                None => None,
            };
            let mut min = glam::Vec3::splat(f32::INFINITY);
            let mut max = glam::Vec3::splat(f32::NEG_INFINITY);

            for vertex in &mesh.vertices {
                if rigid.is_none() && crate::model_asset::has_nonfinite_weights(vertex) {
                    continue;
                }
                if rigid.is_none() {
                    let implicit = 1.0 - vertex.weights[0] - vertex.weights[1] - vertex.weights[2];
                    // The union of per-bone transformed AABBs contains every
                    // weighted point when the four native weights are convex.
                    if !implicit.is_finite()
                        || implicit < 0.0
                        || vertex.weights[..3].iter().any(|w| *w < 0.0 || *w > 1.0)
                    {
                        return None;
                    }
                }
                let position = glam::Vec3::from_array(vertex.position);
                if !position.is_finite() {
                    return None;
                }
                min = min.min(position);
                max = max.max(position);
            }

            if !min.is_finite() || !max.is_finite() {
                continue;
            }

            if let Some(matrix) = rigid {
                if !matrix.is_finite() {
                    return None;
                }
                for x in [min.x, max.x] {
                    for y in [min.y, max.y] {
                        for z in [min.z, max.z] {
                            let point = matrix.transform_point3(glam::Vec3::new(x, y, z));
                            if !point.is_finite() {
                                return None;
                            }
                            world_min = world_min.min(point);
                            world_max = world_max.max(point);
                            found = true;
                        }
                    }
                }
            } else {
                for matrix in &palette {
                    if !matrix.is_finite() {
                        return None;
                    }
                    for x in [min.x, max.x] {
                        for y in [min.y, max.y] {
                            for z in [min.z, max.z] {
                                let point = matrix.transform_point3(glam::Vec3::new(x, y, z));
                                if !point.is_finite() {
                                    return None;
                                }
                                world_min = world_min.min(point);
                                world_max = world_max.max(point);
                                found = true;
                            }
                        }
                    }
                }
            }
        }
    }

    found.then_some((world_min.to_array(), world_max.to_array()))
}
fn world_bounds_disjoint(a: ([f32; 3], [f32; 3]), b: ([f32; 3], [f32; 3])) -> bool {
    (0..3).any(|axis| a.1[axis] + 1.0e-3 < b.0[axis] || b.1[axis] + 1.0e-3 < a.0[axis])
}

fn instancing_eligible(instance: &crate::world_models::Instance, slot: &Slot) -> bool {
    if instance.action.is_some()
        || instance.playback.is_err()
        || !slot.light_cache_valid
        || slot.light_cache.is_some()
        || !slot.transform.as_ref().is_ok_and(|matrix| {
            let determinant = matrix.determinant();
            matrix.is_finite() && determinant.is_finite() && determinant.abs() > 1.0e-8
        })
    {
        return false;
    }
    let Some(Ok(posed)) = &slot.posed else {
        return false;
    };
    posed.sample.is_none() && slot.draw.as_ref().is_some_and(Draw::supports_instancing)
}

/// Upload one slot's already-evaluated pose. Split out of `World::draw_models`
/// so the alpha-order snapshot and the attachment parent are read from the same
/// pose the pass draws.
#[allow(clippy::too_many_arguments)]
fn draw_one(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    frame: Frame,
    night: f32,
    position: [f32; 3],
    asset: &crate::model_asset::ModelAsset,
    slot: &mut Slot,
    grid: &StaticGrid,
    upload: &mut crate::model_receiver_gpu::UploadContext<'_>,
    sampler: &wgpu::Sampler,
    format: wgpu::TextureFormat,
    texture_loader: &mut TextureLoader,
    textures: &mut HashMap<
        String,
        (
            std::sync::Arc<crate::model_texture_gpu::TrackedTexture>,
            bool,
        ),
    >,
    texture_upload_count: &mut usize,
    texture_upload_bytes: &mut u64,
    receivers: &mut crate::model_draw_gpu::ReceiverCache,
) -> Result<(), String> {
    let posed = match &slot.posed {
        Some(Ok(posed)) => posed,
        Some(Err(e)) => return Err(e.clone()),
        None => return Err("model has no pose for this pass".into()),
    };
    let mut f = frame;
    let revision = grid.revision();
    let night_bits = night.to_bits();
    if !slot.light_cache_valid
        || slot.light_cache_revision != revision
        || slot.light_cache_night != night_bits
    {
        slot.light_cache = grid.query(position, night);
        slot.light_cache_revision = revision;
        slot.light_cache_night = night_bits;
        slot.light_cache_valid = true;
    }
    let point = slot.light_cache.clone();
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
        f.attenuation = point.stored_attenuation;
    }
    if let Some(draw) = &mut slot.draw {
        if slot.geometry_dirty || slot.vertex_fog != Some(f.vertex_fog) {
            draw.update_posed_staged(upload, asset, &posed.meshes, f)?;
            slot.geometry_dirty = false;
            slot.vertex_fog = Some(f.vertex_fog);
        } else {
            draw.update_constants_staged(upload, asset, f)?;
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
            let decoded = texture_loader.read_decoded(path)?;
            let bytes = decoded.gpu_bytes();
            if *texture_upload_count >= MAX_MODEL_TEXTURE_UPLOADS_PER_FRAME
                || (*texture_upload_count > 0
                    && texture_upload_bytes.saturating_add(bytes)
                        > MAX_MODEL_TEXTURE_UPLOAD_BYTES_PER_FRAME)
            {
                texture_loader.put_back(path, decoded);
                return Err("retryable texture read: GPU upload budget reached".into());
            }
            let (texture, alpha) =
                crate::model_texture_gpu::upload_decoded(device, queue, decoded)?;
            *texture_upload_count += 1;
            *texture_upload_bytes = texture_upload_bytes.saturating_add(bytes);
            let texture = std::sync::Arc::new(texture);
            textures.insert(path.into(), (texture.clone(), alpha));
            Ok((texture, alpha))
        },
    )?;
    created.update_posed_staged(upload, asset, &posed.meshes, f)?;
    slot.geometry_dirty = false;
    slot.vertex_fog = Some(f.vertex_fog);
    slot.draw = Some(created);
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
    fn path_prefixed_transient_texture_failures_remain_retryable() {
        assert!(is_retryable_texture_error(
            "textures\u{2f}tree.dds: retryable texture read: temporary I/O failure"
        ));
        assert!(!is_retryable_texture_error(
            "textures/tree.dds: missing model texture: textures/tree.dds"
        ));
    }

    unsafe fn count_pose_index(context: usize, index: usize) {
        let counts = unsafe { &*(context as *const Vec<std::sync::atomic::AtomicUsize>) };
        counts[index].fetch_add(1, Ordering::Relaxed);
    }

    #[test]
    fn persistent_pose_workers_claim_each_index_once_across_frames() {
        let counts = (0..129)
            .map(|_| std::sync::atomic::AtomicUsize::new(0))
            .collect::<Vec<_>>();
        let pool = PoseWorkerPool::new(3);
        let context = &counts as *const _ as usize;
        for _ in 0..3 {
            for count in &counts {
                count.store(0, Ordering::Relaxed);
            }
            pool.run(context, counts.len(), count_pose_index);
            assert!(counts
                .iter()
                .all(|count| count.load(Ordering::Relaxed) == 1));
        }
    }

    #[test]
    fn model_visibility_cache_key_distinguishes_each_view_input() {
        let planes = [
            [1.0, 0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, -1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, -1.0, 1.0],
        ];
        let bounds = Some([-100.0, 100.0, -200.0, 200.0]);
        let main = model_visibility_key(Some(planes), bounds, false);
        assert_eq!(main, model_visibility_key(Some(planes), bounds, false));

        let mut reflected_planes = planes;
        reflected_planes[0][3] += 0.25;
        assert_ne!(
            main,
            model_visibility_key(Some(reflected_planes), bounds, false),
            "reflection frusta must keep their own visibility output"
        );
        assert_ne!(
            main,
            model_visibility_key(Some(planes), Some([-90.0, 100.0, -200.0, 200.0]), false),
            "resident bounds are part of the cache key"
        );
        assert_ne!(
            main,
            model_visibility_key(Some(planes), bounds, true),
            "unbounded residency policy changes culling side effects"
        );
        assert_ne!(
            main,
            model_visibility_key(None, bounds, false),
            "an uncullled view cannot reuse a frustum-cull result"
        );
    }

    #[test]
    fn conservative_model_cell_frustum_rejects_only_outside_boxes() {
        let planes = [
            [1.0, 0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 10.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 10.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0, 10.0],
        ];
        assert!(aabb_in_frustum(&planes, [1.0; 3], [2.0; 3]));
        assert!(!aabb_in_frustum(
            &planes,
            [-4.0, 1.0, 1.0],
            [-2.0, 2.0, 2.0]
        ));
        // Touching a plane remains visible, matching the sphere test's >= boundary.
        assert!(aabb_in_frustum(&planes, [0.0, 1.0, 1.0], [1.0, 2.0, 2.0]));
    }

    #[test]
    fn distant_pose_cadence_keeps_near_models_full_rate() {
        assert!(!pose_update_deferred([299.0, 0.0, 0.0], [0.0; 3], 1));
        assert!(pose_update_deferred([300.0, 0.0, 0.0], [0.0; 3], 1));
        assert!(!pose_update_deferred([300.0, 0.0, 0.0], [0.0; 3], 2));
        assert!(pose_update_deferred([600.0, 0.0, 0.0], [0.0; 3], 2));
        assert!(!pose_update_deferred([600.0, 0.0, 0.0], [0.0; 3], 4));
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
