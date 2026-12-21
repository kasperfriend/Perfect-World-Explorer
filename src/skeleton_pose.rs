//! Traced ordinary, unscaled A3D bone palette construction.
//! 0x7b4b63 builds a local matrix from sampled quaternion/position;
//! 0x7b4dc9 accumulates it through the parent. 0x79269c / 0x7926d2
//! combine inverse bind, bone transform and model transform before transpose.
//! Reflection flags, scale controllers and constrained joints fail explicitly.
use crate::{animation::BoneTrack, skeleton::Skeleton, skin::Skin};
use glam::{Mat4, Quat, Vec3};
#[cfg(test)]
mod allocation_probe {
    use std::{
        alloc::{GlobalAlloc, Layout, System},
        cell::Cell,
        sync::atomic::{AtomicUsize, Ordering},
    };

    thread_local! {
        static TRACKING: Cell<bool> = const { Cell::new(false) };
    }
    static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

    struct CountingSystem;

    #[global_allocator]
    static TEST_ALLOCATOR: CountingSystem = CountingSystem;

    fn record_allocation() {
        if TRACKING.try_with(Cell::get).unwrap_or(false) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
    }

    unsafe impl GlobalAlloc for CountingSystem {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let result = unsafe { System.alloc(layout) };
            record_allocation();
            result
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            let result = unsafe { System.alloc_zeroed(layout) };
            record_allocation();
            result
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
            let result = unsafe { System.realloc(ptr, layout, size) };
            record_allocation();
            result
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) };
        }
    }

    /// Count allocations on the calling thread only; unrelated parallel tests
    /// cannot contaminate the measurement.
    pub fn count_allocations(operation: impl FnOnce()) -> usize {
        ALLOCATIONS.store(0, Ordering::Relaxed);
        TRACKING.with(|tracking| tracking.set(true));
        operation();
        TRACKING.with(|tracking| tracking.set(false));
        ALLOCATIONS.load(Ordering::Relaxed)
    }
}

use std::{cell::RefCell, collections::VecDeque, sync::Arc};

/// Immutable execution plan for one skeleton and one animation action.
/// This turns every subsequent frame into a tight track-sampling pass followed
/// by a linear walk over a prevalidated parent-before-child order.
/// Packed immutable keyframe source for the GPU animation sampling pass.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuAnimationKey {
    pub frame: f32,
    pub padding: [f32; 3],
    pub value: [f32; 4],
}

/// One animated bone's position and rotation ranges inside a packed clip.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuAnimationTrack {
    pub bone: u32,
    pub position_offset: u32,
    pub position_count: u32,
    pub rotation_offset: u32,
    pub rotation_count: u32,
    pub position_fps: f32,
    pub rotation_fps: f32,
    pub padding: u32,
}

/// Action keyframes are packed once when a Pose changes action, then reused by
/// every retained SKI palette and every frame. Only sample_seconds changes.
#[derive(Clone, Debug)]
pub struct GpuAnimationClip {
    pub keys: Arc<Vec<GpuAnimationKey>>,
    pub tracks: Arc<Vec<GpuAnimationTrack>>,
    /// Content identity independent of the Pose that packed this action. Actors
    /// using one asset/action can therefore share the same GPU upload.
    pub content_key: u64,
    pub action_key: u64,
}

impl GpuAnimationClip {
    fn pack(
        tracks: &[BoneTrack],
        track_bones: &[usize],
        action_key: u64,
    ) -> Result<Option<Arc<Self>>, String> {
        if tracks.is_empty() {
            return Ok(None);
        }
        if tracks.len() != track_bones.len() {
            return Err("GPU animation track-to-bone map changed size".into());
        }
        let total_keys = tracks.iter().try_fold(0usize, |total, track| {
            total
                .checked_add(track.position.keys.len())
                .and_then(|value| value.checked_add(track.rotation.keys.len()))
                .ok_or("GPU animation key count overflow")
        })?;
        let mut keys = Vec::with_capacity(total_keys);
        let mut packed_tracks = Vec::with_capacity(tracks.len());
        for (track, &bone) in tracks.iter().zip(track_bones) {
            if track.position.keys.is_empty()
                || track.position.frames.len() != track.position.keys.len()
                || track.position.fps <= 0
                || track
                    .position
                    .frames
                    .windows(2)
                    .any(|pair| pair[0] >= pair[1])
                || track.rotation.keys.is_empty()
                || track.rotation.frames.len() != track.rotation.keys.len()
                || track.rotation.fps <= 0
                || track
                    .rotation
                    .frames
                    .windows(2)
                    .any(|pair| pair[0] >= pair[1])
            {
                return Err("GPU animation contains an empty or invalid channel".into());
            }
            let position_offset = u32::try_from(keys.len())
                .map_err(|_| "GPU animation position key offset exceeds u32")?;
            for (&frame, &value) in track.position.frames.iter().zip(&track.position.keys) {
                if !frame.is_finite() || value.iter().any(|value| !value.is_finite()) {
                    return Err("GPU animation position key is nonfinite".into());
                }
                keys.push(GpuAnimationKey {
                    frame,
                    padding: [0.0; 3],
                    value: [value[0], value[1], value[2], 0.0],
                });
            }
            let rotation_offset = u32::try_from(keys.len())
                .map_err(|_| "GPU animation rotation key offset exceeds u32")?;
            for (&frame, &value) in track.rotation.frames.iter().zip(&track.rotation.keys) {
                let length_squared = value
                    .iter()
                    .map(|component| component * component)
                    .sum::<f32>();
                if !frame.is_finite()
                    || value.iter().any(|component| !component.is_finite())
                    || !length_squared.is_finite()
                    || length_squared <= 1.0e-12
                {
                    return Err("GPU animation rotation key is invalid".into());
                }
                keys.push(GpuAnimationKey {
                    frame,
                    padding: [0.0; 3],
                    value,
                });
            }
            packed_tracks.push(GpuAnimationTrack {
                bone: u32::try_from(bone).map_err(|_| "GPU animation bone index exceeds u32")?,
                position_offset,
                position_count: u32::try_from(track.position.keys.len())
                    .map_err(|_| "GPU animation position track exceeds u32")?,
                rotation_offset,
                rotation_count: u32::try_from(track.rotation.keys.len())
                    .map_err(|_| "GPU animation rotation track exceeds u32")?,
                position_fps: track.position.fps as f32,
                rotation_fps: track.rotation.fps as f32,
                padding: 0,
            });
        }
        if keys.is_empty() || packed_tracks.is_empty() {
            return Ok(None);
        }
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        bytemuck::cast_slice::<GpuAnimationKey, u8>(&keys).hash(&mut hasher);
        bytemuck::cast_slice::<GpuAnimationTrack, u8>(&packed_tracks).hash(&mut hasher);
        let content_key = hasher.finish();
        Ok(Some(Arc::new(Self {
            keys: Arc::new(keys),
            tracks: Arc::new(packed_tracks),
            content_key,
            action_key,
        })))
    }
}

struct CompiledPosePlan {
    track_bones: Vec<usize>,
    bind_local: Vec<Mat4>,
    initial: Arc<Vec<Mat4>>,
    parents: Arc<Vec<i32>>,
    order: Vec<usize>,
}

fn compile_pose_plan(s: &Skeleton, tracks: &[BoneTrack]) -> Result<CompiledPosePlan, String> {
    if s.bones.iter().any(|bone| bone.flags > 1) || s.joints.iter().any(|joint| joint.class != 15) {
        return Err(
            "scale/constraint bone controller or non-animation joint is unsupported".into(),
        );
    }

    let count = s.bones.len();
    let mut track_bones = Vec::with_capacity(tracks.len());
    let mut assigned = vec![false; count];
    for track in tracks {
        let joint = usize::try_from(track.id)
            .ok()
            .and_then(|index| s.joints.get(index))
            .ok_or("track references an invalid joint")?;
        let bone = usize::try_from(joint.child)
            .ok()
            .filter(|&index| index < count)
            .ok_or("joint references an invalid child bone")?;
        if std::mem::replace(&mut assigned[bone], true) {
            return Err("multiple sampled joints target one bone".into());
        }
        track_bones.push(bone);
    }

    let mut bind_local = Vec::with_capacity(count);
    let mut initial = Vec::with_capacity(count);
    let mut parents = Vec::with_capacity(count);
    let mut children = vec![Vec::new(); count];
    let mut queue = VecDeque::with_capacity(count);
    for (index, bone) in s.bones.iter().enumerate() {
        let local = Mat4::from_cols_array(&bone.relative);
        let inverse_bind = Mat4::from_cols_array(&bone.initial);
        if !local.is_finite() || !inverse_bind.is_finite() {
            return Err("nonfinite bone matrix".into());
        }
        bind_local.push(local);
        initial.push(inverse_bind);
        if bone.parent == -1 {
            parents.push(-1);
            queue.push_back(index);
        } else {
            let parent = usize::try_from(bone.parent)
                .ok()
                .filter(|&parent| parent < count && parent != index)
                .ok_or("invalid pose hierarchy")?;
            parents.push(bone.parent);
            children[parent].push(index);
        }
    }

    let mut order = Vec::with_capacity(count);
    while let Some(index) = queue.pop_front() {
        order.push(index);
        queue.extend(children[index].iter().copied());
    }
    if order.len() != count {
        return Err("cyclic pose hierarchy".into());
    }

    Ok(CompiledPosePlan {
        track_bones,
        bind_local,
        initial: Arc::new(initial),
        parents: Arc::new(parents),
        order,
    })
}

pub struct Pose {
    pub absolute: Vec<Mat4>,
    pub skin: Vec<Mat4>,
    pub model: Mat4,
    /// Evaluated local transforms, retained across frames.
    local: Arc<Vec<Mat4>>,
    /// Compiled immutable rig/action data. The hierarchy, inverse-bind matrices
    /// and joint-to-bone mapping are resolved once per skeleton/action pair.
    plan: Option<CompiledPosePlan>,
    plan_key: Option<(u64, u64)>,
    /// Per-track keyframe interval cursors, retained while the action is stable.
    track_cursors: Vec<(usize, usize)>,
    /// Per-rig SKI palettes. The World clears the previous frame's posed-mesh
    /// descriptors before rebuilding, letting Arc::make_mut reuse each vector.
    palette_cache: RefCell<Vec<Arc<Vec<Mat4>>>>,
    /// Immutable v9 SKI bone-name remaps are resolved once per skin, not on
    /// every animation frame while refreshing the palette.
    palette_indices_cache: RefCell<Vec<Option<Vec<usize>>>>,
    /// GPU remaps are cached as u32 so the storage buffer can be reused per SKI.
    gpu_palette_indices_cache: RefCell<Vec<Option<Arc<Vec<u32>>>>>,
    /// Immutable GPU keyframe stream for the active action; reused between frames.
    gpu_animation: Option<Arc<GpuAnimationClip>>,
    gpu_animation_seconds: f32,
}

impl Default for Pose {
    fn default() -> Self {
        Self {
            absolute: Vec::new(),
            skin: Vec::new(),
            model: Mat4::IDENTITY,
            local: Arc::new(Vec::new()),
            plan: None,
            plan_key: None,
            track_cursors: Vec::new(),
            palette_cache: RefCell::new(Vec::new()),
            palette_indices_cache: RefCell::new(Vec::new()),
            gpu_palette_indices_cache: RefCell::new(Vec::new()),
            gpu_animation: None,
            gpu_animation_seconds: 0.0,
        }
    }
}

impl Pose {
    /// Local sampled bone transforms, excluding the actor's world placement.
    /// Equal local palettes can share one instanced draw across placements.
    pub fn local_matrices(&self) -> &[Mat4] {
        &self.local
    }

    pub fn has_cpu_composed_matrices(&self) -> bool {
        self.skin.len() == self.local.len() && self.absolute.len() == self.local.len()
    }
}

pub fn evaluate(
    s: &Skeleton,
    tracks: &[BoneTrack],
    seconds: f32,
    model: Mat4,
) -> Result<Pose, String> {
    let mut pose = Pose::default();
    evaluate_into(s, tracks, seconds, model, &mut pose)?;
    Ok(pose)
}

/// Evaluate with a retained, compiled skeleton/action plan. The first use of
/// an action validates and builds its hierarchy order; ordinary display frames
/// then avoid rechecking parent topology, remapping every track ID, rebuilding
/// child adjacency, and copying inverse-bind matrices.
pub fn evaluate_into(
    s: &Skeleton,
    tracks: &[BoneTrack],
    seconds: f32,
    model: Mat4,
    pose: &mut Pose,
) -> Result<(), String> {
    evaluate_into_mode(
        s,
        track_list_action_key(tracks),
        tracks,
        seconds,
        model,
        pose,
        true,
    )
}

/// Stable action-specific path used by retained model assets. The action index is
/// supplied by the asset, so no per-frame track-ID comparison or slice hashing is needed.
pub(crate) fn evaluate_action_into(
    s: &Skeleton,
    action: usize,
    tracks: &[BoneTrack],
    seconds: f32,
    model: Mat4,
    pose: &mut Pose,
) -> Result<(), String> {
    evaluate_into_mode(s, action_key(action), tracks, seconds, model, pose, true)
}

pub(crate) fn evaluate_gpu_action_into(
    s: &Skeleton,
    action: usize,
    tracks: &[BoneTrack],
    seconds: f32,
    model: Mat4,
    pose: &mut Pose,
) -> Result<(), String> {
    evaluate_into_mode(s, action_key(action), tracks, seconds, model, pose, false)
}

fn action_key(action: usize) -> u64 {
    (action as u64).wrapping_add(1)
}

fn track_list_action_key(tracks: &[BoneTrack]) -> u64 {
    // Retained compatibility for APIs that receive a transient track slice
    // rather than an owning ModelAsset action index.
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for track in tracks {
        hash ^= track.id as u32 as u64;
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash ^ (tracks.len() as u64).rotate_left(32) ^ (1u64 << 63)
}

/// Sample local animation channels for GPU hierarchy evaluation. CPU absolute
/// and inverse-bind matrices are deliberately left untouched; hook consumers
/// must use evaluate_into instead.
pub fn evaluate_gpu_into(
    s: &Skeleton,
    tracks: &[BoneTrack],
    seconds: f32,
    model: Mat4,
    pose: &mut Pose,
) -> Result<(), String> {
    evaluate_into_mode(
        s,
        track_list_action_key(tracks),
        tracks,
        seconds,
        model,
        pose,
        false,
    )
}

fn evaluate_into_mode(
    s: &Skeleton,
    action_key: u64,
    tracks: &[BoneTrack],
    seconds: f32,
    model: Mat4,
    pose: &mut Pose,
    compose_cpu: bool,
) -> Result<(), String> {
    if !seconds.is_finite() || !model.is_finite() {
        return Err("nonfinite pose input".into());
    }

    // Parsed skeleton generations survive address reuse and asset reloads.
    // Owning model assets supply a stable action index instead of rescanning tracks.
    let key = (s.asset_generation, action_key);
    if pose.plan_key != Some(key) {
        let skeleton_changed =
            pose.plan_key.map(|(generation, _)| generation) != Some(s.asset_generation);
        let compiled = compile_pose_plan(s, tracks)?;
        if skeleton_changed {
            pose.palette_cache.get_mut().clear();
            pose.palette_indices_cache.get_mut().clear();
            pose.gpu_palette_indices_cache.get_mut().clear();
        }
        // Bind transforms are the default for joints without an animation
        // channel. Initialize them once per action change, not once per frame:
        // every channel below writes a complete local transform each sample.
        pose.local = Arc::new(compiled.bind_local.clone());
        pose.plan = Some(compiled);
        pose.plan_key = Some(key);
        pose.track_cursors.clear();
        pose.gpu_animation = None;
    }
    let plan = pose.plan.as_ref().ok_or("compiled pose plan is missing")?;
    if plan.track_bones.len() != tracks.len() || plan.bind_local.len() != s.bones.len() {
        return Err("compiled pose plan no longer matches its source".into());
    }

    pose.model = model;
    if !compose_cpu {
        // The render path does not interpolate channels on the CPU. It retains
        // this packed action stream and only updates the scalar sample time.
        if pose.gpu_animation.is_none() && !tracks.is_empty() {
            pose.gpu_animation = GpuAnimationClip::pack(tracks, &plan.track_bones, action_key)?;
        }
        pose.gpu_animation_seconds = seconds;
        pose.absolute.clear();
        pose.skin.clear();
        return Ok(());
    }

    pose.gpu_animation = None;
    // CPU consumers (hooks, effects and previews) retain the exact reference
    // sampling path. The ordinary retained renderer uses the GPU clip above.
    pose.track_cursors.resize(tracks.len(), (0, 0));
    let local = Arc::make_mut(&mut pose.local);
    for ((track, &bone), cursors) in tracks
        .iter()
        .zip(&plan.track_bones)
        .zip(pose.track_cursors.iter_mut())
    {
        let position = track
            .position
            .sample_from_cursor(seconds, &mut cursors.0)
            .ok_or("missing/nonfinite position track")?;
        let rotation = track
            .rotation
            .sample_from_cursor(seconds, &mut cursors.1)
            .ok_or("missing/nonfinite rotation track")?;
        local[bone] =
            Mat4::from_rotation_translation(Quat::from_array(rotation), Vec3::from_array(position));
    }
    pose.absolute.resize(plan.order.len(), Mat4::IDENTITY);
    pose.skin.resize(plan.order.len(), Mat4::IDENTITY);
    for &index in &plan.order {
        let local = pose.local[index];
        let parent = plan.parents[index];
        let absolute = if parent >= 0 {
            pose.absolute[parent as usize] * local
        } else {
            model * local
        };
        let skin = absolute * plan.initial[index];
        debug_assert!(absolute.is_finite() && skin.is_finite());
        pose.absolute[index] = absolute;
        pose.skin[index] = skin;
    }
    Ok(())
}
/// Immutable skeleton inputs consumed by the GPU hierarchy pass.
#[derive(Clone)]
pub struct GpuPoseHierarchy {
    pub local: Arc<Vec<Mat4>>,
    pub parents: Arc<Vec<i32>>,
    pub inverse_bind: Arc<Vec<Mat4>>,
    pub model: Mat4,
    pub animation: Option<Arc<GpuAnimationClip>>,
    pub animation_seconds: f32,
}

/// Build a per-SKI joint map once, including the virtual model matrix slot.
/// v9 SKIs use name-based remapping; earlier formats use skeleton order.
pub fn gpu_hierarchy_for_skin(
    pose: &Pose,
    skin: &Skin,
    skeleton: &Skeleton,
    skin_index: usize,
) -> Result<(GpuPoseHierarchy, Arc<Vec<u32>>), String> {
    let plan = pose
        .plan
        .as_ref()
        .ok_or("GPU pose has no compiled hierarchy")?;
    if plan.parents.len() != skeleton.bones.len()
        || plan.initial.len() != skeleton.bones.len()
        || pose.local.len() != skeleton.bones.len()
        || !pose.model.is_finite()
    {
        return Err("GPU pose hierarchy does not match its skeleton".into());
    }
    let mut cache = pose.gpu_palette_indices_cache.borrow_mut();
    cache.resize_with(skin_index + 1, || None);
    if cache[skin_index].is_none() {
        let bones = if skin.version >= 9 {
            palette_indices(skin, skeleton)?
        } else {
            (0..skeleton.bones.len()).collect()
        };
        let mut remap = Vec::with_capacity(bones.len() + 1);
        for bone in bones {
            remap.push(u32::try_from(bone).map_err(|_| "skeleton exceeds GPU bone index range")?);
        }
        remap.push(
            u32::try_from(skeleton.bones.len())
                .map_err(|_| "skeleton exceeds GPU bone index range")?,
        );
        cache[skin_index] = Some(Arc::new(remap));
    }
    Ok((
        GpuPoseHierarchy {
            local: pose.local.clone(),
            parents: plan.parents.clone(),
            inverse_bind: plan.initial.clone(),
            model: pose.model,
            animation: pose.gpu_animation.clone(),
            animation_seconds: pose.gpu_animation_seconds,
        },
        cache[skin_index]
            .as_ref()
            .ok_or("GPU skin remap cache was not initialized")?
            .clone(),
    ))
}

/// Rigid mesh bone IDs address the skeleton blend array directly, including
/// its final virtual/model slot. Unlike weighted v9 vertices they are NOT
/// remapped through SKI bone names (retail 0x7a7158 -> 0x792969).
pub fn rigid_matrix(pose: &Pose, bone: i32) -> Result<Mat4, String> {
    let bone = usize::try_from(bone).map_err(|_| "negative rigid bone index")?;
    let matrix = if bone == pose.skin.len() {
        pose.model
    } else {
        *pose.skin.get(bone).ok_or("rigid bone index out of range")?
    };
    if !matrix.is_finite() {
        return Err("nonfinite rigid matrix".into());
    }
    Ok(matrix)
}

/// Resolve a version-9 skin's names to skeleton indices. Earlier SKI
/// versions use the skeleton's native order and need no remap table.
pub(crate) fn palette_indices(skin: &Skin, skeleton: &Skeleton) -> Result<Vec<usize>, String> {
    if skin.version < 9 {
        return Ok(Vec::new());
    }
    skin.bones
        .iter()
        .enumerate()
        .map(|(slot, name)| {
            if skeleton
                .bones
                .get(slot)
                .is_some_and(|bone| bone.name == *name)
            {
                Ok(slot)
            } else {
                skeleton
                    .bones
                    .iter()
                    .position(|bone| bone.name == *name)
                    .ok_or_else(|| format!("skin bone not found in skeleton: {name}"))
            }
        })
        .collect()
}

/// Fill a palette using a pre-resolved skin-to-skeleton map. The output vector
/// is caller-owned so a resident rig can reuse its allocation every frame.
fn palette_into_mapped(
    skin: &Skin,
    skeleton: &Skeleton,
    pose: &Pose,
    indices: &[usize],
    matrices: &mut Vec<Mat4>,
) -> Result<(), String> {
    if pose.skin.len() != skeleton.bones.len() {
        return Err("pose/skeleton mismatch".into());
    }
    matrices.clear();
    if skin.version >= 9 {
        if indices.len() != skin.bones.len() {
            return Err("cached skin bone remap changed size".into());
        }
        matrices.reserve(indices.len() + 1);
        for &index in indices {
            matrices.push(
                *pose
                    .skin
                    .get(index)
                    .ok_or("cached skin bone remap is invalid")?,
            );
        }
    } else {
        matrices.reserve(pose.skin.len() + 1);
        matrices.extend_from_slice(&pose.skin);
    }
    matrices.push(pose.model);
    Ok(())
}

/// Fill a skin-specific palette for one-shot consumers.
pub fn palette_into(
    skin: &Skin,
    skeleton: &Skeleton,
    pose: &Pose,
    matrices: &mut Vec<Mat4>,
) -> Result<(), String> {
    let indices = palette_indices(skin, skeleton)?;
    palette_into_mapped(skin, skeleton, pose, &indices, matrices)
}

/// Return a shared, cached palette for one SKI. The v9 name remap is retained
/// per rig, avoiding repeated linear bone-name searches every animation frame.
/// In the normal world update prior PosedMesh references are dropped first, so
/// Arc::make_mut reuses the palette allocation.
pub fn cached_palette(
    pose: &Pose,
    skin: &Skin,
    skeleton: &Skeleton,
    skin_index: usize,
) -> Result<Arc<Vec<Mat4>>, String> {
    let mut mappings = pose.palette_indices_cache.borrow_mut();
    mappings.resize_with(skin_index + 1, || None);
    if mappings[skin_index].is_none() {
        mappings[skin_index] = Some(palette_indices(skin, skeleton)?);
    }
    let indices = mappings[skin_index].as_deref().unwrap_or(&[]);

    let mut cache = pose.palette_cache.borrow_mut();
    cache.resize_with(skin_index + 1, || Arc::new(Vec::new()));
    palette_into_mapped(
        skin,
        skeleton,
        pose,
        indices,
        Arc::make_mut(&mut cache[skin_index]),
    )?;
    Ok(cache[skin_index].clone())
}

/// Allocate a standalone palette for one-shot consumers.
pub fn palette(skin: &Skin, skeleton: &Skeleton, pose: &Pose) -> Result<Vec<Mat4>, String> {
    let mut matrices = Vec::new();
    palette_into(skin, skeleton, pose, &mut matrices)?;
    Ok(matrices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        animation::KeyTrack,
        skeleton::{Bone, Joint},
    };
    fn skeleton() -> Skeleton {
        let bone = |name: &str, parent, position: f32, inverse: f32| Bone {
            name: name.into(),
            flags: 0,
            parent,
            first_joint: 0,
            relative: Mat4::from_translation(Vec3::X * position).to_cols_array(),
            initial: Mat4::from_translation(Vec3::X * inverse).to_cols_array(),
            children: Vec::new(),
        };
        Skeleton {
            asset_generation: crate::skeleton::next_asset_generation(),
            version: 6,
            start: 0,
            end: 1,
            fps: 30,
            bones: vec![bone("child", 1, 2., -5.), bone("root", -1, 3., -3.)],
            joints: vec![
                Joint {
                    class: 15,
                    name: "root joint".into(),
                    parent: -1,
                    child: 1,
                    sibling: -1,
                },
                Joint {
                    class: 15,
                    name: "child joint".into(),
                    parent: 1,
                    child: 0,
                    sibling: -1,
                },
            ],
            hooks: Vec::new(),
            embedded_tracks: Vec::new(),
        }
    }
    fn track(id: i32, x: f32) -> BoneTrack {
        BoneTrack {
            id,
            position: KeyTrack {
                fps: 30,
                keys: vec![[x, 0., 0.]],
                frames: vec![0.],
                length_ms: 0,
                compression: 0,
            },
            rotation: KeyTrack {
                fps: 30,
                keys: vec![[0., 0., 0., 1.]],
                frames: vec![0.],
                length_ms: 0,
                compression: 0,
            },
        }
    }
    #[test]
    fn packed_action_content_key_is_stable_across_pose_action_indices() {
        let tracks = [track(1, 5.0)];
        let bones = [1usize];
        let first = GpuAnimationClip::pack(&tracks, &bones, 3).unwrap().unwrap();
        let second = GpuAnimationClip::pack(&tracks, &bones, 91)
            .unwrap()
            .unwrap();
        assert_ne!(first.action_key, second.action_key);
        assert_eq!(first.content_key, second.content_key);
        assert_eq!(
            bytemuck::cast_slice::<GpuAnimationKey, u8>(first.keys.as_slice()),
            bytemuck::cast_slice::<GpuAnimationKey, u8>(second.keys.as_slice())
        );
        assert_eq!(
            bytemuck::cast_slice::<GpuAnimationTrack, u8>(first.tracks.as_slice()),
            bytemuck::cast_slice::<GpuAnimationTrack, u8>(second.tracks.as_slice())
        );
    }

    #[test]
    fn evaluate_into_has_zero_allocations_after_warmup() {
        let skeleton = skeleton();
        let tracks = vec![track(1, 5.), track(0, 3.)];
        let model = Mat4::from_translation(Vec3::X * 10.);
        let mut pose = Pose::default();

        evaluate_into(&skeleton, &tracks, 0.0, model, &mut pose).unwrap();
        evaluate_into(&skeleton, &tracks, 0.5, model, &mut pose).unwrap();

        let allocations = allocation_probe::count_allocations(|| {
            for step in 0..256 {
                let seconds = step as f32 * (1.0 / 60.0);
                evaluate_into(&skeleton, &tracks, seconds, model, &mut pose).unwrap();
            }
        });
        assert_eq!(
            allocations, 0,
            "warmed Pose::evaluate_into must reuse all hierarchy and matrix storage"
        );
    }

    #[test]
    fn reloaded_skeleton_at_same_address_invalidates_the_pose_plan() {
        let mut loaded = Box::new(skeleton());
        let address = (&*loaded as *const Skeleton) as usize;
        let first_generation = loaded.asset_generation;
        let mut pose = Pose::default();
        evaluate_action_into(&loaded, 0, &[], 0.0, Mat4::IDENTITY, &mut pose).unwrap();
        let previous = pose.skin[0];

        // Simulate cache eviction/reload while the allocator reuses this exact slot.
        unsafe {
            std::ptr::drop_in_place(&mut *loaded);
            std::ptr::write(&mut *loaded, skeleton());
        }
        loaded.bones[0].initial = Mat4::from_translation(Vec3::X * -9.0).to_cols_array();
        assert_eq!((&*loaded as *const Skeleton) as usize, address);
        assert_ne!(loaded.asset_generation, first_generation);

        evaluate_action_into(&loaded, 0, &[], 0.0, Mat4::IDENTITY, &mut pose).unwrap();
        assert_ne!(pose.skin[0], previous);
    }

    #[test]
    fn gpu_pose_inputs_reproduce_cpu_hierarchy_and_v9_remapping() {
        let skeleton = skeleton();
        let tracks = [track(1, 5.), track(0, 3.)];
        let model = Mat4::from_translation(Vec3::X * 10.);
        let mut cpu = Pose::default();
        let mut gpu = Pose::default();
        evaluate_into(&skeleton, &tracks, 0.0, model, &mut cpu).unwrap();
        evaluate_gpu_into(&skeleton, &tracks, 0.0, model, &mut gpu).unwrap();

        assert!(cpu.has_cpu_composed_matrices());
        assert!(!gpu.has_cpu_composed_matrices());
        assert_ne!(
            gpu.local_matrices(),
            cpu.local_matrices(),
            "GPU action evaluation must retain bind locals rather than sample keys on the CPU"
        );

        let skin = Skin {
            version: 9,
            bones: vec!["root".into(), "child".into()],
            textures: Vec::new(),
            materials: Vec::new(),
            meshes: Vec::new(),
        };
        let (hierarchy, remap) = gpu_hierarchy_for_skin(&gpu, &skin, &skeleton, 0).unwrap();
        assert_eq!(hierarchy.parents.as_slice(), &[1, -1]);
        assert_eq!(remap.as_slice(), &[1, 0, 2]);
        assert_eq!(hierarchy.model, model);
        let clip = hierarchy
            .animation
            .as_ref()
            .expect("GPU pose retains the source action keyframes");
        assert_eq!(hierarchy.animation_seconds, 0.0);
        assert_eq!(clip.tracks.len(), 2);
        assert_eq!(
            clip.tracks
                .iter()
                .map(|track| track.bone)
                .collect::<Vec<_>>(),
            [0, 1]
        );

        // Verify the packed source records reproduce the CPU reference at a
        // one-key endpoint. The real renderer performs this interpolation in
        // ANIMATION_POSE_WGSL before dispatching the hierarchy pass.
        let mut sampled_local = hierarchy.local.as_ref().clone();
        for track in clip.tracks.iter() {
            let position = clip.keys[track.position_offset as usize].value;
            let rotation = clip.keys[track.rotation_offset as usize].value;
            sampled_local[track.bone as usize] = Mat4::from_rotation_translation(
                Quat::from_array(rotation),
                Vec3::new(position[0], position[1], position[2]),
            );
        }
        assert_eq!(sampled_local, cpu.local_matrices());

        // This is the same parent-chain multiplication performed by POSE_WGSL.
        for bone in 0..skeleton.bones.len() {
            let mut accumulated = sampled_local[bone];
            let mut parent = hierarchy.parents[bone];
            while parent >= 0 {
                accumulated = sampled_local[parent as usize] * accumulated;
                parent = hierarchy.parents[parent as usize];
            }
            let evaluated = (hierarchy.model * accumulated) * hierarchy.inverse_bind[bone];
            assert_eq!(evaluated, cpu.skin[bone]);
        }
    }

    #[test]
    fn joint_to_bone_remapping_parent_order_and_inverse_bind_are_independent() {
        let s = skeleton();
        let pose = evaluate(
            &s,
            &[track(1, 5.), track(0, 3.)],
            0.,
            Mat4::from_translation(Vec3::X * 10.),
        )
        .unwrap();
        assert_eq!(pose.absolute[0].transform_point3(Vec3::ZERO), Vec3::X * 18.);
        assert_eq!(pose.skin[0].transform_point3(Vec3::X), Vec3::X * 14.);
        let rest = evaluate(&s, &[], 0., Mat4::from_translation(Vec3::X * 10.)).unwrap();
        assert_eq!(rest.skin[0].transform_point3(Vec3::X), Vec3::X * 11.);
    }
    #[test]
    fn cached_skin_palette_reuses_storage_after_warmup() {
        let skeleton = skeleton();
        let mut pose = Pose::default();
        evaluate_into(&skeleton, &[], 0.0, Mat4::IDENTITY, &mut pose).unwrap();
        let skin = Skin {
            version: 6,
            bones: Vec::new(),
            textures: Vec::new(),
            materials: Vec::new(),
            meshes: Vec::new(),
        };
        let first = cached_palette(&pose, &skin, &skeleton, 0).unwrap();
        assert_eq!(first.len(), skeleton.bones.len() + 1);
        drop(first);

        let allocations = allocation_probe::count_allocations(|| {
            for _ in 0..256 {
                let palette = cached_palette(&pose, &skin, &skeleton, 0).unwrap();
                assert_eq!(palette.len(), skeleton.bones.len() + 1);
                drop(palette);
            }
        });
        assert_eq!(
            allocations, 0,
            "warmed cached SKI palettes must reuse storage when prior descriptors are released"
        );
    }

    #[test]
    fn cached_v9_skin_remap_reuses_indices_without_frame_allocations() {
        let skeleton = skeleton();
        let mut pose = Pose::default();
        evaluate_into(&skeleton, &[], 0.0, Mat4::IDENTITY, &mut pose).unwrap();
        let skin = Skin {
            version: 9,
            bones: vec!["root".into(), "child".into()],
            textures: Vec::new(),
            materials: Vec::new(),
            meshes: Vec::new(),
        };
        let first = cached_palette(&pose, &skin, &skeleton, 0).unwrap();
        assert_eq!(first[0], pose.skin[1]);
        assert_eq!(first[1], pose.skin[0]);
        drop(first);

        let allocations = allocation_probe::count_allocations(|| {
            for _ in 0..256 {
                let palette = cached_palette(&pose, &skin, &skeleton, 0).unwrap();
                assert_eq!(palette[0], pose.skin[1]);
                assert_eq!(palette[1], pose.skin[0]);
                drop(palette);
            }
        });
        assert_eq!(
            allocations, 0,
            "warmed v9 palette refresh must reuse both its palette and bone-index remap"
        );
    }

    #[test]
    fn rigid_indices_are_not_limited_to_weighted_vertex_bytes() {
        let mut pose = Pose::default();
        pose.skin = vec![Mat4::IDENTITY; 300];
        pose.model = Mat4::from_translation(Vec3::X * 23.);
        pose.skin[299] = Mat4::from_translation(Vec3::X * 17.);
        assert_eq!(rigid_matrix(&pose, 299).unwrap(), pose.skin[299]);
        assert_eq!(rigid_matrix(&pose, 300).unwrap(), pose.model);
        assert!(rigid_matrix(&pose, 301).is_err());
        assert!(rigid_matrix(&pose, -1).is_err());
        pose.skin[299] = Mat4::from_cols_array(&[f32::NAN; 16]);
        assert!(rigid_matrix(&pose, 299).is_err());
    }
    #[test]
    fn skin_names_reorder_matrices_and_keep_separate_model_slot() {
        let s = skeleton();
        let pose = evaluate(&s, &[], 0., Mat4::from_translation(Vec3::X * 10.)).unwrap();
        let mut skin = Skin {
            version: 9,
            bones: vec!["root".into(), "child".into()],
            textures: Vec::new(),
            materials: Vec::new(),
            meshes: Vec::new(),
        };
        let p = palette(&skin, &s, &pose).unwrap();
        assert_eq!(p.len(), 3);
        assert_eq!(p[0], pose.skin[1]);
        assert_eq!(p[1], pose.skin[0]);
        assert_eq!(p[2], pose.model);
        skin.bones.push("missing".into());
        assert!(palette(&skin, &s, &pose).is_err());
    }
    #[test]
    fn unsupported_or_inconsistent_pose_inputs_fail_not_silently_deform() {
        let mut s = skeleton();
        assert!(evaluate(&s, &[track(99, 0.)], 0., Mat4::IDENTITY).is_err());
        assert!(evaluate(&s, &[track(0, 0.), track(0, 0.)], 0., Mat4::IDENTITY).is_err());
        s.bones[1].parent = 0;
        assert!(evaluate(&s, &[], 0., Mat4::IDENTITY).is_err());
        s = skeleton();
        s.bones[0].flags = 2;
        assert!(evaluate(&s, &[], 0., Mat4::IDENTITY).is_err());
        s = skeleton();
        s.joints[0].class = 12;
        assert!(evaluate(&s, &[], 0., Mat4::IDENTITY).is_err());
    }

    /// The helper-joint bit must pose exactly like an ordinary bone, and the
    /// bits the client uses for scale and constraint controllers must still be
    /// refused.
    ///
    /// Measured over the shipped skeletons: 533 bones carry flag 1 and none of
    /// them has a negative-determinant local matrix, so the bit cannot mean
    /// "reflect". They are the leftover 3ds Max helpers (`Box01`, `Cylinder01`,
    /// `02_Bip02 Footsteps`), 515 of them unparented. Flags 2 and 3 do not occur
    /// in the effect archive, so they stay refused rather than guessed.
    #[test]
    fn helper_joint_bones_pose_but_scale_controllers_stay_refused() {
        let mut s = skeleton();
        s.bones[0].flags = 1;
        let posed = evaluate(&s, &[], 0., Mat4::IDENTITY).expect("a helper joint is still a bone");
        assert_eq!(posed.absolute.len(), s.bones.len());
        for flags in [2u8, 3] {
            s.bones[0].flags = flags;
            assert!(
                evaluate(&s, &[], 0., Mat4::IDENTITY).is_err(),
                "flag {flags} is a scale/constraint controller and must stay refused"
            );
        }
    }
}
