//! Character-specific pose adapter. Ordinary models keep using the validated
//! core evaluator. Player skeletons additionally contain fake/flipped bones and
//! controller-only joints; their authored transforms remain in place while
//! class-15 animation joints consume STCK tracks. No core pose rules are changed.

use crate::{animation::BoneTrack, skeleton::Skeleton, skeleton_pose::Pose};
use glam::{Mat4, Quat, Vec3};
use std::{cell::RefCell, collections::VecDeque};

#[derive(Default)]
struct ControlledScratch {
    local: Vec<Mat4>,
    assigned: Vec<bool>,
    scale_settings: Vec<Option<BoneScale>>,
    up_to_root: Vec<Mat4>,
    accumulated_whole: Vec<Vec3>,
    children: Vec<Vec<usize>>,
    queue: VecDeque<usize>,
}

thread_local! {
    static CONTROLLED_SCRATCH: RefCell<ControlledScratch> =
        RefCell::new(ControlledScratch::default());
}

/// A bone-matrix controller in the same transposed-native matrix convention as
/// BON and EFACE data. Native `relative * controlled` is `controlled * relative`
/// here.
#[derive(Clone, Copy, Debug)]
pub struct BoneControl {
    pub bone: usize,
    pub matrix: Mat4,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScaleType {
    None,
    Whole,
    Local,
    LocalNoOffset,
}

/// Old Angelica body scaling (`GetFlagNewBoneScale() == false`). `Whole` is
/// inherited by descendants; `Local` additionally scales child offsets;
/// `LocalNoOffset` affects only the bone's own geometry.
#[derive(Clone, Copy, Debug)]
pub struct BoneScale {
    pub bone: usize,
    pub kind: ScaleType,
    pub factor: Vec3,
}

pub fn evaluate(
    skeleton: &Skeleton,
    tracks: &[BoneTrack],
    seconds: f32,
    model: Mat4,
) -> Result<Pose, String> {
    let mut pose = Pose::default();
    evaluate_into(skeleton, tracks, seconds, model, &mut pose)?;
    Ok(pose)
}

pub fn evaluate_into(
    skeleton: &Skeleton,
    tracks: &[BoneTrack],
    seconds: f32,
    model: Mat4,
    pose: &mut Pose,
) -> Result<(), String> {
    evaluate_controlled_into(skeleton, tracks, seconds, model, &[], &[], pose)
}

pub fn evaluate_controlled(
    skeleton: &Skeleton,
    tracks: &[BoneTrack],
    seconds: f32,
    model: Mat4,
    controls: &[BoneControl],
    scales: &[BoneScale],
) -> Result<Pose, String> {
    let mut pose = Pose::default();
    evaluate_controlled_into(
        skeleton, tracks, seconds, model, controls, scales, &mut pose,
    )?;
    Ok(pose)
}

/// Evaluate into a retained pose so its bone buffers and compiled ordinary-rig
/// plan can be reused across frames. Custom scale/controller rigs reuse
/// thread-local scratch buffers and overwrite the pose's absolute/skin slices.
pub fn evaluate_controlled_into(
    skeleton: &Skeleton,
    tracks: &[BoneTrack],
    seconds: f32,
    model: Mat4,
    controls: &[BoneControl],
    scales: &[BoneScale],
    pose: &mut Pose,
) -> Result<(), String> {
    if !seconds.is_finite() || !model.is_finite() {
        return Err("nonfinite character pose input".into());
    }
    // Default body sliders produce unit scales. Treat them as absent so the
    // ordinary rig can use its compiled plan and cached track cursors.
    let has_scales = scales
        .iter()
        .any(|scale| scale.kind != ScaleType::None && scale.factor != Vec3::ONE);
    let ordinary = controls.is_empty()
        && !has_scales
        && skeleton.bones.iter().all(|b| b.flags == 0)
        && skeleton.joints.iter().all(|j| j.class == 15);
    if ordinary {
        if !scales.is_empty() {
            let mut seen = Vec::with_capacity(scales.len());
            for scale in scales {
                if scale.bone >= skeleton.bones.len() {
                    return Err("character scale references an invalid bone".into());
                }
                if seen.contains(&scale.bone) {
                    return Err("multiple character scales target one bone".into());
                }
                if !scale.factor.is_finite() {
                    return Err("nonfinite character scale factor".into());
                }
                seen.push(scale.bone);
            }
        }
        return crate::skeleton_pose::evaluate_into(skeleton, tracks, seconds, model, pose);
    }
    if skeleton.bones.iter().any(|b| b.flags & !0x03 != 0) {
        return Err("unknown character bone flags".into());
    }
    CONTROLLED_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        evaluate_controlled_custom(
            skeleton,
            tracks,
            seconds,
            model,
            controls,
            scales,
            pose,
            &mut scratch,
        )
    })
}

fn evaluate_custom_bone(
    i: usize,
    skeleton: &Skeleton,
    scale_settings: &[Option<BoneScale>],
    local: &mut [Mat4],
    up_to_root: &mut [Mat4],
    accumulated_whole: &mut [Vec3],
    absolute: &mut [Mat4],
    skin: &mut [Mat4],
    model: Mat4,
) -> Result<(), String> {
    let parent = skeleton.bones[i].parent;
    let setting = scale_settings[i];
    let own_whole = match setting {
        Some(BoneScale {
            kind: ScaleType::Whole,
            factor,
            ..
        }) => factor,
        _ => Vec3::ONE,
    };
    let own_local = match setting {
        Some(BoneScale {
            kind: ScaleType::Local | ScaleType::LocalNoOffset,
            factor,
            ..
        }) => factor,
        _ => Vec3::ONE,
    };
    up_to_root[i] = if parent < 0 {
        accumulated_whole[i] = own_whole;
        local[i]
    } else {
        let parent = parent as usize;
        accumulated_whole[i] = own_whole * accumulated_whole[parent];
        let mut offset_scale = accumulated_whole[parent];
        if let Some(BoneScale {
            kind: ScaleType::Local,
            factor,
            ..
        }) = scale_settings[parent]
        {
            offset_scale *= factor;
        }
        // SCALE_LOCAL_NOOFFSET is deliberately excluded here.
        local[i].w_axis.x *= offset_scale.x;
        local[i].w_axis.y *= offset_scale.y;
        local[i].w_axis.z *= offset_scale.z;
        up_to_root[parent] * local[i]
    };
    let bone_scale = own_local * accumulated_whole[i];
    let abs_m = if bone_scale == Vec3::ONE {
        model * up_to_root[i]
    } else {
        model * up_to_root[i] * Mat4::from_scale(bone_scale)
    };
    absolute[i] = abs_m;
    skin[i] = abs_m * Mat4::from_cols_array(&skeleton.bones[i].initial);
    if !abs_m.is_finite() || !skin[i].is_finite() {
        return Err("nonfinite composed character pose".into());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn evaluate_controlled_custom(
    skeleton: &Skeleton,
    tracks: &[BoneTrack],
    seconds: f32,
    model: Mat4,
    controls: &[BoneControl],
    scales: &[BoneScale],
    pose: &mut Pose,
    scratch: &mut ControlledScratch,
) -> Result<(), String> {
    let count = skeleton.bones.len();
    scratch.local.clear();
    scratch.local.extend(
        skeleton
            .bones
            .iter()
            .map(|b| Mat4::from_cols_array(&b.relative)),
    );
    scratch.assigned.clear();
    scratch.assigned.resize(count, false);
    for track in tracks {
        let joint = usize::try_from(track.id)
            .ok()
            .and_then(|i| skeleton.joints.get(i))
            .ok_or("character track references an invalid joint")?;
        if joint.class != 15 {
            // Controlled/spring joints are driven by their controllers in the
            // client, not by an animation track. Walker retains their authored
            // default rather than misreading a controller as a rotation.
            continue;
        }
        let bone = usize::try_from(joint.child)
            .ok()
            .filter(|&i| i < count)
            .ok_or("character joint references an invalid child bone")?;
        if scratch.assigned[bone] {
            return Err("multiple character joints target one bone".into());
        }
        scratch.assigned[bone] = true;
        let position = track
            .position
            .sample(seconds)
            .ok_or("missing/nonfinite character position track")?;
        let rotation = track
            .rotation
            .sample(seconds)
            .ok_or("missing/nonfinite character rotation track")?;
        scratch.local[bone] =
            Mat4::from_rotation_translation(Quat::from_array(rotation), Vec3::from_array(position));
    }

    for control in controls {
        let local = scratch
            .local
            .get_mut(control.bone)
            .ok_or("character controller references an invalid bone")?;
        if !control.matrix.is_finite() {
            return Err("nonfinite character controller matrix".into());
        }
        *local = control.matrix * *local;
    }
    scratch.scale_settings.clear();
    scratch.scale_settings.resize(count, None);
    for scale in scales {
        let slot = scratch
            .scale_settings
            .get_mut(scale.bone)
            .ok_or("character scale references an invalid bone")?;
        if slot.is_some() {
            return Err("multiple character scales target one bone".into());
        }
        if !scale.factor.is_finite() {
            return Err("nonfinite character scale factor".into());
        }
        *slot = Some(*scale);
    }

    let mut topo_ordered = true;
    for (index, bone) in skeleton.bones.iter().enumerate() {
        if bone.parent != -1 {
            let parent = usize::try_from(bone.parent)
                .ok()
                .filter(|&i| i < count && i != index)
                .ok_or("invalid character pose hierarchy")?;
            if parent > index {
                topo_ordered = false;
            }
        }
        if !scratch.local[index].is_finite() || !Mat4::from_cols_array(&bone.initial).is_finite() {
            return Err("nonfinite character bone matrix".into());
        }
        if bone.flags & 0x02 != 0 {
            // A3DBone::BuildFrameUpToRootMatrix negates _11, _12, _13.
            scratch.local[index].x_axis.x = -scratch.local[index].x_axis.x;
            scratch.local[index].y_axis.x = -scratch.local[index].y_axis.x;
            scratch.local[index].z_axis.x = -scratch.local[index].z_axis.x;
        }
    }

    pose.model = model;
    pose.absolute.resize(count, Mat4::IDENTITY);
    pose.skin.resize(count, Mat4::IDENTITY);
    scratch.up_to_root.resize(count, Mat4::IDENTITY);
    scratch.accumulated_whole.resize(count, Vec3::ONE);
    if topo_ordered {
        for i in 0..count {
            evaluate_custom_bone(
                i,
                skeleton,
                &scratch.scale_settings,
                &mut scratch.local,
                &mut scratch.up_to_root,
                &mut scratch.accumulated_whole,
                &mut pose.absolute,
                &mut pose.skin,
                model,
            )?;
        }
    } else {
        scratch.children.clear();
        scratch.children.resize_with(count, Vec::new);
        for index in 0..count {
            let parent = skeleton.bones[index].parent;
            if parent >= 0 {
                scratch.children[parent as usize].push(index);
            }
        }
        scratch.queue.clear();
        for index in 0..count {
            if skeleton.bones[index].parent == -1 {
                scratch.queue.push_back(index);
            }
        }
        let mut visited = 0;
        while let Some(i) = scratch.queue.pop_front() {
            evaluate_custom_bone(
                i,
                skeleton,
                &scratch.scale_settings,
                &mut scratch.local,
                &mut scratch.up_to_root,
                &mut scratch.accumulated_whole,
                &mut pose.absolute,
                &mut pose.skin,
                model,
            )?;
            let child_start = 0;
            let child_count = scratch.children[i].len();
            for child_index in child_start..child_count {
                let child = scratch.children[i][child_index];
                scratch.queue.push_back(child);
            }
            visited += 1;
        }
        if visited != count {
            return Err("cyclic character pose hierarchy".into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        animation::KeyTrack,
        skeleton::{Bone, Joint},
    };

    fn skeleton(class: u32) -> Skeleton {
        Skeleton {
            asset_generation: crate::skeleton::next_asset_generation(),
            version: 6,
            start: 0,
            end: 1,
            fps: 30,
            bones: vec![Bone {
                name: "Bip01 Head".into(),
                flags: 0,
                parent: -1,
                first_joint: 0,
                relative: Mat4::from_translation(Vec3::new(0., 1.7, 0.)).to_cols_array(),
                initial: Mat4::IDENTITY.to_cols_array(),
                children: vec![],
            }],
            joints: vec![Joint {
                class,
                name: "head".into(),
                parent: -1,
                child: 0,
                sibling: -1,
            }],
            hooks: vec![],
            embedded_tracks: vec![],
        }
    }

    fn track() -> BoneTrack {
        BoneTrack {
            id: 0,
            position: KeyTrack {
                fps: 30,
                keys: vec![[9., 9., 9.]],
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
    fn absolute_head_matrix_includes_character_world_transform() {
        let pose = evaluate(
            &skeleton(15),
            &[],
            0.,
            Mat4::from_translation(Vec3::new(4., 2., -3.)),
        )
        .unwrap();
        assert_eq!(
            pose.absolute[0].transform_point3(Vec3::ZERO),
            Vec3::new(4., 3.7, -3.)
        );
    }

    #[test]
    fn controller_only_joint_keeps_authored_default_instead_of_track() {
        let pose = evaluate(&skeleton(12), &[track()], 0., Mat4::IDENTITY).unwrap();
        assert_eq!(
            pose.absolute[0].transform_point3(Vec3::ZERO),
            Vec3::new(0., 1.7, 0.)
        );
    }

    fn two_bones() -> Skeleton {
        let mut result = skeleton(12);
        result.bones[0].relative = Mat4::from_translation(Vec3::X).to_cols_array();
        result.bones[0].initial = Mat4::IDENTITY.to_cols_array();
        result.bones.push(crate::skeleton::Bone {
            name: "child".into(),
            flags: 0,
            parent: 0,
            first_joint: -1,
            relative: Mat4::from_translation(Vec3::X * 2.0).to_cols_array(),
            initial: Mat4::IDENTITY.to_cols_array(),
            children: vec![],
        });
        result
    }

    #[test]
    fn local_scale_offsets_children_without_scaling_their_geometry() {
        let pose = evaluate_controlled(
            &two_bones(),
            &[],
            0.0,
            Mat4::IDENTITY,
            &[],
            &[BoneScale {
                bone: 0,
                kind: ScaleType::Local,
                factor: Vec3::splat(2.0),
            }],
        )
        .unwrap();
        assert_eq!(pose.absolute[1].transform_point3(Vec3::ZERO), Vec3::X * 5.0);
        assert_eq!(pose.absolute[1].x_axis.x, 1.0);
    }

    #[test]
    fn local_no_offset_and_whole_scale_have_distinct_child_semantics() {
        let no_offset = evaluate_controlled(
            &two_bones(),
            &[],
            0.0,
            Mat4::IDENTITY,
            &[],
            &[BoneScale {
                bone: 0,
                kind: ScaleType::LocalNoOffset,
                factor: Vec3::splat(2.0),
            }],
        )
        .unwrap();
        assert_eq!(
            no_offset.absolute[1].transform_point3(Vec3::ZERO),
            Vec3::X * 3.0
        );
        assert_eq!(no_offset.absolute[1].x_axis.x, 1.0);

        let whole = evaluate_controlled(
            &two_bones(),
            &[],
            0.0,
            Mat4::IDENTITY,
            &[],
            &[BoneScale {
                bone: 0,
                kind: ScaleType::Whole,
                factor: Vec3::splat(2.0),
            }],
        )
        .unwrap();
        assert_eq!(
            whole.absolute[1].transform_point3(Vec3::ZERO),
            Vec3::X * 5.0
        );
        assert_eq!(whole.absolute[1].x_axis.x, 2.0);
    }

    #[test]
    fn malformed_parent_cycles_are_rejected_before_composition() {
        let mut skeleton = two_bones();
        skeleton.bones[0].parent = 1;
        let error = evaluate(&skeleton, &[], 0.0, Mat4::IDENTITY)
            .err()
            .expect("a parent cycle must be rejected");
        assert!(error.contains("cyclic"));
    }
}
