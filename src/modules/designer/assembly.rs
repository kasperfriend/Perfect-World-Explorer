//! Assemble a complete PW player from the same body, face, equipment, and
//! weapon resources used by CECPlayer/CECFace.
//!
//! Geometry is never substituted silently. Required body/face/item resources
//! fail with their actual path; optional face additions retain the base skin
//! and produce an explicit warning when their authentic resource is absent.

use std::collections::HashMap;

use glam::{Mat4, Vec3};

use super::{
    assets::Assets,
    catalog::{
        ArmorSlot, Catalog, Class, ClassSpeeds, FaceTexture, FlightKind, FlightMode, Gender,
    },
    customize::CharacterDesign,
    face::{self, FaceConfig, FaceResources},
};
use crate::{
    ecmodel,
    model_asset::{self, FaceShader, ModelAsset, PosedMesh, SkinAsset},
    modules::walker::pose::{self, BoneControl, BoneScale, ScaleType},
    skeleton::Skeleton,
    skeleton_pose::Pose,
    skin,
};

#[derive(Debug)]
pub struct EquipmentPart {
    pub target: ArmorSlot,
    pub item_id: u32,
    pub equip_location: i32,
    pub path: String,
    pub visible: bool,
}

#[derive(Debug, Clone)]
pub struct FaceTextureStage {
    pub skin: usize,
    pub mesh: usize,
    pub base: String,
    /// Native stage 1/2 texture. Brow stages also populate the dedicated
    /// two-texture `FaceShader`; the remaining records preserve data needed by
    /// the other authentic face-shader implementations.
    pub high: Option<String>,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct FaceSkinSlots {
    pub face: usize,
    pub hair: Option<usize>,
    pub goatee: Option<usize>,
    pub faling: Option<usize>,
}

pub struct WeaponModel {
    pub asset: ModelAsset,
    pub hook: &'static str,
    /// Native GetRight/LeftWeaponOwnHookPos. Models without CC_weapon bind
    /// directly to the hand; only a right-hand model may fall back to CC_qiu.
    pub child_hook: Option<&'static str>,
    /// Psychic soulspheres receive the player's gendered stand/run/wing
    /// actions. Their animated CC_qiu hook also participates in attachment.
    pub state_actions: bool,
}

/// Native 1.8.4 `CECPlayer::GetRightWeaponHookPos` /
/// `GetLeftWeaponHookPos`. Psychic soulspheres hang from HH_qiu, and three
/// newer weapon families use the dedicated body hooks whose offsets match
/// their models' CC_weapon pivot: Nightshadow scythes (major 44879),
/// Technician firearms (major 59831) and Edgerunner sword/shield sets
/// (major 59830, with HH_weapondun on the left). Later clients changed the
/// soulsphere subtype record, so identify it by the weapon's own CC_qiu hook
/// instead of a fixed subtype ID.
fn weapon_parent_hook(
    class: Class,
    major_type: u32,
    soulsphere: bool,
    right: bool,
    ordinary: &'static str,
) -> &'static str {
    if right {
        if class == Class::Psychic && soulsphere {
            "HH_qiu"
        } else if matches!(
            (class, major_type),
            (Class::Duskblade | Class::Stormbringer, 44879)
                | (Class::Technician, 59831)
                | (Class::Edgerunner, 59830)
        ) {
            "HH_weapon"
        } else {
            ordinary
        }
    } else if class == Class::Edgerunner && major_type == 59830 {
        "HH_weapondun"
    } else {
        ordinary
    }
}

/// Native `GetRight/LeftWeaponOwnHookPos` only ever returns CC_weapon, with a
/// CC_qiu fallback for the right hand. CC_weapon1/CC_weapon2 are model GFX
/// hooks, not native attachment hooks: the body HH_weapon/HH_weapondun offsets
/// place the model's CC_weapon pivot at the grip.
fn weapon_child_hook(right: bool, hooks: &[&str]) -> Option<&'static str> {
    let has_hook = |name: &str| hooks.contains(&name);
    if has_hook("CC_weapon") {
        Some("CC_weapon")
    } else if right && has_hook("CC_qiu") {
        Some("CC_qiu")
    } else {
        None
    }
}

/// The armor-reflection shader writes diffuse alpha directly; texture alpha is
/// a specular input, not opacity.
fn apply_armor_reflect_shader(asset: &mut ModelAsset) {
    for (skin_index, skin) in asset.skins.iter().enumerate() {
        asset
            .diffuse_alpha_meshes
            .extend((0..skin.data.meshes.len()).map(|mesh| (skin_index, mesh)));
    }
}

/// `glb_ArmorReplaceShader_ReflectPrefix` replaces only textures whose file
/// title starts with `r_` (with `rw_` handled by a different shader). ChangeWing
/// uses that selective callback: an ordinary wing such as 老鹰羽翅.dds keeps its
/// original texture-alpha opacity instead of becoming an opaque armor card.
fn reflect_prefix_texture(path: &str) -> bool {
    ecmodel::normalize(path)
        .rsplit('/')
        .next()
        .is_some_and(|name| name.to_ascii_lowercase().starts_with("r_"))
}

fn apply_reflect_prefix_shader(asset: &mut ModelAsset) {
    for (skin_index, skin) in asset.skins.iter().enumerate() {
        for (mesh_index, mesh) in skin.data.meshes.iter().enumerate() {
            let matches = usize::try_from(mesh.texture)
                .ok()
                .and_then(|texture| skin.data.textures.get(texture))
                .is_some_and(|texture| reflect_prefix_texture(texture));
            if matches {
                asset.diffuse_alpha_meshes.insert((skin_index, mesh_index));
            }
        }
    }
}

/// CECPlayer::_SetWeaponMaterial additionally overrides every hand-weapon
/// material. ChangeWing does not perform this override on flight models.
fn apply_weapon_material(asset: &mut ModelAsset) {
    for skin in &mut asset.skins {
        for material in &mut skin.data.materials {
            material.specular = [0.0, 0.0, 0.0, 1.0];
            material.power = 15.0;
        }
    }
    apply_armor_reflect_shader(asset);
}

pub struct FlightPart {
    pub asset: ModelAsset,
    pub model_path: String,
    pub parent_hook: &'static str,
    pub child_hook: &'static str,
}

pub struct FlightModel {
    /// One part for a wing/fly-sword; two parts for a double-wheel (right and
    /// left wheel ECMs attached to the same body hanger).
    pub parts: Vec<FlightPart>,
    pub mode: FlightMode,
    pub kind: FlightKind,
    pub normal_speed: (f32, f32),
    pub rush_speed: Option<(f32, f32)>,
}

pub struct MountModel {
    pub asset: ModelAsset,
    pub speed: f32,
    pub speed_per_level: f32,
    pub sound_type: u32,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum TravelState {
    #[default]
    Ground,
    Mounted,
    Flying,
}

#[derive(Clone, Debug, Default)]
pub struct TravelAnimation {
    pub state: TravelState,
    pub mount: Option<(usize, f32)>,
    pub flight: Vec<Option<(usize, f32)>>,
    pub weapon: Option<(usize, f32)>,
}

pub struct Character {
    pub design: CharacterDesign,
    pub body: ModelAsset,
    /// Separate CECFace rig. Some newer clients place all head geometry in the
    /// body skin and ship no separate BON/SKI face package.
    pub face: Option<ModelAsset>,
    pub weapons: Vec<WeaponModel>,
    pub flight: Option<FlightModel>,
    pub mount: Option<MountModel>,
    pub class_speeds: ClassSpeeds,
    pub equipment: Vec<EquipmentPart>,
    pub face_skins: FaceSkinSlots,
    pub face_texture_stages: Vec<FaceTextureStage>,
    pub warnings: Vec<String>,
    body_scales: Vec<BoneScale>,
    face_controls: Vec<BoneControl>,
    body_head: Option<usize>,
    face_neck: Option<usize>,
    original_neck: Option<Mat4>,
}

#[derive(Default)]
pub struct CharacterPose {
    pub body: Pose,
    pub face: Option<Pose>,
    pub weapons: Vec<Pose>,
    pub flight: Vec<Pose>,
    pub mount: Option<Pose>,
    pub travel: TravelState,
}

#[derive(Default)]
pub struct CharacterMeshes {
    pub body: Vec<PosedMesh>,
    pub face: Vec<PosedMesh>,
    pub weapons: Vec<Vec<PosedMesh>>,
    pub flight: Vec<Vec<PosedMesh>>,
    pub mount: Vec<PosedMesh>,
}

impl Character {
    pub fn assemble(design: CharacterDesign, assets: &mut Assets) -> Result<Self, String> {
        if !design.class.allows(design.gender) {
            return Err(format!(
                "{} does not support {} characters",
                design.class.name(),
                design.gender.name()
            ));
        }
        if !assets
            .body_variants(design.class, design.gender)
            .contains(&design.customize.body_id)
        {
            return Err(format!(
                "body ID {} is unavailable for {} {}: this client has no matching body ECM/SKI variant",
                design.customize.body_id,
                design.class.name(),
                design.gender.name()
            ));
        }
        let mut warnings = Vec::new();
        let hd_rig = assets.rig_is_hd(design.class, design.gender);
        let mut effective_design = design.clone();
        apply_head_hair_override(&mut effective_design, &design, &assets.catalog)?;

        let equipment = plan_equipment(&design, assets)?;
        let body_path = assets.body_model_path(design.class, design.gender);
        let (mut body, body_track_warnings) =
            ModelAsset::load_without_skins_with_report(&body_path, |path| assets.read(path))?;
        for warning in body_track_warnings {
            warnings.push(format!(
                "body animation unavailable: {warning}; that action will use the bind pose"
            ));
        }
        // The extended Nightshade BON lists only three hand/root hooks, while
        // its flight, mount and weapon attachments still use classic body
        // hooks (HH_chibang, CC_ride, HH_*handweapon, ...). The extended skeleton
        // keeps the classic 38-bone prefix, so copy absent classic hooks whose
        // bound bone name matches.
        let classic_body_path = design.class.body_model(design.gender);
        if !hd_rig && body_path != classic_body_path {
            if let Some(stem) = classic_body_path.strip_suffix(".ecm") {
                let bon_path = format!("{stem}.bon");
                let parsed = assets.read(&bon_path).and_then(|bytes| {
                    crate::skeleton::Skeleton::parse(&bytes)
                        .map_err(|error| format!("{bon_path}: {error}"))
                });
                match parsed {
                    Ok(classic) => {
                        // Hooks are bone-local, not model-local. The extended
                        // rig retains the classic bone names, but its bind
                        // transforms are not guaranteed to be identical. Copying
                        // the old local hook matrix verbatim can move attachments
                        // (most visibly the Nightshade double-wheel) into the
                        // character's body. Rebase each hook so its model-space
                        // bind-pose transform is preserved on the destination rig.
                        match (
                            bind_pose_absolute_matrices(&classic),
                            bind_pose_absolute_matrices(&body.skeleton),
                        ) {
                            (Ok(classic_bind), Ok(extended_bind)) => {
                                for hook in &classic.hooks {
                                    if body.skeleton.hooks.iter().any(|h| h.name == hook.name) {
                                        continue;
                                    }
                                    match rebase_hook_for_skeleton(
                                        hook,
                                        &classic,
                                        &body.skeleton,
                                        &classic_bind,
                                        &extended_bind,
                                    ) {
                                        Ok(Some(hook)) => body.skeleton.hooks.push(hook),
                                        Ok(None) => {}
                                        Err(error) => warnings.push(format!(
                                            "classic body hook {} could not be transferred: {error}",
                                            hook.name
                                        )),
                                    }
                                }
                            }
                            (Err(error), _) | (_, Err(error)) => warnings.push(format!(
                                "classic body hook bind transforms unavailable: {error}; extended body keeps only its own hooks"
                            )),
                        }
                    }
                    Err(error) => warnings.push(format!(
                        "classic body hooks unavailable: {error}; extended body keeps only its own hooks"
                    )),
                }
            }
        }

        // SMD owns the skeleton/actions; CECPlayer replaces its skin slots.
        // Keep those native slots isolated rather than modifying shared skin
        // data or inventing a combined equipment skeleton.
        let body_skin_path =
            assets.body_skin_path(design.class, design.gender, design.customize.body_id);
        let head_skin_path =
            assets.head_skin_path(design.class, design.gender, design.customize.body_id);
        let head_skin = if assets.contains(&head_skin_path) {
            match load_skin(assets, &head_skin_path) {
                Ok(skin) => Some(skin),
                Err(error) => {
                    warnings.push(format!(
                        "separate head SKI {} could not be loaded: {error}; using the head geometry in its body skin",
                        head_skin_path
                    ));
                    None
                }
            }
        } else {
            // Absent classic head SKI is not a warning: the separate face rig
            // may draw the head, or the body skin may carry its own head.
            None
        };
        let head_mesh_count = head_skin.as_ref().map_or(0, |skin| skin.data.meshes.len());
        let head_skin_index = head_skin.as_ref().map(|_| 1usize);
        let body_skin = load_skin(assets, &body_skin_path)?;
        if body_skin.data.meshes.is_empty() {
            warnings.push(format!(
                "body skin {body_skin_path} has no meshes; this body renders only its equipment skins"
            ));
        }
        let mut body_skins = vec![body_skin];
        let mut body_skin_paths = vec![body_skin_path];
        if let Some(head_skin) = head_skin {
            body_skin_paths.push(head_skin_path);
            body_skins.push(head_skin);
        }
        let mut diffuse_alpha_meshes = std::collections::HashSet::new();
        for part in &equipment {
            match load_skin(assets, &part.path) {
                Ok(skin) if part.visible => {
                    let skin_index = body_skins.len();
                    // Native armor/fashion pixel shaders output v0.a directly.
                    // In particular, armor's base alpha is a specular input,
                    // not opacity; using it in the alpha test cuts away most
                    // legacy starter equipment and exposes/seams the body.
                    diffuse_alpha_meshes.extend(
                        (0..skin.data.meshes.len()).map(|mesh| (skin_index, mesh)),
                    );
                    body_skin_paths.push(part.path.clone());
                    body_skins.push(skin);
                }
                Ok(_) => {}
                Err(error) if part.item_id != 0 => {
                    return Err(format!("equipment {}: {error}", part.item_id));
                }
                Err(error) => warnings.push(format!(
                    "default {} skin {} could not be loaded: {error}; leaving the underlying body visible",
                    part.target.name(),
                    part.path
                )),
            }
        }
        if hd_rig {
            remap_legacy_hd_skins(
                &design,
                &body.skeleton,
                &mut body_skins,
                assets,
                &mut warnings,
            );
        }
        body.skins = body_skins;
        body.model.skins = body_skin_paths;
        body.texture_overrides = HashMap::new();
        body.mesh_tints = HashMap::new();
        body.diffuse_alpha_meshes = diffuse_alpha_meshes;
        if let Some(base) = body.skins.first_mut() {
            // CECPlayer::LoadBodySkin's default body material override.
            for material in &mut base.data.materials {
                material.specular = [58. / 255., 58. / 255., 58. / 255., 1.];
                material.power = 10.;
            }
        }
        let body_color = if design.class == Class::Barbarian {
            // CECPlayer::SetBodyColor explicitly disables Orc skin tinting.
            u32::MAX
        } else {
            design.customize.color_body
        };
        if let Some(base) = body.skins.first() {
            for (mesh, data) in base.data.meshes.iter().enumerate() {
                if data.texture == 0 {
                    // CECPlayer::LoadBodySkin replaces texture 0 with the
                    // dedicated Body shader. Its texture alpha is the
                    // body-colour interpolation mask, not transparency.
                    body.face_shaders
                        .insert((0, mesh), FaceShader::Body { color: body_color });
                }
            }
        }

        // Shared even when the client has no separate face rig: third-eye
        // GFX metadata still belongs to the character design in body-only mode.
        let customized = &effective_design.customize.face;
        let body_head = bone_index(&body.skeleton, "Bip01 Head");
        let mut face_model = None;
        let mut face_skins = FaceSkinSlots::default();
        let mut texture_stages = Vec::new();
        let mut face_controls = Vec::new();
        let mut face_neck = None;
        let mut original_neck = None;

        if assets.has_face_rig(design.class, design.gender, design.customize.body_id) {
            if body_head.is_none() {
                warnings.push(format!(
                    "{} {} has separate face files but its body skeleton has no Bip01 Head attachment; rendering the body without a separate face",
                    design.class.name(),
                    design.gender.name()
                ));
            } else {
                let face_result = (|| -> Result<
                    (ModelAsset, FaceSkinSlots, Vec<FaceTextureStage>, Vec<BoneControl>, usize, Mat4),
                    String,
                > {
                    let face_bon = design
                        .class
                        .face_asset(design.gender, design.customize.body_id, "bon");
                    let face_ski = design
                        .class
                        .face_asset(design.gender, design.customize.body_id, "ski");
                    let mut face_model = ModelAsset::load_static_skins_with(
                        &face_bon,
                        std::slice::from_ref(&face_ski),
                        |path| assets.read(path),
                    )?;
                    let mut face_skins = FaceSkinSlots::default();

                    if customized.id_hair_model != 0 {
                        match assets
                            .catalog
                            .hair_item(customized.id_hair_model as u32)
                            .cloned()
                        {
                            Some(item) => {
                                if let Some(skin) = load_optional_face_skin(
                                    assets,
                                    &item.skin,
                                    &format!("hair model {}", item.id),
                                    &mut warnings,
                                ) {
                                    let index = face_model.skins.len();
                                    face_model.model.skins.push(item.skin.clone());
                                    face_model.skins.push(skin);
                                    face_skins.hair = Some(index);
                                }
                            }
                            None => warnings.push(format!(
                                "hair model ID {} is absent from elements.data; no hair skin was added",
                                customized.id_hair_model
                            )),
                        }
                    }
                    if design.gender == Gender::Male && customized.id_moustache_skin != 0 {
                        match assets
                            .catalog
                            .moustache_item(customized.id_moustache_skin as u32)
                            .cloned()
                        {
                            Some(item) => {
                                if let Some(skin) = load_optional_face_skin(
                                    assets,
                                    &item.path,
                                    &format!("goatee skin {}", item.id),
                                    &mut warnings,
                                ) {
                                    let index = face_model.skins.len();
                                    face_model.model.skins.push(item.path.clone());
                                    face_model.skins.push(skin);
                                    face_skins.goatee = Some(index);
                                }
                            }
                            None => warnings.push(format!(
                                "goatee skin ID {} is absent from elements.data; no goatee skin was added",
                                customized.id_moustache_skin
                            )),
                        }
                    }
                    if design.gender == Gender::Male
                        && design.class != Class::Barbarian
                        && customized.id_faling_skin != 0
                    {
                        match assets
                            .catalog
                            .faling_item(customized.id_faling_skin as u32)
                            .cloned()
                        {
                            Some(item) => {
                                if let Some(skin) = load_optional_face_skin(
                                    assets,
                                    &item.path,
                                    &format!("faling skin {}", item.id),
                                    &mut warnings,
                                ) {
                                    let index = face_model.skins.len();
                                    face_model.model.skins.push(item.path.clone());
                                    face_model.skins.push(skin);
                                    face_skins.faling = Some(index);
                                }
                            }
                            None => warnings.push(format!(
                                "faling skin ID {} is absent from elements.data; no faling skin was added",
                                customized.id_faling_skin
                            )),
                        }
                    }

                    let mut texture_stages = Vec::new();
                    apply_face_textures_and_colors(
                        &effective_design,
                        &face_skins,
                        &mut face_model,
                        assets,
                        &mut texture_stages,
                        &mut warnings,
                    )?;

                    let face_config = FaceConfig::load(assets)?;
                    let face_resources = FaceResources::load(&effective_design, assets, &mut warnings);
                    let rig = face::evaluate_face(
                        &face_model.skeleton,
                        face_config,
                        &effective_design,
                        &face_resources,
                    )?;
                    let face_controls = rig
                        .controlled_bones()
                        .map(|(bone, matrix)| BoneControl { bone, matrix })
                        .collect::<Vec<_>>();


                    let face_neck = bone_index(&face_model.skeleton, "脖子对齐")
                        .ok_or("face skeleton has no 脖子对齐 attachment bone")?;
                    let original_neck =
                        Mat4::from_cols_array(&face_model.skeleton.bones[face_neck].relative);
                    if !original_neck.is_finite() || !original_neck.inverse().is_finite() {
                        return Err("non-invertible/non-finite native neck attachment matrix".into());
                    }
                    Ok((
                        face_model,
                        face_skins,
                        texture_stages,
                        face_controls,
                        face_neck,
                        original_neck,
                    ))
                })();

                match face_result {
                    Ok((model, skins, stages, controls, neck, original)) => {
                        face_model = Some(model);
                        face_skins = skins;
                        texture_stages = stages;
                        face_controls = controls;
                        face_neck = Some(neck);
                        original_neck = Some(original);
                    }
                    Err(error) => warnings.push(format!(
                        "separate face rig unavailable: {error}; rendering the body's own head geometry instead"
                    )),
                }
            }
        }
        // A missing separate face package is normal for newer classes (Seeker,
        // Mystic, Duskblade, Stormbringer, Bard) and for HD: those rigs draw
        // their head from the body or head skin, so it is not a warning. The
        // Designer panel reports the missing face customization separately.
        // The classic head SKI duplicates the head the separate face rig draws,
        // so it is hidden only when that face rig actually loaded. A client
        // without a face package (for example Bard) draws its head from this
        // head skin, and so does the HD rig.
        // The classic head SKI is hidden only when the separate face rig
        // replaces it. In several later clients the face package holds just
        // the facial features (two meshes, e.g. Psychic and Assassin in 1.8.4)
        // while the head SKI still carries the skull and hair; hiding it there
        // removes the head. Only a face rig with at least as many meshes as the
        // head skin covers the whole head.
        let face_mesh_count: usize = face_model
            .as_ref()
            .map(|face| face.skins.iter().map(|skin| skin.data.meshes.len()).sum())
            .unwrap_or(0);
        body.hidden_meshes = match head_skin_index {
            Some(skin)
                if !hd_rig
                    && face_model.is_some()
                    && classic_head_hidden_by_face(face_mesh_count, head_mesh_count) =>
            {
                (0..head_mesh_count).map(|mesh| (skin, mesh)).collect()
            }
            _ => std::collections::HashSet::new(),
        };
        let body_scales = body_scales(&body.skeleton, &design);

        let mut weapons = Vec::new();
        if design.equipment.weapon != 0 {
            let weapon = assets
                .catalog
                .weapon(design.equipment.weapon)
                .cloned()
                .ok_or_else(|| {
                    format!(
                        "weapon ID {} is absent from the loaded elements.data catalogue",
                        design.equipment.weapon
                    )
                })?;
            for (path, ordinary_hook, right) in [
                (weapon.right_model, "HH_righthandweapon", true),
                (weapon.left_model, "HH_lefthandweapon", false),
            ] {
                // elements.data uses "0" for an absent hand model (for
                // example weapon 19's left hand). It is not an archive path.
                if path.is_empty() || path == "0" {
                    continue;
                }
                // Weapons tolerate missing clips and unresolved combined-action
                // bases: the shipped 剑盾 set has `火 -> 剑` with no SMD action,
                // and the client still attaches and draws it.
                let (mut asset, weapon_warnings) =
                    ModelAsset::load_tolerant_with(&path, |path| assets.read(path))
                        .map_err(|error| format!("weapon {} ({path}): {error}", weapon.id))?;
                for warning in weapon_warnings {
                    warnings.push(format!(
                        "weapon {} ({path}): {warning}; the weapon stays equipped and that clip is skipped",
                        weapon.id
                    ));
                }
                apply_weapon_material(&mut asset);
                let hook_names: Vec<&str> = asset
                    .skeleton
                    .hooks
                    .iter()
                    .map(|hook| hook.name.as_str())
                    .collect();
                let soulsphere = right
                    && design.class == Class::Psychic
                    && hook_names.contains(&"CC_qiu")
                    && body.skeleton.hooks.iter().any(|hook| hook.name == "HH_qiu");
                let child_hook = weapon_child_hook(right, &hook_names);
                let special_hook = weapon_parent_hook(
                    design.class,
                    weapon.major_type,
                    soulsphere,
                    right,
                    ordinary_hook,
                );
                let hook = if body
                    .skeleton
                    .hooks
                    .iter()
                    .any(|hook| hook.name == special_hook)
                {
                    special_hook
                } else {
                    ordinary_hook
                };
                weapons.push(WeaponModel {
                    asset,
                    hook,
                    child_hook,
                    state_actions: soulsphere,
                });
            }
        }
        let class_speeds = assets
            .catalog
            .speeds(design.class)
            .ok_or_else(|| format!("missing native class speeds for {}", design.class.name()))?;
        let flight = if design.equipment.flight == 0 {
            None
        } else {
            let item = assets
                .catalog
                .flight(design.equipment.flight)
                .cloned()
                .ok_or_else(|| {
                    format!(
                        "flight item {} is absent from the loaded elements.data catalogue",
                        design.equipment.flight
                    )
                })?;
            if !item.allows(design.class) {
                return Err(format!(
                    "flight item {} does not allow {}",
                    item.id,
                    design.class.name()
                ));
            }
            if item.model.is_empty() || item.model == "0" {
                return Err(format!("flight item {} has no model", item.id));
            }
            let (parent_hook, child_hook) = match item.mode {
                FlightMode::FlySword => (
                    Some(flight_body_hook(&body.skeleton, "HH_feijian", "HH_chibang")),
                    "CC_feijian",
                ),
                FlightMode::Wing => (
                    Some(flight_body_hook(&body.skeleton, "HH_chibang", "HH_feijian")),
                    "CC_chibang",
                ),
                // Native CECPlayer::AddChildModel attaches double wheels
                // independently to HH_左脚 and HH_右脚. Both wheel ECMs use
                // the CC_feijian pivot, even though the body hooks differ.
                FlightMode::DoubleWheel => (None, "CC_feijian"),
            };
            let model_parts: Vec<(String, &'static str)> =
                if let Some(parent_hook) = parent_hook {
                    vec![(item.model.clone(), parent_hook)]
                } else {
                    if item.secondary_model.is_empty() || item.secondary_model == "0" {
                        return Err(format!(
                            "double-wheel flight item {} has no secondary (right-foot) model",
                            item.id
                        ));
                    }
                    for hook_name in ["HH_左脚", "HH_右脚"] {
                        if !body
                            .skeleton
                            .hooks
                            .iter()
                            .any(|hook| hook.name == hook_name)
                        {
                            return Err(format!(
                                "double-wheel flight item {} requires the {hook_name} body hanger; the selected rig does not provide it",
                                item.id
                            ));
                        }
                    }
                    // Keep two separate model instances even when both records
                    // name the same ECM: native loads pWing and pWing2 and
                    // attaches them to opposite feet.
                    vec![
                        (item.model.clone(), "HH_左脚"),
                        (item.secondary_model.clone(), "HH_右脚"),
                    ]
                };
            let mut parts = Vec::with_capacity(model_parts.len());
            for (model_path, parent_hook) in model_parts {
                // ChangeWing loads wings/fly-swords with LSF_UNIQUESKIN. Keep its
                // native missing-SKI tolerance visible as warnings, not a fatal
                // equipment error or an unrelated replacement model.
                let (mut asset, skin_warnings) =
                    ModelAsset::load_unique_with(&model_path, |path| assets.read(path)).map_err(
                        |error| format!("flight item {} ({model_path}): {error}", item.id),
                    )?;
                for warning in skin_warnings {
                    warnings.push(format!(
                        "flight item {} ({model_path}): {warning}; native unique-skin loading continued without that skin and installed no substitute",
                        item.id
                    ));
                }
                if asset.skins.is_empty() {
                    warnings.push(format!(
                        "flight item {} ({model_path}) has no drawable skin; its rig and flight movement remain available",
                        item.id
                    ));
                }
                apply_reflect_prefix_shader(&mut asset);
                parts.push(FlightPart {
                    asset,
                    model_path,
                    parent_hook,
                    child_hook,
                });
            }
            Some(FlightModel {
                parts,
                mode: item.mode,
                kind: item.kind_for(design.class),
                normal_speed: item.normal_speed,
                rush_speed: item.rush_speed,
            })
        };
        let mount = if design.equipment.mount == 0 {
            None
        } else {
            let item = assets
                .catalog
                .mount(design.equipment.mount)
                .cloned()
                .ok_or_else(|| {
                    format!(
                        "mount {} is absent from the loaded client's Ride-pet records",
                        design.equipment.mount
                    )
                })?;
            if !item.allows_class_id(design.class.index() as u32) {
                return Err(format!(
                    "mount {} does not allow {}",
                    item.id,
                    design.class.name()
                ));
            }
            if !item.has_loadable_model() {
                return Err(format!("mount {} has no loadable model path", item.id));
            }
            // CECPlayer::LoadPetModel loads the rig with LSF_NOSKIN, then
            // attaches the SKI obtained by changing the ECM extension. It also
            // uses the armor-reflection replacement shader for the pet.
            let (mut asset, track_warnings) =
                ModelAsset::load_without_skins_with_report(&item.model, |path| assets.read(path))
                    .map_err(|error| format!("mount {} ({}): {error}", item.id, item.model))?;
            for warning in track_warnings {
                warnings.push(format!(
                    "mount {} animation unavailable: {warning}; that action will use the bind pose",
                    item.id
                ));
            }
            let skin_path = ecmodel::normalize(&item.model)
                .rsplit_once('.')
                .map(|(stem, _)| format!("{stem}.ski"))
                .ok_or_else(|| format!("mount {} has an invalid model path", item.id))?;
            asset.skins.push(
                load_skin(assets, &skin_path)
                    .map_err(|error| format!("mount {} skin ({skin_path}): {error}", item.id))?,
            );
            let mut invalid_vertices = 0;
            let mut discarded_triangles = 0;
            for skin in &asset.skins {
                for mesh in &skin.data.meshes {
                    invalid_vertices += mesh
                        .vertices
                        .iter()
                        .filter(|vertex| model_asset::has_nonfinite_weights(vertex))
                        .count();
                    discarded_triangles += model_asset::nonfinite_weight_triangle_count(mesh);
                }
            }
            if invalid_vertices != 0 {
                warnings.push(format!(
                    "mount {} ({}) has {invalid_vertices} non-finite weighted vertices in {skin_path}; source weights are preserved and {discarded_triangles} referenced triangles are not submitted",
                    item.id, item.name
                ));
            }
            apply_armor_reflect_shader(&mut asset);
            Some(MountModel {
                asset,
                speed: item.speed_a,
                speed_per_level: item.speed_b,
                sound_type: item.sound_type,
            })
        };
        if customized.id_third_eye != 0 {
            warnings.push(format!(
                "third-eye GFX ID {} is retained in the design but is not part of the static character assembly",
                customized.id_third_eye
            ));
        }

        Ok(Self {
            design,
            body,
            face: face_model,
            weapons,
            flight,
            mount,
            class_speeds,
            equipment,
            face_skins,
            face_texture_stages: texture_stages,
            warnings,
            body_scales,
            face_controls,
            body_head,
            face_neck,
            original_neck,
        })
    }

    /// Apply the inexpensive body-proportion part of a design edit without
    /// rebuilding body, face, equipment, flight and mount assets. Callers must
    /// first verify that no field other than the six native body scales changed.
    pub fn apply_body_scale_design(&mut self, design: CharacterDesign) {
        self.body_scales = body_scales(&self.body.skeleton, &design);
        self.design = design;
    }

    /// Evaluate the authored bind pose, including body scales, face-bone
    /// controllers, head attachment, and weapon hooks.
    pub fn bind_pose(&self, world: Mat4) -> Result<CharacterPose, String> {
        self.sampled_pose(None, world, TravelAnimation::default())
    }

    /// Evaluate one direct SMD base action while preserving the customized
    /// body scales, face controllers, head attachment, and weapon hooks.
    pub fn action_pose(
        &self,
        action: usize,
        seconds: f32,
        world: Mat4,
    ) -> Result<CharacterPose, String> {
        self.sampled_pose(Some((action, seconds)), world, TravelAnimation::default())
    }

    pub fn sampled_pose(
        &self,
        sample: Option<(usize, f32)>,
        world: Mat4,
        travel: TravelAnimation,
    ) -> Result<CharacterPose, String> {
        let mut pose = CharacterPose::default();
        self.sampled_pose_into(sample, world, travel, &mut pose)?;
        Ok(pose)
    }

    /// Refresh caller-owned poses in place so their bone matrices and compiled
    /// skeleton/action plans survive across animation frames.
    pub fn sampled_pose_into(
        &self,
        sample: Option<(usize, f32)>,
        world: Mat4,
        travel: TravelAnimation,
        out: &mut CharacterPose,
    ) -> Result<(), String> {
        let evaluate_body_into = |world: Mat4, body_pose: &mut Pose| -> Result<(), String> {
            let (tracks, seconds): (&[crate::animation::BoneTrack], f32) = match sample {
                Some((action, seconds)) => {
                    let set = self
                        .body
                        .tracks
                        .get(action)
                        .ok_or("character action index out of range")?;
                    let tracks: &[crate::animation::BoneTrack] = match set {
                        Some(tracks) => &tracks.tracks,
                        None if self
                            .body
                            .model
                            .actions
                            .get(action)
                            .is_some_and(|clip| clip.track_file.is_empty())
                            && !self.body.skeleton.embedded_tracks.is_empty() =>
                        {
                            &self.body.skeleton.embedded_tracks
                        }
                        // A missing external clip follows native player
                        // behavior: keep the character drawable in its bind pose.
                        None => &[],
                    };
                    (tracks, seconds)
                }
                None => (&[], 0.0),
            };
            pose::evaluate_controlled_into(
                &self.body.skeleton,
                tracks,
                seconds,
                world,
                &[],
                &self.body_scales,
                body_pose,
            )
        };
        let body_world = if travel.state == TravelState::Mounted {
            let model = self
                .mount
                .as_ref()
                .ok_or("mounted state requires an assembled Ride pet")?;
            evaluate_asset_into(
                &model.asset,
                travel.mount,
                world,
                out.mount.get_or_insert_with(Pose::default),
            )?;
            // Native riding hangs the player on the pet, not the pet on the
            // player. Evaluate the rider's animated CC hook at identity first.
            evaluate_body_into(Mat4::IDENTITY, &mut out.body)?;
            let rider = model_asset::hook_matrix(&self.body.skeleton, &out.body, "CC_ride")?;
            let parent = model_asset::hook_matrix(
                &model.asset.skeleton,
                out.mount.as_ref().expect("mount pose was written above"),
                "HH_ride",
            )?;
            hanger_world(parent, rider)?
        } else {
            out.mount = None;
            world
        };
        evaluate_body_into(body_world, &mut out.body)?;
        // CECFace is a separate optional rig. Newer clients can provide a
        // complete body ECM/SKI without the head/face BON/SKI package.
        match (&self.face, self.body_head, self.original_neck) {
            (Some(face_model), Some(body_head), Some(original_neck)) => {
                let head = out
                    .body
                    .absolute
                    .get(body_head)
                    .ok_or("character head bone is outside the body pose")?;
                // CECFace::Tick: InverseTM(originalNeck) * headAbsolute.
                // Matrices are transposed native matrices, so reverse product.
                let face_world = *head * original_neck.inverse();
                if !face_world.is_finite() {
                    return Err("non-finite face attachment transform".into());
                }
                pose::evaluate_controlled_into(
                    &face_model.skeleton,
                    &[],
                    0.0,
                    face_world,
                    &self.face_controls,
                    &[],
                    out.face.get_or_insert_with(Pose::default),
                )?;
            }
            (None, _, _) => out.face = None,
            _ => return Err("separate face rig has incomplete body attachment data".into()),
        }
        if out.weapons.len() != self.weapons.len() {
            out.weapons.resize_with(self.weapons.len(), Pose::default);
        }
        for (index, weapon) in self.weapons.iter().enumerate() {
            let parent = model_asset::hook_matrix(&self.body.skeleton, &out.body, weapon.hook)?;
            let sample = if weapon.state_actions {
                travel.weapon
            } else {
                None
            };
            if let Some(child_hook) = weapon.child_hook {
                // CECPlayer::AttachWeapon supplies both HH and the weapon's own
                // CC hook. A3DSkinModelHanger evaluates an animation-driven CC
                // at identity, then uses its inverse for the final attachment.
                // This is essential for HH_qiu: it is a body-root hook, while
                // the soulsphere's authored action supplies its hand-side path.
                evaluate_weapon_into(
                    &weapon.asset,
                    sample,
                    Mat4::IDENTITY,
                    &mut out.weapons[index],
                )?;
                let child = model_asset::hook_matrix(
                    &weapon.asset.skeleton,
                    &out.weapons[index],
                    child_hook,
                )?;
                let attached = hanger_world(parent, child)?;
                evaluate_weapon_into(&weapon.asset, sample, attached, &mut out.weapons[index])?;
            } else {
                evaluate_weapon_into(&weapon.asset, sample, parent, &mut out.weapons[index])?;
            }
        }
        if travel.state == TravelState::Flying {
            let model = self
                .flight
                .as_ref()
                .ok_or("flying state requires an assembled flight item")?;
            if out.flight.len() != model.parts.len() {
                out.flight.resize_with(model.parts.len(), Pose::default);
            }
            for (index, part) in model.parts.iter().enumerate() {
                let sample = travel.flight.get(index).copied().flatten();
                evaluate_asset_into(&part.asset, sample, Mat4::IDENTITY, &mut out.flight[index])?;
                let child = model_asset::hook_matrix(
                    &part.asset.skeleton,
                    &out.flight[index],
                    part.child_hook,
                )?;
                let parent =
                    model_asset::hook_matrix(&self.body.skeleton, &out.body, part.parent_hook)?;
                let attached = hanger_world(parent, child)?;
                evaluate_asset_into(&part.asset, sample, attached, &mut out.flight[index])?;
            }
        } else {
            out.flight.clear();
        }
        out.travel = travel.state;
        Ok(())
    }

    pub fn meshes_from_pose(&self, pose: &CharacterPose) -> Result<CharacterMeshes, String> {
        let mut meshes = CharacterMeshes::default();
        self.meshes_from_pose_into(pose, &mut meshes)?;
        Ok(meshes)
    }

    /// Refresh caller-owned mesh descriptors in place, keeping every vertex
    /// buffer allocation alive between frames.
    pub fn meshes_from_pose_into(
        &self,
        pose: &CharacterPose,
        out: &mut CharacterMeshes,
    ) -> Result<(), String> {
        if pose.weapons.len() != self.weapons.len() {
            return Err("weapon pose count does not match the assembled character".into());
        }
        self.body.meshes_from_pose_into(&pose.body, &mut out.body)?;
        match (&self.face, &pose.face) {
            (Some(model), Some(pose)) => model.meshes_from_pose_into(pose, &mut out.face)?,
            (None, None) => out.face.clear(),
            (Some(_), None) => return Err("separate face asset has no evaluated face pose".into()),
            (None, Some(_)) => return Err("face pose exists without a separate face asset".into()),
        }
        if pose.travel == TravelState::Mounted {
            // CECPlayer hides hand weapons while riding.
            out.weapons.clear();
        } else {
            if out.weapons.len() != self.weapons.len() {
                out.weapons.resize_with(self.weapons.len(), Vec::new);
            }
            for (index, (weapon, pose)) in self.weapons.iter().zip(&pose.weapons).enumerate() {
                weapon
                    .asset
                    .meshes_from_pose_into(pose, &mut out.weapons[index])?;
            }
        }
        if pose.flight.is_empty() {
            out.flight.clear();
        } else {
            let model = self
                .flight
                .as_ref()
                .ok_or("flight pose has no assembled flight model")?;
            if pose.flight.len() != model.parts.len() {
                return Err("flight pose count does not match the assembled flight model".into());
            }
            if out.flight.len() != model.parts.len() {
                out.flight.resize_with(model.parts.len(), Vec::new);
            }
            for (index, (part, pose)) in model.parts.iter().zip(&pose.flight).enumerate() {
                part.asset
                    .meshes_from_pose_into(pose, &mut out.flight[index])?;
            }
        }
        match (&self.mount, &pose.mount) {
            (Some(model), Some(pose)) => model.asset.meshes_from_pose_into(pose, &mut out.mount)?,
            (None, None) | (Some(_), None) => out.mount.clear(),
            (None, Some(_)) => return Err("mount pose has no assembled Ride pet".into()),
        }
        Ok(())
    }

    pub fn face_neck_bone(&self) -> Option<usize> {
        self.face_neck
    }
}

fn evaluate_asset_into(
    asset: &ModelAsset,
    sample: Option<(usize, f32)>,
    world: Mat4,
    pose: &mut Pose,
) -> Result<(), String> {
    let (tracks, seconds): (&[crate::animation::BoneTrack], f32) = match sample {
        Some((action, seconds)) => {
            let set = asset
                .tracks
                .get(action)
                .ok_or("travel model action index out of range")?;
            let tracks = match set {
                Some(tracks) => &tracks.tracks,
                None if !asset.skeleton.embedded_tracks.is_empty() => {
                    &asset.skeleton.embedded_tracks
                }
                None => return Err("travel model action has no external or embedded tracks".into()),
            };
            (tracks, seconds)
        }
        None => (&[], 0.0),
    };
    // Player travel rigs use the same fake/flipped and controller-only joints
    // as bodies and weapons. Non-animation joints retain their authored local
    // transforms instead of being misread as animation tracks.
    pose::evaluate_into(&asset.skeleton, tracks, seconds, world, pose)
}

fn evaluate_weapon_into(
    asset: &ModelAsset,
    sample: Option<(usize, f32)>,
    world: Mat4,
    pose: &mut Pose,
) -> Result<(), String> {
    let (tracks, seconds): (&[crate::animation::BoneTrack], f32) = match sample {
        Some((action, seconds)) => {
            let set = asset
                .tracks
                .get(action)
                .ok_or("weapon action index out of range")?;
            let tracks = match set {
                Some(tracks) => &tracks.tracks,
                None if !asset.skeleton.embedded_tracks.is_empty() => {
                    &asset.skeleton.embedded_tracks
                }
                None => return Err("weapon action has no external or embedded tracks".into()),
            };
            (tracks, seconds)
        }
        None => (&[], 0.0),
    };
    pose::evaluate_controlled_into(&asset.skeleton, tracks, seconds, world, &[], &[], pose)
}

/// Column-transform equivalent of the native row-vector hanger update
/// `inverse(CC) * offset * parent_HH`, with the identity offset used by these
/// player/pet models. The (possibly animated) child CC pose is always evaluated
/// at identity first.
fn hanger_world(parent: Mat4, child: Mat4) -> Result<Mat4, String> {
    if !parent.is_finite() || !child.is_finite() {
        return Err("non-finite native hanger input".into());
    }
    let world = parent * child.inverse();
    if !world.is_finite() {
        return Err("non-invertible/non-finite native hanger transform".into());
    }
    Ok(world)
}

fn bone_index(skeleton: &Skeleton, name: &str) -> Option<usize> {
    skeleton.bones.iter().position(|bone| bone.name == name)
}

/// Evaluate the skeleton's unanimated, model-space bone transforms. This
/// mirrors the bind-local hierarchy accumulation used by the pose evaluator.
fn bind_pose_absolute_matrices(skeleton: &crate::skeleton::Skeleton) -> Result<Vec<Mat4>, String> {
    fn visit(
        index: usize,
        skeleton: &crate::skeleton::Skeleton,
        resolved: &mut [Option<Mat4>],
        visiting: &mut [bool],
    ) -> Result<Mat4, String> {
        if let Some(matrix) = resolved.get(index).copied().flatten() {
            return Ok(matrix);
        }
        let Some(active) = visiting.get_mut(index) else {
            return Err(format!("bone index {index} is out of range"));
        };
        if *active {
            return Err(format!("bone hierarchy cycles at index {index}"));
        }
        *active = true;
        let bone = skeleton
            .bones
            .get(index)
            .ok_or_else(|| format!("bone index {index} is out of range"))?;
        let local = Mat4::from_cols_array(&bone.relative);
        if !local.is_finite() {
            return Err(format!(
                "bone {:?} has a non-finite bind transform",
                bone.name
            ));
        }
        let absolute = if bone.parent < 0 {
            if bone.parent != -1 {
                return Err(format!(
                    "bone {:?} has invalid parent {}",
                    bone.name, bone.parent
                ));
            }
            local
        } else {
            visit(bone.parent as usize, skeleton, resolved, visiting)? * local
        };
        visiting[index] = false;
        resolved[index] = Some(absolute);
        Ok(absolute)
    }

    let mut resolved = vec![None; skeleton.bones.len()];
    let mut visiting = vec![false; skeleton.bones.len()];
    for index in 0..skeleton.bones.len() {
        visit(index, skeleton, &mut resolved, &mut visiting)?;
    }
    resolved
        .into_iter()
        .map(|matrix| matrix.ok_or_else(|| "bone bind transform was not resolved".into()))
        .collect()
}

/// Convert a hook's local matrix from one bone coordinate frame to another
/// without changing its model-space bind-pose placement.
fn rebase_hook_local_matrix(
    source_bone: Mat4,
    target_bone: Mat4,
    source_hook: Mat4,
) -> Result<Mat4, String> {
    if !source_bone.is_finite() || !target_bone.is_finite() || !source_hook.is_finite() {
        return Err("source or target hook transform is non-finite".into());
    }
    let determinant = target_bone.determinant();
    if !determinant.is_finite() || determinant.abs() <= 1.0e-8 {
        return Err("target bone bind transform is not invertible".into());
    }
    let rebased = target_bone.inverse() * source_bone * source_hook;
    if !rebased.is_finite() {
        return Err("rebased hook transform is non-finite".into());
    }
    Ok(rebased)
}

fn rebase_hook_for_skeleton(
    hook: &crate::skeleton::Hook,
    source: &crate::skeleton::Skeleton,
    target: &crate::skeleton::Skeleton,
    source_bind: &[Mat4],
    target_bind: &[Mat4],
) -> Result<Option<crate::skeleton::Hook>, String> {
    if hook.bone < 0 {
        return Ok((hook.bone == -1).then(|| hook.clone()));
    }
    let source_index = hook.bone as usize;
    let Some(source_bone) = source.bones.get(source_index) else {
        return Ok(None);
    };
    let Some(target_index) = target
        .bones
        .iter()
        .position(|bone| bone.name == source_bone.name)
    else {
        return Ok(None);
    };
    let (Some(&source_absolute), Some(&target_absolute)) =
        (source_bind.get(source_index), target_bind.get(target_index))
    else {
        return Ok(None);
    };
    let local = Mat4::from_cols_array(&hook.matrix);
    let rebased = rebase_hook_local_matrix(source_absolute, target_absolute, local)?;
    let mut transferred = hook.clone();
    transferred.bone =
        i32::try_from(target_index).map_err(|_| "target hook bone index exceeds i32")?;
    transferred.matrix = rebased.to_cols_array();
    Ok(Some(transferred))
}

fn flight_body_hook(
    skeleton: &Skeleton,
    preferred: &'static str,
    fallback: &'static str,
) -> &'static str {
    if skeleton.hooks.iter().any(|hook| hook.name == preferred) {
        preferred
    } else if skeleton.hooks.iter().any(|hook| hook.name == fallback) {
        fallback
    } else {
        preferred
    }
}

/// Whether a loaded separate face rig replaces the classic head SKI. The
/// classic face package carries the whole head (8+ meshes on Blademaster);
/// later clients such as Psychic and Assassin ship only two facial-feature
/// meshes (`model人脸_0`, `model人脸_5`) and keep the skull and hair in the
/// classic head SKI, so that head SKI must stay visible.
fn classic_head_hidden_by_face(face_meshes: usize, head_meshes: usize) -> bool {
    face_meshes > 0 && head_meshes > 0 && face_meshes >= head_meshes
}

/// Old v8 equipment SKIs carry no joint names: their vertex joint numbers
/// index the classic class skeleton (35 joints for 武侠男). Binding those
/// numbers to the 108-bone HD skeleton attaches each armor vertex to the
/// wrong bone and stretches the armor. Rewrite the numbers through the
/// classic-to-HD bone name map once at assembly time; the v8 runtime path
/// then addresses HD skeleton indices directly.
fn remap_legacy_hd_skins(
    design: &CharacterDesign,
    skeleton: &Skeleton,
    skins: &mut [SkinAsset],
    assets: &mut Assets,
    warnings: &mut Vec<String>,
) {
    let legacy: Vec<usize> = skins
        .iter()
        .enumerate()
        .filter(|(_, skin)| {
            skin.data.version < 9
                && skin.data.meshes.iter().any(|mesh| {
                    mesh.rigid_bone.is_some() || mesh.vertices.iter().any(|v| v.joints != [0; 4])
                })
        })
        .map(|(index, _)| index)
        .collect();
    if legacy.is_empty() {
        return;
    }
    let classic_path = design.class.body_model(design.gender);
    let classic = match ModelAsset::load_without_skins_with(&classic_path, |path| assets.read(path))
    {
        Ok(model) => model,
        Err(error) => {
            warnings.push(format!(
                "HD armor skins use the classic joint order, but {classic_path} could not be read for the joint map: {error}"
            ));
            return;
        }
    };
    let bones = &classic.skeleton.bones;
    let mut map = Vec::with_capacity(bones.len());
    let mut resolved = 0usize;
    for start in 0..bones.len() {
        // A classic-only bone such as Venomancer's Bip01 Tail has no HD
        // counterpart; its vertices follow the nearest mapped ancestor.
        let mut current = Some(start);
        let mut found = None;
        while let Some(index) = current {
            if let Some(hd) = skeleton
                .bones
                .iter()
                .position(|bone| bone.name == bones[index].name)
            {
                found = Some(hd);
                break;
            }
            let parent = bones[index].parent;
            current = usize::try_from(parent)
                .ok()
                .filter(|&parent| parent != index && parent < bones.len());
        }
        match found {
            Some(hd) => {
                resolved += 1;
                map.push(hd);
            }
            None => map.push(start.min(skeleton.bones.len().saturating_sub(1))),
        }
    }
    if resolved == 0 {
        warnings.push(format!(
            "HD skeleton shares no bone name with the classic skeleton in {classic_path}; classic armor skins keep their original joint numbers"
        ));
        return;
    }
    for index in legacy {
        for mesh in &mut skins[index].data.meshes {
            if let Some(bone) = mesh.rigid_bone {
                if let Ok(slot) = usize::try_from(bone) {
                    if let Some(&mapped) = map.get(slot) {
                        mesh.rigid_bone = i32::try_from(mapped).ok();
                    }
                }
            }
            for vertex in &mut mesh.vertices {
                for joint in &mut vertex.joints {
                    if let Some(&mapped) = map.get(usize::from(*joint)) {
                        if let Ok(mapped) = u8::try_from(mapped) {
                            *joint = mapped;
                        }
                    }
                }
            }
        }
    }
}

fn load_skin(assets: &mut Assets, path: &str) -> Result<SkinAsset, String> {
    let path = ecmodel::normalize(path);
    let bytes = assets.read(&path)?;
    let data = skin::Skin::parse(&bytes).map_err(|error| format!("{path}: {error}"))?;
    Ok(SkinAsset { path, data })
}

fn load_optional_face_skin(
    assets: &mut Assets,
    path: &str,
    label: &str,
    warnings: &mut Vec<String>,
) -> Option<SkinAsset> {
    if path.is_empty() {
        warnings.push(format!("{label} has an empty SKI path; no skin was added"));
        return None;
    }
    match load_skin(assets, path) {
        Ok(skin) => Some(skin),
        Err(error) => {
            warnings.push(format!(
                "{label} could not be loaded: {error}; no skin was added"
            ));
            None
        }
    }
}

fn apply_head_hair_override(
    effective: &mut CharacterDesign,
    original: &CharacterDesign,
    catalog: &Catalog,
) -> Result<(), String> {
    // Orc UpdateHairModel returns before reading helmet hair fields.
    if original.class == Class::Barbarian {
        return Ok(());
    }
    let (id, fashion) = if original.equipment.fashion_mode {
        (original.equipment.fashion_head, true)
    } else {
        (original.equipment.head, false)
    };
    if id == 0 {
        return Ok(());
    }
    if fashion {
        let item = catalog
            .fashion_item(id)
            .ok_or_else(|| format!("fashion head ID {id} is absent from elements.data"))?;
        effective.customize.face.id_hair_model = item.id_hair as u16;
        effective.customize.face.id_hair_tex = item.id_hair_texture as u16;
    } else {
        let item = catalog
            .armor_item(id)
            .ok_or_else(|| format!("armor head ID {id} is absent from elements.data"))?;
        if item.id_hair != 0 {
            effective.customize.face.id_hair_model = item.id_hair as u16;
        }
        if item.id_hair_texture != 0 {
            effective.customize.face.id_hair_tex = item.id_hair_texture as u16;
        }
    }
    Ok(())
}

fn target_index(slot: ArmorSlot) -> usize {
    match slot {
        ArmorSlot::Upper => 0,
        ArmorSlot::Wrist => 1,
        ArmorSlot::Lower => 2,
        ArmorSlot::Foot => 3,
        ArmorSlot::Head => unreachable!(),
    }
}

fn location_target(location: i32) -> Option<ArmorSlot> {
    match location {
        1 | 5 | 6 | 8 => Some(ArmorSlot::Upper),
        2 => Some(ArmorSlot::Wrist),
        3 | 7 => Some(ArmorSlot::Lower),
        4 => Some(ArmorSlot::Foot),
        _ => None,
    }
}

fn plan_equipment(design: &CharacterDesign, assets: &Assets) -> Result<Vec<EquipmentPart>, String> {
    let catalog = &assets.catalog;
    let hd = assets.rig_is_hd(design.class, design.gender);
    let fashion = design.equipment.fashion_mode;
    let mut parts: [Option<EquipmentPart>; 4] = std::array::from_fn(|_| None);
    let mut show_mask = 0_u32;
    for slot in [
        ArmorSlot::Upper,
        ArmorSlot::Wrist,
        ArmorSlot::Lower,
        ArmorSlot::Foot,
    ] {
        let id = if fashion {
            design.equipment.fashion(slot)
        } else {
            design.equipment.armor(slot)
        };
        let basic_location = target_index(slot) as i32 + 1;
        if id == 0 {
            // Only explicitly marked starter/reset slots retain CECPlayer's
            // class/gender default-SKI fallback. An ordinary Designer zero is
            // empty and exposes the base body, including in fashion mode.
            if !fashion && design.equipment.native_default_armor(slot) {
                show_mask |= 1 << basic_location;
                let path = if hd {
                    assets.hd_default_armor_skin(design.class, design.gender, slot)
                } else {
                    assets.default_armor_skin_path(design.class, design.gender, slot)
                };
                if let Some(path) = path {
                    parts[target_index(slot)] = Some(EquipmentPart {
                        target: slot,
                        item_id: 0,
                        equip_location: basic_location,
                        path,
                        visible: true,
                    });
                }
            }
            continue;
        }

        let (realname, location) = if fashion {
            let item = catalog
                .fashion_item(id)
                .ok_or_else(|| format!("fashion item ID {id} is absent from elements.data"))?;
            (item.realname.clone(), item.equip_location)
        } else {
            let item = catalog
                .armor_item(id)
                .ok_or_else(|| format!("armor item ID {id} is absent from elements.data"))?;
            (item.realname.clone(), item.equip_location)
        };
        let target = location_target(location).ok_or_else(|| {
            format!("item {id} has non-body equip_location {location} in a body slot")
        })?;
        show_mask |= 1 << location;
        // LoadPlayerSkin's close/LOD0 suffix is always 一级. Essence
        // item_level is not an LOD selector.
        let path = if hd {
            assets
                .hd_equipment_skin(design.class, design.gender, &realname, 0)
                .ok_or_else(|| {
                    format!(
                        "HD model tree has no skin for item {id} ({realname}); switch to SD or pick another item"
                    )
                })?
        } else {
            assets
                .equipment_skin_path(design.class, design.gender, &realname, 0)
                .ok_or_else(|| {
                    format!(
                        "this client has no skin for item {id} ({realname}) in models.pck or models2.pck"
                    )
                })?
        };
        parts[target_index(target)] = Some(EquipmentPart {
            target,
            item_id: id,
            equip_location: location,
            path,
            visible: true,
        });
    }

    let visible = equipment_visibility(show_mask);
    for (index, part) in parts.iter_mut().enumerate() {
        if let Some(part) = part {
            part.visible = visible[index];
        }
    }
    Ok(parts.into_iter().flatten().collect())
}

/// `_get_skin_show_mask` for one armor or fashion set. Array order is upper,
/// wrist, lower, foot. Composite outfits load their covered default skins but
/// hide those slots, and LowerAndFoot also hides the separately loaded boots.
fn equipment_visibility(show_mask: u32) -> [bool; 4] {
    let mut visible = [true; 4];
    let mut lower_method = 0_i32;
    for location in 1..=8 {
        if show_mask & (1 << location) == 0 {
            continue;
        }
        match location {
            1 => {
                visible[1] = true;
                visible[2] = true;
                visible[3] = lower_method != 7;
            }
            2 => {}
            3 => {
                lower_method = 3;
                visible[3] = true;
            }
            4 => {}
            5 => {
                visible[1] = true;
                visible[2] = false;
                visible[3] = true;
            }
            6 => {
                visible[1] = false;
                visible[2] = true;
                visible[3] = lower_method != 7;
            }
            7 => {
                lower_method = 7;
                visible[3] = false;
            }
            8 => {
                visible[1] = false;
                visible[2] = false;
                visible[3] = true;
            }
            _ => unreachable!(),
        }
    }
    visible
}

fn body_scales(skeleton: &Skeleton, design: &CharacterDesign) -> Vec<BoneScale> {
    fn factor(value: u8) -> f32 {
        1.0 + (value as f32 - 128.0) / 128.0 * 0.99
    }
    let data = &design.customize;
    let head = factor(data.head_scale);
    let up = factor(data.up_scale);
    let waist = factor(data.waist_scale);
    let arm = factor(data.arm_width);
    let leg = factor(data.leg_width);
    let breast = factor(data.breast_scale);
    let mut result = Vec::new();
    let mut add = |name: &str, kind: ScaleType, factor: Vec3| {
        // Default sliders produce unit factors. Omitting them lets the ordinary
        // body rig use its retained compiled pose plan and cached cursors.
        if factor == Vec3::ONE {
            return;
        }
        if let Some(bone) = bone_index(skeleton, name) {
            result.push(BoneScale { bone, kind, factor });
        }
    };
    add(
        "Bip01 Neck",
        ScaleType::LocalNoOffset,
        Vec3::new(1.0, head, head),
    );
    add("Bip01 Head", ScaleType::Whole, Vec3::splat(head));
    if design.gender == Gender::Female {
        add("Bone01", ScaleType::Local, Vec3::splat(breast));
    }
    for name in ["Bip01 L Clavicle", "Bip01 R Clavicle"] {
        add(name, ScaleType::Local, Vec3::splat(up));
    }
    for name in ["Bip01 Spine2", "Bip01 Spine1"] {
        add(name, ScaleType::Local, Vec3::new(1.0, up, up));
    }
    add(
        "Bip01 Spine",
        ScaleType::LocalNoOffset,
        Vec3::new(1.0, waist, waist),
    );
    add(
        "Bip01 Pelvis",
        ScaleType::Local,
        Vec3::new(1.0, waist, waist),
    );
    for name in [
        "Bip01 L UpperArm",
        "Bip01 R UpperArm",
        "Bip01 L Forearm",
        "Bip01 R Forearm",
    ] {
        add(name, ScaleType::Local, Vec3::new(1.0, arm, arm));
    }
    for name in [
        "Bip01 L Thigh",
        "Bip01 R Thigh",
        "Bip01 L Calf",
        "Bip01 R Calf",
    ] {
        add(name, ScaleType::Local, Vec3::new(1.0, leg, leg));
    }
    result
}

#[derive(Clone)]
struct TextureChoice {
    base: String,
    high: Option<String>,
}

fn texture_choice(
    assets: &Assets,
    id: u16,
    label: &str,
    warnings: &mut Vec<String>,
) -> Option<FaceTexture> {
    if id == 0 {
        return None;
    }
    match assets.catalog.face_texture(id as u32).cloned() {
        Some(texture) => Some(texture),
        None => {
            warnings.push(format!(
                "{label} texture ID {id} is absent from elements.data; retaining the SKI texture"
            ));
            None
        }
    }
}

fn choice_base(texture: FaceTexture) -> TextureChoice {
    TextureChoice {
        base: texture.base,
        high: None,
    }
}

fn choice_base_high(texture: FaceTexture) -> TextureChoice {
    TextureChoice {
        base: texture.base,
        high: (!texture.high.is_empty()).then_some(texture.high),
    }
}

fn native_face_texture(class: Class, path: &str) -> String {
    let path = ecmodel::normalize(path);
    // CECFace::ChangeFaceTexture selects the `rw_` face texture for Monk and
    // Ghost (and for later classes not represented by the current Class enum).
    if !matches!(class, Class::Psychic | Class::Assassin) {
        return path;
    }
    match path.rsplit_once('/') {
        Some((directory, file)) => format!("{directory}/rw_{file}"),
        None => format!("rw_{path}"),
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_face_textures_and_colors(
    design: &CharacterDesign,
    slots: &FaceSkinSlots,
    model: &mut ModelAsset,
    assets: &Assets,
    stages: &mut Vec<FaceTextureStage>,
    warnings: &mut Vec<String>,
) -> Result<(), String> {
    let data = &design.customize.face;
    let face_choice = texture_choice(assets, data.id_face_tex, "face", warnings)
        .map(choice_base)
        .and_then(|mut choice| {
            // Orc ChangeFaceTexture returns before inspecting or loading the
            // path. Keep any absent-ID warning above, but do not invent a
            // missing-file warning for a texture the native client never uses.
            if design.class == Class::Barbarian {
                return None;
            }
            choice.base = native_face_texture(design.class, &choice.base);
            Some(choice)
        });
    let eye_base = texture_choice(assets, data.id_eye_base_tex, "eye base", warnings);
    let eye_high = texture_choice(assets, data.id_eye_high_tex, "eye highlight", warnings);
    let eye_choice = match (eye_base, eye_high) {
        (Some(base), Some(high)) if data.id_eye_base_tex != 0 && data.id_eye_high_tex != 0 => {
            Some(TextureChoice {
                base: base.base,
                high: (!high.high.is_empty()).then_some(high.high),
            })
        }
        _ => None,
    };
    let brow_choice =
        texture_choice(assets, data.id_brow_tex, "brow", warnings).map(choice_base_high);
    let nose_choice = texture_choice(assets, data.id_nose_tex, "nose", warnings).map(choice_base);
    let mouth_choice =
        texture_choice(assets, data.id_mouth_tex, "mouth", warnings).map(choice_base_high);
    let eyeball_choice =
        texture_choice(assets, data.id_eye_ball_tex, "eyeball", warnings).map(choice_base_high);
    let moustache_choice = if design.gender == Gender::Male {
        texture_choice(assets, data.id_moustache_tex, "moustache", warnings).map(choice_base_high)
    } else {
        None
    };
    let moustache_color = if design.gender == Gender::Male {
        data.color_moustache
    } else {
        u32::MAX
    };
    for (part, color, choice) in [
        (0, data.color_face, face_choice),
        (1, data.color_eye, eye_choice),
        (2, data.color_brow, brow_choice),
        (3, data.color_mouth, mouth_choice),
        (4, data.color_face, nose_choice),
        (5, data.color_eye_ball, eyeball_choice),
        (6, moustache_color, moustache_choice),
    ] {
        apply_face_part(
            model,
            slots.face,
            part,
            color,
            data.color_face,
            choice,
            assets,
            stages,
            warnings,
        )?;
    }

    let hair_choice =
        texture_choice(assets, data.id_hair_tex, "hair", warnings).map(choice_base_high);
    if let Some(skin) = slots.hair {
        apply_extra_texture(
            model,
            skin,
            data.color_hair,
            hair_choice,
            true,
            assets,
            stages,
            warnings,
        )?;
    }
    if let Some(skin) = slots.goatee {
        let choice =
            texture_choice(assets, data.id_goatee_tex, "goatee", warnings).map(choice_base_high);
        apply_extra_texture(
            model,
            skin,
            data.color_moustache,
            choice,
            true,
            assets,
            stages,
            warnings,
        )?;
    }
    if let Some(skin) = slots.faling {
        let choice =
            texture_choice(assets, data.id_faling_tex, "faling", warnings).map(choice_base);
        apply_extra_texture(
            model,
            skin,
            u32::MAX,
            choice,
            false,
            assets,
            stages,
            warnings,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_face_part(
    model: &mut ModelAsset,
    skin: usize,
    part: usize,
    color: u32,
    skin_color: u32,
    choice: Option<TextureChoice>,
    assets: &Assets,
    stages: &mut Vec<FaceTextureStage>,
    warnings: &mut Vec<String>,
) -> Result<(), String> {
    let name = format!("model人脸_{part}");
    let Some((mesh, texture)) =
        model.skins[skin]
            .data
            .meshes
            .iter()
            .enumerate()
            .find_map(|(index, mesh)| {
                mesh.name
                    .eq_ignore_ascii_case(&name)
                    .then_some((index, mesh.texture))
            })
    else {
        // CECFace::SetPartShader treats an absent part as an unavailable
        // shader, not a load failure. Several authentic rigs (for example
        // 巫师男标准脸1.ski) contain only the base face and eyeball meshes.
        return Ok(());
    };
    // CECFace::SetPartShader applies this material override to the complete
    // base face skin whenever any native part shader is installed.
    for material in &mut model.skins[skin].data.materials {
        material.specular = [50. / 255., 50. / 255., 50. / 255., 1.];
        material.power = 10.;
    }
    if part == 4 || (part == 0 && choice.is_some()) {
        // Face and nose use the same native single-texture shader shape. Keep
        // their colour out of ordinary material modulation so vertex light and
        // specular match the adjoining body instead of being tinted again.
        model.mesh_tints.remove(&(skin, mesh));
        model
            .face_shaders
            .insert((skin, mesh), FaceShader::Face { color });
    } else {
        model.mesh_tints.insert((skin, mesh), color);
    }
    if let Some(choice) = choice {
        let stage =
            apply_texture_choice(model, skin, mesh, texture, choice, assets, stages, warnings);
        if matches!(part, 1 | 2 | 3 | 5 | 6) {
            if let Some(highlight) = stage.and_then(|stage| stage.high) {
                model.mesh_tints.remove(&(skin, mesh));
                let shader = match part {
                    1 => FaceShader::Eye {
                        color,
                        skin_color,
                        highlight,
                    },
                    2 => FaceShader::Brow {
                        color,
                        skin_color,
                        highlight,
                    },
                    3 => FaceShader::Mouth {
                        color,
                        skin_color,
                        highlight,
                    },
                    5 => FaceShader::EyeBall { color, highlight },
                    6 => FaceShader::Moustache {
                        color,
                        skin_color,
                        highlight,
                    },
                    _ => unreachable!(),
                };
                model.face_shaders.insert((skin, mesh), shader);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_extra_texture(
    model: &mut ModelAsset,
    skin: usize,
    color: u32,
    choice: Option<TextureChoice>,
    tinted: bool,
    assets: &Assets,
    stages: &mut Vec<FaceTextureStage>,
    warnings: &mut Vec<String>,
) -> Result<(), String> {
    let meshes = model.skins[skin]
        .data
        .meshes
        .iter()
        .enumerate()
        .filter(|(_, mesh)| mesh.texture == 0)
        .map(|(index, mesh)| (index, mesh.texture))
        .collect::<Vec<_>>();
    if meshes.is_empty() && choice.is_some() {
        warnings.push(format!(
            "{} has no texture-0 mesh for its customized texture",
            model.skins[skin].path
        ));
    }
    for (mesh, texture) in meshes {
        if tinted {
            model.mesh_tints.insert((skin, mesh), color);
        }
        if let Some(choice) = choice.clone() {
            let _ =
                apply_texture_choice(model, skin, mesh, texture, choice, assets, stages, warnings);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_texture_choice(
    model: &mut ModelAsset,
    skin: usize,
    mesh: usize,
    texture: i32,
    choice: TextureChoice,
    assets: &Assets,
    stages: &mut Vec<FaceTextureStage>,
    warnings: &mut Vec<String>,
) -> Option<FaceTextureStage> {
    if texture < 0 {
        warnings.push(format!(
            "{} mesh {mesh} is untextured; customized texture was not applied",
            model.skins[skin].path
        ));
        return None;
    }
    let base = ecmodel::normalize(&choice.base);
    if base.is_empty() || !assets.contains(&base) {
        warnings.push(format!(
            "missing customized texture {base}; retaining the SKI texture"
        ));
        return None;
    }
    let high = choice
        .high
        .map(|path| ecmodel::normalize(&path))
        .filter(|path| !path.is_empty());
    let high = high.and_then(|path| {
        if assets.contains(&path) {
            Some(path)
        } else {
            warnings.push(format!(
                "missing customized highlight texture {path}; highlight stage was not applied"
            ));
            None
        }
    });
    model
        .texture_overrides
        .insert((skin, texture as usize), base.clone());
    let stage = FaceTextureStage {
        skin,
        mesh,
        base,
        high,
    };
    stages.push(stage.clone());
    Some(stage)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn features_only_face_rig_keeps_the_classic_head_skin() {
        // Blademaster: 8 face meshes replace a 2-mesh head skin.
        assert!(classic_head_hidden_by_face(8, 2));
        // Psychic/Assassin in 1.8.4: a 2-mesh feature rig must not hide the
        // 4-mesh head skin that carries the skull and hair.
        assert!(!classic_head_hidden_by_face(2, 4));
        assert!(!classic_head_hidden_by_face(0, 3));
        assert!(!classic_head_hidden_by_face(3, 0));
        // Technician: the head skin repeats the same 3 face meshes.
        assert!(classic_head_hidden_by_face(3, 3));
    }

    #[test]
    fn reflect_prefix_replacement_does_not_capture_ordinary_wing_alpha() {
        assert!(reflect_prefix_texture("Textures\\Wings\\R_Feather.DDS"));
        assert!(!reflect_prefix_texture("Textures\\Wings\\老鹰羽翅.dds"));
        assert!(!reflect_prefix_texture("Textures\\Wings\\rw_Feather.DDS"));
    }

    #[test]
    fn composite_equipment_matches_native_show_masks() {
        assert_eq!(equipment_visibility(1 << 1), [true, true, true, true]);
        assert_eq!(equipment_visibility(1 << 5), [true, true, false, true]);
        assert_eq!(equipment_visibility(1 << 6), [true, false, true, true]);
        assert_eq!(equipment_visibility(1 << 8), [true, false, false, true]);
        assert_eq!(
            equipment_visibility((1 << 3) | (1 << 7)),
            [true, true, true, false]
        );
        assert_eq!(
            equipment_visibility((1 << 7) | (1 << 1)),
            [true, true, true, false]
        );
    }

    #[test]
    fn native_rewu_face_texture_prefix_is_class_specific() {
        assert_eq!(
            native_face_texture(
                Class::Psychic,
                "Models\\Face\\巫师男标准脸\\Tex_巫师男标准脸5\\头05.DDS"
            ),
            "models/face/巫师男标准脸/tex_巫师男标准脸5/rw_头05.dds"
        );
        assert_eq!(
            native_face_texture(Class::Blademaster, "Textures\\Face\\头05.DDS"),
            "textures/face/头05.dds"
        );
    }

    #[test]
    fn authentic_default_characters_assemble_and_deform() {
        let element = std::path::Path::new("google_drive/pw142/element");
        if !element.join("models.pck").exists() {
            crate::pck::corpus_file_absent(&element.join("models.pck"));
            return;
        }
        let mut assets = Assets::open(element).unwrap();
        let mut evaluated = 0;
        for class in Class::ALL.into_iter().take(8) {
            for gender in Gender::ALL {
                if !class.allows(gender) {
                    continue;
                }
                let default_path = class.default_ini(gender);
                let bytes = assets.read(&default_path).unwrap();
                let design = CharacterDesign::from_default_ini(class, gender, &bytes).unwrap();
                let character = Character::assemble(design, &mut assets).unwrap_or_else(|error| {
                    panic!("{} {} assembly: {error}", class.name(), gender.name())
                });
                let pose = character.bind_pose(Mat4::IDENTITY).unwrap_or_else(|error| {
                    panic!("{} {} pose: {error}", class.name(), gender.name())
                });
                let meshes = character.meshes_from_pose(&pose).unwrap_or_else(|error| {
                    panic!("{} {} deformation: {error}", class.name(), gender.name())
                });
                let mut vertices = 0;
                for mesh in meshes.body.iter().chain(&meshes.face) {
                    for vertex in &mesh.vertices {
                        assert!(
                            vertex
                                .position
                                .iter()
                                .chain(&vertex.normal)
                                .all(|value| value.is_finite()),
                            "{} {} produced non-finite geometry",
                            class.name(),
                            gender.name()
                        );
                    }
                    vertices += mesh.vertices.len();
                }
                assert!(
                    vertices > 0,
                    "{} {} produced no body/face geometry",
                    class.name(),
                    gender.name()
                );
                let body_head = character
                    .body_head
                    .expect("test fixture has a body head bone");
                let original_neck = character
                    .original_neck
                    .expect("test fixture has a separate face rig");
                let expected = pose.body.absolute[body_head] * original_neck.inverse();
                let actual = pose
                    .face
                    .as_ref()
                    .expect("test fixture has a separate face rig")
                    .model
                    .to_cols_array();
                let expected = expected.to_cols_array();
                assert!(
                    actual
                        .iter()
                        .zip(expected)
                        .all(|(actual, expected)| (actual - expected).abs() < 1e-5),
                    "incorrect native head attachment for {} {}",
                    class.name(),
                    gender.name()
                );
                evaluated += 1;
            }
        }
        assert_eq!(evaluated, 14);
    }

    #[test]
    fn zero_armor_and_fashion_are_empty_not_native_default_skins() {
        let element = std::path::Path::new("google_drive/pw142/element");
        if !element.join("models.pck").exists() {
            crate::pck::corpus_file_absent(&element.join("models.pck"));
            return;
        }
        let mut assets = Assets::open(element).unwrap();
        for fashion_mode in [false, true] {
            let mut design = assets
                .default_design(Class::Blademaster, Gender::Male)
                .unwrap();
            design.equipment.fashion_mode = fashion_mode;
            for slot in [
                ArmorSlot::Upper,
                ArmorSlot::Wrist,
                ArmorSlot::Lower,
                ArmorSlot::Foot,
            ] {
                design.equipment.set_armor(slot, 0);
                design.equipment.set_fashion(slot, 0);
            }
            let character = Character::assemble(design, &mut assets).unwrap();
            assert!(character.equipment.is_empty());
            assert_eq!(
                character.body.skins.len(),
                2,
                "base body + hidden native head only"
            );
            assert_eq!(character.body.model.skins.len(), 2);
            let pose = character.bind_pose(Mat4::IDENTITY).unwrap();
            assert!(!character.meshes_from_pose(&pose).unwrap().body.is_empty());
        }
    }

    #[test]
    fn authentic_male_human_and_elf_faces_use_native_skin_shaders() {
        let element = std::path::Path::new("google_drive/pw142/element");
        if !element.join("models.pck").exists() {
            crate::pck::corpus_file_absent(&element.join("models.pck"));
            return;
        }
        let mut assets = Assets::open(element).unwrap();
        let mut evaluated = 0;
        for class in [Class::Blademaster, Class::Archer, Class::Cleric] {
            let design = assets.default_design(class, Gender::Male).unwrap();
            let skin_color = design.customize.face.color_face;
            let mouth_color = design.customize.face.color_mouth;
            let mouth_highlight = assets
                .catalog
                .face_texture(design.customize.face.id_mouth_tex as u32)
                .unwrap()
                .high
                .clone();
            let moustache_color = design.customize.face.color_moustache;
            let moustache_highlight = assets
                .catalog
                .face_texture(design.customize.face.id_moustache_tex as u32)
                .map(|texture| texture.high.clone());
            let character = Character::assemble(design, &mut assets).unwrap();
            let face = character
                .face
                .as_ref()
                .expect("test fixture has a separate face rig");
            for part in [0, 4] {
                let name = format!("model人脸_{part}");
                let (mesh, _) = face.skins[character.face_skins.face]
                    .data
                    .meshes
                    .iter()
                    .enumerate()
                    .find(|(_, mesh)| mesh.name.eq_ignore_ascii_case(&name))
                    .unwrap_or_else(|| panic!("{} is missing {name}", class.name()));
                let key = (character.face_skins.face, mesh);
                assert_eq!(
                    face.face_shaders.get(&key),
                    Some(&FaceShader::Face { color: skin_color }),
                    "{} part {part}",
                    class.name()
                );
                assert!(!face.mesh_tints.contains_key(&key));
                evaluated += 1;
            }
            let (mesh, _) = face.skins[character.face_skins.face]
                .data
                .meshes
                .iter()
                .enumerate()
                .find(|(_, mesh)| mesh.name.eq_ignore_ascii_case("model人脸_3"))
                .unwrap_or_else(|| panic!("{} is missing the mouth mesh", class.name()));
            let key = (character.face_skins.face, mesh);
            let mouth = FaceShader::Mouth {
                color: mouth_color,
                skin_color,
                highlight: ecmodel::normalize(&mouth_highlight),
            };
            assert_eq!(face.face_shaders.get(&key), Some(&mouth));
            assert_eq!(mouth.gloss(), Some("textures/face/lipreflect.tga"));
            assert!(!face.mesh_tints.contains_key(&key));
            evaluated += 1;
            if let Some(highlight) = moustache_highlight.filter(|path| !path.is_empty()) {
                let (mesh, _) = face.skins[character.face_skins.face]
                    .data
                    .meshes
                    .iter()
                    .enumerate()
                    .find(|(_, mesh)| mesh.name.eq_ignore_ascii_case("model人脸_6"))
                    .unwrap_or_else(|| panic!("{} is missing the moustache mesh", class.name()));
                let key = (character.face_skins.face, mesh);
                let moustache = FaceShader::Moustache {
                    color: moustache_color,
                    skin_color,
                    highlight: ecmodel::normalize(&highlight),
                };
                assert_eq!(face.face_shaders.get(&key), Some(&moustache));
                assert!(!face.mesh_tints.contains_key(&key));
            }
            for material in &face.skins[character.face_skins.face].data.materials {
                assert_eq!(material.specular, [50. / 255., 50. / 255., 50. / 255., 1.]);
                assert_eq!(material.power, 10.);
            }
        }
        assert_eq!(evaluated, 9);
    }

    #[test]
    fn authentic_brows_keep_highlight_and_separate_skin_color() {
        let element = std::path::Path::new("google_drive/pw142/element");
        if !element.join("models.pck").exists() {
            crate::pck::corpus_file_absent(&element.join("models.pck"));
            return;
        }
        let mut assets = Assets::open(element).unwrap();
        let mut evaluated = 0;
        for class in Class::ALL.into_iter().take(8) {
            for gender in Gender::ALL {
                if !class.allows(gender) {
                    continue;
                }
                let design = assets.default_design(class, gender).unwrap();
                let brow_texture = design.customize.face.id_brow_tex;
                let brow_color = design.customize.face.color_brow;
                let skin_color = design.customize.face.color_face;
                let character = Character::assemble(design, &mut assets).unwrap();
                let face = character
                    .face
                    .as_ref()
                    .expect("test fixture has a separate face rig");
                for (mesh_index, mesh) in face.skins[character.face_skins.face]
                    .data
                    .meshes
                    .iter()
                    .enumerate()
                {
                    if !mesh.name.eq_ignore_ascii_case("model人脸_2") {
                        continue;
                    }
                    if brow_texture == 0 {
                        continue;
                    }
                    let key = (character.face_skins.face, mesh_index);
                    let Some(FaceShader::Brow {
                        color,
                        skin_color: actual_skin,
                        highlight,
                    }) = face.face_shaders.get(&key)
                    else {
                        panic!(
                            "{} {} lost its native brow shader",
                            class.name(),
                            gender.name()
                        );
                    };
                    assert_eq!(*color, brow_color);
                    assert_eq!(*actual_skin, skin_color);
                    assert!(assets.contains(highlight));
                    assert!(!face.mesh_tints.contains_key(&key));
                    assert!(character.face_texture_stages.iter().any(|stage| {
                        stage.skin == key.0
                            && stage.mesh == key.1
                            && stage.high.as_ref() == Some(highlight)
                    }));
                    evaluated += 1;
                }
            }
        }
        // The authentic rigs contain nine customizable brow meshes; several
        // classes intentionally share rigs or omit this optional part.
        assert_eq!(evaluated, 9);
    }

    #[test]
    fn authentic_eye_and_eyeball_use_their_dedicated_two_and_three_stage_shaders() {
        let element = std::path::Path::new("google_drive/pw142/element");
        if !element.join("models.pck").exists() {
            crate::pck::corpus_file_absent(&element.join("models.pck"));
            return;
        }
        let mut assets = Assets::open(element).unwrap();
        let design = assets
            .default_design(Class::Blademaster, Gender::Male)
            .unwrap();
        let eye_color = design.customize.face.color_eye;
        let eyeball_color = design.customize.face.color_eye_ball;
        let skin_color = design.customize.face.color_face;
        let character = Character::assemble(design, &mut assets).unwrap();
        let face = character
            .face
            .as_ref()
            .expect("test fixture has a separate face rig");
        let mut eye = false;
        let mut eyeball = false;
        for (mesh_index, mesh) in face.skins[character.face_skins.face]
            .data
            .meshes
            .iter()
            .enumerate()
        {
            let key = (character.face_skins.face, mesh_index);
            if mesh.name.eq_ignore_ascii_case("model人脸_1") {
                let Some(FaceShader::Eye {
                    color,
                    skin_color: actual_skin,
                    highlight,
                }) = face.face_shaders.get(&key)
                else {
                    panic!("authentic eye mesh lost its native Eye shader");
                };
                assert_eq!(*color, eye_color);
                assert_eq!(*actual_skin, skin_color);
                assert!(assets.contains(highlight));
                assert_eq!(face.face_shaders[&key].gloss(), None);
                eye = true;
            } else if mesh.name.eq_ignore_ascii_case("model人脸_5") {
                let Some(FaceShader::EyeBall { color, highlight }) = face.face_shaders.get(&key)
                else {
                    panic!("authentic eyeball mesh lost its native EyeBall shader");
                };
                assert_eq!(*color, eyeball_color);
                assert!(assets.contains(highlight));
                assert_eq!(
                    face.face_shaders[&key].gloss(),
                    Some("textures/face/eyereflect.tga")
                );
                eyeball = true;
            } else {
                continue;
            }
            assert!(!face.mesh_tints.contains_key(&key));
        }
        assert!(
            eye && eyeball,
            "authentic face must contain Eye and EyeBall meshes"
        );
    }

    #[test]
    fn authentic_body_uses_dedicated_color_mask_shader() {
        let element = std::path::Path::new("google_drive/pw142/element");
        if !element.join("models.pck").exists() {
            crate::pck::corpus_file_absent(&element.join("models.pck"));
            return;
        }
        let mut assets = Assets::open(element).unwrap();
        let design = assets
            .default_design(Class::Blademaster, Gender::Male)
            .unwrap();
        let body_color = design.customize.color_body;
        let character = Character::assemble(design, &mut assets).unwrap();
        let mut evaluated = 0;
        for (mesh, data) in character.body.skins[0].data.meshes.iter().enumerate() {
            if data.texture != 0 {
                continue;
            }
            let key = (0, mesh);
            assert_eq!(
                character.body.face_shaders.get(&key),
                Some(&FaceShader::Body { color: body_color })
            );
            assert!(!character.body.mesh_tints.contains_key(&key));
            evaluated += 1;
        }
        assert!(evaluated > 0, "authentic base body has no texture-0 mesh");
    }

    #[test]
    fn weapon_parent_hook_matches_native_class_special_cases() {
        assert_eq!(
            weapon_parent_hook(Class::Psychic, 0, true, true, "HH_righthandweapon"),
            "HH_qiu"
        );
        assert_eq!(
            weapon_parent_hook(Class::Psychic, 0, false, true, "HH_righthandweapon"),
            "HH_righthandweapon"
        );
        assert_eq!(
            weapon_parent_hook(Class::Wizard, 0, true, true, "HH_righthandweapon"),
            "HH_righthandweapon"
        );
        assert_eq!(
            weapon_parent_hook(Class::Psychic, 0, true, false, "HH_lefthandweapon"),
            "HH_lefthandweapon"
        );
        for class in [Class::Duskblade, Class::Stormbringer] {
            assert_eq!(
                weapon_parent_hook(class, 44879, false, true, "HH_righthandweapon"),
                "HH_weapon"
            );
            assert_eq!(
                weapon_parent_hook(class, 44878, false, true, "HH_righthandweapon"),
                "HH_righthandweapon"
            );
        }
        assert_eq!(
            weapon_parent_hook(Class::Technician, 59831, false, true, "HH_righthandweapon"),
            "HH_weapon"
        );
        assert_eq!(
            weapon_parent_hook(Class::Technician, 1, false, true, "HH_righthandweapon"),
            "HH_righthandweapon"
        );
        assert_eq!(
            weapon_parent_hook(Class::Edgerunner, 59830, false, true, "HH_righthandweapon"),
            "HH_weapon"
        );
        assert_eq!(
            weapon_parent_hook(Class::Edgerunner, 59830, false, false, "HH_lefthandweapon"),
            "HH_weapondun"
        );
        assert_eq!(
            weapon_parent_hook(Class::Edgerunner, 1, false, true, "HH_righthandweapon"),
            "HH_righthandweapon"
        );
        assert_eq!(
            weapon_parent_hook(Class::Edgerunner, 1, false, false, "HH_lefthandweapon"),
            "HH_lefthandweapon"
        );
        assert_eq!(
            weapon_parent_hook(Class::Wizard, 59830, false, true, "HH_righthandweapon"),
            "HH_righthandweapon"
        );
    }

    #[test]
    fn weapon_child_hook_uses_native_cc_weapon_not_gfx_hand_hooks() {
        let sword = ["CC_weapon", "CC_weapon1"];
        let shield = ["CC_weapon", "CC_weapon2"];
        let plain = ["CC_weapon"];
        let qi = ["CC_qiu"];
        assert_eq!(weapon_child_hook(true, &sword), Some("CC_weapon"));
        assert_eq!(weapon_child_hook(false, &shield), Some("CC_weapon"));
        assert_eq!(weapon_child_hook(true, &plain), Some("CC_weapon"));
        assert_eq!(weapon_child_hook(false, &plain), Some("CC_weapon"));
        assert_eq!(weapon_child_hook(true, &["CC_weapon1"]), None);
        assert_eq!(weapon_child_hook(false, &["CC_weapon2"]), None);
        assert_eq!(weapon_child_hook(true, &qi), Some("CC_qiu"));
        assert_eq!(weapon_child_hook(false, &qi), None);
        assert_eq!(weapon_child_hook(true, &[]), None);
    }

    #[test]
    fn authentic_one_handed_weapon_skips_zero_placeholder_and_loads_real_model() {
        let element = std::path::Path::new("google_drive/pw142/element");
        if !element.join("models.pck").exists() {
            crate::pck::corpus_file_absent(&element.join("models.pck"));
            return;
        }
        let mut assets = Assets::open(element).unwrap();
        assert_eq!(assets.catalog.weapon(19).unwrap().left_model, "0");
        let mut design = assets
            .default_design(Class::Blademaster, Gender::Male)
            .unwrap();
        design.equipment.weapon = 19;
        let character = Character::assemble(design, &mut assets).unwrap();
        assert_eq!(character.weapons.len(), 1);
        assert_eq!(character.weapons[0].hook, "HH_righthandweapon");
        assert_eq!(character.weapons[0].child_hook, Some("CC_weapon"));

        let posed = character.bind_pose(Mat4::IDENTITY).unwrap();
        let parent = model_asset::hook_matrix(
            &character.body.skeleton,
            &posed.body,
            character.weapons[0].hook,
        )
        .unwrap();
        let reference = pose::evaluate_controlled(
            &character.weapons[0].asset.skeleton,
            &[],
            0.0,
            Mat4::IDENTITY,
            &[],
            &[],
        )
        .unwrap();
        let child = model_asset::hook_matrix(
            &character.weapons[0].asset.skeleton,
            &reference,
            "CC_weapon",
        )
        .unwrap();
        let expected = hanger_world(parent, child).unwrap().to_cols_array();
        let actual = posed.weapons[0].model.to_cols_array();
        assert!(actual
            .iter()
            .zip(expected)
            .all(|(actual, expected)| (actual - expected).abs() < 1e-5));
    }

    #[test]
    fn authentic_weapons_use_native_material_and_diffuse_only_alpha() {
        let element = std::path::Path::new("google_drive/pw142/element");
        if !element.join("models.pck").exists() {
            crate::pck::corpus_file_absent(&element.join("models.pck"));
            return;
        }
        let mut assets = Assets::open(element).unwrap();
        for weapon_id in [6, 11] {
            let mut design = assets
                .default_design(Class::Blademaster, Gender::Male)
                .unwrap();
            design.equipment.weapon = weapon_id;
            let character = Character::assemble(design, &mut assets).unwrap();
            assert!(!character.weapons.is_empty());
            for weapon in &character.weapons {
                for (skin_index, skin) in weapon.asset.skins.iter().enumerate() {
                    for material in &skin.data.materials {
                        assert_eq!(material.specular, [0.0, 0.0, 0.0, 1.0]);
                        assert_eq!(material.power, 15.0);
                    }
                    for mesh in 0..skin.data.meshes.len() {
                        assert!(weapon
                            .asset
                            .diffuse_alpha_meshes
                            .contains(&(skin_index, mesh)));
                    }
                }
            }
        }
    }

    #[test]
    fn copied_classic_hook_is_rebased_to_the_extended_bone_frame() {
        let classic_bone = Mat4::from_rotation_translation(
            glam::Quat::from_rotation_y(0.35),
            Vec3::new(0.4, 1.2, -0.3),
        );
        let extended_bone = Mat4::from_rotation_translation(
            glam::Quat::from_rotation_x(-0.2) * glam::Quat::from_rotation_y(0.6),
            Vec3::new(-0.8, 0.7, 0.5),
        );
        let classic_hook = Mat4::from_rotation_translation(
            glam::Quat::from_rotation_z(0.45),
            Vec3::new(0.1, 0.3, 0.2),
        );
        let transferred =
            rebase_hook_local_matrix(classic_bone, extended_bone, classic_hook).unwrap();
        let original_world = classic_bone * classic_hook;
        let transferred_world = extended_bone * transferred;
        for (expected, actual) in original_world
            .to_cols_array()
            .iter()
            .zip(transferred_world.to_cols_array())
        {
            assert!(
                (expected - actual).abs() < 1.0e-5,
                "rebasing changed the model-space hook: expected {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn native_hanger_uses_parent_times_inverse_child_hook() {
        let parent = Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0))
            * Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let child = Mat4::from_translation(Vec3::X);
        let world = hanger_world(parent, child).unwrap();
        let origin = world.transform_point3(Vec3::ZERO);
        assert!((origin - Vec3::new(10.0, -1.0, 0.0)).length() < 1e-5);
    }

    #[test]
    fn authentic_mount_parents_rider_and_hides_weapons() {
        let element = std::path::Path::new("google_drive/pw142/element");
        if !element.join("models.pck").exists() {
            crate::pck::corpus_file_absent(&element.join("models.pck"));
            return;
        }
        let mut assets = Assets::open(element).unwrap();
        let mut design = assets
            .default_design(Class::Blademaster, Gender::Male)
            .unwrap();
        design.equipment.weapon = 6;
        design.equipment.mount = 9061;
        let character = Character::assemble(design, &mut assets).unwrap();
        assert_eq!(character.mount.as_ref().unwrap().speed, 8.0);

        let ground = character.bind_pose(Mat4::IDENTITY).unwrap();
        assert!(!character
            .meshes_from_pose(&ground)
            .unwrap()
            .weapons
            .is_empty());
        let mounted = character
            .sampled_pose(
                None,
                Mat4::IDENTITY,
                TravelAnimation {
                    state: TravelState::Mounted,
                    ..TravelAnimation::default()
                },
            )
            .unwrap();
        let meshes = character.meshes_from_pose(&mounted).unwrap();
        assert!(!meshes.mount.is_empty());
        assert!(meshes.weapons.is_empty());
        assert!(meshes.flight.is_empty());
        for vertex in meshes
            .body
            .iter()
            .chain(&meshes.face)
            .chain(&meshes.mount)
            .flat_map(|mesh| &mesh.vertices)
        {
            assert!(vertex.position.iter().all(|value| value.is_finite()));
        }
    }

    #[test]
    fn authentic_wing_and_fly_sword_use_their_native_hangers() {
        let element = std::path::Path::new("google_drive/pw142/element");
        if !element.join("models.pck").exists() {
            crate::pck::corpus_file_absent(&element.join("models.pck"));
            return;
        }
        let mut assets = Assets::open(element).unwrap();
        for (class, gender, item, mode) in [
            (Class::Cleric, Gender::Male, 2092, FlightMode::Wing),
            (Class::Cleric, Gender::Male, 2767, FlightMode::Wing),
            (
                Class::Blademaster,
                Gender::Male,
                27210,
                FlightMode::FlySword,
            ),
        ] {
            let mut design = assets.default_design(class, gender).unwrap();
            design.equipment.flight = item;
            let character = Character::assemble(design, &mut assets)
                .unwrap_or_else(|error| panic!("flight item {item}: {error}"));
            assert_eq!(character.flight.as_ref().unwrap().mode, mode);
            let flight = character.flight.as_ref().unwrap();
            assert_eq!(flight.parts.len(), 1);
            let part = &flight.parts[0];
            let model_path = part.model_path.clone();
            let original = ModelAsset::load_with(&model_path, |path| assets.read(path))
                .unwrap_or_else(|error| panic!("raw flight item {item}: {error}"));
            for (skin_index, (before, after)) in
                original.skins.iter().zip(&part.asset.skins).enumerate()
            {
                for (before, after) in before.data.materials.iter().zip(&after.data.materials) {
                    assert_eq!(after.specular, before.specular);
                    assert_eq!(after.power, before.power);
                }
                for (mesh_index, before_mesh) in before.data.meshes.iter().enumerate() {
                    let expected = usize::try_from(before_mesh.texture)
                        .ok()
                        .and_then(|texture| before.data.textures.get(texture))
                        .is_some_and(|texture| reflect_prefix_texture(texture));
                    assert_eq!(
                        part.asset
                            .diffuse_alpha_meshes
                            .contains(&(skin_index, mesh_index)),
                        expected,
                        "flight item {item} mesh {mesh_index} alpha routing"
                    );
                    if item == 2767 {
                        assert!(!expected, "Dance of clouds Wings must retain texture alpha");
                    }
                }
            }
            let flying = character
                .sampled_pose(
                    None,
                    Mat4::IDENTITY,
                    TravelAnimation {
                        state: TravelState::Flying,
                        ..TravelAnimation::default()
                    },
                )
                .unwrap_or_else(|error| panic!("flight item {item} hanger: {error}"));
            let meshes = character.meshes_from_pose(&flying).unwrap();
            assert!(!meshes.flight.is_empty());
            assert!(meshes.mount.is_empty());
            for vertex in meshes
                .body
                .iter()
                .chain(&meshes.face)
                .chain(meshes.flight.iter().flatten())
                .flat_map(|mesh| &mesh.vertices)
            {
                assert!(vertex.position.iter().all(|value| value.is_finite()));
            }
        }
    }

    #[test]
    fn native_head_attachment_uses_inverse_neck_without_a_body_bind_inverse() {
        let neck = Mat4::from_translation(Vec3::new(0.0, 0.2, 0.1));
        let absolute = Mat4::from_translation(Vec3::new(4.0, 3.0, 2.0));
        let face = absolute * neck.inverse();
        let translation = face.w_axis.truncate();
        assert!(
            (translation - Vec3::new(4.0, 2.8, 1.9)).length() < 1e-6,
            "{translation}"
        );
    }
}
