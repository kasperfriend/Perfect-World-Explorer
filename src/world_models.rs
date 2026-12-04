//! Retain ECWLD model placements and shared model dependencies. Loading an
//! asset does not choose an action namespace or invent an animation schedule.
use crate::{ecmodel, model_asset::ModelAsset, scene::SceneModel};
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
    sync::{Arc, Mutex, OnceLock},
    time::SystemTime,
};

pub struct Instance {
    pub placement: SceneModel,
    pub asset: usize,
    /// Effective combined action after the source idle fallback; None is
    /// a non-playing model, not a direct-SMD-name dispatch.
    pub action: Option<usize>,
    pub playback: Result<crate::model_playback::Playback, String>,
}
const MODEL_ASSET_CACHE_BUDGET: usize = 256 * 1024 * 1024;

struct AssetCacheEntry {
    asset: Arc<ModelAsset>,
    bytes: usize,
    last_used: u64,
}

#[derive(Default)]
struct AssetCache {
    entries: HashMap<String, AssetCacheEntry>,
    lru: BTreeSet<(u64, String)>,
    bytes: usize,
    clock: u64,
}

static MODEL_ASSET_CACHE: OnceLock<Mutex<AssetCache>> = OnceLock::new();

fn model_asset_size(asset: &ModelAsset) -> usize {
    fn add_string(total: &mut usize, value: &String) {
        *total = total.saturating_add(value.capacity());
    }
    let mut bytes = std::mem::size_of::<ModelAsset>();

    // ECM descriptor and all string/action/event backing allocations.
    bytes = bytes
        .saturating_add(
            asset
                .descriptor
                .actions
                .capacity()
                .saturating_mul(std::mem::size_of::<crate::ecmodel::CombinedAction>()),
        )
        .saturating_add(
            asset
                .descriptor
                .events
                .capacity()
                .saturating_mul(std::mem::size_of::<crate::ecmodel::EcmEvent>()),
        )
        .saturating_add(
            asset
                .descriptor
                .additional_skins
                .capacity()
                .saturating_mul(std::mem::size_of::<String>()),
        );
    add_string(&mut bytes, &asset.descriptor.skin_model_path);
    for skin in &asset.descriptor.additional_skins {
        add_string(&mut bytes, skin);
    }
    for action in &asset.descriptor.actions {
        add_string(&mut bytes, &action.name);
        bytes = bytes.saturating_add(
            action
                .bases
                .capacity()
                .saturating_mul(std::mem::size_of::<crate::ecmodel::BaseAction>()),
        );
        for base in &action.bases {
            add_string(&mut bytes, &base.name);
        }
    }
    for event in &asset.descriptor.events {
        bytes = bytes.saturating_add(
            event
                .fields
                .capacity()
                .saturating_mul(std::mem::size_of::<(String, String)>()),
        );
        if let Some(action) = &event.action {
            add_string(&mut bytes, action);
        }
        for (name, value) in &event.fields {
            add_string(&mut bytes, name);
            add_string(&mut bytes, value);
        }
    }

    // SMD model header, action, joint and hanger directories.
    add_string(&mut bytes, &asset.model.skeleton);
    add_string(&mut bytes, &asset.model.physique);
    add_string(&mut bytes, &asset.model.track_directory);
    bytes = bytes
        .saturating_add(
            asset
                .model
                .skins
                .capacity()
                .saturating_mul(std::mem::size_of::<String>()),
        )
        .saturating_add(
            asset
                .model
                .actions
                .capacity()
                .saturating_mul(std::mem::size_of::<crate::ecmodel::Action>()),
        )
        .saturating_add(
            asset
                .model
                .hangers
                .capacity()
                .saturating_mul(std::mem::size_of::<crate::ecmodel::Hanger>()),
        )
        .saturating_add(
            asset
                .model
                .properties
                .capacity()
                .saturating_mul(std::mem::size_of::<(String, String)>()),
        );
    for name in &asset.model.skins {
        add_string(&mut bytes, name);
    }
    for action in &asset.model.actions {
        add_string(&mut bytes, &action.name);
        add_string(&mut bytes, &action.track_file);
        bytes = bytes.saturating_add(
            action
                .joints
                .capacity()
                .saturating_mul(std::mem::size_of::<crate::ecmodel::JointAction>()),
        );
    }
    for hanger in &asset.model.hangers {
        add_string(&mut bytes, &hanger.name);
        add_string(&mut bytes, &hanger.target);
        add_string(&mut bytes, &hanger.file);
        add_string(&mut bytes, &hanger.child_hook);
    }
    for (name, value) in &asset.model.properties {
        add_string(&mut bytes, name);
        add_string(&mut bytes, value);
    }

    // BON skeleton, hooks, joints and embedded tracks.
    bytes = bytes
        .saturating_add(
            asset
                .skeleton
                .bones
                .capacity()
                .saturating_mul(std::mem::size_of::<crate::skeleton::Bone>()),
        )
        .saturating_add(
            asset
                .skeleton
                .joints
                .capacity()
                .saturating_mul(std::mem::size_of::<crate::skeleton::Joint>()),
        )
        .saturating_add(
            asset
                .skeleton
                .hooks
                .capacity()
                .saturating_mul(std::mem::size_of::<crate::skeleton::Hook>()),
        )
        .saturating_add(
            asset
                .skeleton
                .embedded_tracks
                .capacity()
                .saturating_mul(std::mem::size_of::<crate::animation::BoneTrack>()),
        );
    for bone in &asset.skeleton.bones {
        add_string(&mut bytes, &bone.name);
        bytes = bytes.saturating_add(
            bone.children
                .capacity()
                .saturating_mul(std::mem::size_of::<i32>()),
        );
    }
    for joint in &asset.skeleton.joints {
        add_string(&mut bytes, &joint.name);
    }
    for hook in &asset.skeleton.hooks {
        add_string(&mut bytes, &hook.name);
    }

    // Retained skin geometry is generally the dominant CPU allocation.
    bytes = bytes.saturating_add(
        asset
            .skins
            .capacity()
            .saturating_mul(std::mem::size_of::<crate::model_asset::SkinAsset>()),
    );
    for skin in &asset.skins {
        add_string(&mut bytes, &skin.path);
        bytes = bytes
            .saturating_add(
                skin.data
                    .bones
                    .capacity()
                    .saturating_mul(std::mem::size_of::<String>()),
            )
            .saturating_add(
                skin.data
                    .textures
                    .capacity()
                    .saturating_mul(std::mem::size_of::<String>()),
            )
            .saturating_add(
                skin.data
                    .materials
                    .capacity()
                    .saturating_mul(std::mem::size_of::<crate::skin::Material>()),
            )
            .saturating_add(
                skin.data
                    .meshes
                    .capacity()
                    .saturating_mul(std::mem::size_of::<crate::skin::Mesh>()),
            );
        for name in &skin.data.bones {
            add_string(&mut bytes, name);
        }
        for name in &skin.data.textures {
            add_string(&mut bytes, name);
        }
        for material in &skin.data.materials {
            add_string(&mut bytes, &material.name);
        }
        for mesh in &skin.data.meshes {
            add_string(&mut bytes, &mesh.name);
            bytes = bytes
                .saturating_add(
                    mesh.vertices
                        .capacity()
                        .saturating_mul(std::mem::size_of::<crate::skin::Vertex>()),
                )
                .saturating_add(
                    mesh.indices
                        .capacity()
                        .saturating_mul(std::mem::size_of::<u16>()),
                );
        }
    }

    // Per-track key arrays are kept separately from the model descriptors.
    bytes = bytes.saturating_add(
        asset
            .tracks
            .capacity()
            .saturating_mul(std::mem::size_of::<Option<Arc<crate::animation::TrackSet>>>()),
    );
    for track_set in asset.tracks.iter().flatten() {
        bytes = bytes
            .saturating_add(std::mem::size_of::<crate::animation::TrackSet>())
            .saturating_add(
                track_set
                    .tracks
                    .capacity()
                    .saturating_mul(std::mem::size_of::<crate::animation::BoneTrack>()),
            );
        for track in &track_set.tracks {
            bytes = bytes
                .saturating_add(
                    track
                        .position
                        .keys
                        .capacity()
                        .saturating_mul(std::mem::size_of::<[f32; 3]>()),
                )
                .saturating_add(
                    track
                        .position
                        .frames
                        .capacity()
                        .saturating_mul(std::mem::size_of::<f32>()),
                )
                .saturating_add(
                    track
                        .rotation
                        .keys
                        .capacity()
                        .saturating_mul(std::mem::size_of::<[f32; 4]>()),
                )
                .saturating_add(
                    track
                        .rotation
                        .frames
                        .capacity()
                        .saturating_mul(std::mem::size_of::<f32>()),
                );
        }
    }

    // Hash-backed material overrides and visibility/tint tables.
    bytes = bytes
        .saturating_add(
            asset
                .texture_overrides
                .capacity()
                .saturating_mul(std::mem::size_of::<((usize, usize), String)>()),
        )
        .saturating_add(
            asset
                .mesh_tints
                .capacity()
                .saturating_mul(std::mem::size_of::<((usize, usize), u32)>()),
        )
        .saturating_add(
            asset
                .face_shaders
                .capacity()
                .saturating_mul(std::mem::size_of::<(
                    (usize, usize),
                    crate::model_asset::FaceShader,
                )>()),
        )
        .saturating_add(
            asset
                .hidden_meshes
                .capacity()
                .saturating_mul(std::mem::size_of::<(usize, usize)>()),
        )
        .saturating_add(
            asset
                .diffuse_alpha_meshes
                .capacity()
                .saturating_mul(std::mem::size_of::<(usize, usize)>()),
        );
    for value in asset.texture_overrides.values() {
        add_string(&mut bytes, value);
    }
    for shader in asset.face_shaders.values() {
        if let Some(path) = shader.highlight() {
            bytes = bytes.saturating_add(path.len());
        }
        if let Some(path) = shader.gloss() {
            bytes = bytes.saturating_add(path.len());
        }
    }
    bytes
}

fn model_archive_namespace(element: &Path) -> Option<String> {
    // Identity is only an optional parse-cache optimization. If the archive
    // identity cannot be made reliable, bypass the cache and let the normal
    // package reader report any real archive/open/decode error.
    let archive = match std::fs::canonicalize(element.join("models.pck")) {
        Ok(archive) => archive,
        Err(error) => {
            eprintln!(
                "[WorldModels] cannot canonicalize {} for optional model cache identity: {error}",
                element.join("models.pck").display()
            );
            return None;
        }
    };
    let mut parts = vec![archive.clone()];
    let stem = archive.file_stem()?.to_os_string();
    let parent = archive.parent()?;
    for index in 0usize.. {
        let mut name = stem.clone();
        name.push(if index == 0 {
            ".pkx".to_string()
        } else {
            format!(".pkx{index}")
        });
        let part = parent.join(name);
        if !part.exists() {
            break;
        }
        parts.push(part);
    }
    let mut identity = String::new();
    for path in parts {
        let metadata = match std::fs::metadata(&path) {
            Ok(metadata) => metadata,
            Err(error) => {
                eprintln!(
                    "[WorldModels] cannot read {} metadata; bypassing optional model cache: {error}",
                    path.display()
                );
                return None;
            }
        };
        let modified = match metadata.modified() {
            Ok(modified) => match modified.duration_since(SystemTime::UNIX_EPOCH) {
                Ok(duration) => duration,
                Err(error) => {
                    eprintln!(
                        "[WorldModels] {} timestamp predates the Unix epoch; bypassing optional model cache: {error}",
                        path.display()
                    );
                    return None;
                }
            },
            Err(error) => {
                eprintln!(
                    "[WorldModels] cannot read {} modification time; bypassing optional model cache: {error}",
                    path.display()
                );
                return None;
            }
        };
        use std::fmt::Write as _;
        write!(
            &mut identity,
            "{}:{}:{}:{};",
            path.to_string_lossy(),
            metadata.len(),
            modified.as_secs(),
            modified.subsec_nanos()
        )
        .expect("writing archive identity to String cannot fail");
    }
    Some(identity)
}

fn asset_cache_get(key: &str) -> Option<Arc<ModelAsset>> {
    let cache = MODEL_ASSET_CACHE.get()?;
    let mut cache = cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    cache.clock = cache.clock.wrapping_add(1);
    let clock = cache.clock;
    let (previous, asset) = {
        let entry = cache.entries.get(key)?;
        (entry.last_used, Arc::clone(&entry.asset))
    };
    cache.lru.remove(&(previous, key.to_string()));
    if let Some(entry) = cache.entries.get_mut(key) {
        entry.last_used = clock;
    }
    cache.lru.insert((clock, key.to_string()));
    Some(asset)
}

fn asset_cache_insert(key: String, asset: Arc<ModelAsset>) {
    let bytes = model_asset_size(&asset);
    if bytes == 0 || bytes > MODEL_ASSET_CACHE_BUDGET {
        return;
    }
    let cache = MODEL_ASSET_CACHE.get_or_init(|| Mutex::new(AssetCache::default()));
    let mut cache = cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if cache.entries.contains_key(&key) {
        return;
    }
    while cache.bytes.saturating_add(bytes) > MODEL_ASSET_CACHE_BUDGET {
        let Some((last_used, oldest)) = cache.lru.iter().next().cloned() else {
            break;
        };
        cache.lru.remove(&(last_used, oldest.clone()));
        if let Some(entry) = cache.entries.remove(&oldest) {
            cache.bytes = cache.bytes.saturating_sub(entry.bytes);
        }
    }
    cache.clock = cache.clock.wrapping_add(1);
    let last_used = cache.clock;
    cache.bytes = cache.bytes.saturating_add(bytes);
    cache.lru.insert((last_used, key.clone()));
    cache.entries.insert(
        key,
        AssetCacheEntry {
            asset,
            bytes,
            last_used,
        },
    );
}

#[derive(Default)]
pub struct Assets {
    pub assets: Vec<Arc<ModelAsset>>,
    pub instances: Vec<Instance>,
    pub failures: Vec<String>,
    pub unloaded: Vec<SceneModel>,
}
impl Assets {
    /// Failed dependencies remain visible as named failures, not substituted
    /// meshes. A failed shared asset is read once, not retried per placement.
    pub fn load_with(
        placements: Vec<SceneModel>,
        read: impl FnMut(&str) -> Result<Vec<u8>, String>,
    ) -> Self {
        Self::load_with_namespace(placements, read, None)
    }

    fn load_with_namespace(
        placements: Vec<SceneModel>,
        mut read: impl FnMut(&str) -> Result<Vec<u8>, String>,
        namespace: Option<&str>,
    ) -> Self {
        let mut result = Self {
            assets: vec![],
            instances: vec![],
            failures: vec![],
            unloaded: vec![],
        };
        let mut map_assets: HashMap<String, Option<usize>> = HashMap::new();
        let mut tracks = crate::model_asset::TrackCache::default();
        result.instances.reserve(placements.len());
        for placement in placements {
            let path = ecmodel::normalize(&placement.path);
            let asset = if let Some(index) = map_assets.get(&path) {
                *index
            } else {
                let key = namespace.map(|namespace| format!("{namespace}{path}"));
                let loaded = key
                    .as_deref()
                    .and_then(asset_cache_get)
                    .map(Ok)
                    .unwrap_or_else(|| {
                        ModelAsset::load_cached(&path, &mut read, &mut tracks).map(Arc::new)
                    });
                let index = match loaded {
                    Ok(asset) => {
                        if let Some(key) = key {
                            asset_cache_insert(key, Arc::clone(&asset));
                        }
                        let index = result.assets.len();
                        result.assets.push(asset);
                        Some(index)
                    }
                    Err(error) => {
                        result.failures.push(error);
                        None
                    }
                };
                map_assets.insert(path, index);
                index
            };
            if let Some(asset) = asset {
                let action = result.assets[asset]
                    .descriptor
                    .scene_action(&placement.action);
                let playback = crate::model_playback::Playback::new(&result.assets[asset], action);
                result.instances.push(Instance {
                    placement,
                    asset,
                    action,
                    playback,
                });
            } else {
                result.unloaded.push(placement);
            }
        }
        result
    }

    pub fn open(element: &Path, placements: Vec<SceneModel>) -> Result<Self, String> {
        if placements.is_empty() {
            return Ok(Self::load_with(placements, |_| unreachable!()));
        }
        let namespace = model_archive_namespace(element);
        // Open and index the archive only on the first cache miss. Revisiting a
        // fully cached map therefore avoids even the PCK directory scan.
        let mut package: Option<crate::pck::Package> = None;
        let mut entries: Option<HashMap<String, crate::pck::Entry>> = None;
        Ok(Self::load_with_namespace(
            placements,
            |path| {
                if package.is_none() {
                    let mut opened = crate::pck::Package::open(&element.join("models.pck"))
                        .map_err(|error| format!("models.pck: {error}"))?;
                    let directory = opened.directory()?;
                    let mut indexed = HashMap::with_capacity(directory.len());
                    for entry in directory {
                        let name = ecmodel::normalize(&entry.name);
                        if indexed.insert(name.clone(), entry).is_some() {
                            return Err(format!("duplicate normalized models.pck entry: {name}"));
                        }
                    }
                    package = Some(opened);
                    entries = Some(indexed);
                }
                let entry = entries
                    .as_ref()
                    .and_then(|entries| entries.get(path))
                    .ok_or_else(|| format!("missing models.pck entry: {path}"))?;
                package
                    .as_mut()
                    .expect("package is initialized with its directory")
                    .read(entry)
            },
            namespace.as_deref(),
        ))
    }
}
/// 1.4.2 0x6d4304 -> 0x7b0d60 -> 0x788960. Normalize forward/up
/// separately, then their cross product; do NOT silently orthogonalize up.
pub fn transform(placement: &SceneModel) -> Result<glam::Mat4, String> {
    let position = glam::Vec3::from_array(placement.position);
    let direction = glam::Vec3::from_array(placement.direction);
    let up = glam::Vec3::from_array(placement.up);
    if !position.is_finite()
        || !direction.is_finite()
        || !up.is_finite()
        || direction.length_squared() < 1e-12
        || up.length_squared() < 1e-12
    {
        return Err("invalid world model placement basis".into());
    }
    // The version-13+ record carries a per-placement scale. It multiplies the
    // basis, not the position: a static model stands where the map puts it and
    // is drawn at the authored size.
    if !placement.scale.is_finite() || placement.scale <= 0. {
        return Err(format!("invalid world model scale {}", placement.scale));
    }
    let scale = placement.scale;
    let direction = direction.normalize();
    let up = up.normalize();
    let right = up.cross(direction);
    if right.length_squared() < 1e-12 {
        return Err("parallel world model placement axes".into());
    }
    Ok(glam::Mat4::from_cols(
        (right.normalize() * scale).extend(0.),
        (up * scale).extend(0.),
        (direction * scale).extend(0.),
        position.extend(1.),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn source_basis_normalizes_axes_but_preserves_nonorthogonal_up() {
        let p = SceneModel {
            export_id: 1,
            position: [10., 2., -3.],
            direction: [0., 0., 2.],
            up: [0., 2., 2.],
            scale: 1.0,
            path: String::new(),
            action: String::new(),
        };
        let m = transform(&p).unwrap();
        assert_eq!(m.w_axis.to_array(), [10., 2., -3., 1.]);
        for (value, expected) in m.x_axis.to_array().into_iter().zip([1., 0., 0., 0.]) {
            assert!((value - expected).abs() < 1e-6);
        }
        assert_eq!(m.z_axis.to_array(), [0., 0., 1., 0.]);
        assert!((m.y_axis.z - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        let mut p = p;
        p.up = p.direction;
        assert!(transform(&p).is_err());
        p.up = [0., 1., 0.];
        p.position[0] = f32::NAN;
        assert!(transform(&p).is_err());
    }
    #[test]
    fn the_authored_scale_sizes_the_basis_and_not_the_position() {
        let p = SceneModel {
            export_id: 1,
            position: [10., 2., -3.],
            direction: [0., 0., 1.],
            up: [0., 1., 0.],
            scale: 2.,
            path: String::new(),
            action: String::new(),
        };
        let m = transform(&p).unwrap();
        // A doubled model is twice as wide, its axes twice as long, and it
        // still stands exactly where the map placed it.
        assert_eq!(m.w_axis.to_array(), [10., 2., -3., 1.]);
        assert_eq!(m.x_axis.to_array(), [2., 0., 0., 0.]);
        assert_eq!(m.y_axis.to_array(), [0., 2., 0., 0.]);
        assert_eq!(m.z_axis.to_array(), [0., 0., 2., 0.]);
        // The shipped values include exactly 1.0, the neutral scale, and the
        // scale must be exactly linear in the basis: doubling it must double
        // every axis and leave the position alone. An author who writes 2.0
        // must get twice the model, not twice a rotation.
        let mut p = p;
        p.scale = 1.;
        let one = transform(&p).unwrap();
        assert_eq!(one.x_axis.to_array(), [1., 0., 0., 0.]);
        p.scale = 2.;
        let two = transform(&p).unwrap();
        for (a, b) in one
            .to_cols_array()
            .into_iter()
            .zip(two.to_cols_array().into_iter())
        {
            assert!((b - a * 2.).abs() < 1e-6 || (b - a).abs() < 1e-6);
        }
        // A scale of zero or less is not a size. Refuse it rather than
        // collapsing the model to nothing or flipping it inside out.
        for scale in [0., -1., f32::NAN] {
            p.scale = scale;
            assert!(transform(&p).is_err(), "scale {scale} was accepted");
        }
    }
    #[test]
    fn failed_shared_assets_are_read_once_and_named() {
        let mut reads = 0;
        let placement = SceneModel {
            export_id: 7,
            position: [0.; 3],
            direction: [0., 0., 1.],
            up: [0., 1., 0.],
            scale: 1.0,
            path: "Models\\missing.ecm".into(),
            action: "visible".into(),
        };
        let assets = Assets::load_with(vec![placement.clone(), placement], |path| {
            reads += 1;
            assert_eq!(path, "models/missing.ecm");
            Err("missing dependency".into())
        });
        assert_eq!(reads, 1);
        assert!(assets.instances.is_empty());
        assert_eq!(assets.failures.len(), 1);
        assert!(assets.failures[0].contains("models/missing.ecm: missing dependency"));
    }
}
