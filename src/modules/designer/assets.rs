//! Designer-owned archive and loose-file access. No game asset is cached in or
//! written back to the original PCK files.

use super::{
    catalog::{Catalog, Class, Gender, ModelDetail},
    customize::{CharacterDesign, SliderBounds},
};
use crate::{ecmodel, modules::walker::archive::Archive};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

pub struct Assets {
    pub element: PathBuf,
    pub models: Archive,
    /// Supplemental high-detail character archive. Absent in older clients and
    /// in clients that ship only the classic rig set.
    pub models2: Archive,
    /// Which model tree the current Walker assembles.
    pub detail: ModelDetail,
    pub facedata: Archive,
    pub configs: Archive,
    pub textures: Archive,
    pub gfx: Archive,
    pub catalog: Catalog,
    pub catalog_warning: Option<String>,
    pub bounds: SliderBounds,
}
impl Assets {
    pub fn open(element: &Path) -> Result<Self, String> {
        let models = Archive::open(element)?;
        let models2 = Archive::open_optional(&element.join("models2.pck"), element)?;
        let facedata = Archive::open_optional(&element.join("facedata.pck"), element)?;
        let configs = Archive::open_optional(&element.join("configs.pck"), element)?;
        let textures = Archive::open_optional(&element.join("textures.pck"), element)?;
        let gfx = Archive::open_optional(&element.join("gfx.pck"), element)?;
        let elements_path = element.join("data/elements.data");
        let (catalog, catalog_warning) = match fs::read(&elements_path) {
            Ok(elements) => match Catalog::parse(&elements) {
                Ok(catalog) => (catalog, None),
                Err(error) => (
                    Catalog::default(),
                    Some(format!(
                        "{error}; Walker will use files present in this client and omit catalogue-only equipment"
                    )),
                ),
            },
            Err(error) => (
                Catalog::default(),
                Some(format!(
                    "{} could not be read ({error}); Walker will use files present in this client and omit catalogue-only equipment",
                    elements_path.display()
                )),
            ),
        };
        let mut facedata = facedata;
        let mut warnings = Vec::new();
        for archive in [
            "models.pck",
            "facedata.pck",
            "configs.pck",
            "textures.pck",
            "gfx.pck",
        ] {
            if !element.join(archive).is_file() {
                warnings.push(format!("{archive} is absent; Walker will use available loose files and disable features that need missing assets"));
            }
        }
        if let Some(warning) = catalog_warning {
            warnings.insert(0, warning);
        }
        let bounds_path = "facedata/整容卷/普通整容卷限制参数.ini";
        let bounds_bytes = match facedata.read(bounds_path) {
            Ok(bytes) => bytes,
            Err(error) => {
                warnings.push(format!(
                    "{bounds_path} unavailable ({error}); using default slider bounds"
                ));
                Vec::new()
            }
        };
        let bounds = SliderBounds::parse(&bounds_bytes)
            .map_err(|error| format!("{bounds_path}: {error}"))?;
        let catalog_warning = (!warnings.is_empty()).then(|| warnings.join("; "));
        Ok(Self {
            element: element.to_owned(),
            models,
            models2,
            detail: ModelDetail::default(),
            facedata,
            configs,
            textures,
            gfx,
            catalog,
            catalog_warning,
            bounds,
        })
    }

    /// Model-local texture references can be stored in either models.pck or
    /// textures.pck. Retry the exact normalized key in the sibling archive.
    pub fn read_model_texture(&self, path: &str) -> Result<Vec<u8>, String> {
        let normalized = ecmodel::normalize(path);
        if normalized.starts_with("models2/") {
            return self.models2.read(&normalized);
        }
        let (primary, fallback) = if normalized.starts_with("models/") {
            (&self.models, &self.textures)
        } else if normalized.starts_with("textures/") {
            (&self.textures, &self.models)
        } else {
            return Err(format!("not a model texture path: {normalized}"));
        };
        match primary.read(&normalized) {
            Ok(bytes) => Ok(bytes),
            Err(primary_error) => fallback.read(&normalized).map_err(|fallback_error| {
                format!("{primary_error}; sibling archive fallback: {fallback_error}")
            }),
        }
    }

    pub fn read(&mut self, path: &str) -> Result<Vec<u8>, String> {
        let normalized = ecmodel::normalize(path);
        if normalized.starts_with("models2/") {
            return self.models2.read(&normalized);
        }
        if normalized.starts_with("gfx/") {
            return self.gfx.read(&normalized);
        }
        if normalized.starts_with("facedata/") {
            return self.facedata.read(&normalized);
        }
        if normalized.starts_with("configs/") {
            return self.configs.read(&normalized);
        }
        if normalized.starts_with("models/") {
            if self.models.contains(&normalized) {
                return self.models.read(&normalized);
            }
            if normalized.ends_with(".stck") {
                if normalized.starts_with("models/players/形象/") {
                    // Character STCKs are rig-bound. Only the archive resolver's
                    // same-character-folder + same-tcks-directory fallback is
                    // safe here; suffix/global matches can borrow a different
                    // class or face rig with an unrelated joint hierarchy.
                    if let Some(bytes) = self.models.read_unique_track_class_name(&normalized)? {
                        return Ok(bytes);
                    }
                } else {
                    if let Some(bytes) = self.models.read_unique_track_suffix(&normalized)? {
                        return Ok(bytes);
                    }
                    if let Some(bytes) = self.models.read_unique_track_name(&normalized)? {
                        return Ok(bytes);
                    }
                }
            }
            return self.models.read(&normalized);
        }
        if normalized.starts_with("textures/") {
            return self.textures.read(&normalized);
        }
        let relative = safe_relative(path)?;
        let path = self.element.join(relative);
        fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))
    }

    pub fn contains(&self, path: &str) -> bool {
        let normalized = ecmodel::normalize(path);
        if normalized.starts_with("models2/") {
            return self.models2.contains(&normalized);
        }
        if normalized.starts_with("gfx/") {
            self.gfx.contains(&normalized)
        } else if normalized.starts_with("facedata/") {
            self.facedata.contains(&normalized)
        } else if normalized.starts_with("configs/") {
            self.configs.contains(&normalized)
        } else if normalized.starts_with("models/") {
            self.models.contains(&normalized)
        } else if normalized.starts_with("textures/") {
            self.textures.contains(&normalized)
        } else {
            safe_relative(path)
                .map(|relative| self.element.join(relative).is_file())
                .unwrap_or(false)
        }
    }

    pub fn default_design(
        &mut self,
        class: Class,
        gender: Gender,
    ) -> Result<CharacterDesign, String> {
        if !class.allows(gender) {
            return Err(format!(
                "{} does not support {} characters",
                class.name(),
                gender.name()
            ));
        }

        // Many inspected clients ship body rigs but omit the per-character
        // userdata INIs. The native defaults are neutral values, so retain the
        // actual client rig and use those values instead of rejecting it.
        let path = class.default_ini(gender);
        let classic_default = format!(
            "userdata/character/lowpolydefault/character{}{}.ini",
            class.index(),
            gender.index()
        );
        let default_bytes = if self.contains(&path) {
            Some(self.read(&path)?)
        } else if !self.rig_is_hd(class, gender) && self.contains(&classic_default) {
            // Newer clients keep the per-class classic defaults in
            // lowpolydefault/ and only ship root character INIs for user or
            // newer-class records.
            Some(self.read(&classic_default)?)
        } else {
            None
        };
        let (mut design, _) =
            default_design_from_optional_ini(class, gender, default_bytes.as_deref())
                .map_err(|error| format!("{path}: {error}"))?;
        design.clamp(&self.bounds);

        let variants = self.body_variants(class, gender);
        if variants.is_empty() {
            return Err(format!(
                "no loadable body ECM/SKI variant for {} {}",
                class.name(),
                gender.name()
            ));
        }
        // Most clients omit some or all per-character userdata INIs, and an
        // INI may name a body variant this client does not ship. The native
        // defaults are neutral appearance values and the first present body
        // variant is the correct fallback, so neither case is a warning.
        if !variants.contains(&design.customize.body_id) {
            design.customize.body_id = variants[0];
        }
        Ok(design)
    }

    /// Body variants are discovered independently from the optional head and
    /// face assets. Several later clients ship a valid body ECM/SKI and BON but
    /// no separate head SKI or face BON/SKI; those rigs remain renderable using
    /// their own body geometry and must not borrow another class's face.
    /// Numbered body assets use bodyID + 1.
    pub fn body_variants(&self, class: Class, gender: Gender) -> Vec<u16> {
        if self.rig_is_hd(class, gender) {
            return vec![0];
        }
        body_variants_with(class, gender, |path| self.contains(path))
    }

    /// Whether this client ships a `models2.pck` at all.
    pub fn has_models2(&self) -> bool {
        self.element.join("models2.pck").is_file()
    }

    /// Whether `models2.pck` holds at least one complete HD character rig.
    /// Some clients ship the archive with equipment and NPCs only.
    pub fn has_hd_characters(&self) -> bool {
        self.has_models2()
            && Class::ALL.iter().any(|class| {
                Gender::ALL
                    .iter()
                    .any(|gender| self.hd_available(*class, *gender))
            })
    }

    /// Whether the selected class/gender has a complete HD rig and body skin in
    /// this client's `models2.pck`. Clients without the archive, and classes the
    /// archive does not cover, keep the classic rig.
    pub fn hd_available(&self, class: Class, gender: Gender) -> bool {
        self.has_models2()
            && class.allows(gender)
            && self.contains(&class.hd_body_model(gender))
            && self.hd_body_skin_path(class, gender).is_some()
    }

    /// Whether this specific class/gender is assembled from its HD rig. In HD
    /// mode classes the client's `models2.pck` does not cover keep their
    /// classic rig instead of disappearing from the Designer list.
    pub fn rig_is_hd(&self, class: Class, gender: Gender) -> bool {
        self.detail == ModelDetail::Hd && self.hd_available(class, gender)
    }

    /// Real HD body skin for one class. The client ships an empty
    /// `<folder>.ski` placeholder beside the HD rig and authors the body mesh in
    /// `<folder>简化.ski`; take the simplified skin when present and fall back
    /// to the placeholder only when it is the only file the client has.
    pub fn hd_body_skin_path(&self, class: Class, gender: Gender) -> Option<String> {
        class
            .hd_body_skin_candidates(gender)
            .into_iter()
            .find(|path| self.contains(path))
    }

    /// The body rig path for the current model detail. HD falls back to the
    /// classic rig only when the caller already checked `hd_available`.
    pub fn body_model_path(&self, class: Class, gender: Gender) -> String {
        if self.rig_is_hd(class, gender) {
            return class.hd_body_model(gender);
        }
        let base = class.body_model(gender);
        if base.ends_with("ex.ecm") || class.numbered_body() {
            return base;
        }
        // Later clients add an extended body rig beside the classic one. Its
        // skeleton keeps the classic joint order as a prefix, adds extra joints,
        // and owns the `tcks_<folder>ex` action clips (including clips missing
        // from the classic track folder). Use it only when the extended skin is
        // byte-identical to the classic skin, which proves the classic skin can
        // bind to that skeleton safely.
        let extended = class.extended_body_model(gender);
        if !self.contains(&extended) {
            return base;
        }
        let Some(stem) = extended.strip_suffix(".ecm") else {
            return base;
        };
        if !self.contains(&format!("{stem}.smd")) || !self.contains(&format!("{stem}.bon")) {
            return base;
        }
        let base_skin = ecmodel::normalize(&class.body_skin(gender, 0));
        let extended_skin = ecmodel::normalize(&class.extended_body_skin(gender));
        match (
            self.models.read(&base_skin),
            self.models.read(&extended_skin),
        ) {
            (Ok(base), Ok(extended)) if base == extended => class.extended_body_model(gender),
            _ => base,
        }
    }
    pub fn body_skin_path(&self, class: Class, gender: Gender, body_id: u16) -> String {
        if self.rig_is_hd(class, gender) {
            self.hd_body_skin_path(class, gender)
                .unwrap_or_else(|| class.hd_body_skin(gender))
        } else {
            class.body_skin(gender, body_id)
        }
    }
    pub fn head_skin_path(&self, class: Class, gender: Gender, body_id: u16) -> String {
        if self.rig_is_hd(class, gender) {
            class.hd_head_skin(gender)
        } else {
            class.head_skin(gender, body_id)
        }
    }
    /// Classic equipment SKI. Clients from about v268 onward keep the whole
    /// `装备` tree in `models2.pck` while the classic bodies stay in
    /// `models.pck`, so the same relative path is tried there second.
    pub fn equipment_skin_path(
        &self,
        class: Class,
        gender: Gender,
        realname: &str,
        lod: i32,
    ) -> Option<String> {
        let classic = class.equipment_skin(gender, realname, lod);
        self.classic_or_models2(classic)
    }

    /// Classic default starter armor SKI with the same `models2` fallback.
    pub fn default_armor_skin_path(
        &self,
        class: Class,
        gender: Gender,
        slot: super::catalog::ArmorSlot,
    ) -> Option<String> {
        self.classic_or_models2(class.default_armor_skin(gender, slot)?)
    }

    /// Return the classic path when present, else the identical relative path
    /// under `models2/` (which holds the equipment tree in later clients).
    fn classic_or_models2(&self, classic: String) -> Option<String> {
        if self.contains(&classic) {
            return Some(classic);
        }
        let relocated = classic
            .strip_prefix("models/")
            .map(|rest| format!("models2/{rest}"))?;
        self.contains(&relocated).then_some(relocated)
    }

    /// First HD equipment SKI the client actually ships for a realname.
    pub fn hd_equipment_skin(
        &self,
        class: Class,
        gender: Gender,
        realname: &str,
        lod: i32,
    ) -> Option<String> {
        class
            .hd_equipment_skin_candidates(gender, realname, lod)
            .into_iter()
            .find(|path| self.contains(path))
    }
    /// First HD default starter armor SKI the client ships for one slot.
    pub fn hd_default_armor_skin(
        &self,
        class: Class,
        gender: Gender,
        slot: super::catalog::ArmorSlot,
    ) -> Option<String> {
        class
            .hd_default_armor_skin_candidates(gender, slot)
            .into_iter()
            .find(|path| self.contains(path))
    }

    /// Whether the selected body variant has a separate native face BON/SKI.
    /// The separate head SKI is independently optional: some clients still
    /// ship the face skeleton while folding head geometry into the body skin.
    pub fn has_face_rig(&self, class: Class, gender: Gender, body_id: u16) -> bool {
        if self.rig_is_hd(class, gender) {
            // The HD head is a skin on the HD rig; the classic 41-joint face
            // BON/SKI is a different skeleton and is never mixed in.
            return false;
        }
        has_face_rig_with(class, gender, body_id, |path| self.contains(path))
    }

    pub fn has_head_skin(&self, class: Class, gender: Gender, body_id: u16) -> bool {
        if self.rig_is_hd(class, gender) {
            return self.contains(&class.hd_head_skin(gender));
        }
        has_head_skin_with(class, gender, body_id, |path| self.contains(path))
    }

    pub fn apply_preset(&mut self, design: &mut CharacterDesign, path: &str) -> Result<(), String> {
        // The caller supplies a catalog entry or a user preset from the scanned
        // directory. Read through the same archive/loose-file rules as defaults.
        let bytes = self.read(path)?;
        design.apply_preset_ini(&bytes)?;
        design.clamp(&self.bounds);
        Ok(())
    }

    pub fn save_preset(&self, design: &CharacterDesign, name: &str) -> Result<PathBuf, String> {
        let name = valid_preset_name(name)?;
        let directory = self
            .element
            .join("userdata/character/Customize")
            .join(format!("{}{}", design.class.index(), design.gender.index()));
        fs::create_dir_all(&directory)
            .map_err(|error| format!("{}: {error}", directory.display()))?;
        let path = directory.join(format!("{name}.ini"));
        let bytes = design.to_ini_gbk()?;
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        file.write_all(&bytes)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        Ok(path)
    }

    pub fn user_presets(&self, class: Class, gender: Gender) -> Result<Vec<UserPreset>, String> {
        let directory = self
            .element
            .join("userdata/character/Customize")
            .join(format!("{}{}", class.index(), gender.index()));
        let entries = match fs::read_dir(&directory) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(format!("{}: {error}", directory.display())),
        };
        let mut presets = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|error| error.to_string())?;
            let path = entry.path();
            if path
                .extension()
                .and_then(|x| x.to_str())
                .map(|x| x.eq_ignore_ascii_case("ini"))
                != Some(true)
            {
                continue;
            }
            let Some(name) = path.file_stem().and_then(|x| x.to_str()) else {
                continue;
            };
            presets.push(UserPreset {
                name: name.to_owned(),
                path,
            });
        }
        presets.sort_unstable_by(|a, b| a.name.cmp(&b.name));
        Ok(presets)
    }

    pub fn apply_user_preset(
        &self,
        design: &mut CharacterDesign,
        path: &Path,
    ) -> Result<(), String> {
        let bytes = fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
        design.apply_preset_ini(&bytes)?;
        design.clamp(&self.bounds);
        Ok(())
    }
}

fn default_design_from_optional_ini(
    class: Class,
    gender: Gender,
    bytes: Option<&[u8]>,
) -> Result<(CharacterDesign, bool), String> {
    match bytes {
        Some(bytes) => {
            CharacterDesign::from_default_ini(class, gender, bytes).map(|design| (design, false))
        }
        None => Ok((CharacterDesign::new(class, gender), true)),
    }
}

fn body_variants_with(
    class: Class,
    gender: Gender,
    mut contains: impl FnMut(&str) -> bool,
) -> Vec<u16> {
    if !contains(&class.body_model(gender)) {
        return Vec::new();
    }
    let count = if class.numbered_body() { 16 } else { 1 };
    (0..count)
        .filter(|&body_id| contains(&class.body_skin(gender, body_id)))
        .collect()
}

fn has_face_rig_with(
    class: Class,
    gender: Gender,
    body_id: u16,
    mut contains: impl FnMut(&str) -> bool,
) -> bool {
    contains(&class.face_asset(gender, body_id, "bon"))
        && contains(&class.face_asset(gender, body_id, "ski"))
}

fn has_head_skin_with(
    class: Class,
    gender: Gender,
    body_id: u16,
    mut contains: impl FnMut(&str) -> bool,
) -> bool {
    contains(&class.head_skin(gender, body_id))
}

#[derive(Clone, Debug)]
pub struct UserPreset {
    pub name: String,
    pub path: PathBuf,
}

fn safe_relative(path: &str) -> Result<PathBuf, String> {
    let mut result = PathBuf::new();
    for component in path.replace('\\', "/").split('/') {
        if component.is_empty() || component == "." || component == ".." || component.contains(':')
        {
            return Err(format!("unsafe asset path: {path}"));
        }
        result.push(component);
    }
    if result.as_os_str().is_empty() {
        Err("empty asset path".into())
    } else {
        Ok(result)
    }
}

fn valid_preset_name(name: &str) -> Result<&str, String> {
    let name = name.trim();
    if name.is_empty()
        || name.len() > 96
        || name == "."
        || name == ".."
        || name.contains(['/', '\\', ':', '\0'])
        || name.chars().any(char::is_control)
    {
        return Err("Preset name must be 1–96 plain characters without path separators".into());
    }
    Ok(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn absent_default_ini_uses_neutral_character_design_instead_of_rejecting_body() {
        let (design, missing_ini) =
            default_design_from_optional_ini(Class::Seeker, Gender::Male, None).unwrap();
        assert!(missing_ini);
        assert_eq!(design.class, Class::Seeker);
        assert_eq!(design.gender, Gender::Male);
        assert_eq!(design.customize.body_id, 0);
        assert_eq!(design.equipment, Default::default());
    }

    #[test]
    fn body_only_clients_remain_spawnable_without_separate_head_or_face_files() {
        let class = Class::Seeker;
        let gender = Gender::Male;
        let mut files = std::collections::HashSet::new();
        files.insert(class.body_model(gender));
        files.insert(class.body_skin(gender, 0));

        let variants = body_variants_with(class, gender, |path| files.contains(path));
        assert_eq!(variants, vec![0]);
        assert!(!has_face_rig_with(class, gender, 0, |path| files.contains(path)));
    }

    #[test]
    fn separate_face_skeleton_does_not_require_a_separate_head_skin() {
        let class = Class::Seeker;
        let gender = Gender::Female;
        let mut files = std::collections::HashSet::new();
        files.insert(class.face_asset(gender, 0, "bon"));
        files.insert(class.face_asset(gender, 0, "ski"));
        assert!(has_face_rig_with(class, gender, 0, |path| files.contains(path)));
        assert!(!has_head_skin_with(class, gender, 0, |path| files.contains(path)));
    }

    #[test]
    fn numbered_body_variants_are_discovered_only_when_their_own_skins_exist() {
        let class = Class::Venomancer;
        let gender = Gender::Female;
        let mut files = std::collections::HashSet::new();
        files.insert(class.body_model(gender));
        for body_id in [0, 2, 5] {
            files.insert(class.body_skin(gender, body_id));
        }
        assert_eq!(
            body_variants_with(class, gender, |path| files.contains(path)),
            vec![0, 2, 5]
        );
    }

    #[test]
    fn loose_paths_cannot_escape_element_directory() {
        assert!(safe_relative("../outside.ini").is_err());
        assert!(safe_relative("C:/outside.ini").is_err());
        assert_eq!(
            safe_relative("userdata\\character\\a.ini").unwrap(),
            PathBuf::from("userdata/character/a.ini")
        );
        assert!(valid_preset_name("../bad").is_err());
        assert!(valid_preset_name("My preset 1").is_ok());
    }
}
