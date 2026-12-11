//! Module-owned model archive access. Loose files are the fallback used by
//! regional and unpacked clients; split PCK continuations are read as one pack.

use crate::{ecmodel, pck};
use std::{
    collections::HashMap,
    fs,
    path::{Component, Path, PathBuf},
};

#[derive(Clone, Debug, Default)]
pub struct DiagnosticArchiveInfo {
    /// PCK trailer revision (for example, 0x0002_0003).
    pub version: Option<u32>,
    /// Logical size including any .pkx continuation pieces.
    pub logical_size: u64,
    pub is_split: bool,
    /// File name and physical byte length for each PCK piece.
    pub part_sizes: Vec<(String, u64)>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TrackDiagnosticResolution {
    /// Exact archive, exact loose file, unique suffix, class-folder basename,
    /// global basename, ambiguous fallback, or missing.
    pub strategy: &'static str,
    /// The actual member selected by a unique resolution.
    pub matched_path: Option<String>,
    /// A unique same-character candidate in a different tcks directory.
    /// Diagnostics may inspect it, but runtime loading must never use it.
    pub rejected_candidate_path: Option<String>,
    pub ambiguous: bool,
}

pub struct Archive {
    package: Option<pck::Package>,
    diagnostic_info: DiagnosticArchiveInfo,
    diagnostic_entries: Vec<pck::Entry>,
    entries: HashMap<String, pck::Entry>,
    /// Unique (parent-directory, filename) suffixes for external STCK clips.
    /// A None value means more than one archive path shares that suffix.
    track_suffixes: HashMap<String, Option<String>>,
    /// Unique basenames for STCK clips whose authored directory was relocated.
    /// A None value means more than one archive entry has the same filename.
    track_names: HashMap<String, Option<String>>,
    /// Unique STCK basenames scoped to one character folder AND tcks directory.
    /// Runtime resolution uses only this strict index.
    track_class_names: HashMap<String, Option<String>>,
    /// Broader same-character-folder index used only to explain rejected
    /// cross-rig candidates in diagnostics. Never used for asset resolution.
    track_character_names: HashMap<String, Option<String>>,
    root: Option<PathBuf>,
    label: String,
}

impl Archive {
    pub fn open(element: &Path) -> Result<Self, String> {
        Self::open_optional(&element.join("models.pck"), element)
    }

    pub fn open_archive(path: &Path) -> Result<Self, String> {
        let package = pck::Package::open(path)?;
        Self::from_package(package, path, None)
    }

    /// Open a client archive when present, while retaining its loose-file
    /// directory as a fallback. A present but malformed archive remains an
    /// error; only an absent archive is optional.
    pub fn open_optional(path: &Path, root: &Path) -> Result<Self, String> {
        match fs::metadata(path) {
            Ok(_) => {
                let package = pck::Package::open(path)?;
                Self::from_package(package, path, Some(root.to_path_buf()))
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Self {
                package: None,
                diagnostic_info: DiagnosticArchiveInfo::default(),
                diagnostic_entries: Vec::new(),
                entries: HashMap::new(),
                track_suffixes: HashMap::new(),
                track_names: HashMap::new(),
                track_class_names: HashMap::new(),
                track_character_names: HashMap::new(),
                root: Some(root.to_path_buf()),
                label: path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or("archive")
                    .to_owned(),
            }),
            Err(error) => Err(format!("{}: {error}", path.display())),
        }
    }

    fn from_package(
        mut package: pck::Package,
        path: &Path,
        root: Option<PathBuf>,
    ) -> Result<Self, String> {
        let version = package.version().ok();
        let logical_size = package.len();
        let is_split = package.is_split();
        let mut part_sizes = Vec::with_capacity(1 + package.continuation_count());
        let base_name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("models.pck")
            .to_owned();
        part_sizes.push((
            base_name,
            fs::metadata(path)
                .map(|metadata| metadata.len())
                .unwrap_or(0),
        ));
        for index in 1..=package.continuation_count() {
            if let Some(part_path) = package.continuation_path(index) {
                let name = part_path
                    .file_name()
                    .and_then(|value| value.to_str())
                    .unwrap_or("models.pkx")
                    .to_owned();
                let size = fs::metadata(&part_path)
                    .map(|metadata| metadata.len())
                    .unwrap_or(0);
                part_sizes.push((name, size));
            }
        }
        let diagnostic_info = DiagnosticArchiveInfo {
            version,
            logical_size,
            is_split,
            part_sizes,
        };
        // Preserve the original directory rows for the diagnostic manifest.
        // The runtime map below intentionally normalizes lookups; retaining this
        // vector lets the report expose duplicate/case-colliding archive names.
        let diagnostic_entries = package.directory()?;
        let entries: HashMap<String, pck::Entry> = diagnostic_entries
            .iter()
            .cloned()
            .map(|entry| (ecmodel::normalize(&entry.name), entry))
            .collect();
        let mut track_suffixes = HashMap::new();
        let mut track_names = HashMap::new();
        let mut track_class_names = HashMap::new();
        let mut track_character_names = HashMap::new();
        for path in entries.keys() {
            index_track_suffix(&mut track_suffixes, path);
            index_track_name(&mut track_names, path);
            index_track_class_name(&mut track_class_names, path);
            index_track_character_name(&mut track_character_names, path);
        }
        Ok(Self {
            package: Some(package),
            diagnostic_info,
            diagnostic_entries,
            entries,
            track_suffixes,
            track_names,
            track_class_names,
            track_character_names,
            root,
            label: path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("archive")
                .to_owned(),
        })
    }

    fn loose_path(&self, path: &str) -> Option<PathBuf> {
        let root = self.root.as_ref()?;
        let relative = Path::new(path);
        if relative.components().any(|component| {
            matches!(
                component,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        }) {
            return None;
        }
        Some(root.join(relative))
    }

    /// Compact, metadata-only inventory for Walker diagnostics. This reuses the
    /// archive directory index and performs a bounded walk of loose player
    /// files; it never reads or exports asset payloads. Player directories are
    /// candidates, not asserted class mappings (regional clients may differ).
    pub fn diagnostic_inventory(&self) -> (Vec<(String, usize)>, Vec<String>, Vec<String>) {
        const MAX_LOOSE_FILES: usize = 50_000;
        let mut extensions = std::collections::BTreeMap::<String, usize>::new();
        let mut player_directories = std::collections::BTreeSet::<String>::new();
        let mut character_folders = std::collections::BTreeSet::<String>::new();
        let mut indexed_paths = std::collections::HashSet::<String>::new();
        for path in self.entries.keys() {
            indexed_paths.insert(path.clone());
            Self::record_diagnostic_path(
                path,
                &mut extensions,
                &mut player_directories,
                &mut character_folders,
            );
        }

        // Some regional clients unpack models beside (or instead of) models.pck.
        // Walk only models/players, never the whole game folder, and cap work.
        if let Some(root) = &self.root {
            let players = root.join("models/players");
            let mut pending = vec![players];
            let mut visited_files = 0usize;
            while let Some(directory) = pending.pop() {
                let Ok(entries) = fs::read_dir(&directory) else {
                    continue;
                };
                for entry in entries.flatten() {
                    let path = entry.path();
                    let Ok(kind) = entry.file_type() else {
                        continue;
                    };
                    if kind.is_dir() {
                        pending.push(path);
                    } else if kind.is_file() {
                        visited_files += 1;
                        if visited_files > MAX_LOOSE_FILES {
                            break;
                        }
                        let Ok(relative) = path.strip_prefix(root) else {
                            continue;
                        };
                        let normalized = ecmodel::normalize(&relative.to_string_lossy());
                        if indexed_paths.insert(normalized.clone()) {
                            Self::record_diagnostic_path(
                                &normalized,
                                &mut extensions,
                                &mut player_directories,
                                &mut character_folders,
                            );
                        }
                    }
                }
                if visited_files > MAX_LOOSE_FILES {
                    break;
                }
            }
        }

        (
            extensions.into_iter().collect(),
            player_directories.into_iter().collect(),
            character_folders.into_iter().collect(),
        )
    }

    fn record_diagnostic_path(
        path: &str,
        extensions: &mut std::collections::BTreeMap<String, usize>,
        player_directories: &mut std::collections::BTreeSet<String>,
        character_folders: &mut std::collections::BTreeSet<String>,
    ) {
        if let Some(extension) = Path::new(path).extension().and_then(|value| value.to_str()) {
            *extensions
                .entry(extension.to_ascii_lowercase())
                .or_default() += 1;
        }
        let mut parts = path.split('/');
        if parts.next() == Some("models") && parts.next() == Some("players") {
            if let Some(directory) = parts.next() {
                if !directory.is_empty() {
                    player_directories.insert(directory.to_owned());
                }
                if directory == "形象" {
                    if let Some(character_folder) = parts.next() {
                        if !character_folder.is_empty() {
                            character_folders.insert(character_folder.to_owned());
                        }
                    }
                }
            }
        }
    }

    /// Metadata for the opened package, including split continuations.
    pub fn diagnostic_archive_info(&self) -> &DiagnosticArchiveInfo {
        &self.diagnostic_info
    }

    /// Original directory records, in package order, without discarding
    /// duplicate normalized names. No member payload is read by this accessor.
    pub fn diagnostic_entries(&self) -> &[pck::Entry] {
        &self.diagnostic_entries
    }

    /// Explain which exact/fallback rule would satisfy an external STCK path.
    /// This follows the same precedence as Designer::Assets::read and never
    /// chooses an ambiguous basename.
    pub fn diagnostic_track_resolution(&self, path: &str) -> TrackDiagnosticResolution {
        let normalized = ecmodel::normalize(path);
        if self.entries.contains_key(&normalized) {
            return TrackDiagnosticResolution {
                strategy: "exact archive path",
                matched_path: Some(normalized),
                rejected_candidate_path: None,
                ambiguous: false,
            };
        }
        if self
            .loose_path(&normalized)
            .is_some_and(|candidate| candidate.is_file())
        {
            return TrackDiagnosticResolution {
                strategy: "exact loose file",
                matched_path: Some(normalized),
                rejected_candidate_path: None,
                ambiguous: false,
            };
        }

        // Character rigs are a separate compatibility namespace. Never use a
        // same-suffix or global basename to borrow animation from another
        // class/face rig; only the same character folder + tcks directory leaf
        // can satisfy a relocated path.
        if is_character_track_path(&normalized) {
            if let Some(key) = track_class_name_key(&normalized) {
                match self.track_class_names.get(&key) {
                    Some(Some(candidate)) => {
                        return TrackDiagnosticResolution {
                            strategy: "unique character-folder track-directory basename",
                            matched_path: Some(candidate.clone()),
                            rejected_candidate_path: None,
                            ambiguous: false,
                        };
                    }
                    Some(None) => {
                        return TrackDiagnosticResolution {
                            strategy: "ambiguous character-folder track-directory basename",
                            matched_path: None,
                            rejected_candidate_path: None,
                            ambiguous: true,
                        };
                    }
                    None => {}
                }
            }
            let rejected_candidate_path = track_character_name_key(&normalized)
                .and_then(|key| self.track_character_names.get(&key))
                .and_then(|candidate| candidate.clone());
            let has_broader_candidate = rejected_candidate_path.is_some()
                || track_suffix_key(&normalized)
                    .and_then(|key| self.track_suffixes.get(&key))
                    .is_some()
                || track_name_key(&normalized)
                    .and_then(|key| self.track_names.get(&key))
                    .is_some();
            return TrackDiagnosticResolution {
                strategy: if rejected_candidate_path.is_some() || has_broader_candidate {
                    "unsafe cross-rig basename candidate rejected"
                } else {
                    "missing"
                },
                matched_path: None,
                rejected_candidate_path,
                ambiguous: false,
            };
        }

        if let Some(key) = track_suffix_key(&normalized) {
            match self.track_suffixes.get(&key) {
                Some(Some(candidate)) => {
                    return TrackDiagnosticResolution {
                        strategy: "unique directory + filename",
                        matched_path: Some(candidate.clone()),
                        rejected_candidate_path: None,
                        ambiguous: false,
                    };
                }
                Some(None) => {
                    return TrackDiagnosticResolution {
                        strategy: "ambiguous directory + filename",
                        matched_path: None,
                        rejected_candidate_path: None,
                        ambiguous: true,
                    };
                }
                None => {}
            }
        }
        if let Some(key) = track_name_key(&normalized) {
            match self.track_names.get(&key) {
                Some(Some(candidate)) => {
                    return TrackDiagnosticResolution {
                        strategy: "unique global basename",
                        matched_path: Some(candidate.clone()),
                        rejected_candidate_path: None,
                        ambiguous: false,
                    };
                }
                Some(None) => {
                    return TrackDiagnosticResolution {
                        strategy: "ambiguous global basename",
                        matched_path: None,
                        rejected_candidate_path: None,
                        ambiguous: true,
                    };
                }
                None => {}
            }
        }
        TrackDiagnosticResolution {
            strategy: "missing",
            matched_path: None,
            rejected_candidate_path: None,
            ambiguous: false,
        }
    }

    pub fn contains(&self, path: &str) -> bool {
        let normalized = ecmodel::normalize(path);
        self.entries.contains_key(&normalized)
            || self
                .loose_path(&normalized)
                .is_some_and(|path| path.is_file())
    }

    /// Read a relocated .stck only when its final directory and filename
    /// identify exactly one archive member. This avoids borrowing a clip from
    /// another class when client builds move animation directories.
    pub fn read_unique_track_suffix(&self, path: &str) -> Result<Option<Vec<u8>>, String> {
        if is_character_track_path(path) {
            return Ok(None);
        }
        let Some(suffix) = track_suffix_key(path) else {
            return Ok(None);
        };
        let Some(Some(candidate)) = self.track_suffixes.get(&suffix) else {
            return Ok(None);
        };
        let entry = self.entries.get(candidate).ok_or_else(|| {
            format!(
                "indexed track path disappeared from {}: {candidate}",
                self.label
            )
        })?;
        let package = self
            .package
            .as_ref()
            .ok_or_else(|| format!("{} package handle is unavailable", self.label))?;
        package.read(entry).map(Some)
    }

    /// Read a relocated .stck only when both its character folder and
    /// `tcks_*` directory name match the requested rig. A class folder can
    /// contain several rig variants (for example `tcks_武侠女` and
    /// `tcks_武侠女ex`); using the class name alone borrows clips across
    /// skeletons. The path may move above the matching `tcks_*` directory,
    /// but a different track-directory name is never considered compatible.
    pub fn read_unique_track_class_name(&self, path: &str) -> Result<Option<Vec<u8>>, String> {
        let Some(key) = track_class_name_key(path) else {
            return Ok(None);
        };
        let Some(Some(candidate)) = self.track_class_names.get(&key) else {
            return Ok(None);
        };
        let entry = self.entries.get(candidate).ok_or_else(|| {
            format!(
                "indexed class-scoped track path disappeared from {}: {candidate}",
                self.label
            )
        })?;
        let package = self
            .package
            .as_ref()
            .ok_or_else(|| format!("{} package handle is unavailable", self.label))?;
        package.read(entry).map(Some)
    }

    /// Read a relocated .stck by filename only when that basename occurs once
    /// in the entire archive. This is the broadest fallback and therefore runs
    /// only after the class-scoped lookup has failed.
    pub fn read_unique_track_name(&self, path: &str) -> Result<Option<Vec<u8>>, String> {
        if is_character_track_path(path) {
            return Ok(None);
        }
        let Some(name) = track_name_key(path) else {
            return Ok(None);
        };
        let Some(Some(candidate)) = self.track_names.get(&name) else {
            return Ok(None);
        };
        let entry = self.entries.get(candidate).ok_or_else(|| {
            format!(
                "indexed track filename disappeared from {}: {candidate}",
                self.label
            )
        })?;
        let package = self
            .package
            .as_ref()
            .ok_or_else(|| format!("{} package handle is unavailable", self.label))?;
        package.read(entry).map(Some)
    }

    pub fn read(&self, path: &str) -> Result<Vec<u8>, String> {
        let normalized = ecmodel::normalize(path);
        if let Some(entry) = self.entries.get(&normalized) {
            let package = self
                .package
                .as_ref()
                .ok_or_else(|| format!("{} package handle is unavailable", self.label))?;
            return package.read(entry);
        }
        let loose = self
            .loose_path(&normalized)
            .ok_or_else(|| format!("invalid loose {} path: {normalized}", self.label))?;
        fs::read(&loose).map_err(|error| {
            format!(
                "missing {} entry or loose file {normalized}: {error}",
                self.label
            )
        })
    }
}

fn is_character_track_path(path: &str) -> bool {
    let normalized = ecmodel::normalize(path);
    normalized.starts_with("models/players/形象/") && normalized.ends_with(".stck")
}

fn track_suffix_key(path: &str) -> Option<String> {
    let normalized = ecmodel::normalize(path);
    if !normalized.ends_with(".stck") {
        return None;
    }
    let mut components = normalized.rsplitn(3, '/');
    let filename = components.next()?;
    let directory = components.next()?;
    if filename.is_empty() || directory.is_empty() {
        return None;
    }
    Some(format!("{directory}/{filename}"))
}

fn index_track_suffix(index: &mut HashMap<String, Option<String>>, path: &str) {
    let Some(suffix) = track_suffix_key(path) else {
        return;
    };
    match index.entry(suffix) {
        std::collections::hash_map::Entry::Vacant(entry) => {
            entry.insert(Some(path.to_owned()));
        }
        std::collections::hash_map::Entry::Occupied(mut entry) => {
            entry.insert(None);
        }
    }
}

fn track_character_name_key(path: &str) -> Option<String> {
    let normalized = ecmodel::normalize(path);
    if !normalized.ends_with(".stck") {
        return None;
    }
    let mut components = normalized.split('/');
    if components.next() != Some("models")
        || components.next() != Some("players")
        || components.next() != Some("形象")
    {
        return None;
    }
    let class_folder = components.next()?;
    if class_folder.is_empty() {
        return None;
    }
    let basename = normalized.rsplit('/').next()?;
    (!basename.is_empty()).then(|| format!("models/players/形象/{class_folder}/{basename}"))
}

fn index_track_character_name(index: &mut HashMap<String, Option<String>>, path: &str) {
    let Some(key) = track_character_name_key(path) else {
        return;
    };
    match index.entry(key) {
        std::collections::hash_map::Entry::Vacant(entry) => {
            entry.insert(Some(path.to_owned()));
        }
        std::collections::hash_map::Entry::Occupied(mut entry) => {
            entry.insert(None);
        }
    }
}

fn track_class_name_key(path: &str) -> Option<String> {
    let normalized = ecmodel::normalize(path);
    if !normalized.ends_with(".stck") {
        return None;
    }
    let parent = normalized.rsplitn(2, '/').nth(1)?;
    let track_folder = parent.rsplit('/').next()?;
    // External character actions live in tcks* folders. Do not let a unique
    // basename from an unrelated class asset directory satisfy an action.
    if !track_folder.starts_with("tcks") {
        return None;
    }
    let mut components = normalized.split('/');
    if components.next() != Some("models")
        || components.next() != Some("players")
        || components.next() != Some("形象")
    {
        return None;
    }
    let class_folder = components.next()?;
    if class_folder.is_empty() {
        return None;
    }
    let basename = normalized.rsplit('/').next()?;
    (!basename.is_empty())
        .then(|| format!("models/players/形象/{class_folder}/{track_folder}/{basename}"))
}

fn index_track_class_name(index: &mut HashMap<String, Option<String>>, path: &str) {
    let Some(key) = track_class_name_key(path) else {
        return;
    };
    match index.entry(key) {
        std::collections::hash_map::Entry::Vacant(entry) => {
            entry.insert(Some(path.to_owned()));
        }
        std::collections::hash_map::Entry::Occupied(mut entry) => {
            entry.insert(None);
        }
    }
}

fn track_name_key(path: &str) -> Option<String> {
    let normalized = ecmodel::normalize(path);
    if !normalized.ends_with(".stck") {
        return None;
    }
    let name = normalized.rsplit('/').next()?;
    (!name.is_empty()).then(|| name.to_owned())
}

fn index_track_name(index: &mut HashMap<String, Option<String>>, path: &str) {
    let Some(name) = track_name_key(path) else {
        return;
    };
    match index.entry(name) {
        std::collections::hash_map::Entry::Vacant(entry) => {
            entry.insert(Some(path.to_owned()));
        }
        std::collections::hash_map::Entry::Occupied(mut entry) => {
            entry.insert(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        index_track_character_name, index_track_class_name, index_track_name, index_track_suffix,
        track_character_name_key, track_class_name_key, track_name_key, track_suffix_key, Archive,
        DiagnosticArchiveInfo,
    };
    use std::{collections::HashMap, fs};

    #[test]
    fn stck_suffix_index_requires_a_unique_directory_and_filename_pair() {
        let mut index = std::collections::HashMap::new();
        index_track_suffix(&mut index, "models/players/class-a/tcks_class-a/ex_ok.stck");
        assert_eq!(
            index.get("tcks_class-a/ex_ok.stck"),
            Some(&Some(
                "models/players/class-a/tcks_class-a/ex_ok.stck".to_owned()
            ))
        );

        index_track_suffix(
            &mut index,
            "models/alternate/class-a/tcks_class-a/ex_ok.stck",
        );
        assert_eq!(index.get("tcks_class-a/ex_ok.stck"), Some(&None));

        assert_eq!(
            track_suffix_key("models/a/tcks_a/run.stck").as_deref(),
            Some("tcks_a/run.stck")
        );
        assert!(track_suffix_key("models/a/run.smd").is_none());
        assert!(track_suffix_key("run.stck").is_none());
    }

    #[test]
    fn stck_class_scoped_basename_includes_track_directory_and_character_folder() {
        let mut index = std::collections::HashMap::new();
        index_track_class_name(
            &mut index,
            "models/players/形象/武侠女/躯干/tcks_武侠女/ex_ok.stck",
        );
        index_track_class_name(
            &mut index,
            "models/players/形象/武侠男/躯干/tcks_武侠男/ex_ok.stck",
        );
        let key = "models/players/形象/武侠女/tcks_武侠女/ex_ok.stck";
        assert_eq!(
            index.get(key),
            Some(&Some(
                "models/players/形象/武侠女/躯干/tcks_武侠女/ex_ok.stck".to_owned()
            ))
        );
        assert_eq!(
            track_class_name_key("models/players/形象/武侠女/躯干/tcks_武侠女/ex_ok.stck")
                .as_deref(),
            Some(key)
        );
        assert_eq!(
            track_class_name_key("models/players/形象/武侠女/躯干/tcks_武侠女ex/ex_ok.stck")
                .as_deref(),
            Some("models/players/形象/武侠女/tcks_武侠女ex/ex_ok.stck")
        );
        assert!(track_class_name_key("models/players/npcs/ex_ok.stck").is_none());
        assert!(track_class_name_key("models/players/形象/武侠女/animation/ex_ok.stck").is_none());
        assert!(track_class_name_key("models/players/形象/武侠女/body.smd").is_none());
    }

    #[test]
    fn stck_class_scoped_basename_rejects_duplicates_inside_the_same_track_directory() {
        let mut index = std::collections::HashMap::new();
        index_track_class_name(
            &mut index,
            "models/players/形象/武侠女/躯干/tcks_武侠女/ex_ok.stck",
        );
        index_track_class_name(
            &mut index,
            "models/players/形象/武侠女/动作/tcks_武侠女/ex_ok.stck",
        );
        assert_eq!(
            index.get("models/players/形象/武侠女/tcks_武侠女/ex_ok.stck"),
            Some(&None)
        );
    }

    #[test]
    fn class_scoped_track_fallback_never_crosses_tcks_rig_variants() {
        let mut track_class_names = HashMap::new();
        index_track_class_name(
            &mut track_class_names,
            "models/players/形象/武侠女/躯干/tcks_武侠女ex/ex_ok.stck",
        );
        let archive = Archive {
            package: None,
            diagnostic_info: DiagnosticArchiveInfo::default(),
            diagnostic_entries: Vec::new(),
            entries: HashMap::new(),
            track_suffixes: HashMap::new(),
            track_names: HashMap::new(),
            track_class_names,
            track_character_names: HashMap::new(),
            root: None,
            label: "models.pck".into(),
        };
        let result = archive
            .diagnostic_track_resolution("models/players/形象/武侠女/躯干/tcks_武侠女/ex_ok.stck");
        assert_eq!(result.strategy, "missing");
        assert!(result.matched_path.is_none());
        assert!(!result.ambiguous);
    }

    #[test]
    fn stck_basename_fallback_requires_one_archive_match() {
        let mut index = std::collections::HashMap::new();
        index_track_name(&mut index, "models/players/class-a/tcks_class-a/ex_ok.stck");
        assert_eq!(
            index.get("ex_ok.stck"),
            Some(&Some(
                "models/players/class-a/tcks_class-a/ex_ok.stck".to_owned()
            ))
        );
        assert_eq!(
            track_name_key("models/players/class-b/tcks_class-b/ex_ok.stck").as_deref(),
            Some("ex_ok.stck")
        );

        index_track_name(&mut index, "models/players/class-b/tcks_class-b/ex_ok.stck");
        assert_eq!(index.get("ex_ok.stck"), Some(&None));
        assert!(track_name_key("models/players/class-a/body.smd").is_none());
    }

    #[test]
    fn character_track_resolution_rejects_suffix_and_global_candidates_from_other_rigs() {
        let mut track_suffixes = HashMap::new();
        index_track_suffix(
            &mut track_suffixes,
            "models/players/形象/武侠男/躯干/tcks_武侠女/ex_ok.stck",
        );
        let mut track_names = HashMap::new();
        index_track_name(
            &mut track_names,
            "models/face/法师女标准脸/tcks_法师女标准脸ex/ex_ok.stck",
        );
        let archive = Archive {
            package: None,
            diagnostic_info: DiagnosticArchiveInfo::default(),
            diagnostic_entries: Vec::new(),
            entries: HashMap::new(),
            track_suffixes,
            track_names,
            track_class_names: HashMap::new(),
            track_character_names: HashMap::new(),
            root: None,
            label: "models.pck".into(),
        };
        let expected = "models/players/形象/武侠女/躯干/tcks_武侠女/ex_ok.stck";
        let result = archive.diagnostic_track_resolution(expected);
        assert_eq!(
            result.strategy,
            "unsafe cross-rig basename candidate rejected"
        );
        assert!(result.matched_path.is_none());
        assert!(!result.ambiguous);
        assert!(archive
            .read_unique_track_suffix(expected)
            .unwrap()
            .is_none());
        assert!(archive.read_unique_track_name(expected).unwrap().is_none());
    }

    #[test]
    fn diagnostic_character_lookup_identifies_but_does_not_select_other_tcks_folder() {
        let mut track_class_names = HashMap::new();
        let mut track_character_names = HashMap::new();
        let candidate = "models/players/形象/武侠女/躯干/tcks_武侠女ex/ex_run.stck";
        index_track_class_name(&mut track_class_names, candidate);
        index_track_character_name(&mut track_character_names, candidate);
        let archive = Archive {
            package: None,
            diagnostic_info: DiagnosticArchiveInfo::default(),
            diagnostic_entries: Vec::new(),
            entries: HashMap::new(),
            track_suffixes: HashMap::new(),
            track_names: HashMap::new(),
            track_class_names,
            track_character_names,
            root: None,
            label: "models.pck".into(),
        };
        let result = archive
            .diagnostic_track_resolution("models/players/形象/武侠女/躯干/tcks_武侠女/ex_run.stck");
        assert_eq!(
            result.strategy,
            "unsafe cross-rig basename candidate rejected"
        );
        assert_eq!(result.matched_path, None);
        assert_eq!(result.rejected_candidate_path.as_deref(), Some(candidate));
    }

    #[test]
    fn diagnostic_track_resolution_reports_the_same_safe_class_fallback() {
        let mut track_class_names = HashMap::new();
        index_track_class_name(
            &mut track_class_names,
            "models/players/形象/武侠女/躯干/tcks_body/run.stck",
        );
        let archive = Archive {
            package: None,
            diagnostic_info: DiagnosticArchiveInfo::default(),
            diagnostic_entries: Vec::new(),
            entries: HashMap::new(),
            track_suffixes: HashMap::new(),
            track_names: HashMap::new(),
            track_class_names,
            track_character_names: HashMap::new(),
            root: None,
            label: "models.pck".into(),
        };
        let result = archive
            .diagnostic_track_resolution("models/players/形象/武侠女/动作/tcks_body/run.stck");
        assert_eq!(
            result.strategy,
            "unique character-folder track-directory basename"
        );
        assert_eq!(
            result.matched_path.as_deref(),
            Some("models/players/形象/武侠女/躯干/tcks_body/run.stck")
        );
        assert!(!result.ambiguous);
    }

    #[test]
    fn diagnostic_track_resolution_keeps_ambiguous_names_unresolved() {
        let mut track_class_names = HashMap::new();
        index_track_class_name(
            &mut track_class_names,
            "models/players/形象/武侠女/躯干/tcks_body/run.stck",
        );
        index_track_class_name(
            &mut track_class_names,
            "models/players/形象/武侠女/动作/tcks_body/run.stck",
        );
        let mut track_names = HashMap::new();
        index_track_name(
            &mut track_names,
            "models/players/形象/武侠女/躯干/tcks_body/run.stck",
        );
        index_track_name(
            &mut track_names,
            "models/players/形象/武侠女/动作/tcks_body/run.stck",
        );
        let archive = Archive {
            package: None,
            diagnostic_info: DiagnosticArchiveInfo::default(),
            diagnostic_entries: Vec::new(),
            entries: HashMap::new(),
            track_suffixes: HashMap::new(),
            track_names,
            track_class_names,
            track_character_names: HashMap::new(),
            root: None,
            label: "models.pck".into(),
        };
        let result = archive
            .diagnostic_track_resolution("models/players/形象/武侠女/头部/tcks_body/run.stck");
        assert!(result.ambiguous);
        assert!(result.matched_path.is_none());
        assert_eq!(
            result.strategy,
            "ambiguous character-folder track-directory basename"
        );
    }

    #[test]
    fn diagnostic_inventory_counts_loose_model_extensions_and_player_folder_candidates() {
        let root = std::env::temp_dir().join(format!("pw-walker-inventory-{}", std::process::id()));
        fs::create_dir_all(root.join("models/players/class-a")).unwrap();
        fs::create_dir_all(root.join("models/players/class-b")).unwrap();
        fs::create_dir_all(root.join("models/players/形象/武侠男/躯干")).unwrap();
        fs::write(
            root.join("models/players/形象/武侠男/躯干/body.ecm"),
            b"ecm",
        )
        .unwrap();
        fs::write(root.join("models/players/class-a/body.ecm"), b"ecm").unwrap();
        fs::write(root.join("models/players/class-a/body.ski"), b"ski").unwrap();
        fs::write(root.join("models/players/class-b/body.bon"), b"bon").unwrap();

        let archive = Archive::open_optional(&root.join("models.pck"), &root).unwrap();
        let (extensions, folders, character_folders) = archive.diagnostic_inventory();
        assert_eq!(
            extensions,
            vec![("bon".into(), 1), ("ecm".into(), 2), ("ski".into(), 1)]
        );
        assert_eq!(
            folders,
            vec![
                "class-a".to_owned(),
                "class-b".to_owned(),
                "形象".to_owned(),
            ]
        );
        assert_eq!(character_folders, vec!["武侠男".to_owned()]);

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn optional_archive_reads_loose_client_assets_and_rejects_parent_paths() {
        let root = std::env::temp_dir().join(format!("pw-walker-loose-{}", std::process::id()));
        let asset = root.join("models/players/test.ski");
        fs::create_dir_all(asset.parent().unwrap()).unwrap();
        fs::write(&asset, b"loose asset").unwrap();

        let archive = Archive::open_optional(&root.join("models.pck"), &root).unwrap();
        assert!(archive.contains("models/players/test.ski"));
        assert_eq!(
            archive.read("models/players/test.ski").unwrap(),
            b"loose asset"
        );
        assert!(!archive.contains("../outside.ski"));
        assert!(archive.read("../outside.ski").is_err());

        fs::remove_dir_all(root).unwrap();
    }
}
