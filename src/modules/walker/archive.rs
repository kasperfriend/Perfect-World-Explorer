//! Module-owned model archive access. Loose files are the fallback used by
//! regional and unpacked clients; split PCK continuations are read as one pack.

use crate::{ecmodel, pck};
use std::{
    collections::HashMap,
    fs,
    path::{Component, Path, PathBuf},
};

pub struct Archive {
    package: Option<pck::Package>,
    entries: HashMap<String, pck::Entry>,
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
                entries: HashMap::new(),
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
        let entries = package
            .directory()?
            .into_iter()
            .map(|entry| (ecmodel::normalize(&entry.name), entry))
            .collect();
        Ok(Self {
            package: Some(package),
            entries,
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

    pub fn contains(&self, path: &str) -> bool {
        let normalized = ecmodel::normalize(path);
        self.entries.contains_key(&normalized)
            || self
                .loose_path(&normalized)
                .is_some_and(|path| path.is_file())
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

#[cfg(test)]
mod tests {
    use super::Archive;
    use std::fs;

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
