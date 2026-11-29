//! Portable application paths shared by settings, diagnostics and derived caches.
//!
//! The executable directory is the portable root (Cargo's target/debug and
//! target/release layouts resolve back to the checkout root for development).
//! Environment overrides are explicit and relative cache overrides are rooted
//! here rather than inheriting an arbitrary process working directory.

use std::{
    fs, io,
    path::{Path, PathBuf},
};

pub(crate) fn root_dir() -> PathBuf {
    #[cfg(test)]
    if let Some(root) = std::env::var_os("PW_TEST_APP_ROOT") {
        return PathBuf::from(root);
    }
    std::env::current_exe()
        .ok()
        .map(|exe| root_from_executable(&exe))
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
}

fn root_from_executable(exe: &Path) -> PathBuf {
    let Some(dir) = exe.parent() else {
        return PathBuf::from(".");
    };
    let profile = matches!(
        dir.file_name().and_then(|name| name.to_str()),
        Some("debug") | Some("release")
    );
    if profile {
        let parent = dir.parent();
        if parent
            .and_then(Path::file_name)
            .and_then(|name| name.to_str())
            == Some("target")
        {
            if let Some(root) = parent.and_then(Path::parent) {
                return root.to_path_buf();
            }
        }
        if let Some(target) = parent.and_then(Path::parent) {
            if target.file_name().and_then(|name| name.to_str()) == Some("target") {
                if let Some(root) = target.parent() {
                    return root.to_path_buf();
                }
            }
        }
    }
    dir.to_path_buf()
}
pub(crate) fn settings_dir() -> PathBuf {
    root_dir().join("settings")
}

pub(crate) fn settings_file(name: &str) -> PathBuf {
    settings_dir().join(name)
}

pub(crate) fn cache_root() -> PathBuf {
    cache_root_from(&root_dir(), std::env::var_os("PW_CACHE_DIR").as_deref())
}

fn cache_root_from(root: &Path, override_path: Option<&std::ffi::OsStr>) -> PathBuf {
    match override_path.filter(|value| !value.is_empty()) {
        Some(value) => {
            let path = PathBuf::from(value);
            if path.is_absolute() {
                path
            } else {
                root.join(path)
            }
        }
        None => root.join("cache"),
    }
}

pub(crate) fn ngx_logs_dir() -> PathBuf {
    root_dir().join("pwe-logs").join("ngx")
}

pub(crate) fn migrate_legacy_viewer_file(name: &str, destination: &Path) {
    let Some(source) = legacy_viewer_settings_dir().map(|dir| dir.join(name)) else {
        return;
    };
    if let Err(error) = move_file_if_missing(&source, destination) {
        eprintln!(
            "[paths] Could not migrate legacy settings {} -> {}: {error}",
            source.display(),
            destination.display()
        );
    }
}

pub(crate) fn migrate_legacy_viewer_directory(name: &str, destination: &Path) -> io::Result<bool> {
    let Some(source) = legacy_viewer_settings_dir().map(|dir| dir.join(name)) else {
        return Ok(false);
    };
    migrate_legacy_directory(&source, destination)
}

pub(crate) fn remove_dir_all_best_effort(path: &Path, operation: &str) {
    if let Err(error) = fs::remove_dir_all(path) {
        eprintln!(
            "Could not clean up {} while {operation}: {error}",
            path.display()
        );
    }
}

pub(crate) fn remove_file_best_effort(path: &Path, operation: &str) {
    if let Err(error) = fs::remove_file(path) {
        if error.kind() != io::ErrorKind::NotFound {
            eprintln!(
                "Could not remove {} while {operation}: {error}",
                path.display()
            );
        }
    }
}

pub(crate) fn migrate_legacy_directory(source: &Path, destination: &Path) -> io::Result<bool> {
    if destination.exists() || !source.is_dir() {
        return Ok(false);
    }
    let parent = destination
        .parent()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "destination has no parent"))?;
    fs::create_dir_all(parent)?;

    if fs::rename(source, destination).is_ok() {
        return Ok(true);
    }

    let leaf = destination
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "destination has no file name"))?
        .to_string_lossy();
    let staging = parent.join(format!(".{leaf}.migrating-{}", std::process::id()));
    if staging.exists() {
        fs::remove_dir_all(&staging)?;
    }
    if let Err(error) = copy_directory(source, &staging) {
        remove_dir_all_best_effort(&staging, "abandoning a failed staged copy");
        return Err(error);
    }
    match fs::rename(&staging, destination) {
        Ok(()) => {
            remove_dir_all_best_effort(source, "finishing the legacy directory migration");
            Ok(true)
        }
        Err(_error) if destination.exists() => {
            remove_dir_all_best_effort(&staging, "discarding a duplicate staged copy");
            Ok(false)
        }
        Err(error) => {
            remove_dir_all_best_effort(&staging, "handling a failed staging rename");
            Err(error)
        }
    }
}

fn copy_directory(source: &Path, destination: &Path) -> io::Result<()> {
    fs::create_dir_all(destination)?;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        let target = destination.join(entry.file_name());
        if kind.is_dir() {
            copy_directory(&entry.path(), &target)?;
        } else if kind.is_file() {
            fs::copy(entry.path(), target)?;
        }
        // Avoid following or recreating links from a user-writable old cache.
    }
    Ok(())
}

fn move_file_if_missing(source: &Path, destination: &Path) -> io::Result<bool> {
    if destination.exists() || !source.is_file() {
        return Ok(false);
    }
    let parent = destination
        .parent()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "destination has no parent"))?;
    fs::create_dir_all(parent)?;
    if fs::rename(source, destination).is_ok() {
        return Ok(true);
    }

    let leaf = destination
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "destination has no file name"))?
        .to_string_lossy();
    let staging = parent.join(format!(".{leaf}.migrating-{}.tmp", std::process::id()));
    fs::copy(source, &staging)?;
    match fs::rename(&staging, destination) {
        Ok(()) => {
            remove_file_best_effort(source, "finishing the legacy file migration");
            Ok(true)
        }
        Err(_error) if destination.exists() => {
            remove_file_best_effort(&staging, "discarding or abandoning staged file");
            Ok(false)
        }
        Err(error) => {
            remove_file_best_effort(&staging, "handling a failed staging rename");
            Err(error)
        }
    }
}

fn legacy_viewer_settings_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .map(|base| base.join("PerfectWorldViewer"))
    }
    #[cfg(not(windows))]
    {
        std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".config")))
            .map(|base| base.join("PerfectWorldViewer"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        ffi::OsStr,
        time::{SystemTime, UNIX_EPOCH},
    };

    fn temp_root(label: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "pwe-app-paths-{label}-{}-{nonce}",
            std::process::id()
        ))
    }

    #[test]
    fn executable_root_handles_native_and_cross_target_cargo_layouts() {
        let root = std::env::temp_dir().join("pwe-portable-root");
        let native = root.join("target").join("release").join("viewer.exe");
        let cross = root
            .join("target")
            .join("x86_64-pc-windows-msvc")
            .join("release")
            .join("viewer.exe");
        let portable = root.join("portable").join("viewer.exe");
        assert_eq!(root_from_executable(&native), root);
        assert_eq!(root_from_executable(&cross), root);
        assert_eq!(root_from_executable(&portable), portable.parent().unwrap());
    }
    #[test]
    fn cache_root_is_portable_and_relative_overrides_use_the_app_root() {
        let root = Path::new("portable-viewer");
        assert_eq!(cache_root_from(root, None), root.join("cache"));
        assert_eq!(
            cache_root_from(root, Some(OsStr::new("fast-cache"))),
            root.join("fast-cache")
        );
        let absolute = std::env::temp_dir().join("pwe-explicit-cache");
        assert_eq!(cache_root_from(root, Some(absolute.as_os_str())), absolute);
    }

    #[test]
    fn directory_migration_preserves_contents_and_leaves_existing_destination_alone() {
        let root = temp_root("move");
        let source = root.join("old").join("tree-cache");
        let destination = root.join("portable").join("cache").join("tree-cache");
        fs::create_dir_all(&source).unwrap();
        fs::write(source.join("tree-000.pwt"), b"tree-data").unwrap();
        assert!(migrate_legacy_directory(&source, &destination).unwrap());
        assert!(!source.exists());
        assert_eq!(
            fs::read(destination.join("tree-000.pwt")).unwrap(),
            b"tree-data"
        );

        let old_again = root.join("old-again");
        fs::create_dir_all(&old_again).unwrap();
        fs::write(old_again.join("keep.bin"), b"old").unwrap();
        assert!(!migrate_legacy_directory(&old_again, &destination).unwrap());
        assert!(old_again.join("keep.bin").is_file());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn file_migration_moves_settings_without_overwriting_portable_choice() {
        let root = temp_root("file");
        fs::create_dir_all(&root).unwrap();
        let source = root.join("legacy-settings.txt");
        let destination = root.join("portable").join("settings.txt");
        fs::write(&source, b"legacy").unwrap();
        assert!(move_file_if_missing(&source, &destination).unwrap());
        assert!(!source.exists());
        assert_eq!(fs::read(&destination).unwrap(), b"legacy");

        fs::write(&source, b"newer-legacy").unwrap();
        assert!(!move_file_if_missing(&source, &destination).unwrap());
        assert_eq!(fs::read(&destination).unwrap(), b"legacy");
        assert!(source.exists());
        fs::remove_dir_all(root).unwrap();
    }
}
