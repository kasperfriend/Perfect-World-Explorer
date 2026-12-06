//! User-triggered, bounded diagnostics for Walker client compatibility.
//!
//! Reports are written beside the Explorer executable, never into a game
//! installation. The scan reuses the same client detector, archive readers,
//! class catalogue and native model parsers as the application itself.

use std::{
    fmt::Write as FmtWrite,
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::mpsc::{self, Receiver, TryRecvError},
    thread,
};

use crate::{
    client_detect,
    modules::designer::{
        assets::Assets,
        catalog::{class_name_for_id, Class, Gender},
    },
    model_asset::ModelAsset,
};

const REPORT_NAME: &str = "Walker-Client-Diagnostics.txt";
const MAX_CLIENTS: usize = 12;
const MAX_TRACK_EXAMPLES: usize = 8;

#[derive(Default)]
pub(super) struct Diagnostics {
    folders: Vec<PathBuf>,
    path_input: String,
    status: String,
    scanning: bool,
    result_rx: Option<Receiver<Result<(), String>>>,
}

impl Diagnostics {
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        self.poll_result();

        ui.heading("Walker diagnostics");
        ui.label(
            egui::RichText::new(
                "Select multiple Perfect World client folders, then scan their actual files and model assets. One compact report is written to the Explorer root.",
            )
            .small()
            .weak(),
        );

        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(!self.scanning && self.folders.len() < MAX_CLIENTS, egui::Button::new("Add client folder…"))
                .clicked()
            {
                if let Some(path) = pick_client_folder() {
                    self.add_folder(path);
                }
            }
            if ui
                .add_enabled(!self.scanning && !self.folders.is_empty(), egui::Button::new("Scan selected clients"))
                .clicked()
            {
                self.start_scan();
            }
            if ui
                .add_enabled(!self.scanning && !self.folders.is_empty(), egui::Button::new("Clear list"))
                .clicked()
            {
                self.folders.clear();
                self.status.clear();
            }
        });

        ui.horizontal(|ui| {
            ui.label("Or add a path:");
            ui.text_edit_singleline(&mut self.path_input);
            if ui
                .add_enabled(!self.scanning && !self.path_input.trim().is_empty(), egui::Button::new("Add"))
                .clicked()
            {
                let path = PathBuf::from(self.path_input.trim());
                self.add_folder(path);
                self.path_input.clear();
            }
        });

        ui.separator();
        ui.label(format!("Selected clients: {} / {MAX_CLIENTS}", self.folders.len()));
        egui::ScrollArea::vertical()
            .id_source("walker_diagnostics_client_folders")
            .max_height(170.0)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                if self.folders.is_empty() {
                    ui.label(
                        egui::RichText::new("No client folders selected yet.")
                            .weak()
                            .italics(),
                    );
                }
                let mut remove = None;
                for (index, folder) in self.folders.iter().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(folder.display().to_string())
                                .small()
                                .monospace(),
                        );
                        if ui
                            .add_enabled(!self.scanning, egui::Button::new("Remove"))
                            .clicked()
                        {
                            remove = Some(index);
                        }
                    });
                }
                if let Some(index) = remove {
                    self.folders.remove(index);
                }
            });

        ui.separator();
        if self.scanning {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Scanning selected clients and validating Walker assets…");
            });
        }
        if !self.status.is_empty() {
            ui.label(&self.status);
        }
        ui.label(
            egui::RichText::new(format!(
                "Output: {}",
                crate::app_paths::root_dir().join(REPORT_NAME).display()
            ))
            .small()
            .weak()
            .monospace(),
        );
        ui.label(
            egui::RichText::new(
                "The report includes client/build markers, data and archive versions, detected class IDs, body/face rig availability, skeleton/action counts, and missing or invalid animation tracks. It does not copy game assets.",
            )
            .small()
            .weak(),
        );
    }

    fn add_folder(&mut self, path: PathBuf) {
        if self.folders.len() >= MAX_CLIENTS {
            self.status = format!("The limit is {MAX_CLIENTS} client folders per report.");
            return;
        }
        if !path.is_dir() {
            self.status = format!("Not a folder: {}", path.display());
            return;
        }
        let key = normalized_path(&path);
        if self.folders.iter().any(|existing| normalized_path(existing) == key) {
            self.status = "That client folder is already in the list.".into();
            return;
        }
        self.folders.push(path);
        self.status.clear();
    }

    fn start_scan(&mut self) {
        if self.scanning || self.folders.is_empty() {
            return;
        }
        let folders = self.folders.clone();
        let output = crate::app_paths::root_dir().join(REPORT_NAME);
        let (tx, rx) = mpsc::channel();
        self.scanning = true;
        self.status = "The scan is running. The report will be saved when it finishes.".into();
        self.result_rx = Some(rx);

        let spawn = thread::Builder::new()
            .name("walker-client-diagnostics".into())
            .spawn(move || {
                let report = build_report(&folders);
                let result = fs::write(&output, report)
                    .map_err(|error| format!("Could not write {}: {error}", output.display()));
                let _ = tx.send(result);
            });
        if let Err(error) = spawn {
            self.scanning = false;
            self.result_rx = None;
            self.status = format!("Could not start diagnostics: {error}");
        }
    }

    fn poll_result(&mut self) {
        let result = self.result_rx.as_ref().map(Receiver::try_recv);
        match result {
            None | Some(Err(TryRecvError::Empty)) => {}
            Some(Ok(Ok(()))) => {
                self.scanning = false;
                self.result_rx = None;
                self.status = format!("Diagnostics complete. Saved {}", REPORT_NAME);
            }
            Some(Ok(Err(error))) => {
                self.scanning = false;
                self.result_rx = None;
                self.status = error;
            }
            Some(Err(TryRecvError::Disconnected)) => {
                self.scanning = false;
                self.result_rx = None;
                self.status = "Diagnostics stopped unexpectedly; no report was written.".into();
            }
        }
    }
}

fn normalized_path(path: &Path) -> String {
    fs::canonicalize(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .replace('\\', "/")
        .to_lowercase()
}

/// Each click adds one folder to the multi-client selection. Repeating the
/// picker is intentional: the standard Windows folder browser is single-pick,
/// while the Walker report itself accepts and scans up to twelve clients.
#[cfg(windows)]
fn pick_client_folder() -> Option<PathBuf> {
    use std::os::windows::process::CommandExt;

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let script = r#"
Add-Type -AssemblyName System.Windows.Forms
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$dialog = New-Object System.Windows.Forms.FolderBrowserDialog
$dialog.Description = 'Select a Perfect World client root or element folder'
$dialog.ShowNewFolderButton = $false
if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
    [Console]::WriteLine($dialog.SelectedPath)
}
"#;
    let output = Command::new("powershell.exe")
        .args(["-NoProfile", "-STA", "-WindowStyle", "Hidden", "-Command", script])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let selected = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    (!selected.is_empty()).then(|| PathBuf::from(selected))
}

#[cfg(target_os = "macos")]
fn pick_client_folder() -> Option<PathBuf> {
    let output = Command::new("osascript")
        .args([
            "-e",
            "POSIX path of (choose folder with prompt \"Select a Perfect World client folder\")",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let selected = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    (!selected.is_empty()).then(|| PathBuf::from(selected))
}

#[cfg(all(unix, not(target_os = "macos")))]
fn pick_client_folder() -> Option<PathBuf> {
    let output = Command::new("zenity")
        .args([
            "--file-selection",
            "--directory",
            "--title=Select a Perfect World client folder",
        ])
        .output()
        .or_else(|_| {
            Command::new("kdialog")
                .args(["--getexistingdirectory", ".", "Select a Perfect World client folder"])
                .output()
        })
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let selected = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    (!selected.is_empty()).then(|| PathBuf::from(selected))
}

fn build_report(folders: &[PathBuf]) -> String {
    let mut out = String::new();
    writeln!(out, "PERFECT WORLD EXPLORER — WALKER CLIENT DIAGNOSTICS").unwrap();
    writeln!(out, "Generated: {:?}", std::time::SystemTime::now()).unwrap();
    writeln!(out, "Clients selected: {}", folders.len()).unwrap();
    writeln!(
        out,
        "Scope: client metadata, archive inventory, Walker legacy body rigs and their referenced animation dependencies"
    ).unwrap();
    writeln!(
        out,
        "No client assets are copied into this report. Per-client output is intentionally bounded."
    ).unwrap();

    for (index, selected) in folders.iter().take(MAX_CLIENTS).enumerate() {
        writeln!(out, "\n{}", "=".repeat(76)).unwrap();
        writeln!(out, "CLIENT {} — {}", index + 1, selected.display()).unwrap();
        writeln!(out, "{}", "=".repeat(76)).unwrap();
        append_client_report(&mut out, selected);
    }
    if folders.len() > MAX_CLIENTS {
        writeln!(
            out,
            "\n{} additional selected folder(s) were skipped; the report limit is {MAX_CLIENTS}.",
            folders.len() - MAX_CLIENTS
        ).unwrap();
    }
    out
}

fn has_client_markers(folder: &Path) -> bool {
    [
        "elementclient.exe",
        "models.pck",
        "data/elements.data",
        "maps",
    ]
    .iter()
    .any(|relative| folder.join(relative).exists())
}

/// client_detect::scan normally identifies element/ from its map files.
/// For incomplete installations with no maps, still follow a conventional
/// game-root/element layout rather than scanning the launcher directory.
fn element_folder(selected: &Path, scan: &client_detect::Scan) -> PathBuf {
    if scan.readable_map.is_some() {
        return scan.element.clone();
    }
    let nested = selected.join("element");
    if nested.is_dir() && has_client_markers(&nested) && !has_client_markers(selected) {
        nested
    } else {
        scan.element.clone()
    }
}

fn append_client_report(out: &mut String, selected: &Path) {
    let first_scan = client_detect::scan(selected);
    let element = element_folder(selected, &first_scan);
    let scan = if element == first_scan.element {
        first_scan
    } else {
        client_detect::scan(&element)
    };

    writeln!(out, "Element folder: {}", element.display()).unwrap();
    writeln!(out, "\n[Client identity and data]").unwrap();
    out.push_str(&scan.report());

    writeln!(out, "\n[Walker catalogue]").unwrap();
    match Assets::open(&element) {
        Ok(mut assets) => {
            let catalogue = &assets.catalog;
            let class_ids = catalogue.class_ids();
            let (elements_version, _) = scan.data_versions();
            writeln!(
                out,
                "elements.data: {}",
                elements_version.as_deref().unwrap_or("not detected")
            ).unwrap();
            writeln!(
                out,
                "Catalogue records: weapons={}, armor={}, fashion={}, face textures={}, face shapes={}, hair={}, flights={}, mounts={}",
                catalogue.weapons.len(),
                catalogue.armor.len(),
                catalogue.fashion.len(),
                catalogue.face_textures.len(),
                catalogue.face_shapes.len(),
                catalogue.hair.len(),
                catalogue.flights.len(),
                catalogue.mounts.len()
            ).unwrap();
            if class_ids.is_empty() {
                writeln!(
                    out,
                    "Class table: no readable class IDs were extracted from this elements.data layout."
                ).unwrap();
            } else {
                let labels = class_ids
                    .iter()
                    .map(|id| {
                        class_name_for_id(*id)
                            .map(|name| format!("{id}={name}"))
                            .unwrap_or_else(|| format!("{id}=unknown"))
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                writeln!(out, "Class IDs present in client: {labels}").unwrap();
                let newer = catalogue
                    .additional_class_ids()
                    .iter()
                    .map(|id| {
                        class_name_for_id(*id)
                            .map(|name| format!("{id}={name}"))
                            .unwrap_or_else(|| format!("{id}=unknown"))
                    })
                    .collect::<Vec<_>>();
                if !newer.is_empty() {
                    writeln!(
                        out,
                        "Class IDs beyond Walker's mapped legacy rigs: {}",
                        newer.join(", ")
                    ).unwrap();
                }
            }
            if let Some(warning) = &assets.catalog_warning {
                writeln!(out, "Catalogue/archive warning: {}", compact(warning, 700)).unwrap();
            }

            writeln!(out, "\n[Walker character rig compatibility]").unwrap();
            for class in Class::ALL {
                for gender in Gender::ALL {
                    if !class.allows(gender) {
                        continue;
                    }
                    append_character_rig(out, &mut assets, class, gender);
                }
            }
        }
        Err(error) => {
            writeln!(
                out,
                "Could not initialize the Walker asset readers: {}",
                compact(&error, 1200)
            ).unwrap();
            writeln!(
                out,
                "Rig-level results are unavailable because the model archive could not be opened."
            ).unwrap();
        }
    }
}

fn append_character_rig(
    out: &mut String,
    assets: &mut Assets,
    class: Class,
    gender: Gender,
) {
    let label = format!("{} {}", class.name(), gender.name());
    let body_path = class.body_model(gender);
    let default_path = class.default_ini(gender);
    let body_variants = assets.body_variants(class, gender);
    let default_design = assets.default_design(class, gender);
    let default_body_id = default_design
        .as_ref()
        .map(|design| design.customize.body_id)
        .unwrap_or(0);

    writeln!(
        out,
        "\n{} — default INI: {}; complete body/head/face variants: {}",
        label,
        if default_design.is_ok() { "valid" } else { "unavailable" },
        body_variants.len()
    ).unwrap();
    writeln!(out, "  body ECM: {}", body_path).unwrap();
    if !assets.contains(&default_path) {
        writeln!(out, "  default INI missing: {default_path}").unwrap();
    }
    if let Err(error) = &default_design {
        writeln!(out, "  default design: {}", compact(error, 420)).unwrap();
    }
    if !body_variants.is_empty() {
        writeln!(
            out,
            "  complete body IDs: {}",
            body_variants
                .iter()
                .take(16)
                .map(u16::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ).unwrap();
    }

    let body_skin = class.body_skin(gender, default_body_id);
    let head_skin = class.head_skin(gender, default_body_id);
    let face_bon = class.face_asset(gender, default_body_id, "bon");
    let face_ski = class.face_asset(gender, default_body_id, "ski");
    let body_status = skin_status(assets, &body_skin);
    let head_status = skin_status(assets, &head_skin);
    let face_bon_status = skeleton_status(assets, &face_bon);
    let face_ski_status = skin_status(assets, &face_ski);
    writeln!(
        out,
        "  selected skins: body [{body_status}], head [{head_status}], face BON [{face_bon_status}], face SKI [{face_ski_status}]"
    ).unwrap();

    if !assets.contains(&body_path) {
        writeln!(out, "  BODY MODEL MISSING").unwrap();
        return;
    }

    match ModelAsset::load_without_skins_with_report(&body_path, |path| assets.read(path)) {
        Ok((body, warnings)) => {
            writeln!(
                out,
                "  parsed rig: BON bones={}, joints={}, hooks={}, embedded tracks={}",
                body.skeleton.bones.len(),
                body.skeleton.joints.len(),
                body.skeleton.hooks.len(),
                body.skeleton.embedded_tracks.len()
            ).unwrap();
            let external = body
                .model
                .actions
                .iter()
                .filter(|action| !action.track_file.is_empty())
                .count();
            let loaded = body
                .model
                .actions
                .iter()
                .enumerate()
                .filter(|(index, action)| {
                    !action.track_file.is_empty()
                        && body.tracks.get(*index).is_some_and(Option::is_some)
                })
                .count();
            let missing = external.saturating_sub(loaded);
            writeln!(
                out,
                "  SMD: v{}, actions={}, external STCK refs={}, loaded={}, missing/invalid={}",
                body.model.version,
                body.model.actions.len(),
                external,
                loaded,
                missing
            ).unwrap();
            if missing > 0 {
                writeln!(out, "  missing/invalid external action tracks (up to {MAX_TRACK_EXAMPLES}):").unwrap();
                let mut shown = 0;
                for (index, action) in body.model.actions.iter().enumerate() {
                    if action.track_file.is_empty()
                        || body.tracks.get(index).is_some_and(Option::is_some)
                    {
                        continue;
                    }
                    let path = body
                        .model
                        .action_track_path(&body.descriptor.skin_model_path, action)
                        .unwrap_or_else(|| action.track_file.clone());
                    writeln!(out, "    {} -> {}", action.name, path).unwrap();
                    shown += 1;
                    if shown >= MAX_TRACK_EXAMPLES {
                        break;
                    }
                }
            }
            if !warnings.is_empty() {
                writeln!(out, "  track reader details:").unwrap();
                for warning in warnings.iter().take(MAX_TRACK_EXAMPLES) {
                    writeln!(out, "    {}", compact(warning, 360)).unwrap();
                }
                if warnings.len() > MAX_TRACK_EXAMPLES {
                    writeln!(
                        out,
                        "    … {} additional track warning(s) omitted",
                        warnings.len() - MAX_TRACK_EXAMPLES
                    ).unwrap();
                }
            }
        }
        Err(error) => {
            writeln!(out, "  rig parse failed: {}", compact(&error, 900)).unwrap();
        }
    }
}

fn skin_status(assets: &mut Assets, path: &str) -> String {
    match assets.read(path) {
        Ok(bytes) => match crate::skin::Skin::parse(&bytes) {
            Ok(skin) => format!(
                "OK v{}; {} mesh(es), {} bone name(s)",
                skin.version,
                skin.meshes.len(),
                skin.bones.len()
            ),
            Err(error) => format!("parse error: {}", compact(&error, 160)),
        },
        Err(error) => format!("missing: {}", compact(&error, 160)),
    }
}

fn skeleton_status(assets: &mut Assets, path: &str) -> String {
    match assets.read(path) {
        Ok(bytes) => match crate::skeleton::Skeleton::parse(&bytes) {
            Ok(skeleton) => format!(
                "OK v{}; {} bones, {} joints",
                skeleton.version,
                skeleton.bones.len(),
                skeleton.joints.len()
            ),
            Err(error) => format!("parse error: {}", compact(&error, 160)),
        },
        Err(error) => format!("missing: {}", compact(&error, 160)),
    }
}

fn compact(value: &str, max_chars: usize) -> String {
    let one_line = value.replace(['\r', '\n'], " ");
    if one_line.chars().count() <= max_chars {
        return one_line;
    }
    let end = one_line
        .char_indices()
        .nth(max_chars)
        .map(|(index, _)| index)
        .unwrap_or(one_line.len());
    format!("{}…", &one_line[..end])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_element_folder_is_found_when_world_maps_are_absent() {
        let root = std::env::temp_dir().join(format!(
            "pwe-walker-diagnostics-{}",
            std::process::id()
        ));
        let element = root.join("element");
        fs::create_dir_all(element.join("data")).unwrap();
        fs::write(element.join("models.pck"), b"placeholder").unwrap();

        let scan = client_detect::scan(&root);
        assert_eq!(element_folder(&root, &scan), element);

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn report_caps_number_of_clients_and_names_skipped_folders() {
        let folders = (0..MAX_CLIENTS + 2)
            .map(|index| PathBuf::from(format!("client-{index}")))
            .collect::<Vec<_>>();
        let report = build_report(&folders);
        assert!(report.contains("CLIENT 1"));
        assert!(report.contains("CLIENT 12"));
        assert!(report.contains("2 additional selected folder(s) were skipped"));
        assert!(!report.contains("CLIENT 13"));
    }

    #[test]
    fn compact_report_text_is_single_line_and_bounded() {
        let value = compact("first line\nsecond line\nthird line", 24);
        assert!(!value.contains('\n'));
        assert!(value.chars().count() <= 25);
    }
}
