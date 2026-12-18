//! User-triggered, bounded diagnostics for Walker client compatibility.
//!
//! Reports are written beside the Explorer executable, never into a game
//! installation. The scan reuses the same client detector, archive readers,
//! class catalogue and native model parsers as the application itself.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fmt::Write as FmtWrite,
    fs,
    io::Write as IoWrite,
    path::{Path, PathBuf},
    process::Command,
    sync::mpsc::{self, Receiver, TryRecvError},
    thread,
};

use crate::{
    client_detect,
    model_asset::{ModelAsset, SkinAsset},
    modules::designer::{
        assets::Assets,
        catalog::{class_name_for_id, Class, Gender},
    },
};

const REPORT_NAME: &str = "Walker-Client-Diagnostics.txt";
const MANIFEST_NAME: &str = "Walker-Model-Archive-Manifest.tsv.gz";
const FORENSICS_NAME: &str = "Walker-Model-Problem-Assets.tsv.gz";
const MAX_FORENSIC_BYTES_PER_CLIENT: usize = 8 * 1024 * 1024;
const MAX_REJECTED_TRACK_SAMPLES_PER_RIG: usize = 16;
const MAX_CLIENTS: usize = 12;
const MAX_TRACK_EXAMPLES: usize = 8;
const MAX_CHARACTER_FOLDER_EXAMPLES: usize = 128;
const MAX_CANDIDATE_MODEL_PROBES: usize = 512;
const MAX_CANDIDATE_SKIN_PROBES: usize = 2048;

#[derive(Default)]
pub(super) struct Diagnostics {
    folders: Vec<PathBuf>,
    path_input: String,
    status: String,
    scanning: bool,
    result_rx: Option<Receiver<DiagnosticsMessage>>,
    progress: Option<ScanProgress>,
    selecting: bool,
    pending_folders: Vec<PathBuf>,
    report: Option<DiagnosticReport>,
}

struct DiagnosticReport {
    text: String,
    summaries: Vec<String>,
    model_manifest: Vec<u8>,
    model_forensics: Vec<u8>,
}

struct ModelForensics {
    manifest: flate2::write::GzEncoder<Vec<u8>>,
    written_paths: HashSet<String>,
    per_client_bytes: HashMap<String, usize>,
    per_rig_candidate_samples: HashMap<String, usize>,
    exported_assets: usize,
}

impl ModelForensics {
    fn new() -> Self {
        let mut manifest =
            flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        write_forensics_row(
            &mut manifest,
            &[
                "record_type",
                "client",
                "class",
                "gender",
                "model_path",
                "action_index",
                "action_name",
                "expected_track_path",
                "rejected_candidate_path",
                "asset_path",
                "track_error",
                "byte_length",
                "sha256",
                "raw_hex",
            ],
        );
        Self {
            manifest,
            written_paths: HashSet::new(),
            per_client_bytes: HashMap::new(),
            per_rig_candidate_samples: HashMap::new(),
            exported_assets: 0,
        }
    }

    fn finish(self) -> Vec<u8> {
        self.manifest
            .finish()
            .expect("in-memory GZIP forensic asset encoding failed")
    }
}

fn write_forensics_row(manifest: &mut flate2::write::GzEncoder<Vec<u8>>, cells: &[&str]) {
    let row = cells
        .iter()
        .map(|cell| {
            cell.replace('\\', "\\\\")
                .replace('\t', "\\t")
                .replace('\r', "\\r")
                .replace('\n', "\\n")
        })
        .collect::<Vec<_>>()
        .join("\t");
    writeln!(manifest, "{row}").unwrap();
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn raw_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len().saturating_mul(2));
    for byte in bytes {
        output.push(HEX[(byte >> 4) as usize] as char);
        output.push(HEX[(byte & 0x0f) as usize] as char);
    }
    output
}

fn matrix_sha256(matrix: &[f32; 16]) -> String {
    let mut bytes = Vec::with_capacity(16 * 4);
    for value in matrix {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    sha256_hex(&bytes)
}

fn append_forensic_asset(
    forensics: &mut ModelForensics,
    archive: &super::archive::Archive,
    record_type: &str,
    client: &str,
    class_label: &str,
    gender_label: &str,
    model_path: &str,
    action_index: &str,
    action_name: &str,
    expected_path: &str,
    rejected_path: &str,
    asset_path: &str,
    track_error: &str,
) {
    if asset_path.is_empty() {
        return;
    }
    let dedupe_key = format!("{client}\t{asset_path}");
    if forensics.written_paths.contains(&dedupe_key) {
        return;
    }
    let bytes = match archive.read(asset_path) {
        Ok(bytes) => bytes,
        Err(error) => {
            let detail = compact(&error, 700);
            write_forensics_row(
                &mut forensics.manifest,
                &[
                    "ASSET_READ_ERROR",
                    client,
                    class_label,
                    gender_label,
                    model_path,
                    action_index,
                    action_name,
                    expected_path,
                    rejected_path,
                    asset_path,
                    &detail,
                    "",
                    "",
                    "",
                ],
            );
            forensics.written_paths.insert(dedupe_key);
            return;
        }
    };
    let used = forensics.per_client_bytes.get(client).copied().unwrap_or(0);
    if bytes.len() > MAX_FORENSIC_BYTES_PER_CLIENT.saturating_sub(used) {
        let byte_length = bytes.len().to_string();
        let digest = sha256_hex(&bytes);
        write_forensics_row(
            &mut forensics.manifest,
            &[
                "ASSET_SKIPPED_LIMIT",
                client,
                class_label,
                gender_label,
                model_path,
                action_index,
                action_name,
                expected_path,
                rejected_path,
                asset_path,
                "per-client forensic raw-byte limit reached",
                &byte_length,
                &digest,
                "",
            ],
        );
        forensics.written_paths.insert(dedupe_key);
        return;
    }
    let byte_length = bytes.len().to_string();
    let digest = sha256_hex(&bytes);
    let payload = raw_hex(&bytes);
    let detail = compact(track_error, 1000);
    write_forensics_row(
        &mut forensics.manifest,
        &[
            record_type,
            client,
            class_label,
            gender_label,
            model_path,
            action_index,
            action_name,
            expected_path,
            rejected_path,
            asset_path,
            &detail,
            &byte_length,
            &digest,
            &payload,
        ],
    );
    *forensics
        .per_client_bytes
        .entry(client.to_owned())
        .or_default() += bytes.len();
    forensics.written_paths.insert(dedupe_key);
    forensics.exported_assets += 1;
}

fn relative_model_dependency(model_path: &str, reference: &str) -> String {
    let normalized = crate::ecmodel::normalize(reference);
    if normalized.starts_with("models/") {
        normalized
    } else {
        let parent = model_path.rsplit_once('/').map_or("", |part| part.0);
        crate::ecmodel::normalize(&format!("{parent}/{normalized}"))
    }
}

fn append_forensic_model_dependencies(
    forensics: &mut ModelForensics,
    archive: &super::archive::Archive,
    client: &str,
    class_label: &str,
    gender_label: &str,
    model_path: &str,
    asset: &ModelAsset,
) {
    append_forensic_asset(
        forensics,
        archive,
        "ECM",
        client,
        class_label,
        gender_label,
        model_path,
        "",
        "",
        "",
        "",
        model_path,
        "",
    );
    let smd_path = &asset.descriptor.skin_model_path;
    append_forensic_asset(
        forensics,
        archive,
        "SMD",
        client,
        class_label,
        gender_label,
        model_path,
        "",
        "",
        "",
        "",
        smd_path,
        "",
    );
    let bon_path = relative_model_dependency(smd_path, &asset.model.skeleton);
    append_forensic_asset(
        forensics,
        archive,
        "BON",
        client,
        class_label,
        gender_label,
        model_path,
        "",
        "",
        "",
        "",
        &bon_path,
        "",
    );
    for reference in &asset.descriptor.additional_skins {
        let normalized = crate::ecmodel::normalize(reference);
        let primary = if normalized.starts_with("models/") {
            normalized
        } else {
            format!("models/{normalized}")
        };
        append_forensic_asset(
            forensics,
            archive,
            "SKI",
            client,
            class_label,
            gender_label,
            model_path,
            "",
            "",
            "",
            "",
            &primary,
            "",
        );
    }
}

type DiagnosticRigMap = BTreeMap<String, Vec<(String, crate::skeleton::Skeleton)>>;

#[derive(Clone)]
struct ScanProgress {
    client_index: usize,
    total_clients: usize,
    fraction: f32,
    client_name: String,
    phase: String,
}

enum DiagnosticsMessage {
    Progress(ScanProgress),
    Complete(Result<DiagnosticReport, String>),
}

impl Diagnostics {
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        self.poll_result();

        ui.heading("Walker diagnostics");
        ui.label(
            egui::RichText::new(
                "Select multiple Perfect World client folders, scan their actual files and model assets, then export the readable report, full metadata manifest and a bounded bundle of problem STCK samples.",
            )
            .small()
            .weak(),
        );

        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(!self.scanning, egui::Button::new("Select client folders…"))
                .clicked()
            {
                self.pending_folders = self.folders.clone();
                self.selecting = true;
            }
            if ui
                .add_enabled(
                    !self.scanning && !self.folders.is_empty(),
                    egui::Button::new("Scan selected clients"),
                )
                .clicked()
            {
                self.start_scan();
            }
            if ui
                .add_enabled(
                    !self.scanning && self.report.is_some(),
                    egui::Button::new("Export diagnostics + model manifest"),
                )
                .clicked()
            {
                self.export_report();
            }
            if ui
                .add_enabled(
                    !self.scanning && !self.folders.is_empty(),
                    egui::Button::new("Clear list"),
                )
                .clicked()
            {
                self.folders.clear();
                self.report = None;
                self.status.clear();
            }
        });

        ui.horizontal(|ui| {
            ui.label("Or add a path:");
            ui.text_edit_singleline(&mut self.path_input);
            if ui
                .add_enabled(
                    !self.scanning && !self.path_input.trim().is_empty(),
                    egui::Button::new("Add"),
                )
                .clicked()
            {
                let path = PathBuf::from(self.path_input.trim());
                self.add_folder(path);
                self.path_input.clear();
            }
        });

        if self.selecting {
            self.selection_ui(ui.ctx());
        }

        ui.separator();
        ui.label(format!(
            "Selected clients: {} / {MAX_CLIENTS}",
            self.folders.len()
        ));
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
                    self.report = None;
                }
            });

        ui.separator();
        if self.scanning {
            if let Some(progress) = &self.progress {
                let total = progress.total_clients.max(1);
                let overall = ((progress.client_index as f32 + progress.fraction.clamp(0.0, 1.0))
                    / total as f32)
                    .clamp(0.0, 1.0);
                ui.label(
                    egui::RichText::new(format!(
                        "Current client: {} · {}",
                        progress.client_name, progress.phase
                    ))
                    .small()
                    .weak(),
                );
                ui.add(
                    egui::ProgressBar::new(progress.fraction.clamp(0.0, 1.0))
                        .desired_width(ui.available_width())
                        .text(format!(
                            "Current client · {:.0}%",
                            progress.fraction.clamp(0.0, 1.0) * 100.0
                        )),
                );
                ui.add(
                    egui::ProgressBar::new(overall)
                        .desired_width(ui.available_width())
                        .text(format!(
                            "Overall · client {} / {} · {:.0}%",
                            progress.client_index + 1,
                            total,
                            overall * 100.0
                        )),
                );
            } else {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label("Preparing Walker client scan…");
                });
            }
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(100));
        }
        if !self.status.is_empty() {
            ui.label(&self.status);
        }
        if let Some(report) = &self.report {
            ui.separator();
            ui.heading("Scan results");
            ui.label(
                egui::RichText::new(format!("{} client(s) scanned", report.summaries.len()))
                    .small()
                    .weak(),
            );
            egui::ScrollArea::vertical()
                .id_source("walker_diagnostics_summary")
                .max_height(210.0)
                .show(ui, |ui| {
                    for (index, summary) in report.summaries.iter().enumerate() {
                        ui.group(|ui| {
                            ui.label(egui::RichText::new(format!("Client {}", index + 1)).strong());
                            ui.label(summary);
                        });
                    }
                });
            ui.label(
                egui::RichText::new(format!(
                    "Text report: {}",
                    crate::app_paths::root_dir().join(REPORT_NAME).display()
                ))
                .small()
                .weak()
                .monospace(),
            );
            ui.label(
                egui::RichText::new(format!(
                    "Model manifest: {}",
                    crate::app_paths::root_dir().join(MANIFEST_NAME).display()
                ))
                .small()
                .weak()
                .monospace(),
            );
        }
        ui.label(
            egui::RichText::new(
                "The text report summarizes client/build markers, catalogue support and rig probes. The .tsv.gz sidecar inventories every models.pck member (path, offset and stored/unpacked sizes), character-folder assets, split-package metadata, and every parsed external STCK reference with the resolver decision. No model payloads or textures are copied.",
            )
            .small()
            .weak(),
        );
    }

    fn selection_ui(&mut self, ctx: &egui::Context) {
        let mut open = self.selecting;
        egui::Window::new("Select Walker client folders")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_width(520.0)
            .show(ctx, |ui| {
                ui.label("Add every game client you want to compare. All selected folders will be scanned together and exported into one report.");
                ui.horizontal(|ui| {
                    if ui.add_enabled(self.pending_folders.len() < MAX_CLIENTS, egui::Button::new("Browse and add folder…")).clicked() {
                        for path in pick_client_folders() {
                            self.add_pending_folder(path);
                        }
                    }
                    ui.label(format!("{} / {MAX_CLIENTS} selected", self.pending_folders.len()));
                });
                ui.separator();
                egui::ScrollArea::vertical().max_height(230.0).show(ui, |ui| {
                    let mut remove = None;
                    for (index, path) in self.pending_folders.iter().enumerate() {
                        ui.horizontal(|ui| {
                            ui.label(egui::RichText::new(path.display().to_string()).small().monospace());
                            if ui.button("Remove").clicked() { remove = Some(index); }
                        });
                    }
                    if let Some(index) = remove { self.pending_folders.remove(index); }
                });
                ui.separator();
                ui.horizontal(|ui| {
                    if ui.button("Use selected folders").clicked() {
                        self.folders = self.pending_folders.clone();
                        self.report = None;
                        self.status = format!("{} client folder(s) selected.", self.folders.len());
                        self.selecting = false;
                    }
                    if ui.button("Cancel").clicked() { self.selecting = false; }
                });
            });
        self.selecting = open && self.selecting;
    }

    fn add_pending_folder(&mut self, path: PathBuf) {
        if self.pending_folders.len() >= MAX_CLIENTS {
            self.status = format!("The limit is {MAX_CLIENTS} client folders per scan.");
            return;
        }
        if !path.is_dir() {
            self.status = format!("Not a folder: {}", path.display());
            return;
        }
        let key = normalized_path(&path);
        if self
            .pending_folders
            .iter()
            .any(|existing| normalized_path(existing) == key)
        {
            self.status = "That client folder is already selected.".into();
            return;
        }
        self.pending_folders.push(path);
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
        if self
            .folders
            .iter()
            .any(|existing| normalized_path(existing) == key)
        {
            self.status = "That client folder is already in the list.".into();
            return;
        }
        self.folders.push(path);
        self.report = None;
        self.status.clear();
    }

    fn start_scan(&mut self) {
        if self.scanning || self.folders.is_empty() {
            return;
        }
        let folders = self.folders.clone();
        let (tx, rx) = mpsc::channel();
        self.scanning = true;
        self.status = "Scanning selected clients…".into();
        self.progress = Some(ScanProgress {
            client_index: 0,
            total_clients: folders.len().min(MAX_CLIENTS),
            fraction: 0.0,
            client_name: folders
                .first()
                .and_then(|path| path.file_name())
                .and_then(|name| name.to_str())
                .unwrap_or("Client")
                .to_owned(),
            phase: "Preparing scan".into(),
        });
        self.result_rx = Some(rx);

        let spawn = thread::Builder::new()
            .name("walker-client-diagnostics".into())
            .spawn(move || {
                let report = build_report(
                    &folders,
                    |client_index, total_clients, fraction, client_name, phase| {
                        if let Err(error) = tx.send(DiagnosticsMessage::Progress(ScanProgress {
                            client_index,
                            total_clients,
                            fraction,
                            client_name: client_name.to_owned(),
                            phase: phase.to_owned(),
                        })) {
                            eprintln!("Walker diagnostics progress receiver closed: {error}");
                        }
                    },
                );
                if tx.send(DiagnosticsMessage::Complete(Ok(report))).is_err() {
                    eprintln!("Walker diagnostics result receiver closed before delivery");
                }
            });
        if let Err(error) = spawn {
            self.scanning = false;
            self.result_rx = None;
            self.progress = None;
            self.status = format!("Could not start diagnostics: {error}");
        }
    }

    fn export_report(&mut self) {
        let Some(report) = &self.report else {
            return;
        };
        let root = crate::app_paths::root_dir();
        let output = root.join(REPORT_NAME);
        let manifest = root.join(MANIFEST_NAME);
        let forensics = root.join(FORENSICS_NAME);
        let result = (|| -> std::io::Result<()> {
            fs::write(&output, &report.text)?;
            fs::write(&manifest, &report.model_manifest)?;
            fs::write(&forensics, &report.model_forensics)?;
            Ok(())
        })();
        match result {
            Ok(()) => {
                self.status = format!(
                    "Export complete: {}, {} and {}",
                    output.display(),
                    manifest.display(),
                    forensics.display()
                )
            }
            Err(error) => {
                self.status = format!(
                    "Could not export diagnostics ({} / {} / {}): {error}",
                    output.display(),
                    manifest.display(),
                    forensics.display()
                )
            }
        }
    }

    fn poll_result(&mut self) {
        loop {
            let result = self.result_rx.as_ref().map(Receiver::try_recv);
            match result {
                None | Some(Err(TryRecvError::Empty)) => break,
                Some(Ok(DiagnosticsMessage::Progress(progress))) => {
                    self.progress = Some(progress);
                }
                Some(Ok(DiagnosticsMessage::Complete(Ok(report)))) => {
                    self.scanning = false;
                    self.result_rx = None;
                    self.progress = None;
                    self.status = format!(
                        "Scan complete: {} client(s). Review the summaries, then export when ready.",
                        report.summaries.len()
                    );
                    self.report = Some(report);
                    break;
                }
                Some(Ok(DiagnosticsMessage::Complete(Err(error)))) => {
                    self.scanning = false;
                    self.result_rx = None;
                    self.progress = None;
                    self.status = error;
                    break;
                }
                Some(Err(TryRecvError::Disconnected)) => {
                    self.scanning = false;
                    self.result_rx = None;
                    self.progress = None;
                    self.status = "Diagnostics stopped unexpectedly; no report was written.".into();
                    break;
                }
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

/// Native multi-folder picker used by the client selection dialog.
#[cfg(windows)]
fn pick_client_folders() -> Vec<PathBuf> {
    use std::os::windows::process::CommandExt;

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let script = r#"
$source = @'
using System;
using System.Runtime.InteropServices;
using System.Collections.Generic;
[ComImport, Guid("D57C7288-D4AD-4768-BE02-9D969532D960"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IFileOpenDialog {
 [PreserveSig] int Show(IntPtr parent);
 [PreserveSig] int SetFileTypes(uint count, IntPtr types);
 [PreserveSig] int SetFileTypeIndex(uint index);
 [PreserveSig] int GetFileTypeIndex(out uint index);
 [PreserveSig] int Advise(IntPtr sink, out uint cookie);
 [PreserveSig] int Unadvise(uint cookie);
 [PreserveSig] int SetOptions(uint options);
 [PreserveSig] int GetOptions(out uint options);
 [PreserveSig] int SetDefaultFolder(IntPtr folder);
 [PreserveSig] int SetFolder(IntPtr folder);
 [PreserveSig] int GetFolder(out IntPtr folder);
 [PreserveSig] int GetCurrentSelection(out IntPtr item);
 [PreserveSig] int SetFileName([MarshalAs(UnmanagedType.LPWStr)] string name);
 [PreserveSig] int GetFileName(out IntPtr name);
 [PreserveSig] int SetTitle([MarshalAs(UnmanagedType.LPWStr)] string title);
 [PreserveSig] int SetOkButtonLabel([MarshalAs(UnmanagedType.LPWStr)] string text);
 [PreserveSig] int SetFileNameLabel([MarshalAs(UnmanagedType.LPWStr)] string text);
 [PreserveSig] int GetResult(out IntPtr item);
 [PreserveSig] int AddPlace(IntPtr item, int alignment);
 [PreserveSig] int SetDefaultExtension([MarshalAs(UnmanagedType.LPWStr)] string extension);
 [PreserveSig] int Close(int result);
 [PreserveSig] int SetClientGuid(ref Guid guid);
 [PreserveSig] int ClearClientData();
 [PreserveSig] int SetFilter(IntPtr filter);
 [PreserveSig] int GetResults(out IShellItemArray items);
 [PreserveSig] int GetSelectedItems(out IShellItemArray items);
}
[ComImport, Guid("43826D1E-E718-42EE-BC55-A1E261C37BFE"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IShellItem {
 [PreserveSig] int BindToHandler(IntPtr bind, ref Guid handler, ref Guid iid, out IntPtr result);
 [PreserveSig] int GetParent(out IntPtr parent);
 [PreserveSig] int GetDisplayName(uint kind, out IntPtr name);
 [PreserveSig] int GetAttributes(uint mask, out uint attributes);
 [PreserveSig] int Compare(IntPtr item, uint hint, out int order);
}
[ComImport, Guid("B63EA76D-1F85-456F-A19C-48159EFA858B"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IShellItemArray {
 [PreserveSig] int BindToHandler(IntPtr bind, ref Guid handler, ref Guid iid, out IntPtr result);
 [PreserveSig] int GetPropertyStore(int flags, ref Guid iid, out IntPtr store);
 [PreserveSig] int GetPropertyDescriptionList(IntPtr key, ref Guid iid, out IntPtr list);
 [PreserveSig] int GetAttributes(uint flags, uint mask, out uint attributes);
 [PreserveSig] int GetCount(out uint count);
 [PreserveSig] int GetItemAt(uint index, out IShellItem item);
 [PreserveSig] int EnumItems(out IntPtr enumerator);
}
[ComImport, Guid("DC1C5A9C-E88A-4DDE-A5A1-60F82A20AEF7"), ClassInterface(ClassInterfaceType.None)]
class FileOpenDialog {}
public static class MultiFolderPicker {
 public static string[] Pick() {
  IFileOpenDialog dialog = (IFileOpenDialog)new FileOpenDialog();
  uint options; dialog.GetOptions(out options);
  dialog.SetOptions(options | 0x20 | 0x40 | 0x200);
  dialog.SetTitle("Select Perfect World client folders (Ctrl/Shift for multiple)");
  if (dialog.Show(IntPtr.Zero) < 0) { Marshal.ReleaseComObject(dialog); return new string[0]; }
  IShellItemArray items; dialog.GetResults(out items);
  uint count; items.GetCount(out count);
  var paths = new List<string>();
  for (uint i = 0; i < count; i++) {
   IShellItem item; items.GetItemAt(i, out item);
   IntPtr name; item.GetDisplayName(0x80058000, out name);
   if (name != IntPtr.Zero) { paths.Add(Marshal.PtrToStringUni(name)); Marshal.FreeCoTaskMem(name); }
   Marshal.ReleaseComObject(item);
  }
  Marshal.ReleaseComObject(items); Marshal.ReleaseComObject(dialog);
  return paths.ToArray();
 }
}
'@
Add-Type -TypeDefinition $source
[MultiFolderPicker]::Pick() | ForEach-Object { [Console]::WriteLine($_) }
"#;
    let output = Command::new("powershell.exe")
        .args([
            "-NoProfile",
            "-STA",
            "-WindowStyle",
            "Hidden",
            "-Command",
            script,
        ])
        .creation_flags(CREATE_NO_WINDOW)
        .output();
    let Ok(output) = output else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::trim)
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
        .collect()
}

#[cfg(target_os = "macos")]
fn pick_client_folders() -> Vec<PathBuf> {
    let script = r#"set selectedFolders to choose folder with multiple selections allowed with prompt "Select Perfect World client folders"
set outputText to ""
repeat with selectedFolder in selectedFolders
    set outputText to outputText & (POSIX path of selectedFolder) & linefeed
end repeat
return outputText"#;
    let output = Command::new("osascript").args(["-e", script]).output();
    let Ok(output) = output else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::trim)
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
        .collect()
}

#[cfg(all(unix, not(target_os = "macos")))]
fn pick_client_folders() -> Vec<PathBuf> {
    let output = Command::new("zenity")
        .args([
            "--file-selection",
            "--directory",
            "--multiple",
            "--separator=\n",
            "--title=Select Perfect World client folders",
        ])
        .output()
        .or_else(|_| {
            Command::new("kdialog")
                .args([
                    "--getexistingdirectory",
                    ".",
                    "Select a Perfect World client folder",
                ])
                .output()
        });
    let Ok(output) = output else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::trim)
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
        .collect()
}

fn build_report(
    folders: &[PathBuf],
    mut report_progress: impl FnMut(usize, usize, f32, &str, &str),
) -> DiagnosticReport {
    let mut out = String::new();
    let mut summaries = Vec::new();
    let mut manifest = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    let mut forensics = ModelForensics::new();
    write_manifest_row(
        &mut manifest,
        &[
            "record_type".to_owned(),
            "client".to_owned(),
            "archive_member".to_owned(),
            "archive_offset".to_owned(),
            "compressed_bytes".to_owned(),
            "uncompressed_bytes".to_owned(),
            "extension".to_owned(),
            "normalized_path_duplicates".to_owned(),
            "class".to_owned(),
            "gender".to_owned(),
            "model_path".to_owned(),
            "action_index".to_owned(),
            "action_name".to_owned(),
            "expected_track_path".to_owned(),
            "resolution".to_owned(),
            "matched_path".to_owned(),
            "ambiguous".to_owned(),
            "track_status".to_owned(),
            "rejected_candidate_path".to_owned(),
        ],
    );
    writeln!(out, "PERFECT WORLD EXPLORER — WALKER CLIENT DIAGNOSTICS").unwrap();
    writeln!(out, "Generated: {:?}", std::time::SystemTime::now()).unwrap();
    writeln!(out, "Clients selected: {}", folders.len()).unwrap();
    writeln!(
        out,
        "Scope: client metadata, complete models.pck directory metadata, Walker body/head/face rigs, external STCK references, referenced textures and CPU spawn/pose probes"
    ).unwrap();
    writeln!(
        out,
        "Model payloads remain local except for a bounded forensic sidecar: malformed STCK clips and a small sample of rejected cross-rig candidates (maximum 8 MiB per client)."
    )
    .unwrap();

    let total_clients = folders.len().min(MAX_CLIENTS);
    for (index, selected) in folders.iter().take(MAX_CLIENTS).enumerate() {
        let client_name = selected
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("Client")
            .to_owned();
        report_progress(
            index,
            total_clients,
            0.02,
            &client_name,
            "Starting client scan",
        );
        writeln!(out, "\n{}", "=".repeat(76)).unwrap();
        writeln!(out, "CLIENT {} — {}", index + 1, selected.display()).unwrap();
        writeln!(out, "{}", "=".repeat(76)).unwrap();
        let mut client_progress = |fraction: f32, phase: String| {
            report_progress(index, total_clients, fraction, &client_name, &phase);
        };
        summaries.push(append_client_report(
            &mut out,
            selected,
            &mut client_progress,
            &mut manifest,
            &mut forensics,
        ));
        report_progress(index, total_clients, 1.0, &client_name, "Client complete");
    }
    if folders.len() > MAX_CLIENTS {
        writeln!(
            out,
            "\n{} additional selected folder(s) were skipped; the report limit is {MAX_CLIENTS}.",
            folders.len() - MAX_CLIENTS
        )
        .unwrap();
    }
    let model_manifest = manifest
        .finish()
        .expect("in-memory GZIP manifest encoding failed");
    let forensic_raw_bytes = forensics.per_client_bytes.values().copied().sum::<usize>();
    let forensic_asset_count = forensics.exported_assets;
    let model_forensics = forensics.finish();
    writeln!(
        out,
        "\nModel archive metadata sidecar: {MANIFEST_NAME} (gzip-compressed TSV; no archive payloads)."
    )
    .unwrap();
    writeln!(
        out,
        "Problem/model asset sidecar: {FORENSICS_NAME} (gzip-compressed TSV; {} raw asset(s), {} MiB total uncompressed, at most {} MiB per client). It includes parsed-model dependencies, malformed STCK files, and up to {MAX_REJECTED_TRACK_SAMPLES_PER_RIG} rejected alternate-rig clips per rig.",
        forensic_asset_count,
        forensic_raw_bytes / (1024 * 1024),
        MAX_FORENSIC_BYTES_PER_CLIENT / (1024 * 1024)
    )
    .unwrap();
    DiagnosticReport {
        text: out,
        summaries,
        model_manifest,
        model_forensics,
    }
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

fn append_client_report(
    out: &mut String,
    selected: &Path,
    progress: &mut impl FnMut(f32, String),
    manifest: &mut flate2::write::GzEncoder<Vec<u8>>,
    forensics: &mut ModelForensics,
) -> String {
    progress(0.05, "Detecting executable and client data".to_owned());
    let first_scan = client_detect::scan(selected);
    let element = element_folder(selected, &first_scan);
    let scan = if element == first_scan.element {
        first_scan
    } else {
        client_detect::scan(&element)
    };
    progress(
        0.20,
        "Reading client identity, data revisions and archive versions".to_owned(),
    );

    writeln!(out, "Element folder: {}", element.display()).unwrap();
    writeln!(out, "\n[Client identity and data]").unwrap();
    let identity_report = scan.report();
    out.push_str(&identity_report);
    let identity_summary = identity_report
        .lines()
        .filter(|line| !line.trim().is_empty())
        .take(4)
        .collect::<Vec<_>>()
        .join(" · ");
    let mut summary = format!(
        "{} — {}",
        selected
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("Client"),
        compact(&identity_summary, 260)
    );

    writeln!(out, "\n[Walker catalogue]").unwrap();
    progress(
        0.28,
        "Opening Walker archives and parsing the client catalogue".to_owned(),
    );
    match Assets::open(&element) {
        Ok(mut assets) => {
            progress(
                0.34,
                "Discovering model and character asset inventory".to_owned(),
            );
            let (model_extensions, player_directories, character_folders) =
                assets.models.diagnostic_inventory();
            let relevant_extensions = ["ecm", "ski", "bon", "smd", "stck", "dds", "tga"];
            let extension_summary = relevant_extensions
                .iter()
                .filter_map(|extension| {
                    model_extensions
                        .iter()
                        .find(|(found, _)| found == extension)
                        .map(|(_, count)| format!(".{extension}={count}"))
                })
                .collect::<Vec<_>>();
            writeln!(out, "\n[Model archive discovery]").unwrap();
            writeln!(
                out,
                "Discovered model assets: {} total file(s); {}",
                model_extensions
                    .iter()
                    .map(|(_, count)| count)
                    .sum::<usize>(),
                if extension_summary.is_empty() {
                    "no recognized model extensions found".to_owned()
                } else {
                    extension_summary.join(", ")
                }
            )
            .unwrap();
            if player_directories.is_empty() {
                writeln!(
                    out,
                    "Player model folders: none found under models/players/"
                )
                .unwrap();
            } else {
                writeln!(
                    out,
                    "Player model folder candidates ({}): {}{}",
                    player_directories.len(),
                    player_directories
                        .iter()
                        .take(32)
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(", "),
                    if player_directories.len() > 32 {
                        format!(" … {} more", player_directories.len() - 32)
                    } else {
                        String::new()
                    }
                )
                .unwrap();
            }
            if character_folders.is_empty() {
                writeln!(
                    out,
                    "Character-model folders under models/players/形象: none discovered"
                )
                .unwrap();
            } else {
                writeln!(
                    out,
                    "Character-model folder candidates under models/players/形象 ({}): {}{}",
                    character_folders.len(),
                    character_folders
                        .iter()
                        .take(MAX_CHARACTER_FOLDER_EXAMPLES)
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(", "),
                    if character_folders.len() > MAX_CHARACTER_FOLDER_EXAMPLES {
                        format!(
                            " … {} more",
                            character_folders.len() - MAX_CHARACTER_FOLDER_EXAMPLES
                        )
                    } else {
                        String::new()
                    }
                )
                .unwrap();
            }
            writeln!(
                out,
                "Inventory scope: models.pck members plus loose files under models/players (bounded scan); no asset contents are exported."
            )
            .unwrap();
            append_archive_manifest(out, manifest, selected, &assets.models);

            let catalogue = &assets.catalog;
            let class_ids = catalogue.class_ids();
            let (elements_version, _) = scan.data_versions();
            writeln!(
                out,
                "elements.data: {}",
                elements_version.as_deref().unwrap_or("not detected")
            )
            .unwrap();
            let elements_path = element.join("data/elements.data");
            match fs::read(&elements_path) {
                Ok(bytes) => {
                    use sha2::Digest;
                    let digest = sha2::Sha256::digest(&bytes);
                    let sha256 = digest
                        .iter()
                        .map(|byte| format!("{byte:02x}"))
                        .collect::<String>();
                    let header = bytes
                        .get(..4)
                        .map(|raw| u32::from_le_bytes(raw.try_into().unwrap()))
                        .map(|value| format!("0x{value:08x}"))
                        .unwrap_or_else(|| "truncated".to_owned());
                    writeln!(
                        out,
                        "elements.data fingerprint: {} bytes; header={header}; SHA-256={sha256}",
                        bytes.len()
                    )
                    .unwrap();
                    write_manifest_row(
                        manifest,
                        &[
                            "ELEMENTS".to_owned(),
                            selected.display().to_string(),
                            elements_path.display().to_string(),
                            String::new(),
                            bytes.len().to_string(),
                            bytes.len().to_string(),
                            "data".to_owned(),
                            String::new(),
                            String::new(),
                            String::new(),
                            String::new(),
                            String::new(),
                            String::new(),
                            String::new(),
                            String::new(),
                            String::new(),
                            String::new(),
                            format!("header={header};sha256={sha256}"),
                        ],
                    );
                }
                Err(error) => {
                    writeln!(out, "elements.data fingerprint unavailable: {error}").unwrap();
                }
            }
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
                    )
                    .unwrap();
                }
            }
            summary.push_str(&format!(
                " · Catalogue: {} weapons, {} armor, {} fashion, {} mounts, {} flights",
                catalogue.weapons.len(),
                catalogue.armor.len(),
                catalogue.fashion.len(),
                catalogue.mounts.len(),
                catalogue.flights.len()
            ));
            if !class_ids.is_empty() {
                summary.push_str(&format!(
                    " · Class IDs: {}",
                    class_ids
                        .iter()
                        .map(|id| id.to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
            if let Some(warning) = &assets.catalog_warning {
                writeln!(out, "Catalogue/archive warning: {}", compact(warning, 700)).unwrap();
                summary.push_str(&format!(" · Warning: {}", compact(warning, 180)));
            }

            writeln!(out, "\n[Walker character rig compatibility]").unwrap();
            let mut texture_cache = HashMap::<String, Result<(), String>>::new();
            let rig_targets = diagnostic_rig_targets(&class_ids);
            let total_rigs = rig_targets.len();
            let mut completed_rigs = 0usize;
            let mut rig_skeletons = DiagnosticRigMap::new();
            progress(0.38, "Checking available character rigs".to_owned());
            for (class, gender) in rig_targets {
                append_character_rig(
                    out,
                    &mut assets,
                    class,
                    gender,
                    &mut texture_cache,
                    manifest,
                    forensics,
                    &selected.display().to_string(),
                    &mut rig_skeletons,
                );
                completed_rigs += 1;
                let fraction = 0.38 + 0.60 * completed_rigs as f32 / total_rigs.max(1) as f32;
                progress(
                    fraction,
                    format!("Checking {} {}", class.name(), gender.name()),
                );
            }
            progress(
                0.985,
                "Probing additional character-folder ECM models".to_owned(),
            );
            append_candidate_character_models(
                out,
                &mut assets,
                manifest,
                forensics,
                &selected.display().to_string(),
                &mut rig_skeletons,
            );
            append_candidate_skin_compatibility(
                out,
                &mut assets,
                manifest,
                &selected.display().to_string(),
                &rig_skeletons,
            );
        }
        Err(error) => {
            progress(
                0.96,
                "Walker archives unavailable; recording compatibility reason".to_owned(),
            );
            writeln!(
                out,
                "Could not initialize the Walker asset readers: {}",
                compact(&error, 1200)
            )
            .unwrap();
            writeln!(
                out,
                "Rig-level results are unavailable because the model archive could not be opened."
            )
            .unwrap();
            summary.push_str(&format!(
                " · Walker assets unavailable: {}",
                compact(&error, 180)
            ));
        }
    }
    summary
}

/// Return the mapped legacy rigs that the selected client actually declares.
/// An empty class table means its elements.data revision is not understood, so
/// probe the known legacy rigs without claiming that they are the client's full
/// class list.
fn diagnostic_rig_targets(class_ids: &[u32]) -> Vec<(Class, Gender)> {
    Class::ALL
        .iter()
        .copied()
        .flat_map(|class| {
            Gender::ALL
                .iter()
                .copied()
                .map(move |gender| (class, gender))
        })
        .filter(|(class, gender)| {
            class.allows(*gender)
                && (class_ids.is_empty() || class_ids.contains(&(class.index() as u32)))
        })
        .collect()
}

fn append_character_rig(
    out: &mut String,
    assets: &mut Assets,
    class: Class,
    gender: Gender,
    texture_cache: &mut HashMap<String, Result<(), String>>,
    manifest: &mut flate2::write::GzEncoder<Vec<u8>>,
    forensics: &mut ModelForensics,
    client_label: &str,
    rig_skeletons: &mut DiagnosticRigMap,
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

    let default_ini_present = assets.contains(&default_path);
    let body_skin = class.body_skin(gender, default_body_id);
    let head_skin = class.head_skin(gender, default_body_id);
    let face_bon = class.face_asset(gender, default_body_id, "bon");
    let face_ski = class.face_asset(gender, default_body_id, "ski");
    let head_present = assets.has_head_skin(class, gender, default_body_id);
    let face_present = assets.has_face_rig(class, gender, default_body_id);

    writeln!(
        out,
        "\n{} — default INI: {}; body variants: {}; separate head SKI: {}; separate face BON/SKI: {}",
        label,
        if default_ini_present { "present" } else { "missing (neutral fallback)" },
        body_variants.len(),
        if head_present { "available" } else { "missing" },
        if face_present { "available" } else { "missing" }
    ).unwrap();
    writeln!(out, "  body ECM: {}", body_path).unwrap();
    if !default_ini_present {
        writeln!(
            out,
            "  default INI missing: {default_path}; neutral customization values are used"
        )
        .unwrap();
    }
    if let Err(error) = &default_design {
        writeln!(out, "  default design: {}", compact(error, 420)).unwrap();
    }
    if !body_variants.is_empty() {
        writeln!(
            out,
            "  body variant IDs: {}",
            body_variants
                .iter()
                .take(16)
                .map(u16::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        )
        .unwrap();
    }

    let body_status = skin_status(assets, &body_skin, texture_cache);
    let head_status = skin_status(assets, &head_skin, texture_cache);
    let face_bon_status = skeleton_status(assets, &face_bon);
    let face_ski_status = skin_status(assets, &face_ski, texture_cache);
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
            rig_skeletons
                .entry(class.body_folder(gender).to_owned())
                .or_default()
                .push((body_path.clone(), body.skeleton.clone()));
            writeln!(
                out,
                "  parsed rig: BON bones={}, joints={}, hooks={}, embedded tracks={}",
                body.skeleton.bones.len(),
                body.skeleton.joints.len(),
                body.skeleton.hooks.len(),
                body.skeleton.embedded_tracks.len()
            )
            .unwrap();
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
            append_model_structure_manifest(
                manifest,
                client_label,
                class.name(),
                gender.name(),
                &body_path,
                &body,
                &assets.models,
                &warnings,
                forensics,
            );
            for (record_type, skin_path) in [
                ("BODY_SKIN", body_skin.as_str()),
                ("HEAD_SKIN", head_skin.as_str()),
                ("FACE_BON", face_bon.as_str()),
                ("FACE_SKIN", face_ski.as_str()),
            ] {
                append_forensic_asset(
                    forensics,
                    &assets.models,
                    record_type,
                    client_label,
                    class.name(),
                    gender.name(),
                    &body_path,
                    "",
                    "",
                    "",
                    "",
                    skin_path,
                    "",
                );
            }
            writeln!(
                out,
                "  SMD: v{}, actions={}, external STCK refs={}, loaded={}, missing/invalid={}",
                body.model.version,
                body.model.actions.len(),
                external,
                loaded,
                missing
            )
            .unwrap();
            if missing > 0 {
                writeln!(
                    out,
                    "  missing/invalid external action tracks (up to {MAX_TRACK_EXAMPLES}):"
                )
                .unwrap();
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
                    )
                    .unwrap();
                }
            }
        }
        Err(error) => {
            writeln!(out, "  rig parse failed: {}", compact(&error, 900)).unwrap();
        }
    }

    // This is the same character-construction and bind-pose path Walker uses.
    // It distinguishes assembly from the later render validation and GPU assets.
    if !body_variants.is_empty() {
        let spawn = super::character::starter_design(assets, class, gender).and_then(|design| {
            super::character::Character::load(assets, design, glam::Mat4::IDENTITY)
        });
        match spawn {
            Ok(character) => {
                writeln!(
                    out,
                    "  CPU spawn/pose: OK; {} compatibility/action warning(s)",
                    character.warnings.len()
                )
                .unwrap();

                match super::render_models(&character, &character.posed.meshes) {
                    Ok(models) => {
                        let mut prepared_count = 0usize;
                        let mut render_errors = Vec::new();
                        for model in models {
                            let label = match model.part {
                                super::ModelPart::Body => "body",
                                super::ModelPart::Face => "face",
                                super::ModelPart::Weapon { right: true } => "right weapon",
                                super::ModelPart::Weapon { right: false } => "left weapon",
                                super::ModelPart::Flight => "flight",
                                super::ModelPart::Mount => "mount",
                            };
                            match crate::model_draw::prepare(model.asset, model.poses) {
                                Ok(prepared) => prepared_count += prepared.len(),
                                Err(error) => render_errors.push(format!("{label}: {error}")),
                            }
                        }
                        if render_errors.is_empty() {
                            writeln!(
                                out,
                                "  model draw preparation: OK; {prepared_count} drawable mesh(es)"
                            )
                            .unwrap();
                        } else {
                            writeln!(
                                out,
                                "  model draw preparation FAILED: {}",
                                render_errors
                                    .iter()
                                    .take(4)
                                    .cloned()
                                    .collect::<Vec<_>>()
                                    .join("; ")
                            )
                            .unwrap();
                        }
                    }
                    Err(error) => writeln!(
                        out,
                        "  model draw preparation FAILED: {}",
                        compact(&error, 500)
                    )
                    .unwrap(),
                }

                match character
                    .gfx
                    .quads(&character.assembly, &character.posed.pose)
                {
                    Ok(quads) => {
                        let paths = quads
                            .iter()
                            .map(|quad| quad.texture.clone())
                            .collect::<BTreeSet<_>>();
                        let mut decoded = 0usize;
                        let mut failures = Vec::new();
                        for path in &paths {
                            let result = assets.read(path).and_then(|bytes| {
                                crate::model_texture_gpu::decode_for_gpu(
                                    &bytes,
                                    crate::model_texture_gpu::UploadMode::Decoded,
                                    false,
                                    u32::MAX,
                                )
                                .map(|_| ())
                                .map_err(|error| format!("{path}: {error}"))
                            });
                            match result {
                                Ok(()) => decoded += 1,
                                Err(error) => failures.push(error),
                            }
                        }
                        writeln!(
                            out,
                            "  static character GFX decals: {} quad(s), {decoded}/{} texture(s) decoded",
                            quads.len(),
                            paths.len()
                        )
                        .unwrap();
                        for error in failures.iter().take(3) {
                            writeln!(out, "    GFX texture failure: {}", compact(error, 280))
                                .unwrap();
                        }
                    }
                    Err(error) => writeln!(
                        out,
                        "  static character GFX decals: could not prepare: {}",
                        compact(&error, 500)
                    )
                    .unwrap(),
                }

                if !character.warnings.is_empty() {
                    writeln!(out, "  compatibility/action warning details (up to 4):").unwrap();
                    for warning in character.warnings.iter().take(4) {
                        writeln!(out, "    {}", compact(warning, 320)).unwrap();
                    }
                    if character.warnings.len() > 4 {
                        writeln!(
                            out,
                            "    … {} additional warning(s) omitted",
                            character.warnings.len() - 4
                        )
                        .unwrap();
                    }
                }
            }
            Err(error) => {
                writeln!(out, "  CPU spawn/pose FAILED: {}", compact(&error, 700)).unwrap();
            }
        }
    }
}

/// Parse candidate character ECMs that do not use one of Walker's currently
/// mapped legacy body paths. This is the important discovery path for classes
/// introduced by newer clients: the report captures the native skeleton and
/// action metadata without exporting the ECM/SMD/BON/STCK payloads.
fn append_candidate_character_models(
    out: &mut String,
    assets: &mut Assets,
    manifest: &mut flate2::write::GzEncoder<Vec<u8>>,
    forensics: &mut ModelForensics,
    client_label: &str,
    rig_skeletons: &mut DiagnosticRigMap,
) {
    let mut known_legacy_models = BTreeSet::new();
    for class in Class::ALL {
        for gender in Gender::ALL {
            if class.allows(gender) {
                known_legacy_models.insert(crate::ecmodel::normalize(&class.body_model(gender)));
            }
        }
    }

    let mut candidate_paths = BTreeSet::new();
    for entry in assets.models.diagnostic_entries() {
        let normalized = crate::ecmodel::normalize(&entry.name);
        if !normalized.starts_with("models/players/形象/") {
            continue;
        }
        if !Path::new(&normalized)
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("ecm"))
        {
            continue;
        }
        if known_legacy_models.contains(&normalized) {
            continue;
        }
        candidate_paths.insert(normalized);
    }

    let total_candidates = candidate_paths.len();
    let selected_paths = candidate_paths
        .into_iter()
        .take(MAX_CANDIDATE_MODEL_PROBES)
        .collect::<Vec<_>>();
    writeln!(out, "\n[Additional character-folder ECM probes]").unwrap();
    writeln!(
        out,
        "Candidate ECMs outside the mapped legacy body paths: {}; probing {} (limit {}).",
        total_candidates,
        selected_paths.len(),
        MAX_CANDIDATE_MODEL_PROBES
    )
    .unwrap();

    let mut parsed = 0usize;
    let mut failed = 0usize;
    for model_path in &selected_paths {
        let folder = model_path.split('/').nth(3).unwrap_or("unmapped");
        match ModelAsset::load_without_skins_with_report(model_path, |path| assets.read(path)) {
            Ok((model, warnings)) => {
                parsed += 1;
                rig_skeletons
                    .entry(folder.to_owned())
                    .or_default()
                    .push((model_path.clone(), model.skeleton.clone()));
                let external = model
                    .model
                    .actions
                    .iter()
                    .filter(|action| !action.track_file.is_empty())
                    .count();
                let loaded = model
                    .model
                    .actions
                    .iter()
                    .enumerate()
                    .filter(|(index, action)| {
                        !action.track_file.is_empty()
                            && model.tracks.get(*index).is_some_and(Option::is_some)
                    })
                    .count();
                writeln!(
                    out,
                    "  {folder} — {}: parsed SMD v{}; BON v{}; bones={}, joints={}, hooks={}, actions={}, external STCK refs={}/{} loaded",
                    model_path,
                    model.model.version,
                    model.skeleton.version,
                    model.skeleton.bones.len(),
                    model.skeleton.joints.len(),
                    model.skeleton.hooks.len(),
                    model.model.actions.len(),
                    loaded,
                    external
                )
                .unwrap();
                writeln!(
                    out,
                    "    SMD skeleton path: {}; ECM selected skin model: {}",
                    model.model.skeleton, model.descriptor.skin_model_path
                )
                .unwrap();

                write_manifest_row(
                    manifest,
                    &[
                        "MODEL".to_owned(),
                        client_label.to_owned(),
                        String::new(),
                        String::new(),
                        String::new(),
                        String::new(),
                        "ecm".to_owned(),
                        String::new(),
                        format!("character-folder:{folder}"),
                        String::new(),
                        model_path.clone(),
                        String::new(),
                        format!(
                            "SMD v{} / BON v{}",
                            model.model.version, model.skeleton.version
                        ),
                        String::new(),
                        String::new(),
                        String::new(),
                        String::new(),
                        format!(
                            "parsed;bones={};joints={};hooks={};actions={};external_tracks={};loaded={};smd_skeleton={};skin_model={}",
                            model.skeleton.bones.len(),
                            model.skeleton.joints.len(),
                            model.skeleton.hooks.len(),
                            model.model.actions.len(),
                            external,
                            loaded,
                            model.model.skeleton,
                            model.descriptor.skin_model_path
                        ),
                    ],
                );

                append_model_structure_manifest(
                    manifest,
                    client_label,
                    &format!("character-folder:{folder}"),
                    "",
                    model_path,
                    &model,
                    &assets.models,
                    &warnings,
                    forensics,
                );
                for warning in warnings.iter().take(16) {
                    write_manifest_row(
                        manifest,
                        &[
                            "WARNING".to_owned(),
                            client_label.to_owned(),
                            String::new(),
                            String::new(),
                            String::new(),
                            String::new(),
                            "ecm/smd/stck".to_owned(),
                            String::new(),
                            format!("character-folder:{folder}"),
                            String::new(),
                            model_path.clone(),
                            String::new(),
                            String::new(),
                            String::new(),
                            String::new(),
                            String::new(),
                            String::new(),
                            warning.clone(),
                        ],
                    );
                }
            }
            Err(error) => {
                failed += 1;
                writeln!(
                    out,
                    "  {folder} — {}: parse failed: {}",
                    model_path,
                    compact(&error, 520)
                )
                .unwrap();
                write_manifest_row(
                    manifest,
                    &[
                        "MODEL_ERROR".to_owned(),
                        client_label.to_owned(),
                        String::new(),
                        String::new(),
                        String::new(),
                        String::new(),
                        "ecm".to_owned(),
                        String::new(),
                        format!("character-folder:{folder}"),
                        String::new(),
                        model_path.clone(),
                        String::new(),
                        String::new(),
                        String::new(),
                        String::new(),
                        String::new(),
                        String::new(),
                        error,
                    ],
                );
            }
        }
    }
    writeln!(
        out,
        "Additional ECM probe result: {parsed} parsed, {failed} failed."
    )
    .unwrap();
    if total_candidates > MAX_CANDIDATE_MODEL_PROBES {
        writeln!(
            out,
            "  … {} remaining ECM candidates were not parsed; their archive paths and sizes remain in the complete sidecar inventory.",
            total_candidates - MAX_CANDIDATE_MODEL_PROBES
        )
        .unwrap();
    }
}

/// Compare each discovered character SKI with every mapped/discovered BON rig
/// in that same character folder. This reuses the renderer's actual v9 bone-name
/// remapping rule and checks the weighted and rigid index spaces separately.
fn append_candidate_skin_compatibility(
    out: &mut String,
    assets: &mut Assets,
    manifest: &mut flate2::write::GzEncoder<Vec<u8>>,
    client_label: &str,
    rig_skeletons: &DiagnosticRigMap,
) {
    let mut skin_paths = BTreeSet::new();
    for entry in assets.models.diagnostic_entries() {
        let normalized = crate::ecmodel::normalize(&entry.name);
        if !normalized.starts_with("models/players/形象/") {
            continue;
        }
        if !Path::new(&normalized)
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("ski"))
        {
            continue;
        }
        let folder = normalized.split('/').nth(3).unwrap_or("unmapped");
        if rig_skeletons.contains_key(folder) {
            skin_paths.insert(normalized);
        }
    }

    let total_skins = skin_paths.len();
    let selected_paths = skin_paths
        .into_iter()
        .take(MAX_CANDIDATE_SKIN_PROBES)
        .collect::<Vec<_>>();
    writeln!(out, "\n[Character-folder SKI-to-BON compatibility]").unwrap();
    writeln!(
        out,
        "Found {total_skins} SKI files in folders with parsed rigs; parsing {} (limit {}).",
        selected_paths.len(),
        MAX_CANDIDATE_SKIN_PROBES
    )
    .unwrap();

    let mut parsed_skins = 0usize;
    let mut failed_skins = 0usize;
    let mut compatible_pairs = 0usize;
    let mut incompatible_pairs = 0usize;
    for skin_path in &selected_paths {
        let folder = skin_path.split('/').nth(3).unwrap_or("unmapped");
        let raw = match assets.read(skin_path) {
            Ok(raw) => raw,
            Err(error) => {
                failed_skins += 1;
                write_skin_error_row(
                    manifest,
                    client_label,
                    folder,
                    skin_path,
                    &format!("read failed: {error}"),
                );
                continue;
            }
        };
        let skin = match crate::skin::Skin::parse(&raw) {
            Ok(skin) => skin,
            Err(error) => {
                failed_skins += 1;
                write_skin_error_row(
                    manifest,
                    client_label,
                    folder,
                    skin_path,
                    &format!("parse failed: {error}"),
                );
                continue;
            }
        };
        parsed_skins += 1;
        let skeleton_bones_hint = match crate::skin::Skin::skeleton_bones_hint(&raw) {
            Ok(value) => Some(value),
            Err(error) => {
                writeln!(
                    out,
                    "    SKI header BON-size hint unavailable: {}",
                    compact(&error, 180)
                )
                .unwrap();
                None
            }
        };

        let weighted_meshes = skin
            .meshes
            .iter()
            .filter(|mesh| mesh.rigid_bone.is_none())
            .count();
        let rigid_meshes = skin.meshes.len().saturating_sub(weighted_meshes);
        let vertex_count = skin
            .meshes
            .iter()
            .map(|mesh| mesh.vertices.len())
            .sum::<usize>();
        let index_count = skin
            .meshes
            .iter()
            .map(|mesh| mesh.indices.len())
            .sum::<usize>();
        let non_finite_weight_vertices = skin
            .meshes
            .iter()
            .filter(|mesh| {
                mesh.rigid_bone.is_none()
                    && mesh
                        .vertices
                        .iter()
                        .any(|vertex| vertex.weights.iter().any(|weight| !weight.is_finite()))
            })
            .count();
        let negative_weight_vertices = skin
            .meshes
            .iter()
            .filter(|mesh| {
                mesh.rigid_bone.is_none()
                    && mesh.vertices.iter().any(|vertex| {
                        vertex
                            .weights
                            .iter()
                            .any(|weight| weight.is_finite() && *weight < 0.0)
                    })
            })
            .count();
        writeln!(
            out,
            "  {skin_path}: SKI v{}; BON-size hint={:?}; bone names={}; meshes={} (weighted={}, rigid={}); vertices={}; indices={}; non-finite weight vertices={}; negative-weight vertices={}",
            skin.version,
            skeleton_bones_hint,
            skin.bones.len(),
            skin.meshes.len(),
            weighted_meshes,
            rigid_meshes,
            vertex_count,
            index_count,
            non_finite_weight_vertices,
            negative_weight_vertices
        )
        .unwrap();

        write_manifest_row(
            manifest,
            &[
                "SKIN".to_owned(),
                client_label.to_owned(),
                skin_path.clone(),
                String::new(),
                raw.len().to_string(),
                raw.len().to_string(),
                "ski".to_owned(),
                String::new(),
                format!("character-folder:{folder}"),
                String::new(),
                String::new(),
                String::new(),
                format!("SKI v{}", skin.version),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                format!(
                    "BON_size_hint={};bone_names={};weighted_meshes={};rigid_meshes={};vertices={};indices={};materials={};textures={};nonfinite_weight_vertices={};negative_weight_vertices={}",
                    skeleton_bones_hint.map_or("unknown".to_owned(), |value| value.to_string()),
                    skin.bones.len(),
                    weighted_meshes,
                    rigid_meshes,
                    vertex_count,
                    index_count,
                    skin.materials.len(),
                    skin.textures.len(),
                    non_finite_weight_vertices,
                    negative_weight_vertices
                ),
            ],
        );

        if let Some(rigs) = rig_skeletons.get(folder) {
            for (rig_path, skeleton) in rigs {
                let compatibility = compare_skin_to_skeleton(&skin, skeleton, skeleton_bones_hint);
                if compatibility.compatible {
                    compatible_pairs += 1;
                } else {
                    incompatible_pairs += 1;
                }
                writeln!(
                    out,
                    "    vs {}: {}",
                    rig_path,
                    compact(&compatibility.summary, 520)
                )
                .unwrap();
                append_skin_palette_map_rows(
                    manifest,
                    client_label,
                    folder,
                    skin_path,
                    rig_path,
                    &skin,
                    skeleton,
                );
                write_manifest_row(
                    manifest,
                    &[
                        "SKIN_MATCH".to_owned(),
                        client_label.to_owned(),
                        skin_path.clone(),
                        String::new(),
                        raw.len().to_string(),
                        raw.len().to_string(),
                        "ski".to_owned(),
                        String::new(),
                        format!("character-folder:{folder}"),
                        String::new(),
                        rig_path.clone(),
                        String::new(),
                        format!("SKI v{} vs BON v{}", skin.version, skeleton.version),
                        skin_path.clone(),
                        if compatibility.compatible {
                            "compatible".to_owned()
                        } else {
                            "incompatible".to_owned()
                        },
                        rig_path.clone(),
                        "false".to_owned(),
                        compatibility.summary,
                    ],
                );
            }
        }
    }

    writeln!(
        out,
        "SKI-to-BON result: {parsed_skins} parsed SKI, {failed_skins} read/parse failures, {compatible_pairs} compatible SKI/BON pairs, {incompatible_pairs} incompatible pairs."
    )
    .unwrap();
    if total_skins > MAX_CANDIDATE_SKIN_PROBES {
        writeln!(
            out,
            "  … {} additional SKI files were not parsed; their paths and sizes remain in the complete archive member inventory.",
            total_skins - MAX_CANDIDATE_SKIN_PROBES
        )
        .unwrap();
    }
}

/// Match exactly what skeleton_pose::palette_indices uses at runtime. For
/// v9+ SKIs the vertex palette is the SKI's named bone list plus the model
/// transform slot; older SKIs use the full BON bone order plus that slot.
struct SkinRigCompatibility {
    compatible: bool,
    summary: String,
}

fn compare_skin_to_skeleton(
    skin: &crate::skin::Skin,
    skeleton: &crate::skeleton::Skeleton,
    skeleton_bones_hint: Option<i32>,
) -> SkinRigCompatibility {
    let palette_mapping = crate::skeleton_pose::palette_indices(skin, skeleton);
    let palette_size = if skin.version >= 9 {
        skin.bones.len()
    } else {
        skeleton.bones.len()
    }
    .saturating_add(1);
    let mut invalid_active_joint_refs = 0usize;
    let mut max_active_joint = None::<u8>;
    let mut non_finite_weight_vertices = 0usize;
    let mut negative_weight_vertices = 0usize;
    let mut invalid_rigid_bones = Vec::new();

    for mesh in &skin.meshes {
        if let Some(bone) = mesh.rigid_bone {
            if bone < 0 || bone as usize > skeleton.bones.len() {
                invalid_rigid_bones.push(format!("{}:{}", mesh.name, bone));
            }
            continue;
        }
        for vertex in &mesh.vertices {
            if vertex.weights.iter().any(|weight| !weight.is_finite()) {
                non_finite_weight_vertices += 1;
            }
            if vertex
                .weights
                .iter()
                .any(|weight| weight.is_finite() && *weight < 0.0)
            {
                negative_weight_vertices += 1;
            }
            for (weight, joint) in vertex.weights.iter().zip(vertex.joints.iter()) {
                if weight.is_finite() && *weight > 0.0 {
                    max_active_joint = Some(max_active_joint.map_or(*joint, |old| old.max(*joint)));
                    if *joint as usize >= palette_size {
                        invalid_active_joint_refs += 1;
                    }
                }
            }
        }
    }

    let (palette_mode, missing_bone_names) = if skin.version < 9 {
        ("native BON order".to_owned(), Vec::new())
    } else {
        let missing = skin
            .bones
            .iter()
            .filter(|name| !skeleton.bones.iter().any(|bone| bone.name == **name))
            .cloned()
            .collect::<Vec<_>>();
        let remapped = skin.bones.iter().enumerate().any(|(slot, name)| {
            !skeleton
                .bones
                .get(slot)
                .is_some_and(|bone| bone.name == *name)
        });
        (
            if missing.is_empty() && remapped {
                "name-remapped".to_owned()
            } else if missing.is_empty() {
                "identity-name-order".to_owned()
            } else {
                "unresolved-name-remap".to_owned()
            },
            missing,
        )
    };
    let palette_error = palette_mapping.err();
    let compatible = palette_error.is_none()
        && missing_bone_names.is_empty()
        && invalid_active_joint_refs == 0
        && invalid_rigid_bones.is_empty();
    let header_hint_match = match skeleton_bones_hint {
        Some(value) if value >= 0 => {
            if value as usize == skeleton.bones.len() {
                "yes"
            } else {
                "no"
            }
        }
        Some(_) => "negative/unknown",
        None => "unavailable",
    };
    let mut details = vec![
        format!("palette={palette_mode}"),
        format!(
            "BON_size_hint={};header_hint_matches_BON_bones={header_hint_match}",
            skeleton_bones_hint.map_or("unknown".to_owned(), |value| value.to_string())
        ),
        format!("SKI_palette_bones={}", palette_size.saturating_sub(1)),
        format!("BON_bones={}", skeleton.bones.len()),
        format!("weighted_joint_oob={invalid_active_joint_refs}"),
        format!(
            "max_active_joint={}",
            max_active_joint.map_or("none".to_owned(), |value| value.to_string())
        ),
        format!("invalid_rigid_bones={}", invalid_rigid_bones.len()),
        format!("nonfinite_weight_vertices={non_finite_weight_vertices}"),
        format!("negative_weight_vertices={negative_weight_vertices}"),
    ];
    if !missing_bone_names.is_empty() {
        details.push(format!(
            "missing_bone_names={}",
            missing_bone_names
                .iter()
                .take(8)
                .cloned()
                .collect::<Vec<_>>()
                .join(",")
        ));
    }
    if !invalid_rigid_bones.is_empty() {
        details.push(format!(
            "rigid_bone_examples={}",
            invalid_rigid_bones
                .iter()
                .take(8)
                .cloned()
                .collect::<Vec<_>>()
                .join(",")
        ));
    }
    if let Some(error) = palette_error {
        details.push(format!("palette_error={error}"));
    }
    SkinRigCompatibility {
        compatible,
        summary: details.join(";"),
    }
}

/// Export non-identity v9 SKI bone remaps explicitly. BON rows already list
/// the destination names/indices; these rows identify the SKI palette slot and
/// the exact destination (or missing name) selected by the runtime algorithm.
fn append_skin_palette_map_rows(
    manifest: &mut flate2::write::GzEncoder<Vec<u8>>,
    client_label: &str,
    folder: &str,
    skin_path: &str,
    rig_path: &str,
    skin: &crate::skin::Skin,
    skeleton: &crate::skeleton::Skeleton,
) {
    if skin.version < 9 {
        return;
    }
    match crate::skeleton_pose::palette_indices(skin, skeleton) {
        Ok(indices) => {
            for (slot, (name, target)) in skin.bones.iter().zip(indices.iter()).enumerate() {
                if slot == *target {
                    continue;
                }
                let target_name = skeleton
                    .bones
                    .get(*target)
                    .map(|bone| bone.name.clone())
                    .unwrap_or_else(|| "(invalid target)".to_owned());
                write_manifest_row(
                    manifest,
                    &[
                        "SKIN_BONE_MAP".to_owned(),
                        client_label.to_owned(),
                        skin_path.to_owned(),
                        String::new(),
                        String::new(),
                        String::new(),
                        "ski-bone-map".to_owned(),
                        String::new(),
                        format!("character-folder:{folder}"),
                        String::new(),
                        rig_path.to_owned(),
                        slot.to_string(),
                        name.clone(),
                        target_name.clone(),
                        "remapped".to_owned(),
                        target_name,
                        "false".to_owned(),
                        format!("ski_palette_slot={slot};bon_bone_index={target}"),
                    ],
                );
            }
        }
        Err(_) => {
            for (slot, name) in skin.bones.iter().enumerate() {
                if skeleton.bones.iter().any(|bone| bone.name == *name) {
                    continue;
                }
                write_manifest_row(
                    manifest,
                    &[
                        "SKIN_BONE_MAP".to_owned(),
                        client_label.to_owned(),
                        skin_path.to_owned(),
                        String::new(),
                        String::new(),
                        String::new(),
                        "ski-bone-map".to_owned(),
                        String::new(),
                        format!("character-folder:{folder}"),
                        String::new(),
                        rig_path.to_owned(),
                        slot.to_string(),
                        name.clone(),
                        String::new(),
                        "missing".to_owned(),
                        String::new(),
                        "false".to_owned(),
                        "skin bone name is not present in this BON skeleton".to_owned(),
                    ],
                );
            }
        }
    }
}

fn write_skin_error_row(
    manifest: &mut flate2::write::GzEncoder<Vec<u8>>,
    client_label: &str,
    folder: &str,
    skin_path: &str,
    error: &str,
) {
    write_manifest_row(
        manifest,
        &[
            "SKIN_ERROR".to_owned(),
            client_label.to_owned(),
            skin_path.to_owned(),
            String::new(),
            String::new(),
            String::new(),
            "ski".to_owned(),
            String::new(),
            format!("character-folder:{folder}"),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            skin_path.to_owned(),
            "parse-error".to_owned(),
            String::new(),
            "false".to_owned(),
            error.to_owned(),
        ],
    );
}

/// Record the skin paths selected by the ECM separately from the SMD's
/// available-skin menu. AddiSkinPath is authoritative when present; the SMD
/// list becomes the fallback selection only when that ECM field is empty.
fn append_model_skin_reference_manifest(
    manifest: &mut flate2::write::GzEncoder<Vec<u8>>,
    client_label: &str,
    class_label: &str,
    gender_label: &str,
    model_path: &str,
    asset: &ModelAsset,
    archive: &super::archive::Archive,
) {
    let smd_dir = asset
        .descriptor
        .skin_model_path
        .rsplit_once('/')
        .map(|parent| parent.0.to_owned());
    let descriptor_selects_skins = !asset.descriptor.additional_skins.is_empty();

    if descriptor_selects_skins {
        for (index, reference) in asset.descriptor.additional_skins.iter().enumerate() {
            let full = crate::ecmodel::normalize(reference);
            let primary = if full.starts_with("models/") {
                full.clone()
            } else {
                format!("models/{full}")
            };
            let leaf = full.rsplit('/').next().unwrap_or(full.as_str());
            let beside_smd = smd_dir
                .as_ref()
                .map(|directory| crate::ecmodel::normalize(&format!("{directory}/{leaf}")));
            let primary_exists = archive.contains(&primary);
            let beside_exists = beside_smd
                .as_deref()
                .is_some_and(|candidate| archive.contains(candidate));
            write_manifest_row(
                manifest,
                &[
                    "ECM_SKIN_REF".to_owned(),
                    client_label.to_owned(),
                    primary.clone(),
                    String::new(),
                    String::new(),
                    String::new(),
                    "ski".to_owned(),
                    String::new(),
                    class_label.to_owned(),
                    gender_label.to_owned(),
                    model_path.to_owned(),
                    index.to_string(),
                    reference.clone(),
                    match &beside_smd {
                        Some(path) => path.clone(),
                        None => String::new(),
                    },
                    "authoritative AddiSkinPath".to_owned(),
                    if primary_exists {
                        primary.clone()
                    } else if beside_exists {
                        match &beside_smd {
                            Some(path) => path.clone(),
                            None => String::new(),
                        }
                    } else {
                        String::new()
                    },
                    "false".to_owned(),
                    format!(
                        "primary_exists={primary_exists};smd_directory_fallback_exists={beside_exists};smd_skin_menu_count={}",
                        asset.model.skins.len()
                    ),
                ],
            );
        }
        for (index, reference) in asset.model.skins.iter().enumerate() {
            let resolved = resolve_smd_skin_reference(&asset.descriptor.skin_model_path, reference);
            write_manifest_row(
                manifest,
                &[
                    "SMD_SKIN_MENU".to_owned(),
                    client_label.to_owned(),
                    resolved.clone(),
                    String::new(),
                    String::new(),
                    String::new(),
                    "ski".to_owned(),
                    String::new(),
                    class_label.to_owned(),
                    gender_label.to_owned(),
                    model_path.to_owned(),
                    index.to_string(),
                    reference.clone(),
                    String::new(),
                    "menu only; ECM AddiSkinPath takes precedence".to_owned(),
                    if archive.contains(&resolved) {
                        resolved
                    } else {
                        String::new()
                    },
                    "false".to_owned(),
                    "not the selected skin list for this ECM".to_owned(),
                ],
            );
        }
    } else {
        for (index, reference) in asset.model.skins.iter().enumerate() {
            let resolved = resolve_smd_skin_reference(&asset.descriptor.skin_model_path, reference);
            write_manifest_row(
                manifest,
                &[
                    "SMD_SKIN_REF".to_owned(),
                    client_label.to_owned(),
                    resolved.clone(),
                    String::new(),
                    String::new(),
                    String::new(),
                    "ski".to_owned(),
                    String::new(),
                    class_label.to_owned(),
                    gender_label.to_owned(),
                    model_path.to_owned(),
                    index.to_string(),
                    reference.clone(),
                    String::new(),
                    "selected fallback; ECM AddiSkinPath is empty".to_owned(),
                    if archive.contains(&resolved) {
                        resolved
                    } else {
                        String::new()
                    },
                    "false".to_owned(),
                    format!("skin_model={}", asset.descriptor.skin_model_path),
                ],
            );
        }
    }
}

fn resolve_smd_skin_reference(skin_model_path: &str, reference: &str) -> String {
    let normalized = crate::ecmodel::normalize(reference);
    if normalized.starts_with("models/") {
        normalized
    } else {
        let parent = skin_model_path.rsplit_once('/').map_or("", |path| path.0);
        crate::ecmodel::normalize(&format!("{parent}/{normalized}"))
    }
}

/// Export only the structural metadata decoded by the existing ECM/SMD/BON/STCK
/// readers. Keyframe values and vertex/texture payloads stay in models.pck.
fn append_model_structure_manifest(
    manifest: &mut flate2::write::GzEncoder<Vec<u8>>,
    client_label: &str,
    class_label: &str,
    gender_label: &str,
    model_path: &str,
    asset: &ModelAsset,
    archive: &super::archive::Archive,
    warnings: &[String],
    forensics: &mut ModelForensics,
) {
    append_forensic_model_dependencies(
        forensics,
        archive,
        client_label,
        class_label,
        gender_label,
        model_path,
        asset,
    );
    let skeleton = &asset.skeleton;
    append_model_skin_reference_manifest(
        manifest,
        client_label,
        class_label,
        gender_label,
        model_path,
        asset,
        archive,
    );
    write_manifest_row(
        manifest,
        &[
            "RIG".to_owned(),
            client_label.to_owned(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            "bon".to_owned(),
            String::new(),
            class_label.to_owned(),
            gender_label.to_owned(),
            model_path.to_owned(),
            String::new(),
            format!("BON v{}", skeleton.version),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            format!(
                "start={};end={};fps={};bones={};joints={};hooks={};embedded_tracks={};SMD_v={};ECM_AddiSkinPath={};SMD_skin_menu={}",
                skeleton.start,
                skeleton.end,
                skeleton.fps,
                skeleton.bones.len(),
                skeleton.joints.len(),
                skeleton.hooks.len(),
                skeleton.embedded_tracks.len(),
                asset.model.version,
                asset.descriptor.additional_skins.len(),
                asset.model.skins.len()
            ),
        ],
    );
    for (index, bone) in skeleton.bones.iter().enumerate() {
        write_manifest_row(
            manifest,
            &[
                "BONE".to_owned(),
                client_label.to_owned(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                "bone".to_owned(),
                String::new(),
                class_label.to_owned(),
                gender_label.to_owned(),
                model_path.to_owned(),
                index.to_string(),
                bone.name.clone(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                format!(
                    "parent={};flags={};first_joint={};children={};relative_sha256={};initial_sha256={}",
                    bone.parent,
                    bone.flags,
                    bone.first_joint,
                    bone.children
                        .iter()
                        .map(i32::to_string)
                        .collect::<Vec<_>>()
                        .join(","),
                    matrix_sha256(&bone.relative),
                    matrix_sha256(&bone.initial)
                ),
            ],
        );
    }
    for (index, joint) in skeleton.joints.iter().enumerate() {
        write_manifest_row(
            manifest,
            &[
                "JOINT".to_owned(),
                client_label.to_owned(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                "joint".to_owned(),
                String::new(),
                class_label.to_owned(),
                gender_label.to_owned(),
                model_path.to_owned(),
                index.to_string(),
                joint.name.clone(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                format!(
                    "class={};parent={};child={};sibling={}",
                    joint.class, joint.parent, joint.child, joint.sibling
                ),
            ],
        );
    }
    for (index, hook) in skeleton.hooks.iter().enumerate() {
        write_manifest_row(
            manifest,
            &[
                "HOOK".to_owned(),
                client_label.to_owned(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                "hook".to_owned(),
                String::new(),
                class_label.to_owned(),
                gender_label.to_owned(),
                model_path.to_owned(),
                index.to_string(),
                hook.name.clone(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                format!(
                    "kind={};bone={};matrix_sha256={}",
                    hook.kind,
                    hook.bone,
                    matrix_sha256(&hook.matrix)
                ),
            ],
        );
    }

    for (index, action) in asset.model.actions.iter().enumerate() {
        let expected_path = match asset
            .model
            .action_track_path(&asset.descriptor.skin_model_path, action)
        {
            Some(path) => path,
            None => String::new(),
        };
        let resolution = if expected_path.is_empty() {
            super::archive::TrackDiagnosticResolution {
                strategy: "no external track path",
                matched_path: None,
                rejected_candidate_path: None,
                ambiguous: false,
            }
        } else {
            archive.diagnostic_track_resolution(&expected_path)
        };
        let track_set = asset
            .tracks
            .get(index)
            .and_then(|track_set| track_set.as_deref());
        let track_status = if action.track_file.is_empty() {
            "no external track"
        } else if track_set.is_some() {
            "loaded"
        } else {
            "missing-or-invalid"
        };
        // ModelAsset reports one path-prefixed warning for every unavailable
        // external track. Preserve that exact parse/read/validation reason on
        // the action row instead of collapsing all failures into one status.
        let normalized_expected = crate::ecmodel::normalize(&expected_path);
        let warning_prefix = format!("{normalized_expected}: ");
        let track_error = warnings
            .iter()
            .find_map(|warning| warning.strip_prefix(&warning_prefix))
            .map(|error| compact(error, 480))
            .unwrap_or_else(|| {
                if track_status == "missing-or-invalid" {
                    "no per-track warning was returned by ModelAsset".to_owned()
                } else {
                    String::new()
                }
            });
        write_manifest_row(
            manifest,
            &[
                "ACTION".to_owned(),
                client_label.to_owned(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                "smd-action".to_owned(),
                String::new(),
                class_label.to_owned(),
                gender_label.to_owned(),
                model_path.to_owned(),
                index.to_string(),
                action.name.clone(),
                expected_path.clone(),
                resolution.strategy.to_owned(),
                match &resolution.matched_path {
                    Some(path) => path.clone(),
                    None => String::new(),
                },
                resolution.ambiguous.to_string(),
                format!(
                    "{track_status};start={:.4};end={:.4};fps={};joint_actions={};track_error={}",
                    action.start,
                    action.end,
                    action
                        .fps
                        .map(|fps| fps.to_string())
                        .unwrap_or_else(|| "unspecified".to_owned()),
                    action.joints.len(),
                    track_error
                ),
                match &resolution.rejected_candidate_path {
                    Some(path) => path.clone(),
                    None => String::new(),
                },
            ],
        );

        if track_status == "missing-or-invalid" {
            if let Some(actual_path) = &resolution.matched_path {
                append_forensic_asset(
                    forensics,
                    archive,
                    "MALFORMED_STCK",
                    client_label,
                    class_label,
                    gender_label,
                    model_path,
                    &index.to_string(),
                    &action.name,
                    &expected_path,
                    "",
                    actual_path,
                    &track_error,
                );
            }
        }
        if let Some(rejected_path) = &resolution.rejected_candidate_path {
            let rig_key = format!("{client_label}	{class_label}	{gender_label}");
            let sampled = forensics
                .per_rig_candidate_samples
                .get(&rig_key)
                .copied()
                .unwrap_or(0);
            if sampled < MAX_REJECTED_TRACK_SAMPLES_PER_RIG {
                append_forensic_asset(
                    forensics,
                    archive,
                    "REJECTED_CROSS_RIG_STCK",
                    client_label,
                    class_label,
                    gender_label,
                    model_path,
                    &index.to_string(),
                    &action.name,
                    &expected_path,
                    rejected_path,
                    rejected_path,
                    "candidate is intentionally not used by the runtime resolver",
                );
                forensics
                    .per_rig_candidate_samples
                    .insert(rig_key, sampled + 1);
            }
        }

        for (joint_index, joint_action) in action.joints.iter().enumerate() {
            write_manifest_row(
                manifest,
                &[
                    "ACTION_JOINT".to_owned(),
                    client_label.to_owned(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    "smd-joint-action".to_owned(),
                    String::new(),
                    class_label.to_owned(),
                    gender_label.to_owned(),
                    model_path.to_owned(),
                    format!("{index}:{joint_index}"),
                    action.name.clone(),
                    expected_path.clone(),
                    String::new(),
                    String::new(),
                    String::new(),
                    format!(
                        "joint={};start={:.4};end={:.4};loops={};speed={:.6}",
                        joint_action.joint,
                        joint_action.start,
                        joint_action.end,
                        joint_action.loops,
                        joint_action.speed
                    ),
                ],
            );
        }

        if let Some(track_set) = track_set {
            write_manifest_row(
                manifest,
                &[
                    "TRACKSET".to_owned(),
                    client_label.to_owned(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    "stck".to_owned(),
                    String::new(),
                    class_label.to_owned(),
                    gender_label.to_owned(),
                    model_path.to_owned(),
                    index.to_string(),
                    action.name.clone(),
                    expected_path.clone(),
                    resolution.strategy.to_owned(),
                    match &resolution.matched_path {
                        Some(path) => path.clone(),
                        None => String::new(),
                    },
                    resolution.ambiguous.to_string(),
                    format!(
                        "STCK_v={};start={};end={};fps={};bone_tracks={}",
                        track_set.version,
                        track_set.start,
                        track_set.end,
                        track_set.fps,
                        track_set.tracks.len()
                    ),
                ],
            );
            for bone_track in &track_set.tracks {
                write_manifest_row(
                    manifest,
                    &[
                        "BONE_TRACK".to_owned(),
                        client_label.to_owned(),
                        String::new(),
                        String::new(),
                        String::new(),
                        String::new(),
                        "stck-bone-track".to_owned(),
                        String::new(),
                        class_label.to_owned(),
                        gender_label.to_owned(),
                        model_path.to_owned(),
                        index.to_string(),
                        format!("{}:bone-track:{}", action.name, bone_track.id),
                        expected_path.clone(),
                        String::new(),
                        String::new(),
                        String::new(),
                        format!(
                            "position[{}];rotation[{}]",
                            key_track_summary(&bone_track.position),
                            key_track_summary(&bone_track.rotation)
                        ),
                    ],
                );
            }
        }
    }
}

fn key_track_summary<const N: usize>(track: &crate::animation::KeyTrack<N>) -> String {
    let first_frame = track
        .frames
        .first()
        .map(|frame| format!("{frame:.4}"))
        .unwrap_or_else(|| "none".to_owned());
    let last_frame = track
        .frames
        .last()
        .map(|frame| format!("{frame:.4}"))
        .unwrap_or_else(|| "none".to_owned());
    format!(
        "fps={};keys={};frames={};frame_range={first_frame}..{last_frame};length_ms={};compression={}",
        track.fps,
        track.keys.len(),
        track.frames.len(),
        track.length_ms,
        track.compression
    )
}

fn skin_status(
    assets: &mut Assets,
    path: &str,
    texture_cache: &mut HashMap<String, Result<(), String>>,
) -> String {
    match assets.read(path) {
        Ok(bytes) => match crate::skin::Skin::parse(&bytes) {
            Ok(skin) => {
                let asset = SkinAsset {
                    path: crate::ecmodel::normalize(path),
                    data: skin,
                };
                let used_textures: BTreeSet<usize> = asset
                    .data
                    .meshes
                    .iter()
                    .filter_map(|mesh| usize::try_from(mesh.texture).ok())
                    .collect();
                let untextured = asset
                    .data
                    .meshes
                    .iter()
                    .filter(|mesh| mesh.texture == -1)
                    .count();
                let mut resolved = 0usize;
                let mut missing = Vec::new();
                for index in used_textures.iter().copied() {
                    let paths = match asset.texture_paths(index) {
                        Ok(paths) => paths,
                        Err(error) => {
                            missing.push(format!("texture {index}: {error}"));
                            continue;
                        }
                    };
                    let mut found = false;
                    for candidate in &paths {
                        let result = texture_cache.entry(candidate.clone()).or_insert_with(|| {
                            let bytes = assets.read_model_texture(candidate)?;
                            crate::model_texture_gpu::decode_for_gpu(
                                &bytes,
                                crate::model_texture_gpu::UploadMode::Decoded,
                                false,
                                u32::MAX,
                            )
                            .map(|_| ())
                        });
                        if result.is_ok() {
                            found = true;
                            break;
                        }
                    }
                    if found {
                        resolved += 1;
                    } else {
                        missing.push(format!("texture {index}: {}", paths.join(" | ")));
                    }
                }
                let mut status = format!(
                    "OK v{}; {} mesh(es), {} bone name(s); texture images decoded {resolved}/{}; untextured meshes={untextured}",
                    asset.data.version,
                    asset.data.meshes.len(),
                    asset.data.bones.len(),
                    used_textures.len()
                );
                if !missing.is_empty() {
                    status.push_str(&format!(
                        "; missing: {}",
                        missing
                            .iter()
                            .take(3)
                            .cloned()
                            .collect::<Vec<_>>()
                            .join("; ")
                    ));
                    if missing.len() > 3 {
                        status.push_str(&format!("; {} more missing", missing.len() - 3));
                    }
                }
                status
            }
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

/// Write a TSV row with escaped control characters so client-supplied paths
/// and action names cannot break the sidecar's row structure.
fn write_manifest_row(manifest: &mut flate2::write::GzEncoder<Vec<u8>>, cells: &[String]) {
    let mut padded = cells.to_vec();
    padded.resize(19, String::new());
    let row = padded
        .iter()
        .map(|cell| {
            cell.replace('\\', "\\\\")
                .replace('\t', "\\t")
                .replace('\r', "\\r")
                .replace('\n', "\\n")
        })
        .collect::<Vec<_>>()
        .join("\t");
    writeln!(manifest, "{row}").unwrap();
}

/// Append every models.pck directory row to the compressed manifest. This
/// captures the names, exact offsets and stored/unpacked lengths needed to
/// inspect a large archive without uploading or copying the archive itself.
fn append_archive_manifest(
    out: &mut String,
    manifest: &mut flate2::write::GzEncoder<Vec<u8>>,
    selected: &Path,
    archive: &super::archive::Archive,
) {
    let info = archive.diagnostic_archive_info();
    let version = info
        .version
        .map(|value| format!("0x{value:08x}"))
        .unwrap_or_else(|| "unknown".to_owned());
    writeln!(
        out,
        "models.pck: revision={version}; logical bytes={}; storage={}; directory members={}",
        info.logical_size,
        if info.is_split {
            format!("split across {} piece(s)", info.part_sizes.len())
        } else {
            "single file".to_owned()
        },
        archive.diagnostic_entries().len()
    )
    .unwrap();
    for (name, size) in &info.part_sizes {
        writeln!(out, "  package piece: {name} ({size} bytes)").unwrap();
    }

    let mut normalized_counts = HashMap::<String, usize>::new();
    for entry in archive.diagnostic_entries() {
        let normalized = entry.name.replace('\\', "/").to_lowercase();
        *normalized_counts.entry(normalized).or_default() += 1;
    }
    let collision_paths = normalized_counts
        .values()
        .filter(|count| **count > 1)
        .count();
    writeln!(
        out,
        "Archive normalized-path collisions: {collision_paths} path(s); full original names and duplicate counts are in the sidecar."
    )
    .unwrap();

    let mut folder_inventory =
        std::collections::BTreeMap::<String, std::collections::BTreeMap<String, usize>>::new();
    for entry in archive.diagnostic_entries() {
        let normalized = entry.name.replace('\\', "/");
        let mut parts = normalized.split('/');
        if parts.next() != Some("models")
            || parts.next() != Some("players")
            || parts.next() != Some("形象")
        {
            continue;
        }
        let Some(folder) = parts.next() else {
            continue;
        };
        if folder.is_empty() {
            continue;
        }
        let extension = Path::new(&entry.name)
            .extension()
            .and_then(|value| value.to_str())
            .unwrap_or("(none)")
            .to_ascii_lowercase();
        *folder_inventory
            .entry(folder.to_owned())
            .or_default()
            .entry(extension)
            .or_default() += 1;
    }
    if folder_inventory.is_empty() {
        writeln!(
            out,
            "Archive character-folder inventory: no models/players/形象 members."
        )
        .unwrap();
    } else {
        writeln!(
            out,
            "Archive character-folder inventory ({} folders; extension counts):",
            folder_inventory.len()
        )
        .unwrap();
        for (folder, extensions) in folder_inventory.iter().take(MAX_CHARACTER_FOLDER_EXAMPLES) {
            let summary = ["ecm", "ski", "bon", "smd", "stck", "dds", "tga"]
                .iter()
                .filter_map(|extension| {
                    extensions
                        .get(*extension)
                        .map(|count| format!(".{extension}={count}"))
                })
                .collect::<Vec<_>>();
            writeln!(
                out,
                "  {folder}: {}",
                if summary.is_empty() {
                    "no recognized rig/texture extensions".to_owned()
                } else {
                    summary.join(", ")
                }
            )
            .unwrap();
        }
        if folder_inventory.len() > MAX_CHARACTER_FOLDER_EXAMPLES {
            writeln!(
                out,
                "  … {} additional character folder(s) are fully listed in the sidecar.",
                folder_inventory.len() - MAX_CHARACTER_FOLDER_EXAMPLES
            )
            .unwrap();
        }
    }

    for entry in archive.diagnostic_entries() {
        let normalized = entry.name.replace('\\', "/").to_lowercase();
        let extension = Path::new(&entry.name)
            .extension()
            .and_then(|value| value.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let duplicate_count = normalized_counts.get(&normalized).copied().unwrap_or(1);
        write_manifest_row(
            manifest,
            &[
                "MEMBER".to_owned(),
                selected.display().to_string(),
                entry.name.clone(),
                entry.offset.to_string(),
                entry.compressed.to_string(),
                entry.size.to_string(),
                extension,
                duplicate_count.to_string(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
            ],
        );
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
    use crate::modules::walker::archive::Archive;

    #[test]
    fn diagnostics_only_probe_client_declared_classes_when_table_is_readable() {
        let early = (0..8).collect::<Vec<u32>>();
        let middle = (0..10).collect::<Vec<u32>>();
        let current = (0..12).collect::<Vec<u32>>();

        let early_targets = diagnostic_rig_targets(&early);
        assert_eq!(early_targets.len(), 14);
        assert!(early_targets.iter().all(|(class, _)| class.index() < 8));

        let middle_targets = diagnostic_rig_targets(&middle);
        assert_eq!(middle_targets.len(), 18);
        assert!(middle_targets.iter().all(|(class, _)| class.index() < 10));

        assert_eq!(diagnostic_rig_targets(&current).len(), 22);
    }

    #[test]
    fn diagnostics_probe_mapped_legacy_classes_when_table_is_unavailable() {
        assert_eq!(diagnostic_rig_targets(&[]).len(), 29);
    }

    #[test]
    fn skin_compatibility_uses_the_renderer_v9_name_remap_and_model_slot() {
        let skeleton = crate::skeleton::Skeleton {
            asset_generation: crate::skeleton::next_asset_generation(),
            version: 6,
            start: 0,
            end: 1,
            fps: 30,
            bones: vec![
                crate::skeleton::Bone {
                    name: "spine".to_owned(),
                    flags: 0,
                    parent: -1,
                    first_joint: 0,
                    relative: [0.0; 16],
                    initial: [0.0; 16],
                    children: Vec::new(),
                },
                crate::skeleton::Bone {
                    name: "root".to_owned(),
                    flags: 0,
                    parent: -1,
                    first_joint: 0,
                    relative: [0.0; 16],
                    initial: [0.0; 16],
                    children: Vec::new(),
                },
            ],
            joints: Vec::new(),
            hooks: Vec::new(),
            embedded_tracks: Vec::new(),
        };
        let skin = crate::skin::Skin {
            version: 9,
            bones: vec!["root".to_owned(), "spine".to_owned()],
            textures: Vec::new(),
            materials: Vec::new(),
            meshes: vec![
                crate::skin::Mesh {
                    name: "weighted".to_owned(),
                    rigid_bone: None,
                    texture: -1,
                    material: -1,
                    vertices: vec![crate::skin::Vertex {
                        position: [0.0; 3],
                        weights: [1.0, 0.0, 0.0, 0.0],
                        joints: [0, 0, 0, 0],
                        normal: [0.0; 3],
                        uv: [0.0; 2],
                    }],
                    indices: Vec::new(),
                },
                crate::skin::Mesh {
                    name: "rigid-model-slot".to_owned(),
                    rigid_bone: Some(2),
                    texture: -1,
                    material: -1,
                    vertices: Vec::new(),
                    indices: Vec::new(),
                },
            ],
        };
        let result = compare_skin_to_skeleton(&skin, &skeleton, None);
        assert!(result.compatible, "{}", result.summary);
        assert!(result.summary.contains("palette=name-remapped"));
        assert!(result.summary.contains("invalid_rigid_bones=0"));
        assert!(result.summary.contains("weighted_joint_oob=0"));
    }

    #[test]
    fn skin_compatibility_reports_missing_names_and_bad_active_indices() {
        let skeleton = crate::skeleton::Skeleton {
            asset_generation: crate::skeleton::next_asset_generation(),
            version: 6,
            start: 0,
            end: 1,
            fps: 30,
            bones: vec![crate::skeleton::Bone {
                name: "root".to_owned(),
                flags: 0,
                parent: -1,
                first_joint: 0,
                relative: [0.0; 16],
                initial: [0.0; 16],
                children: Vec::new(),
            }],
            joints: Vec::new(),
            hooks: Vec::new(),
            embedded_tracks: Vec::new(),
        };
        let skin = crate::skin::Skin {
            version: 9,
            bones: vec!["root".to_owned(), "missing-bone".to_owned()],
            textures: Vec::new(),
            materials: Vec::new(),
            meshes: vec![
                crate::skin::Mesh {
                    name: "weighted-out-of-range".to_owned(),
                    rigid_bone: None,
                    texture: -1,
                    material: -1,
                    vertices: vec![crate::skin::Vertex {
                        position: [0.0; 3],
                        weights: [1.0, 0.0, 0.0, 0.0],
                        joints: [3, 0, 0, 0],
                        normal: [0.0; 3],
                        uv: [0.0; 2],
                    }],
                    indices: Vec::new(),
                },
                crate::skin::Mesh {
                    name: "rigid-out-of-range".to_owned(),
                    rigid_bone: Some(4),
                    texture: -1,
                    material: -1,
                    vertices: Vec::new(),
                    indices: Vec::new(),
                },
            ],
        };
        let result = compare_skin_to_skeleton(&skin, &skeleton, None);
        assert!(!result.compatible);
        assert!(result.summary.contains("unresolved-name-remap"));
        assert!(result.summary.contains("missing_bone_names=missing-bone"));
        assert!(result.summary.contains("weighted_joint_oob=1"));
        assert!(result.summary.contains("invalid_rigid_bones=1"));
    }

    #[test]
    fn nested_element_folder_is_found_when_world_maps_are_absent() {
        let root =
            std::env::temp_dir().join(format!("pwe-walker-diagnostics-{}", std::process::id()));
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
        let report = build_report(&folders, |_, _, _, _, _| {});
        assert!(report.text.contains("CLIENT 1"));
        assert!(report.text.contains("CLIENT 12"));
        assert!(report
            .text
            .contains("2 additional selected folder(s) were skipped"));
        assert!(!report.text.contains("CLIENT 13"));
        assert_eq!(report.summaries.len(), MAX_CLIENTS);
    }

    #[test]
    fn report_progress_advances_for_each_client_and_reaches_completion() {
        let folders = vec![
            PathBuf::from("walker-progress-client-a"),
            PathBuf::from("walker-progress-client-b"),
        ];
        let mut events = Vec::new();
        let report = build_report(&folders, |index, total, fraction, name, phase| {
            events.push((index, total, fraction, name.to_owned(), phase.to_owned()));
        });

        assert_eq!(report.summaries.len(), 2);
        assert!(events.iter().any(|event| {
            event.0 == 0 && event.1 == 2 && event.3 == "walker-progress-client-a"
        }));
        assert!(events.iter().any(|event| {
            event.0 == 1 && event.1 == 2 && event.3 == "walker-progress-client-b"
        }));
        assert!(events.iter().any(|event| {
            event.0 == 0 && event.2 >= 0.28 && event.4.starts_with("Opening Walker archives")
        }));
        assert!(events
            .iter()
            .any(|event| { event.0 == 1 && event.4 == "Detecting executable and client data" }));
        assert_eq!(events.last().map(|event| event.2), Some(1.0));
        assert_eq!(
            events.last().map(|event| event.4.as_str()),
            Some("Client complete")
        );
    }

    #[test]
    fn model_manifest_is_a_gzip_tsv_with_archive_and_track_columns() {
        let report = build_report(&[PathBuf::from("unavailable-client")], |_, _, _, _, _| {});
        let mut decoder = flate2::read::GzDecoder::new(report.model_manifest.as_slice());
        let mut contents = String::new();
        std::io::Read::read_to_string(&mut decoder, &mut contents).unwrap();
        assert!(contents
            .starts_with("record_type\tclient\tarchive_member\tarchive_offset\tcompressed_bytes"));
        assert!(report.text.contains(MANIFEST_NAME));

        let mut forensic_decoder = flate2::read::GzDecoder::new(report.model_forensics.as_slice());
        let mut forensic_contents = String::new();
        std::io::Read::read_to_string(&mut forensic_decoder, &mut forensic_contents).unwrap();
        assert!(forensic_contents
            .starts_with("record_type\tclient\tclass\tgender\tmodel_path\taction_index"));
        assert!(report.text.contains(FORENSICS_NAME));
    }

    #[test]
    fn compact_report_text_is_single_line_and_bounded() {
        let value = compact("first line\nsecond line\nthird line", 24);
        assert!(!value.contains('\n'));
        assert!(value.chars().count() <= 25);
    }

    /// Print what a client's supplemental `models2.pck` archive holds, so the
    /// later-version split archives can be judged from their own directory
    /// instead of assumed to duplicate `models.pck`.
    #[test]
    #[ignore = "reads the staged client corpus; run with --ignored"]
    fn probe_models2_archive_inventory() {
        let root = std::env::var_os("PWE_WALKER_CORPUS")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("U:\\PW"));
        if !root.is_dir() {
            crate::pck::corpus_file_absent(&root);
            return;
        }
        let mut clients = fs::read_dir(&root)
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.is_dir())
            .collect::<Vec<_>>();
        clients.sort();
        if let Ok(only) = std::env::var("PWE_WALKER_CORPUS_ONLY") {
            clients.retain(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.contains(&only))
            });
        }
        for client in &clients {
            let element = client.join("element");
            let path = element.join("models2.pck");
            if !path.is_file() {
                eprintln!("MODELS2 {}: absent", client.display());
                continue;
            }
            match Archive::open_optional(&path, &element) {
                Ok(archive) => {
                    let entries = archive.diagnostic_entries();
                    let players = entries
                        .iter()
                        .filter(|entry| entry.name.starts_with("models/players/"))
                        .count();
                    let stck = entries
                        .iter()
                        .filter(|entry| entry.name.ends_with(".stck"))
                        .count();
                    let fashion = entries
                        .iter()
                        .filter(|entry| entry.name.contains("时装动作_天使"))
                        .count();
                    let tcks_man = entries
                        .iter()
                        .filter(|entry| entry.name.contains("tcks_武侠男"))
                        .count();
                    eprintln!(
                        "MODELS2 {}: revision={:?} members={} players={} stck={} fashion_angel={} tcks_wuxiaman={}\n  first={:?}",
                        client.display(),
                        archive.diagnostic_archive_info().version,
                        entries.len(),
                        players,
                        stck,
                        fashion,
                        tcks_man,
                        entries.first().map(|entry| entry.name.as_str()),
                    );
                    for entry in entries
                        .iter()
                        .filter(|entry| {
                            entry.name.contains("时装动作_天使")
                                || entry.name.contains("tcks_武侠女/ex_ok")
                        })
                        .take(10)
                    {
                        eprintln!("  sample: {}", entry.name);
                    }
                }
                Err(error) => eprintln!("MODELS2 {}: read error {error}", client.display()),
            }
        }
    }

    /// Describe the HD (`通用高模`) tree of `models2.pck`, so the SD/HD switch
    /// can be built from the layout the client actually ships.
    #[test]
    #[ignore = "reads the staged client corpus; run with --ignored"]
    fn probe_hd_models2_tree() {
        let root = std::env::var_os("PWE_WALKER_CORPUS")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("U:\\PW"));
        if !root.is_dir() {
            crate::pck::corpus_file_absent(&root);
            return;
        }
        let mut clients = fs::read_dir(&root)
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.is_dir())
            .collect::<Vec<_>>();
        clients.sort();
        if let Ok(only) = std::env::var("PWE_WALKER_CORPUS_ONLY") {
            clients.retain(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.contains(&only))
            });
        }
        for client in &clients {
            let element = client.join("element");
            let path = element.join("models2.pck");
            if !path.is_file() {
                continue;
            }
            let Ok(archive) = Archive::open_optional(&path, &element) else {
                continue;
            };
            let entries = archive.diagnostic_entries();
            let hd: Vec<_> = entries
                .iter()
                .filter(|entry| entry.name.contains("通用高模"))
                .collect();
            eprintln!(
                "HD {}: members={} hd={}",
                client.display(),
                entries.len(),
                hd.len()
            );
            let mut dirs = std::collections::BTreeMap::<String, usize>::new();
            for entry in &hd {
                if let Some(rest) = entry.name.split("通用高模/").nth(1) {
                    let folder = rest.split('/').next().unwrap_or("");
                    *dirs.entry(folder.to_owned()).or_default() += 1;
                }
            }
            let mut roots = std::collections::BTreeMap::<String, usize>::new();
            for entry in entries {
                let trimmed = entry.name.strip_prefix("models2/").unwrap_or(&entry.name);
                let folder = trimmed.split('/').next().unwrap_or("");
                *roots.entry(folder.to_owned()).or_default() += 1;
            }
            eprintln!("  models2 roots: {roots:?}");
            let mut player_dirs = std::collections::BTreeMap::<String, usize>::new();
            for entry in entries {
                if let Some(rest) = entry.name.strip_prefix("models2/players/") {
                    let folder = rest.split('/').next().unwrap_or("");
                    *player_dirs.entry(folder.to_owned()).or_default() += 1;
                }
            }
            eprintln!("  models2 players dirs: {player_dirs:?}");
            let mut equip_dirs = std::collections::BTreeMap::<String, usize>::new();
            for entry in entries {
                if let Some(rest) = entry.name.strip_prefix("models2/players/装备/") {
                    let folder = rest.split('/').next().unwrap_or("");
                    *equip_dirs.entry(folder.to_owned()).or_default() += 1;
                }
            }
            eprintln!("  models2 装备 dirs: {equip_dirs:?}");
            for root in [
                "装备/通用高模/男",
                "装备/男",
                "装备/新男",
                "装备/通用高模/女",
            ] {
                let prefix = format!("models2/players/{root}/");
                let mut subs = std::collections::BTreeSet::new();
                for entry in entries {
                    if let Some(rest) = entry.name.strip_prefix(&prefix) {
                        subs.insert(rest.split('/').next().unwrap_or("").to_owned());
                    }
                }
                let names: Vec<_> = subs.iter().take(45).cloned().collect();
                eprintln!("  subdirs {root} ({}): {names:?}", subs.len());
            }
            for entry in entries {
                if entry.name.contains("默认") && entry.name.contains("装备") {
                    eprintln!("  default {}", entry.name);
                }
            }
            let mut equip_listed = 0;
            for entry in entries {
                if entry.name.starts_with("models2/players/装备/") && entry.name.ends_with(".ski")
                {
                    eprintln!("  equip {}", entry.name);
                    equip_listed += 1;
                    if equip_listed >= 12 {
                        break;
                    }
                }
            }
            for folder in ["男", "女", "女通用头", "女捏脸头", "通用配饰"] {
                let prefix = format!("通用高模/{folder}/");
                let mut listed = 0;
                for entry in &hd {
                    if entry.name.contains(&prefix) && entry.name.ends_with(".ecm")
                        || entry.name.contains(&prefix)
                            && entry.name.ends_with(".ski")
                            && !entry.name.contains("/textures/")
                    {
                        eprintln!("  shared {}", entry.name);
                        listed += 1;
                        if listed >= 15 {
                            break;
                        }
                    }
                }
            }
            for (folder, count) in &dirs {
                eprintln!("  dir {folder} ({count})");
            }
            let wanted = [
                "武侠男",
                "武侠女",
                "男",
                "女",
                "女通用头",
                "女捏脸头",
                "通用配饰",
                "神机女",
                "羽锋男",
                "妖猴男",
            ];
            for folder in wanted {
                let prefix = format!("通用高模/{folder}/");
                let mut listed = 0;
                for entry in &hd {
                    let Some(rest) = entry.name.split(&prefix).nth(1) else {
                        continue;
                    };
                    if rest.contains('/') {
                        continue;
                    }
                    eprintln!("  {folder}/ {rest} ({} bytes)", entry.size);
                    listed += 1;
                    if listed >= 40 {
                        break;
                    }
                }
            }
            for folder in ["神机女", "武侠男"] {
                let prefix = format!("通用高模/{folder}/");
                let mut listed = 0;
                for entry in &hd {
                    if !entry.name.contains(&prefix) {
                        continue;
                    }
                    eprintln!("  tree {}", entry.name);
                    listed += 1;
                    if listed >= 80 {
                        break;
                    }
                }
            }
            let names: std::collections::BTreeSet<String> =
                entries.iter().map(|entry| entry.name.clone()).collect();
            for folder in dirs.keys() {
                let body = format!("models2/players/形象/通用高模/{folder}/躯干/{folder}.ecm");
                if !names.contains(&body) {
                    continue;
                }
                let skin = format!("models2/players/形象/通用高模/{folder}/躯干/{folder}.ski");
                let head = format!("models2/players/形象/通用高模/{folder}/头简化/头简化.ski");
                let parsed = crate::model_asset::ModelAsset::load_without_skins_with(&body, |p| {
                    archive.read(p)
                });
                match parsed {
                    Ok(model) => {
                        eprintln!(
                            "  rig {folder}: bones={} actions={} skin={} head={} skeleton={:?} skins={:?} tracks={:?}",
                            model.skeleton.bones.len(),
                            model.model.actions.len(),
                            names.contains(&skin),
                            names.contains(&head),
                            model.model.skeleton,
                            model.model.skins,
                            model.model.track_directory,
                        );
                        for action in model.model.actions.iter().take(3) {
                            eprintln!("    action {:?} track={:?}", action.name, action.track_file);
                        }
                    }
                    Err(error) => eprintln!("  rig {folder}: PARSE ERROR {error}"),
                }
            }
            // Parse one HD rig and one HD skin to prove the tree is readable.
            if let Some(ecm) = hd.iter().find(|entry| entry.name.ends_with(".ecm")) {
                match crate::model_asset::ModelAsset::load_without_skins_with(&ecm.name, |p| {
                    archive.read(p)
                }) {
                    Ok(model) => eprintln!(
                        "  parse {}: bones={} actions={}",
                        ecm.name,
                        model.skeleton.bones.len(),
                        model.model.actions.len()
                    ),
                    Err(error) => eprintln!("  parse error {}: {error}", ecm.name),
                }
            }
            if let Some(ski) = hd.iter().find(|entry| entry.name.ends_with(".ski")) {
                eprintln!(
                    "  skin {}: {} bytes readable={}",
                    ski.name,
                    ski.size,
                    archive.read(&ski.name).is_ok()
                );
            }
        }
    }

    /// Compare HD skin joints with the HD rig skeleton, and check which
    /// `models2` equipment root actually matches the HD rig.
    #[test]
    #[ignore = "reads the staged client corpus; run with --ignored"]
    fn probe_hd_skin_joint_compatibility() {
        let root = std::env::var_os("PWE_WALKER_CORPUS")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("U:\\PW"));
        if !root.is_dir() {
            crate::pck::corpus_file_absent(&root);
            return;
        }
        let mut clients = fs::read_dir(&root)
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.is_dir())
            .collect::<Vec<_>>();
        clients.sort();
        if let Ok(only) = std::env::var("PWE_WALKER_CORPUS_ONLY") {
            clients.retain(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.contains(&only))
            });
        }
        for client in &clients {
            let element = client.join("element");
            if !element.join("models2.pck").is_file() {
                continue;
            }
            let Ok(archive) = Archive::open_optional(&element.join("models2.pck"), &element) else {
                continue;
            };
            let entries = archive.diagnostic_entries();
            let names: std::collections::BTreeSet<String> =
                entries.iter().map(|entry| entry.name.clone()).collect();
            eprintln!("HDJOINTS {}", client.display());
            for (folder, gender, owner) in [
                ("武侠男", "男", "武侠男"),
                ("武侠女", "女", "武侠女"),
                ("神机女", "女", "神机女"),
                ("羽锋男", "男", "羽锋男"),
                ("妖猴男", "男", "妖猴男"),
            ] {
                let body = format!("models2/players/形象/通用高模/{folder}/躯干/{folder}.ecm");
                if !names.contains(&body) {
                    continue;
                }
                let Ok(model) =
                    crate::model_asset::ModelAsset::load_without_skins_with(&body, |p| {
                        archive.read(p)
                    })
                else {
                    continue;
                };
                let bones: std::collections::BTreeSet<&str> = model
                    .skeleton
                    .bones
                    .iter()
                    .map(|b| b.name.as_str())
                    .collect();
                for candidate in [
                    format!("models2/players/形象/通用高模/{folder}/躯干/{folder}简化.ski"),
                    format!("models2/players/形象/通用高模/{folder}/躯干/{folder}.ski"),
                    format!("models2/players/形象/通用高模/{folder}/头简化/头简化.ski"),
                    format!("models2/players/装备/{gender}/默认上衣/{owner}默认上衣一级.ski"),
                    format!(
                        "models2/players/装备/通用高模/{gender}/默认上衣/{owner}默认上衣一级.ski"
                    ),
                    format!("models2/players/装备/{gender}/玄黄履/男通用玄黄履一级.ski"),
                    "models2/players/装备/通用高模/男/白银套装男上衣/男通用白银套装男上衣一级.ski"
                        .to_owned(),
                ] {
                    if !names.contains(&candidate) {
                        eprintln!("  missing {candidate}");
                        continue;
                    }
                    match archive
                        .read(&candidate)
                        .map(|bytes| crate::skin::Skin::parse(&bytes))
                    {
                        Ok(Ok(skin)) => {
                            let missing: Vec<_> = skin
                                .bones
                                .iter()
                                .filter(|bone| !bones.contains(bone.as_str()))
                                .take(4)
                                .cloned()
                                .collect();
                            eprintln!(
                                "  ok {}: joints={} meshes={} missing={}/{} {:?}",
                                candidate.rsplit('/').next().unwrap_or(&candidate),
                                skin.bones.len(),
                                skin.meshes.len(),
                                skin.bones
                                    .iter()
                                    .filter(|bone| !bones.contains(bone.as_str()))
                                    .count(),
                                skin.bones.len(),
                                missing
                            );
                        }
                        Ok(Err(error)) => eprintln!("  parse error {candidate}: {error}"),
                        Err(error) => eprintln!("  read error {candidate}: {error}"),
                    }
                }
            }
        }
    }

    /// Read a scenery model from the last piece of a split `litmodels.pck`.
    ///
    /// Later clients store `litmodels` as `.pck` + `.pkx` (+ `.pkx1`) pieces, so
    /// a reader that opens only the first file cannot reach anything past the
    /// 2 GiB split point. The last directory member proves the whole package is
    /// readable.
    #[test]
    #[ignore = "reads the staged client corpus; run with --ignored"]
    fn probe_split_litmodels_reads_last_piece() {
        let root = std::env::var_os("PWE_WALKER_CORPUS")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("U:\\PW"));
        if !root.is_dir() {
            crate::pck::corpus_file_absent(&root);
            return;
        }
        let mut clients = fs::read_dir(&root)
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.is_dir())
            .collect::<Vec<_>>();
        clients.sort();
        if let Ok(only) = std::env::var("PWE_WALKER_CORPUS_ONLY") {
            clients.retain(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.contains(&only))
            });
        }
        for client in &clients {
            let element = client.join("element");
            let path = element.join("litmodels.pck");
            if !path.is_file() {
                eprintln!("LITMODELS {}: absent", client.display());
                continue;
            }
            let mut package = match crate::pck::Package::open(&path) {
                Ok(package) => package,
                Err(error) => {
                    eprintln!("LITMODELS {}: open error {error}", client.display());
                    continue;
                }
            };
            let pieces = package.part_list().len();
            let split = package.is_split();
            let directory = match package.directory() {
                Ok(directory) => directory,
                Err(error) => {
                    eprintln!("LITMODELS {}: directory error {error}", client.display());
                    continue;
                }
            };
            let Some(last) = directory
                .iter()
                .filter(|entry| entry.name.ends_with(".bmd"))
                .next_back()
            else {
                eprintln!("LITMODELS {}: no .bmd members", client.display());
                continue;
            };
            let bytes = package.read(last).expect("last litmodels entry must read");
            let parsed = crate::bmd::Model::parse(&bytes);
            eprintln!(
                "LITMODELS {}: pieces={pieces} split={split} members={} last={} bytes={} parse={}",
                client.display(),
                directory.len(),
                last.name,
                bytes.len(),
                match &parsed {
                    Ok(model) => format!(
                        "ok ({} brushes, {} meshes)",
                        model.collision.len(),
                        model.meshes.len()
                    ),
                    Err(error) => format!("FAIL {error}"),
                }
            );
            assert!(parsed.is_ok(), "{}: {}", last.name, parsed.err().unwrap());
        }
    }

    /// Inventory the body, head and face asset names of the later-class
    /// character folders, so their class mappings can be written from the
    /// client's own files instead of guessed folder spellings.
    #[test]
    #[ignore = "prints archive inventory; run with --ignored"]
    fn probe_later_class_character_folders() {
        let root = std::env::var_os("PWE_WALKER_CORPUS")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("U:\\PW"));
        if !root.is_dir() {
            crate::pck::corpus_file_absent(&root);
            return;
        }
        let mut clients = fs::read_dir(&root)
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.is_dir())
            .collect::<Vec<_>>();
        clients.sort();
        if let Ok(only) = std::env::var("PWE_WALKER_CORPUS_ONLY") {
            clients.retain(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.contains(&only))
            });
        }
        let folders = [
            "神机女",
            "羽锋男",
            "妖猴男",
            "琴剑女",
            "琴剑男",
            "血灵女",
            "血灵男",
        ];
        for client in &clients {
            let element = client.join("element");
            let archive = match Archive::open(&element) {
                Ok(archive) => archive,
                Err(error) => {
                    eprintln!("LATER {}: {error}", client.display());
                    continue;
                }
            };
            let mut prefixes = Vec::new();
            for entry in archive.diagnostic_entries() {
                if !entry.name.starts_with("models/face/") {
                    continue;
                }
                if let Some(stem) = entry.name.strip_prefix("models/face/") {
                    if let Some(stem) = stem.split('/').next() {
                        if !prefixes.iter().any(|known| known == stem) {
                            prefixes.push(stem.to_owned());
                        }
                    }
                }
            }
            let keywords = ["神机", "羽锋", "妖猴", "琴剑", "血灵"];
            prefixes.retain(|stem| keywords.iter().any(|keyword| stem.contains(keyword)));
            eprintln!("LATER {}: face stems {:?}", client.display(), prefixes);
            for folder in folders {
                let mut body = Vec::new();
                let mut head = Vec::new();
                for entry in archive.diagnostic_entries() {
                    let Some(rest) = entry.name.strip_prefix("models/players/形象/") else {
                        continue;
                    };
                    let Some((name, tail)) = rest.split_once('/') else {
                        continue;
                    };
                    if name != folder {
                        continue;
                    }
                    if !(tail.ends_with(".ecm") || tail.ends_with(".ski") || tail.ends_with(".bon"))
                    {
                        continue;
                    }
                    if tail.starts_with("躯干/") {
                        body.push(tail.to_owned());
                    } else if tail.starts_with("头/") {
                        head.push(tail.to_owned());
                    }
                }
                if body.is_empty() && head.is_empty() {
                    continue;
                }
                eprintln!(
                    "LATER {} {folder}: body={:?} head={:?}",
                    client.display(),
                    body,
                    head
                );
            }
        }
    }

    /// Headless Walker read pass over a staged client corpus.
    ///
    /// Point `PWE_WALKER_CORPUS` at a directory that holds one folder per
    /// client (each with an `element/` folder, like `U:\PW`). The test runs the
    /// same report builder the Diagnostics button uses, so every archive and
    /// every mapped character rig is opened and parsed exactly as the
    /// application does. A client whose archives are missing or whose present
    /// asset cannot be parsed fails the test; an authored-absent clip does not.
    ///
    /// The full text report lands in `PWE_WALKER_CORPUS_OUT` (default: the
    /// system temp directory) so a run can be inspected without the GUI.
    #[test]
    #[ignore = "reads the staged client corpus; run with --ignored"]
    fn walker_client_corpus_reads_every_required_file() {
        let root = std::env::var_os("PWE_WALKER_CORPUS")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("U:\\PW"));
        if !root.is_dir() {
            crate::pck::corpus_file_absent(&root);
            return;
        }
        let out_dir = std::env::var_os("PWE_WALKER_CORPUS_OUT")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        fs::create_dir_all(&out_dir).unwrap();

        let mut clients = fs::read_dir(&root)
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.is_dir())
            .collect::<Vec<_>>();
        clients.sort();
        if let Ok(only) = std::env::var("PWE_WALKER_CORPUS_ONLY") {
            clients.retain(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.contains(&only))
            });
        }
        let limit = std::env::var("PWE_WALKER_CORPUS_LIMIT")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(usize::MAX);
        clients.truncate(limit);
        assert!(
            !clients.is_empty(),
            "{} holds no client folders",
            root.display()
        );

        let mut report = String::new();
        let mut manifest =
            flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        let mut forensics = ModelForensics::new();
        let mut totals = (0usize, 0usize, 0usize, 0usize);
        for client in &clients {
            let name = client
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("client")
                .to_owned();
            let mut section = String::new();
            let summary = append_client_report(
                &mut section,
                client,
                &mut |_, _| {},
                &mut manifest,
                &mut forensics,
            );
            fs::write(out_dir.join(format!("{name}.txt")), &section).unwrap();

            assert!(
                !section.contains("Walker archives unavailable"),
                "{name}: {summary}\n{}",
                compact(&section, 4000)
            );
            assert!(
                section.contains("models.pck: revision="),
                "{name}: models.pck directory was not read\n{}",
                compact(&section, 4000)
            );
            assert!(
                !section.contains("parse error:"),
                "{name}: a present asset failed to parse\n{}",
                compact(&section, 8000)
            );
            assert!(
                !section.contains("could not be read"),
                "{name}: a present file could not be read\n{}",
                compact(&section, 8000)
            );
            assert!(
                !section.contains("model draw preparation: FAIL"),
                "{name}: a mapped rig failed to prepare for drawing\n{}",
                compact(&section, 8000)
            );

            let rigs = section.matches("  parsed rig: BON bones=").count();
            let actions = section
                .lines()
                .filter_map(|line| {
                    let rest = line.trim().strip_prefix("SMD: v")?;
                    let totals = rest.split_once("actions=")?.1;
                    totals.split_once(',').map(|(value, _)| value)
                })
                .filter_map(|value| value.trim().parse::<usize>().ok())
                .sum::<usize>();
            let missing = section
                .lines()
                .filter_map(|line| {
                    let rest = line.trim().strip_prefix("SMD: v")?;
                    let tail = rest.rsplit_once("missing/invalid=")?.1;
                    tail.trim().parse::<usize>().ok()
                })
                .sum::<usize>();
            let models2 = Archive::open_optional(
                &client.join("element/models2.pck"),
                &client.join("element"),
            )
            .map(|archive| archive.diagnostic_entries().len())
            .unwrap_or(0);
            totals.0 += rigs;
            totals.1 += actions;
            totals.2 += missing;
            totals.3 += models2.min(1);
            eprintln!(
                "WALKER CORPUS {name}: {summary}\n  rigs={rigs} actions={actions} missing/invalid={missing} models2 members={models2}"
            );
            report.push_str(&section);
        }
        fs::write(out_dir.join("Walker-Client-Diagnostics.txt"), &report).unwrap();
        eprintln!(
            "WALKER CORPUS TOTAL: clients={} rigs={} actions={} missing/invalid={} clients_with_models2={}; report in {}",
            clients.len(),
            totals.0,
            totals.1,
            totals.2,
            totals.3,
            out_dir.join("Walker-Client-Diagnostics.txt").display()
        );
    }

    /// Report which default armor SKI paths exist, plus the lowest level-1
    /// armor records per slot, to explain empty starter equipment.
    #[test]
    #[ignore = "prints archive inventory; run with --ignored"]
    fn probe_starter_armor_inventory() {
        use crate::modules::designer::catalog::{ArmorSlot, Class, Gender};

        let root = std::env::var_os("PWE_WALKER_CORPUS")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("U:\\PW"));
        if !root.is_dir() {
            crate::pck::corpus_file_absent(&root);
            return;
        }
        let mut clients = fs::read_dir(&root)
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.is_dir())
            .collect::<Vec<_>>();
        clients.sort();
        if let Ok(only) = std::env::var("PWE_WALKER_CORPUS_ONLY") {
            clients.retain(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.contains(&only))
            });
        }
        for client in &clients {
            let element = client.join("element");
            let Ok(mut assets) = Assets::open(&element) else {
                continue;
            };
            let name = client
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("client");
            let mut lines = Vec::new();
            for slot in [
                ArmorSlot::Upper,
                ArmorSlot::Wrist,
                ArmorSlot::Lower,
                ArmorSlot::Foot,
            ] {
                let path = Class::Blademaster
                    .default_armor_skin(Gender::Male, slot)
                    .unwrap_or_default();
                let found = assets.contains(&path);
                let parsed = assets
                    .read(&path)
                    .ok()
                    .and_then(|bytes| crate::skin::Skin::parse(&bytes).ok())
                    .map(|skin| format!("parse ok meshes={}", skin.meshes.len()))
                    .unwrap_or_else(|| "no parse".to_owned());
                lines.push(format!("{slot:?} {path} exists={found} {parsed}"));
            }
            // Where do this client's armor SKIs live: models.pck or models2.pck?
            for (label, archive) in [("models", &assets.models), ("models2", &assets.models2)] {
                let mut samples = Vec::new();
                for entry in archive.diagnostic_entries() {
                    if entry.name.ends_with(".ski")
                        && (entry.name.contains("默认上衣")
                            || entry.name.contains("守护战甲")
                            || entry.name.contains("软皮战铠"))
                    {
                        samples.push(entry.name.clone());
                        if samples.len() >= 6 {
                            break;
                        }
                    }
                }
                eprintln!("  {label} armor samples: {samples:?}");
            }
            // First catalogue candidates actually available for this class.
            let mut candidates = Vec::new();
            for item in assets
                .catalog
                .starter_armors_for_class(Class::Blademaster, ArmorSlot::Upper)
                .take(5)
            {
                let path = Class::Blademaster.equipment_skin(Gender::Male, &item.realname, 0);
                candidates.push(format!(
                    "id={} realname={:?} level={} item_level={} skin_exists={} ",
                    item.id,
                    item.realname,
                    item.required_level,
                    item.item_level,
                    assets.contains(&path)
                ));
            }
            for class_id in [12u32, 13, 14, 15, 16] {
                let mut best = Vec::new();
                for item in assets.catalog.weapons.iter().filter(|item| {
                    crate::modules::designer::catalog::class_mask_allows_id(
                        item.class_mask,
                        class_id,
                    )
                }) {
                    best.push((item.required_level, item.item_level, item.id));
                }
                best.sort_unstable();
                eprintln!(
                    "  class {class_id} weapons-matching={} lowest={:?}",
                    best.len(),
                    &best[..best.len().min(3)]
                );
            }
            let probes = assets
                .catalog
                .weapons
                .iter()
                .filter(|item| {
                    item.required_level == 1
                        && item.item_level <= 1
                        && crate::modules::designer::catalog::class_mask_allows_id(
                            item.class_mask,
                            13,
                        )
                })
                .take(4)
                .cloned()
                .collect::<Vec<_>>();
            for item in &probes {
                let model = item.right_model.clone();
                let exists = assets.contains(&model);
                let moved = model
                    .strip_prefix("models/")
                    .map(|rest| format!("models2/{rest}"))
                    .filter(|path| assets.contains(path));
                let loaded = crate::model_asset::ModelAsset::load_with(&model, |p| assets.read(p));
                eprintln!(
                    "  class13 weapon id={} item_level={} model={model} exists={exists} models2={moved:?} load={}",
                    item.id,
                    item.item_level,
                    loaded.map(|asset| format!("ok actions={}", asset.model.actions.len()))
                        .unwrap_or_else(|error| format!("FAIL {error}"))
                );
            }
            // Why do 剑盾 weapon models fail? Print their ECM combined actions
            // and the SMD action names side by side.
            let ecm_path = "models/weapons/人物/剑盾/剑盾1品/剑.ecm";
            if let Ok(bytes) = assets.read(ecm_path) {
                if let Ok(descriptor) = crate::ecmodel::parse_ecm(&bytes) {
                    let smd = assets
                        .read(&crate::ecmodel::normalize(&descriptor.skin_model_path))
                        .ok()
                        .and_then(|raw| crate::ecmodel::parse_smd(&raw).ok());
                    eprintln!(
                        "  ECM {ecm_path}: smd={:?} combined={:?}",
                        descriptor.skin_model_path,
                        descriptor
                            .actions
                            .iter()
                            .map(|action| (
                                action.name.clone(),
                                action
                                    .bases
                                    .iter()
                                    .map(|b| b.name.clone())
                                    .collect::<Vec<_>>()
                            ))
                            .take(8)
                            .collect::<Vec<_>>()
                    );
                    if let Some(smd) = smd {
                        eprintln!(
                            "  SMD actions: {:?}",
                            smd.actions
                                .iter()
                                .map(|action| action.name.clone())
                                .take(24)
                                .collect::<Vec<_>>()
                        );
                    }
                }
            }
            for slot in [
                crate::modules::designer::catalog::ArmorSlot::Upper,
                crate::modules::designer::catalog::ArmorSlot::Wrist,
                crate::modules::designer::catalog::ArmorSlot::Lower,
                crate::modules::designer::catalog::ArmorSlot::Foot,
            ] {
                let path = crate::modules::designer::catalog::Class::Blademaster
                    .default_armor_skin(Gender::Male, slot)
                    .unwrap_or_default();
                let moved = path
                    .strip_prefix("models/")
                    .map(|rest| format!("models2/{rest}"));
                eprintln!(
                    "  default {slot:?}: models={} models2={:?}",
                    assets.contains(&path),
                    moved.as_deref().map(|p| assets.contains(p))
                );
            }
            eprintln!(
                "STARTER ARMOR {name}: {}\n  catalogue candidates: {}",
                lines.join("\n  "),
                candidates.join("; ")
            );
        }
    }

    /// Assemble every classic (SD) class a client ships with the same starter
    /// weapon and armor selection the Walker uses on spawn. A body, weapon or
    /// equipment asset that cannot be read or bound fails the test, so this
    /// covers rigs, classes and wearable items per client.
    #[test]
    #[ignore = "reads the staged client corpus; run with --ignored"]
    fn walker_starter_spawn_assembles_for_every_client_class() {
        use crate::modules::designer::assembly::Character;
        use crate::modules::designer::catalog::ModelDetail;

        let root = std::env::var_os("PWE_WALKER_CORPUS")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("U:\\PW"));
        if !root.is_dir() {
            crate::pck::corpus_file_absent(&root);
            return;
        }
        let mut clients = fs::read_dir(&root)
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.is_dir())
            .collect::<Vec<_>>();
        clients.sort();
        if let Ok(only) = std::env::var("PWE_WALKER_CORPUS_ONLY") {
            clients.retain(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.contains(&only))
            });
        }
        let mut total_rigs = 0usize;
        let mut total_armor = 0usize;
        for client in &clients {
            let element = client.join("element");
            if !element.is_dir() {
                continue;
            }
            let name = client
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("client");
            let mut assets = Assets::open(&element).expect("client element folder opens");
            assets.detail = ModelDetail::Sd;
            let mut rigs = Vec::new();
            for class in Class::ALL {
                for gender in Gender::ALL {
                    if !class.allows(gender) || assets.body_variants(class, gender).is_empty() {
                        continue;
                    }
                    let design = crate::modules::walker::character::starter_design(
                        &mut assets,
                        class,
                        gender,
                    )
                    .unwrap_or_else(|error| {
                        panic!(
                            "{name}: {} {} starter design: {error}",
                            class.name(),
                            gender.name()
                        )
                    });
                    let weapon = design.equipment.weapon;
                    match Character::assemble(design, &mut assets) {
                        Ok(character) => {
                            // Every SD rig must draw a head: either through the
                            // separate face rig or through its own body/head
                            // skin. Hiding the classic head skin without a
                            // loaded face rig removes the head completely.
                            assert!(
                                character.face.is_some() || character.body.hidden_meshes.is_empty(),
                                "{name}: {} {} hides its head skin without a face rig",
                                class.name(),
                                gender.name()
                            );
                            assert!(
                                !character
                                    .warnings
                                    .iter()
                                    .any(|warning| warning.contains("has no separate head SKI")),
                                "{name}: {} {} did not find its head SKI: {:?}",
                                class.name(),
                                gender.name(),
                                character.warnings
                            );
                            assert!(
                                !character.warnings.iter().any(|warning| {
                                    warning.contains("has no separate face BON/SKI")
                                        || warning.contains("has no userdata/character")
                                        || warning.contains("body variant")
                                }),
                                "{name}: {} {} noisy warning: {:?}",
                                class.name(),
                                gender.name(),
                                character.warnings
                            );
                            // Every SD rig must carry visible head geometry:
                            // either a loaded face rig or its own head skin.
                            assert!(
                                character.face.is_some()
                                    || character
                                        .body
                                        .skins
                                        .iter()
                                        .any(|skin| skin.path.contains("/头/")),
                                "{name}: {} {} assembled without any head geometry",
                                class.name(),
                                gender.name()
                            );
                            // Count the armor skins actually planned and bound,
                            // not the catalogue IDs: a client without a
                            // catalogue still wears class/gender default SKIs.
                            let armor = character.equipment.len();
                            total_armor += armor;
                            rigs.push(format!(
                                "{} {} bones={} skins={} weapon={weapon} armor={armor}",
                                class.name(),
                                gender.name(),
                                character.body.skeleton.bones.len(),
                                character.body.skins.len()
                            ));
                        }
                        Err(error) => panic!(
                            "{name}: SD spawn failed for {} {} (weapon {weapon}): {error}",
                            class.name(),
                            gender.name()
                        ),
                    }
                }
            }
            total_rigs += rigs.len();
            if let Some(warning) = &assets.catalog_warning {
                eprintln!(
                    "WALKER SPAWN {name}: catalogue warning: {warning} (weapons={} armor={})",
                    assets.catalog.weapons.len(),
                    assets.catalog.armor.len()
                );
            }
            eprintln!(
                "WALKER SPAWN {name}: rigs={}\n  {}",
                rigs.len(),
                rigs.join("\n  ")
            );
        }
        eprintln!(
            "WALKER SPAWN TOTAL: clients={} assembled_rigs={total_rigs} armor_skins={total_armor}",
            clients.len()
        );
    }

    /// Assemble every high-detail character a client ships in `models2.pck`.
    ///
    /// This is the same path the Walker uses in HD mode: it opens the HD body
    /// rig, the body and `头简化` skins, and the HD starter armor, so a present
    /// HD asset that cannot be read or bound fails the test.
    #[test]
    #[ignore = "reads the staged client corpus; run with --ignored"]
    fn walker_hd_models_read_and_assemble_for_every_client() {
        use crate::modules::designer::assembly::Character;
        use crate::modules::designer::catalog::ModelDetail;

        let root = std::env::var_os("PWE_WALKER_CORPUS")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("U:\\PW"));
        if !root.is_dir() {
            crate::pck::corpus_file_absent(&root);
            return;
        }
        let mut clients = fs::read_dir(&root)
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.is_dir())
            .collect::<Vec<_>>();
        clients.sort();
        if let Ok(only) = std::env::var("PWE_WALKER_CORPUS_ONLY") {
            clients.retain(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.contains(&only))
            });
        }
        let mut clients_with_hd = 0usize;
        let mut total_rigs = 0usize;
        for client in &clients {
            let element = client.join("element");
            if !element.join("models2.pck").is_file() {
                continue;
            }
            let name = client
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("client");
            let mut assets = Assets::open(&element).expect("client element folder opens");
            assets.detail = ModelDetail::Hd;
            let mut rigs = Vec::new();
            let mut sd_fallbacks = Vec::new();
            for class in Class::ALL {
                for gender in Gender::ALL {
                    if !class.allows(gender) {
                        continue;
                    }
                    if !assets.hd_available(class, gender) {
                        // Classes without an HD rig stay selectable in HD mode
                        // and use their classic SD rig.
                        if !assets.body_variants(class, gender).is_empty() {
                            assert_eq!(
                                assets.body_model_path(class, gender),
                                class.body_model(gender),
                                "{name}: {} {} HD fallback body rig",
                                class.name(),
                                gender.name()
                            );
                            assert!(
                                assets
                                    .body_skin_path(class, gender, 0)
                                    .starts_with("models/players/形象/"),
                                "{name}: {} {} HD fallback body skin",
                                class.name(),
                                gender.name()
                            );
                            sd_fallbacks.push(format!("{} {}", class.name(), gender.name()));
                        }
                        continue;
                    }
                    let design = crate::modules::walker::character::starter_design(
                        &mut assets,
                        class,
                        gender,
                    )
                    .unwrap_or_else(|error| {
                        panic!(
                            "{name}: {} {} starter design: {error}",
                            class.name(),
                            gender.name()
                        )
                    });
                    match Character::assemble(design, &mut assets) {
                        Ok(character) => {
                            // A present but empty body SKI is useless: the client
                            // ships the real HD body in `<folder>简化.ski`.
                            let body_meshes = character
                                .body
                                .skins
                                .first()
                                .map_or(0, |skin| skin.data.meshes.len());
                            assert!(
                                body_meshes > 0,
                                "{name}: {} {} HD body skin has no meshes",
                                class.name(),
                                gender.name()
                            );
                            // The HD rig has no face package, so its head skin
                            // must stay visible or the character is headless.
                            assert!(
                                character.body.hidden_meshes.is_empty(),
                                "{name}: {} {} HD hidden the only head skin",
                                class.name(),
                                gender.name()
                            );
                            // Every vertex joint index must address the HD
                            // skeleton, including remapped v8 armor skins.
                            let bone_count = character.body.skeleton.bones.len();
                            for skin in &character.body.skins {
                                for mesh in &skin.data.meshes {
                                    let max_joint = mesh
                                        .vertices
                                        .iter()
                                        .flat_map(|vertex| vertex.joints)
                                        .max()
                                        .unwrap_or(0);
                                    assert!(
                                        usize::from(max_joint) < bone_count,
                                        "{name}: {} {} HD skin {} mesh {} joint {} outside {bone_count} bones",
                                        class.name(),
                                        gender.name(),
                                        skin.path,
                                        mesh.name,
                                        max_joint
                                    );
                                }
                            }
                            assert!(
                                !character.warnings.iter().any(|warning| {
                                    warning.contains("classic armor joint map")
                                        || warning.contains("keep their original joint numbers")
                                        || warning.contains("could not be read for")
                                }),
                                "{name}: {} {} HD armor joint remap warning: {:?}",
                                class.name(),
                                gender.name(),
                                character.warnings
                            );
                            rigs.push(format!(
                                "{} {} bones={} skins={} body_meshes={body_meshes}",
                                class.name(),
                                gender.name(),
                                character.body.skeleton.bones.len(),
                                character.body.skins.len()
                            ));
                        }
                        Err(error) => panic!(
                            "{name}: HD assembly failed for {} {}: {error}",
                            class.name(),
                            gender.name()
                        ),
                    }
                }
            }
            if rigs.is_empty() {
                eprintln!("WALKER HD {name}: models2.pck has no HD character tree");
                continue;
            }
            // 1.8.4 ships 29 SD class/gender rigs but only 9 HD rigs. Every
            // SD rig must remain in the HD class list through the fallback.
            let sd_total = {
                assets.detail = ModelDetail::Sd;
                let count = Class::ALL
                    .into_iter()
                    .flat_map(|class| Gender::ALL.into_iter().map(move |gender| (class, gender)))
                    .filter(|(class, gender)| {
                        class.allows(*gender) && !assets.body_variants(*class, *gender).is_empty()
                    })
                    .count();
                assets.detail = ModelDetail::Hd;
                count
            };
            assert_eq!(
                rigs.len() + sd_fallbacks.len(),
                sd_total,
                "{name}: HD mode dropped class rigs: HD={} SD fallback={} SD={}",
                rigs.len(),
                sd_fallbacks.len(),
                sd_total
            );
            if name.contains("pw184") {
                for expected in [
                    format!("{} {}", Class::Bard.name(), Gender::Male.name()),
                    format!("{} {}", Class::Bard.name(), Gender::Female.name()),
                    format!("{} {}", Class::Technician.name(), Gender::Female.name()),
                    format!("{} {}", Class::Stormbringer.name(), Gender::Male.name()),
                ] {
                    assert!(
                        rigs.iter().any(|rig| rig.starts_with(&format!("{expected} ")))
                            || sd_fallbacks.contains(&expected),
                        "{name}: 1.8.4 HD mode is missing {expected}; HD rigs={rigs:?}; fallbacks={sd_fallbacks:?}"
                    );
                }
            }
            clients_with_hd += 1;
            total_rigs += rigs.len();
            eprintln!(
                "WALKER HD {name}: rigs={} sd_fallbacks={}\n  {}",
                rigs.len(),
                sd_fallbacks.len(),
                rigs.join("\n  ")
            );
        }
        eprintln!(
            "WALKER HD TOTAL: clients_with_models2={clients_with_hd} assembled_rigs={total_rigs}"
        );
    }

    /// Print the HD body and head skin geometry. Walker hides the separate head
    /// skin because a face rig draws the head; the HD rig has no separate face,
    /// so this probe shows whether the HD body skin already reaches head height
    /// (the head is part of the body) or the head would be hidden.
    #[test]
    #[ignore = "reads the staged client corpus; run with --ignored"]
    fn probe_hd_body_and_head_skin_geometry() {
        use crate::modules::designer::catalog::{Class, ModelDetail};
        let root = std::env::var_os("PWE_WALKER_CORPUS")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("U:\\PW"));
        if !root.is_dir() {
            crate::pck::corpus_file_absent(&root);
            return;
        }
        let mut clients = fs::read_dir(&root)
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.is_dir())
            .collect::<Vec<_>>();
        clients.sort();
        if let Ok(only) = std::env::var("PWE_WALKER_CORPUS_ONLY") {
            clients.retain(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.contains(&only))
            });
        }
        for client in &clients {
            let element = client.join("element");
            if !element.join("models2.pck").is_file() {
                continue;
            }
            let name = client
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("client");
            let mut assets = Assets::open(&element).expect("element folder opens");
            assets.detail = ModelDetail::Hd;
            for class in Class::ALL {
                for gender in Gender::ALL {
                    if !class.allows(gender) || !assets.hd_available(class, gender) {
                        continue;
                    }
                    let prefix = format!(
                        "models2/players/形象/通用高模/{}/",
                        class.body_folder(gender)
                    );
                    let listed: Vec<_> = assets
                        .models2
                        .diagnostic_entries()
                        .iter()
                        .map(|entry| entry.name.as_str())
                        .filter(|name| name.starts_with(&prefix))
                        .filter(|name| name.ends_with(".ski") || name.ends_with(".ecm"))
                        .collect();
                    eprintln!(
                        "HDLIST {name} {} {}: {listed:?}",
                        class.name(),
                        gender.name()
                    );
                    let default_armor = assets
                        .hd_default_armor_skin(
                            class,
                            gender,
                            crate::modules::designer::catalog::ArmorSlot::Upper,
                        )
                        .unwrap_or_default();
                    let simplified = format!(
                        "models2/players/形象/通用高模/{}/躯干/{}简化.ski",
                        class.body_folder(gender),
                        class.body_folder(gender)
                    );
                    let rig = class.hd_body_model(gender);
                    if let Ok(bytes) = assets.read(&rig) {
                        if let Ok(descriptor) = crate::ecmodel::parse_ecm(&bytes) {
                            let smd = assets
                                .read(&crate::ecmodel::normalize(&descriptor.skin_model_path))
                                .ok()
                                .and_then(|raw| crate::ecmodel::parse_smd(&raw).ok());
                            let (smd_skins, smd_actions) = match smd {
                                Some(smd) => (smd.skins, smd.actions.len()),
                                None => (Vec::new(), 0),
                            };
                            eprintln!(
                                "HDRIG {name} {} {}: ecm_skins={:?} smd_skins={smd_skins:?} smd_actions={smd_actions}",
                                class.name(),
                                gender.name(),
                                descriptor.additional_skins,
                            );
                        }
                    }
                    for path in [
                        assets.body_skin_path(class, gender, 0),
                        assets.head_skin_path(class, gender, 0),
                        default_armor,
                        simplified,
                    ] {
                        if path.is_empty() {
                            continue;
                        }
                        let parsed = assets
                            .read(&path)
                            .and_then(|bytes| crate::skin::Skin::parse(&bytes));
                        match parsed {
                            Ok(skin) => {
                                let vertices: Vec<_> =
                                    skin.meshes.iter().flat_map(|m| m.vertices.iter()).collect();
                                let min_y = vertices
                                    .iter()
                                    .map(|v| v.position[1])
                                    .fold(f32::INFINITY, f32::min);
                                let max_y = vertices
                                    .iter()
                                    .map(|v| v.position[1])
                                    .fold(f32::NEG_INFINITY, f32::max);
                                let meshes = skin
                                    .meshes
                                    .iter()
                                    .map(|m| {
                                        format!("{}({}v,{}t)", m.name, m.vertices.len(), m.texture)
                                    })
                                    .collect::<Vec<_>>();
                                eprintln!(
                                    "HDGEO {name} {} {} {path}: y=[{min_y:.2},{max_y:.2}] meshes={meshes:?} textures={:?}",
                                    class.name(),
                                    gender.name(),
                                    skin.textures
                                );
                            }
                            Err(error) => {
                                eprintln!(
                                    "HDGEO {name} {} {} {path}: FAIL {error}",
                                    class.name(),
                                    gender.name()
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// Prints how the HD armor skins bind to the HD skeleton.
    #[test]
    #[ignore = "reads the staged client corpus; run with --ignored"]
    fn probe_hd_armor_skinning() {
        use crate::modules::designer::assembly::Character;
        use crate::modules::designer::catalog::ModelDetail;

        let root = std::env::var_os("PWE_WALKER_CORPUS")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("U:\\PW"));
        let Ok(only) = std::env::var("PWE_WALKER_CORPUS_ONLY") else {
            return;
        };
        let mut clients: Vec<PathBuf> = fs::read_dir(&root)
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.is_dir())
            .filter(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.contains(&only))
            })
            .collect();
        clients.sort();
        for client in &clients {
            let element = client.join("element");
            let mut assets = Assets::open(&element).expect("client element folder opens");
            assets.detail = ModelDetail::Hd;
            for (class, gender) in [
                (Class::Blademaster, Gender::Male),
                (Class::Wildwalker, Gender::Male),
                (Class::Venomancer, Gender::Female),
            ] {
                if !assets.hd_available(class, gender) {
                    continue;
                }
                let design =
                    crate::modules::walker::character::starter_design(&mut assets, class, gender)
                        .unwrap_or_else(|error| panic!("starter design FAIL {error}"));
                let character = Character::assemble(design, &mut assets)
                    .unwrap_or_else(|error| panic!("assemble FAIL {error}"));
                if class == Class::Venomancer {
                    eprintln!(
                        "HDARMOR {only} Venomancer skeleton={:?} warnings={:?}",
                        character
                            .body
                            .skeleton
                            .bones
                            .iter()
                            .map(|bone| bone.name.as_str())
                            .collect::<Vec<_>>(),
                        character.warnings
                    );
                }
                for (index, skin) in character.body.skins.iter().enumerate() {
                    let palette =
                        crate::skeleton_pose::palette_indices(&skin.data, &character.body.skeleton)
                            .unwrap_or_default();
                    let non_identity = palette
                        .iter()
                        .enumerate()
                        .filter(|(slot, mapped)| *slot != **mapped)
                        .count();
                    let meshes: Vec<String> = skin
                        .data
                        .meshes
                        .iter()
                        .map(|mesh| {
                            let max_joint = mesh
                                .vertices
                                .iter()
                                .flat_map(|v| v.joints)
                                .max()
                                .unwrap_or(0);
                            format!(
                                "{}/rigid={:?}/verts={}/maxj={}",
                                mesh.name,
                                mesh.rigid_bone,
                                mesh.vertices.len(),
                                max_joint
                            )
                        })
                        .collect();
                    eprintln!(
                        "HDARMOR {only} {} skin{index} {} v{} bones={} nonidentity={non_identity} {meshes:?}",
                        class.name(),
                        skin.path,
                        skin.data.version,
                        skin.data.bones.len()
                    );
                }
            }
        }
    }

    /// Lists the actual classic body/head/face archive files and the SD
    /// assembled head state for each client rig.
    #[test]
    #[ignore = "reads the staged client corpus; run with --ignored"]
    fn probe_sd_head_inventory() {
        use crate::modules::designer::assembly::Character;
        use crate::modules::designer::catalog::ModelDetail;

        let root = std::env::var_os("PWE_WALKER_CORPUS")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("U:\\PW"));
        if !root.is_dir() {
            crate::pck::corpus_file_absent(&root);
            return;
        }
        let mut clients = fs::read_dir(&root)
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.is_dir())
            .collect::<Vec<_>>();
        clients.sort();
        if let Ok(only) = std::env::var("PWE_WALKER_CORPUS_ONLY") {
            clients.retain(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.contains(&only))
            });
        }
        for client in &clients {
            let element = client.join("element");
            if !element.is_dir() {
                continue;
            }
            let name = client
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("client");
            let mut assets = Assets::open(&element).expect("client element folder opens");
            assets.detail = ModelDetail::Sd;
            let archive = match super::super::archive::Archive::open(&element) {
                Ok(archive) => archive,
                Err(error) => {
                    eprintln!("SDHEAD {name}: archive FAIL {error}");
                    continue;
                }
            };
            for class in Class::ALL {
                for gender in Gender::ALL {
                    if !class.allows(gender) || assets.body_variants(class, gender).is_empty() {
                        continue;
                    }
                    let folder = class.body_folder(gender);
                    let prefix = format!("models/players/形象/{folder}/");
                    let mut files: Vec<String> = archive
                        .diagnostic_entries()
                        .into_iter()
                        .filter_map(|entry| entry.name.strip_prefix(&prefix).map(str::to_owned))
                        .filter(|rest| rest.ends_with(".ski") || rest.ends_with(".ecm"))
                        .collect();
                    files.sort();
                    let design = crate::modules::walker::character::starter_design(
                        &mut assets,
                        class,
                        gender,
                    )
                    .unwrap_or_else(|error| panic!("{name}: starter design FAIL {error}"));
                    let character = Character::assemble(design, &mut assets)
                        .unwrap_or_else(|error| panic!("{name}: assemble FAIL {error}"));
                    let body_skins: Vec<String> = character
                        .body
                        .skins
                        .iter()
                        .map(|skin| {
                            format!(
                                "{}[{}:{}]",
                                skin.path.rsplit('/').next().unwrap_or(""),
                                skin.data.meshes.len(),
                                skin.data
                                    .meshes
                                    .iter()
                                    .map(|mesh| mesh.name.clone())
                                    .collect::<Vec<_>>()
                                    .join(",")
                            )
                        })
                        .collect();
                    let face_meshes: Vec<String> = character
                        .face
                        .as_ref()
                        .map(|face| {
                            face.skins
                                .iter()
                                .flat_map(|skin| {
                                    skin.data.meshes.iter().map(|mesh| mesh.name.clone())
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    eprintln!(
                        "SDHEAD {name} {} {} files={files:?} face={face_meshes:?} hidden={} body={body_skins:?} warnings={:?}",
                        class.name(),
                        gender.name(),
                        character.body.hidden_meshes.len(),
                        character.warnings
                    );
                }
            }
        }
    }

    /// Prints head/body asset coverage and HD body mesh bounds for every
    /// client/class so missing combinations and duplicate body geometry can
    /// be located without the GUI.
    #[test]
    #[ignore = "reads the staged client corpus; run with --ignored"]
    fn probe_rig_coverage_for_all_clients() {
        use crate::modules::designer::catalog::ModelDetail;

        let root = std::env::var_os("PWE_WALKER_CORPUS")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("U:\\PW"));
        if !root.is_dir() {
            crate::pck::corpus_file_absent(&root);
            return;
        }
        let mut clients = fs::read_dir(&root)
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.is_dir())
            .collect::<Vec<_>>();
        clients.sort();
        if let Ok(only) = std::env::var("PWE_WALKER_CORPUS_ONLY") {
            clients.retain(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.contains(&only))
            });
        }
        for client in &clients {
            let element = client.join("element");
            if !element.is_dir() {
                continue;
            }
            let name = client
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("client");
            let mut assets = Assets::open(&element).expect("client element folder opens");
            assets.detail = ModelDetail::Sd;
            let mut sd_classes = Vec::new();
            for class in Class::ALL {
                for gender in Gender::ALL {
                    if !class.allows(gender) {
                        continue;
                    }
                    let variants = assets.body_variants(class, gender);
                    if variants.is_empty() {
                        continue;
                    }
                    sd_classes.push(format!("{} {}", class.name(), gender.name()));
                    for &variant in &variants {
                        let head = class.head_skin(gender, variant);
                        let head_ok = assets.contains(&head);
                        let face_ok = assets.has_face_rig(class, gender, variant);
                        if !head_ok && !face_ok {
                            eprintln!(
                                "COVER {name} SD {} {} variant {variant}: NO HEAD skin={head} face={face_ok}",
                                class.name(),
                                gender.name()
                            );
                        }
                    }
                }
            }
            eprintln!(
                "COVER {name} SD classes({}): {}",
                sd_classes.len(),
                sd_classes.join(", ")
            );
            if assets.has_models2() {
                let mut hd_classes = Vec::new();
                for class in Class::ALL {
                    for gender in Gender::ALL {
                        if !class.allows(gender) || !assets.hd_available(class, gender) {
                            continue;
                        }
                        hd_classes.push(format!("{} {}", class.name(), gender.name()));
                        let head = class.hd_head_skin(gender);
                        if !assets.contains(&head) {
                            eprintln!(
                                "COVER {name} HD {} {}: NO HEAD skin={head}",
                                class.name(),
                                gender.name()
                            );
                        }
                        if class == Class::Blademaster || class == Class::Wildwalker {
                            let previous = assets.detail;
                            assets.detail = ModelDetail::Hd;
                            let path = assets.body_skin_path(class, gender, 0);
                            assets.detail = previous;
                            if let Ok(skin) = assets
                                .read(&path)
                                .and_then(|bytes| crate::skin::Skin::parse(&bytes))
                            {
                                let meshes: Vec<String> = skin
                                    .meshes
                                    .iter()
                                    .map(|mesh| {
                                        let (mut min, mut max) =
                                            ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
                                        let mut unique = std::collections::HashSet::new();
                                        for v in &mesh.vertices {
                                            for i in 0..3 {
                                                min[i] = min[i].min(v.position[i]);
                                                max[i] = max[i].max(v.position[i]);
                                            }
                                            unique.insert((
                                                (v.position[0] * 1000.0) as i32,
                                                (v.position[1] * 1000.0) as i32,
                                                (v.position[2] * 1000.0) as i32,
                                            ));
                                        }
                                        format!(
                                            "{}({}v,{}unique,{}i,min={min:.2?},max={max:.2?})",
                                            mesh.name,
                                            mesh.vertices.len(),
                                            unique.len(),
                                            mesh.indices.len()
                                        )
                                    })
                                    .collect();
                                eprintln!(
                                    "COVER {name} HD {} {} body meshes: {meshes:?}",
                                    class.name(),
                                    gender.name()
                                );
                                if let Some(mesh) = skin.meshes.first() {
                                    let count = mesh.vertices.len();
                                    let mut parent: Vec<usize> = (0..count).collect();
                                    fn find(parent: &mut [usize], mut x: usize) -> usize {
                                        while parent[x] != x {
                                            parent[x] = parent[parent[x]];
                                            x = parent[x];
                                        }
                                        x
                                    }
                                    for tri in mesh.indices.chunks_exact(3) {
                                        let a = find(&mut parent, tri[0] as usize);
                                        let b = find(&mut parent, tri[1] as usize);
                                        let c = find(&mut parent, tri[2] as usize);
                                        parent[b] = a;
                                        parent[c] = a;
                                    }
                                    let mut sizes = std::collections::BTreeMap::new();
                                    for i in 0..count {
                                        let root = find(&mut parent, i);
                                        *sizes.entry(root).or_insert(0usize) += 1;
                                    }
                                    let mut top: Vec<usize> = sizes.into_values().collect();
                                    top.sort_unstable_by(|a, b| b.cmp(a));
                                    top.truncate(8);
                                    eprintln!(
                                        "COVER {name} HD {} {} body components: {:?}",
                                        class.name(),
                                        gender.name(),
                                        top
                                    );
                                }
                            }
                        }
                    }
                }
                eprintln!(
                    "COVER {name} HD classes({}): {}",
                    hd_classes.len(),
                    hd_classes.join(", ")
                );
            }
        }
    }
}
