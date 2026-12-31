//! Builds the compact prebuilt PBR material library from real client texture
//! archives. Each record is keyed by the exact RGBA content hash used by the
//! renderer, so lookups match the pixels the app loads.
//!
//! Usage: pbr-build-library <out.bin> <element-dir> [<element-dir> ...]
#![allow(dead_code)]
#[path = "../auto_pbr.rs"]
mod auto_pbr;
#[path = "../pck.rs"]
mod pck;
#[path = "../pbr_material.rs"]
mod pbr_material;

use auto_pbr::AutoPbrMaterialClass;
use pbr_material::{
    analyze_texture_content, default_profile, material_class_id, texture_content_hash,
    PbrMaterialProfile,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn name_hint(name: &str) -> Option<(AutoPbrMaterialClass, u8)> {
    let n = name.to_ascii_lowercase();
    let has = |keys: &[&str]| keys.iter().any(|k| n.contains(k));
    if has(&["bark", "trunk", "tree_bark"]) {
        return Some((AutoPbrMaterialClass::Bark, 4));
    }
    if has(&["leaf", "leaves", "foliage", "canopy", "grass", "plant", "flower", "fern", "ivy", "moss"]) {
        return Some((AutoPbrMaterialClass::Foliage, 5));
    }
    if has(&["brick", "masonry", "cobble", "paving", "stonewall", "stone_wall"]) {
        let pat = if n.contains("cobble") || n.contains("paving") { 2 } else { 1 };
        return Some((AutoPbrMaterialClass::StoneBrick, pat));
    }
    if has(&["roof", "tile"]) {
        return Some((AutoPbrMaterialClass::RoofTile, 3));
    }
    if has(&["wood", "plank", "board", "timber"]) {
        return Some((AutoPbrMaterialClass::Wood, 4));
    }
    if has(&["bark", "tree"]) && !has(&["leaf", "leaves", "foliage"]) {
        return Some((AutoPbrMaterialClass::Bark, 4));
    }
    if has(&["rock", "cliff", "mountain", "crag"]) {
        return Some((AutoPbrMaterialClass::Cliff, 0));
    }
    if has(&["road", "path", "cobble", "pave", "dirt", "soil", "ground", "sand", "gravel"]) {
        return Some((AutoPbrMaterialClass::Road, 2));
    }
    if has(&["plaster", "stucco", "wall"]) {
        return Some((AutoPbrMaterialClass::Plaster, 6));
    }
    if has(&["skin", "face", "head", "hair", "facedata"]) {
        return Some((AutoPbrMaterialClass::Skin, 6));
    }
    if has(&["terrain", "grassland", "meadow"]) {
        return Some((AutoPbrMaterialClass::Terrain, 0));
    }
    None
}

fn refine(profile: PbrMaterialProfile, name: &str) -> PbrMaterialProfile {
    if let Some((class, pattern)) = name_hint(name) {
        // Strong name evidence chooses the material family; keep the measured
        // contrast calibration from the pixel analyzer.
        let contrast = (profile.relief / default_profile(profile.class).relief.max(0.01)).clamp(0.35, 1.15);
        let mut out = default_profile(class);
        out.relief = (out.relief * contrast).clamp(0.05, 1.35);
        out.pattern = pattern;
        return out;
    }
    profile
}

fn decode(data: &[u8], name: &str) -> Option<(usize, usize, Vec<u8>)> {
    let lower = name.to_ascii_lowercase();
    let decoded = if lower.ends_with(".tga") {
        image::load_from_memory_with_format(data, image::ImageFormat::Tga)
    } else {
        image::load_from_memory(data)
    };
    let img = decoded.ok()?.into_rgba8();
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 || w > 8192 || h > 8192 {
        return None;
    }
    Some((w as usize, h as usize, img.into_raw()))
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let out = PathBuf::from(args.next().ok_or("need output .bin path")?);
    let roots: Vec<PathBuf> = args.map(PathBuf::from).collect();
    if roots.is_empty() {
        return Err("need at least one element directory".into());
    }
    let mut records: BTreeMap<u64, PbrMaterialProfile> = BTreeMap::new();
    for root in &roots {
        for archive in [
            "textures.pck",
            "surfaces.pck",
            "trees.pck",
            "grasses.pck",
            "building.pck",
            "litmodels.pck",
        ] {
            let path = root.join(archive);
            if !path.is_file() {
                continue;
            }
            let mut package = match pck::Package::open(&path) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("skip {}: {e}", path.display());
                    continue;
                }
            };
            let entries = match package.directory() {
                Ok(e) => e,
                Err(e) => {
                    eprintln!("skip {} directory: {e}", path.display());
                    continue;
                }
            };
            let entries = std::sync::Arc::new(entries);
            let next = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let workers = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .clamp(1, 8);
            let (tx, rx) = std::sync::mpsc::channel::<(u64, PbrMaterialProfile)>();
            std::thread::scope(|scope| {
                for _ in 0..workers {
                    let entries = std::sync::Arc::clone(&entries);
                    let next = std::sync::Arc::clone(&next);
                    let tx = tx.clone();
                    let path = path.clone();
                    scope.spawn(move || {
                        let mut package = match pck::Package::open(&path) {
                            Ok(p) => p,
                            Err(_) => return,
                        };
                        loop {
                            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let Some(entry) = entries.get(i) else {
                                break;
                            };
                            let lower = entry.name.to_ascii_lowercase();
                            if !(lower.ends_with(".tga")
                                || lower.ends_with(".dds")
                                || lower.ends_with(".bmp")
                                || lower.ends_with(".png")
                                || lower.ends_with(".jpg")
                                || lower.ends_with(".jpeg"))
                            {
                                continue;
                            }
                            if entry.size > 48 * 1024 * 1024 {
                                continue;
                            }
                            let Ok(data) = package.read(entry) else {
                                continue;
                            };
                            let Some((w, h, rgba)) = decode(&data, &entry.name) else {
                                continue;
                            };
                            let hash = texture_content_hash(w, h, &rgba);
                            let profile =
                                refine(analyze_texture_content(&rgba, w, h), &entry.name);
                            if tx.send((hash, profile)).is_err() {
                                break;
                            }
                        }
                    });
                }
                drop(tx);
                let mut decoded = 0usize;
                let mut added = 0usize;
                while let Ok((hash, profile)) = rx.recv() {
                    decoded += 1;
                    if records.contains_key(&hash) {
                        continue;
                    }
                    records.insert(hash, profile);
                    added += 1;
                    if decoded % 500 == 0 {
                        eprintln!(
                            "{}: {} decoded, {} new hash records (total {})",
                            file_label(&path),
                            decoded,
                            added,
                            records.len()
                        );
                    }
                }
                eprintln!(
                    "{}: {} images decoded, {} new hash records (total {})",
                    file_label(&path),
                    decoded,
                    added,
                    records.len()
                );
            });
        }
    }
    let mut bytes = Vec::with_capacity(12 + records.len() * 16);
    bytes.extend_from_slice(b"PWPBRM01");
    bytes.extend_from_slice(&(records.len() as u32).to_le_bytes());
    for (hash, p) in &records {
        bytes.extend_from_slice(&hash.to_le_bytes());
        bytes.push(material_class_id(p.class));
        bytes.push(((p.relief * 64.0).round().clamp(0.0, 255.0)) as u8);
        bytes.push(((p.depth * 255.0).round().clamp(0.0, 255.0)) as u8);
        bytes.push(((p.roughness * 255.0).round().clamp(0.0, 255.0)) as u8);
        bytes.push(p.pattern);
        bytes.push(0);
        bytes.extend_from_slice(&0u16.to_le_bytes());
    }
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    std::fs::write(&out, &bytes).map_err(|e| e.to_string())?;
    println!("wrote {} records ({} bytes) to {}", records.len(), bytes.len(), out.display());
    Ok(())
}

fn file_label(path: &Path) -> String {
    path.parent()
        .and_then(|p| p.parent())
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| path.display().to_string())
        + "/"
        + &path.file_name().unwrap_or_default().to_string_lossy()
}
