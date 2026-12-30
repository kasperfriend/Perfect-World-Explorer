//! Offline asset cooker that packs a directory tree into a `PWECOOK1` container
//! (16-byte-aligned payloads, sorted 64-bit hash index, Zstd compression, and
//! SHA-256 integrity tags) ready for DirectStorage loading.
//!
//! Usage:
//!   pwe-cook <input-dir> <output.cook> [zstd-level]

#[path = "../cooked_archive.rs"]
mod cooked_archive;
#[path = "../direct_storage.rs"]
mod direct_storage;
#[allow(dead_code)]
mod pck {
    #[allow(unused_imports)]
    pub(crate) use crate::direct_storage;
}

use std::{
    env, fs,
    path::{Path, PathBuf},
    time::Instant,
};

fn collect_files(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) -> std::io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_files(root, &path, out)?;
        } else if path.is_file() {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/")
                .to_ascii_lowercase();
            out.push((rel, path));
        }
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 || args.len() > 3 {
        eprintln!("Usage: pwe-cook <input-dir> <output.cook> [zstd-level]");
        std::process::exit(2);
    }
    let input_dir = PathBuf::from(&args[0]);
    let output_path = PathBuf::from(&args[1]);
    let zstd_level: i32 = args
        .get(2)
        .map(|s| s.parse().expect("invalid zstd level"))
        .unwrap_or(3);

    let started = Instant::now();
    let mut files = Vec::new();
    collect_files(&input_dir, &input_dir, &mut files).expect("failed to scan input directory");
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut writer =
        cooked_archive::Writer::create(&output_path, zstd_level).expect("failed to create output");
    let mut raw_bytes = 0u64;
    for (key, path) in &files {
        let data = fs::read(path).expect("failed to read input file");
        raw_bytes += data.len() as u64;
        writer
            .add_entry(key, &data)
            .expect("failed to add cooked entry");
    }
    let final_bytes = writer.finish().expect("failed to finalize cooked archive");
    let ratio = if raw_bytes > 0 {
        (final_bytes as f64 / raw_bytes as f64) * 100.0
    } else {
        100.0
    };
    println!(
        "Cooked {} entries into {} ({:.2} MiB -> {:.2} MiB, {:.1}%) in {:.2}s",
        files.len(),
        output_path.display(),
        raw_bytes as f64 / (1024.0 * 1024.0),
        final_bytes as f64 / (1024.0 * 1024.0),
        ratio,
        started.elapsed().as_secs_f64()
    );
}
