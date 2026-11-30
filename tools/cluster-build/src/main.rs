use cluster_build::{build_page, read_page_input, write_cluster_page};
use std::path::PathBuf;

fn main() {
    if let Err(error) = run() {
        eprintln!("cluster-build: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut args = std::env::args_os().skip(1);
    let input = args.next().map(PathBuf::from).ok_or_else(|| {
        "usage: cargo run --release --manifest-path tools/cluster-build/Cargo.toml -- <page.pwin> [page.pwlod]".to_string()
    })?;
    let output = args.next().map(PathBuf::from).unwrap_or_else(|| input.with_extension("pwlod"));
    if args.next().is_some() { return Err("too many arguments".into()); }
    let page = read_page_input(&input)?;
    let built = build_page(&page)?;
    write_cluster_page(&output, &built)?;
    let size = std::fs::metadata(&output).map_err(|e| e.to_string())?.len();
    println!(
        "[LOD] page {}: leaf triangles {}, total stored triangles {}, levels {}, max error {:.6}, file {:.2} MiB",
        input.display(), built.leaf_triangles, built.stored_triangles, built.levels,
        built.max_error, size as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}
