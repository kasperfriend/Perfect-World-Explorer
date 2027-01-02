//! Persistent Raywatcher shader intermediate cache.
//!
//! WGSL is parsed, validated and emitted as SPIR-V on a cold cache entry. The
//! SPIR-V artifact is then reused on later launches. wgpu still creates a
//! device-specific ShaderModule and backend pipelines for each adapter/session;
//! DXR's driver-specific PSO cache remains separate in dxr.rs.

use naga::{
    back::spv,
    front::wgsl,
    valid::{Capabilities, ValidationFlags, Validator},
};
use sha2::{Digest, Sha256};
use std::{
    borrow::Cow,
    // Hash tables use ahash below for faster cache-key lookups.
    fs::{self, OpenOptions},
    io::Write,
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex, OnceLock,
    },
};

#[derive(Default)]
struct MemoryCache {
    spirv: ahash::AHashMap<[u8; 32], Arc<[u32]>>,
    failed_wgsl_only: ahash::AHashSet<[u8; 32]>,
}

fn memory_cache() -> &'static Mutex<MemoryCache> {
    static CACHE: OnceLock<Mutex<MemoryCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(MemoryCache::default()))
}

const MAGIC: &[u8; 8] = b"PWERSPV1";
const FORMAT_VERSION: u32 = 2;
const HEADER_BYTES: usize = 8 + 4 + 32 + 4 + 32;
const MAX_SPIRV_BYTES: usize = 16 * 1024 * 1024;
const SPIRV_MAGIC: u32 = 0x0723_0203;
static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

fn cache_key(source: &str) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(b"Perfect-World-Explorer/Raywatcher/WGSL-to-SPIRV");
    hash.update(FORMAT_VERSION.to_le_bytes());
    hash.update(b"naga-30.0/spv-1.0");
    hash.update((source.len() as u64).to_le_bytes());
    hash.update(source.as_bytes());
    hash.finalize().into()
}

fn cache_path(key: &[u8; 32]) -> PathBuf {
    crate::app_paths::cache_root()
        .join("raywatcher")
        .join("shaders-v1")
        .join(format!("{}.spvbin", hex(key)))
}

fn wgsl_only_marker_path(key: &[u8; 32]) -> PathBuf {
    crate::app_paths::cache_root()
        .join("raywatcher")
        .join("shaders-v1")
        .join(format!("{}.wgslonly", hex(key)))
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        output.push(DIGITS[(byte >> 4) as usize] as char);
        output.push(DIGITS[(byte & 15) as usize] as char);
    }
    output
}

fn encode(key: &[u8; 32], words: &[u32]) -> Option<Vec<u8>> {
    let payload_bytes = words.len().checked_mul(4)?;
    if words.first().copied() != Some(SPIRV_MAGIC) || payload_bytes > MAX_SPIRV_BYTES {
        return None;
    }
    if words.len() > u32::MAX as usize {
        eprintln!(
            "[Raywatcher shader cache] refusing {} SPIR-V words: the file header stores a u32 word count",
            words.len()
        );
        return None;
    }
    let word_count = words.len() as u32;
    let mut bytes = Vec::with_capacity(HEADER_BYTES + payload_bytes);
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    bytes.extend_from_slice(key);
    bytes.extend_from_slice(&word_count.to_le_bytes());
    let digest_offset = bytes.len();
    bytes.extend_from_slice(&[0u8; 32]);
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    let digest = Sha256::digest(&bytes[HEADER_BYTES..]);
    bytes[digest_offset..HEADER_BYTES].copy_from_slice(&digest);
    Some(bytes)
}

fn decode(key: &[u8; 32], bytes: &[u8]) -> Option<Vec<u32>> {
    if bytes.len() < HEADER_BYTES
        || &bytes[..8] != MAGIC
        || u32::from_le_bytes(bytes[8..12].try_into().ok()?) != FORMAT_VERSION
        || &bytes[12..44] != key
    {
        return None;
    }
    let words = u32::from_le_bytes(bytes[44..48].try_into().ok()?) as usize;
    let payload_bytes = words.checked_mul(4)?;
    if payload_bytes > MAX_SPIRV_BYTES || bytes.len() != HEADER_BYTES.checked_add(payload_bytes)? {
        return None;
    }
    if Sha256::digest(&bytes[HEADER_BYTES..]).as_slice() != &bytes[48..80] {
        return None;
    }
    let mut output = Vec::with_capacity(words);
    for chunk in bytes[HEADER_BYTES..].chunks_exact(4) {
        output.push(u32::from_le_bytes(chunk.try_into().ok()?));
    }
    (output.first().copied() == Some(SPIRV_MAGIC)).then_some(output)
}

fn validate_spirv(words: &[u32]) -> Result<(), String> {
    // wgpu 30 parses ShaderSource::SpirV with this same Naga front end.
    // Validate the emitted artifact before it reaches create_shader_module:
    // WGSL validation alone cannot catch a writer/reader round-trip mismatch.
    let options = naga::front::spv::Options {
        adjust_coordinate_space: false,
        strict_capabilities: true,
        block_ctx_dump_prefix: None,
    };
    let module = naga::front::spv::Frontend::new(words.iter().copied(), &options)
        .parse()
        .map_err(|error| format!("SPIR-V round-trip parse: {error:?}"))?;
    Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .map_err(|error| format!("SPIR-V round-trip validation: {error:?}"))?;
    Ok(())
}

pub(super) fn compile_wgsl_to_spirv(source: &str) -> Result<Vec<u32>, String> {
    let module = wgsl::parse_str(source).map_err(|error| format!("WGSL parse: {error:?}"))?;
    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .map_err(|error| format!("WGSL validation: {error:?}"))?;
    let mut options = spv::Options::default();
    // Cached SPIR-V is re-imported into Naga by wgpu (`ShaderSource::SpirV`)
    // before backend translation; leaving ADJUST_COORDINATE_SPACE enabled
    // bakes a Position.y negation into vertex shaders and flips them upside down.
    options
        .flags
        .remove(spv::WriterFlags::ADJUST_COORDINATE_SPACE);
    spv::write_vec(&module, &info, &options, None)
        .map_err(|error| format!("SPIR-V emit: {error:?}"))
}

/// Produce an artifact only when it survives the same Naga SPIR-V import and
/// validation that wgpu 30 performs for ShaderSource::SpirV. Some valid WGSL
/// constructs currently emitted by Naga 30 do not survive this round trip;
/// those shaders must use the original WGSL source path instead.
pub(super) fn compile_validated_wgsl_to_spirv(source: &str) -> Result<Vec<u32>, String> {
    let words = compile_wgsl_to_spirv(source)?;
    validate_spirv(&words)?;
    Ok(words)
}

fn remove_cache_file(path: &std::path::Path, operation: &str) {
    match fs::remove_file(path) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => eprintln!(
            "[Raywatcher] {operation} {} failed: {error}",
            path.display()
        ),
    }
}

fn load(key: &[u8; 32]) -> Option<Vec<u32>> {
    let path = cache_path(key);
    let metadata = match fs::metadata(&path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return None,
        Err(error) => {
            eprintln!(
                "[Raywatcher] reading shader-cache metadata {} failed: {error}",
                path.display()
            );
            return None;
        }
    };
    if metadata.len() > (HEADER_BYTES + MAX_SPIRV_BYTES) as u64
        || metadata.len() < HEADER_BYTES as u64
    {
        remove_cache_file(&path, "removing invalid shader cache");
        return None;
    }
    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!(
                "[Raywatcher] reading shader cache {} failed: {error}",
                path.display()
            );
            remove_cache_file(&path, "removing unreadable shader cache");
            return None;
        }
    };
    match decode(key, &bytes) {
        // decode() already verifies the SHA-256 digest of both the source key
        // and payload. Skipping a redundant Naga SPIR-V parse+ValidationFlags::all()
        // here avoids parsing every cached shader three times at startup
        // (validate_spirv + wgpu create_shader_module + driver compile).
        // Cold entries are still round-trip validated before store().
        Some(words) => Some(words),
        None => {
            remove_cache_file(&path, "removing invalid shader cache");
            None
        }
    }
}

fn store(key: &[u8; 32], words: &[u32]) {
    let Some(bytes) = encode(key, words) else {
        return;
    };
    let path = cache_path(key);
    let Some(parent) = path.parent() else {
        return;
    };
    if let Err(error) = fs::create_dir_all(parent) {
        eprintln!(
            "[Raywatcher] could not create shader-cache folder {}: {error}",
            parent.display()
        );
        return;
    }

    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return;
    };
    let temp = parent.join(format!(
        ".{name}.{}.{}.tmp",
        std::process::id(),
        TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)
    ));
    let result = (|| -> std::io::Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        drop(file);
        match fs::rename(&temp, &path) {
            Ok(()) => Ok(()),
            Err(_error) if path.is_file() => {
                remove_cache_file(&temp, "removing temporary shader cache");
                Ok(())
            }
            Err(error) => Err(error),
        }
    })();
    if let Err(error) = result {
        remove_cache_file(&temp, "removing temporary shader cache");
        eprintln!(
            "[Raywatcher] could not write shader cache {}: {error}",
            path.display()
        );
    }
}

fn resolve_spirv(label: &'static str, source: &'static str) -> Option<(Arc<[u32]>, &'static str)> {
    let key = cache_key(source);
    if let Ok(guard) = memory_cache().lock() {
        if let Some(words) = guard.spirv.get(&key) {
            return Some((Arc::clone(words), "memory hit"));
        }
        if guard.failed_wgsl_only.contains(&key) {
            return None;
        }
    }
    let marker = wgsl_only_marker_path(&key);
    if marker.is_file() {
        if let Ok(mut guard) = memory_cache().lock() {
            guard.failed_wgsl_only.insert(key);
        }
        return None;
    }
    if let Some(words) = load(&key) {
        let arc: Arc<[u32]> = Arc::from(words);
        if let Ok(mut guard) = memory_cache().lock() {
            guard.spirv.insert(key, Arc::clone(&arc));
        }
        return Some((arc, "cache hit"));
    }
    match compile_validated_wgsl_to_spirv(source) {
        Ok(words) => {
            store(&key, &words);
            let arc: Arc<[u32]> = Arc::from(words);
            if let Ok(mut guard) = memory_cache().lock() {
                guard.spirv.insert(key, Arc::clone(&arc));
            }
            Some((arc, "compiled and cached"))
        }
        Err(error) => {
            eprintln!(
                "[Raywatcher] {label}: SPIR-V cache compilation failed; using WGSL path: {error}"
            );
            if let Some(parent) = marker.parent() {
                if let Err(dir_err) = fs::create_dir_all(parent) {
                    eprintln!("[Raywatcher] {label}: could not create shader cache dir: {dir_err}");
                } else if let Err(write_err) = fs::write(&marker, FORMAT_VERSION.to_le_bytes()) {
                    eprintln!(
                        "[Raywatcher] {label}: could not write shader cache marker: {write_err}"
                    );
                }
            }
            if let Ok(mut guard) = memory_cache().lock() {
                guard.failed_wgsl_only.insert(key);
            }
            None
        }
    }
}

/// Load or compile multiple shader modules in parallel across CPU cores so
/// cold or warm pipeline setup overlaps Naga compilation and disk I/O.
pub(super) fn prewarm_shaders(shaders: &[(&'static str, &'static str)]) {
    if shaders.len() <= 1 {
        if let Some(&(label, source)) = shaders.first() {
            // Prewarming is best-effort: resolve_spirv logs compilation errors,
            // and create_shader_module later uses the WGSL fallback on a miss.
            let _prewarm_result = resolve_spirv(label, source);
        }
        return;
    }
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 8)
        .min(shaders.len());
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let next_ref = &next;
            scope.spawn(move || loop {
                let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                let Some(&(label, source)) = shaders.get(idx) else {
                    break;
                };
                // The cache warm-up is a side effect; failures are logged by
                // resolve_spirv and leave the normal WGSL path available.
                let _prewarm_result = resolve_spirv(label, source);
            });
        }
    });
}

/// Create a shader module from its original WGSL source without the optional
/// WGSL -> SPIR-V -> Naga round trip.
///
/// Keep this path for shaders that define world positions, camera reprojection,
/// depth reconstruction, or temporal history. Round-trip validation guarantees
/// that SPIR-V is structurally valid, but does not prove pixel equivalence to
/// the original WGSL on every backend. A coordinate-space mismatch here can
/// corrupt every downstream shadow and reflection ray while still validating.
pub(super) fn create_wgsl_shader_module(
    device: &wgpu::Device,
    label: &'static str,
    source: &'static str,
) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
    })
}

pub(super) fn create_shader_module(
    device: &wgpu::Device,
    label: &'static str,
    source: &'static str,
) -> wgpu::ShaderModule {
    match resolve_spirv(label, source) {
        Some((words, status)) => {
            if status != "memory hit" {
                eprintln!("[Raywatcher] shader {status}: {label}");
            }
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::SpirV(Cow::Borrowed(&words)),
            })
        }
        None => device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
        }),
    }
}

const PIPELINE_CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;

fn pipeline_cache_path() -> PathBuf {
    crate::app_paths::cache_root()
        .join("raywatcher")
        .join("pipeline-cache-v1")
        .join("cache.bin")
}

fn shared_pipeline_cache() -> &'static Mutex<Option<wgpu::PipelineCache>> {
    static CACHE: OnceLock<Mutex<Option<wgpu::PipelineCache>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

fn last_saved_pipeline_hash() -> &'static Mutex<Option<[u8; 32]>> {
    static HASH: OnceLock<Mutex<Option<[u8; 32]>>> = OnceLock::new();
    HASH.get_or_init(|| Mutex::new(None))
}

/// Returns a persistent `wgpu::PipelineCache` for Raywatcher pipelines when
/// the active backend/adapter exposes `wgpu::Features::PIPELINE_CACHE`.
///
/// On backends without pipeline-cache support (e.g. DX12 on wgpu 30), returns
/// `None` so callers fall back cleanly while the SPIR-V disk cache handles
/// WGSL parse/validation reuse.
pub(crate) fn pipeline_cache(device: &wgpu::Device) -> Option<wgpu::PipelineCache> {
    if !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
        static REPORTED_UNSUPPORTED: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        if !REPORTED_UNSUPPORTED.swap(true, Ordering::Relaxed) {
            eprintln!(concat!(
                "[Raywatcher] this backend has no persistent wgpu pipeline-cache feature; ",
                "wgpu PSOs are retained for the device lifetime, while the native DXR PSO ",
                "uses its separate D3D12 pipeline library"
            ));
        }
        return None;
    }
    let mut guard = match shared_pipeline_cache().lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    if let Some(existing) = guard.as_ref() {
        return Some(existing.clone());
    }
    let path = pipeline_cache_path();
    let initial = match fs::metadata(&path) {
        Ok(meta) if meta.len() > 0 && meta.len() <= PIPELINE_CACHE_MAX_BYTES as u64 => {
            fs::read(&path).ok()
        }
        _ => None,
    };
    if let Some(bytes) = initial.as_deref() {
        if let Ok(mut saved) = last_saved_pipeline_hash().lock() {
            *saved = Some(Sha256::digest(bytes).into());
        }
    }
    let created = unsafe {
        device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
            label: Some("raywatcher pipeline cache"),
            data: initial.as_deref(),
            fallback: true,
        })
    };
    *guard = Some(created.clone());
    Some(created)
}

/// Persists the shared `wgpu::PipelineCache` blob to disk atomically so future
/// launches reuse compiled backend pipelines without stalling.
pub(crate) fn save_pipeline_cache(cache: Option<&wgpu::PipelineCache>) {
    let Some(cache) = cache else {
        return;
    };
    let Some(bytes) = cache.get_data() else {
        return;
    };
    if bytes.is_empty() || bytes.len() > PIPELINE_CACHE_MAX_BYTES {
        return;
    }
    let digest: [u8; 32] = Sha256::digest(&bytes).into();
    if let Ok(saved) = last_saved_pipeline_hash().lock() {
        if saved.as_ref() == Some(&digest) {
            return;
        }
    }
    let path = pipeline_cache_path();
    let Some(parent) = path.parent() else {
        return;
    };
    if let Err(error) = fs::create_dir_all(parent) {
        eprintln!(
            "[Raywatcher] could not create pipeline-cache folder {}: {error}",
            parent.display()
        );
        return;
    }
    let temp = parent.join(format!(
        ".cache.{}.{}.tmp",
        std::process::id(),
        TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)
    ));
    let result = (|| -> std::io::Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temp, &path)
    })();
    match result {
        Ok(()) => {
            if let Ok(mut saved) = last_saved_pipeline_hash().lock() {
                *saved = Some(digest);
            }
        }
        Err(error) => {
            remove_cache_file(&temp, "removing temporary pipeline cache");
            eprintln!(
                "[Raywatcher] could not write pipeline cache {}: {error}",
                path.display()
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_cache_envelope_round_trips_and_binds_the_source_key() {
        let key = cache_key("@compute @workgroup_size(1) fn main() {}");
        let words = vec![SPIRV_MAGIC, 0x0001_0000, 0, 1, 0];
        let bytes = encode(&key, &words).unwrap();
        assert_eq!(decode(&key, &bytes), Some(words));
        assert_eq!(decode(&cache_key("different source"), &bytes), None);
    }

    #[test]
    fn shader_cache_rejects_corrupt_headers_and_lengths() {
        let key = cache_key("source");
        let bytes = encode(&key, &[SPIRV_MAGIC, 1, 2, 3, 4]).unwrap();
        let mut corrupt_magic = bytes.clone();
        corrupt_magic[0] ^= 0xff;
        assert_eq!(decode(&key, &corrupt_magic), None);
        let mut corrupt_length = bytes.clone();
        corrupt_length[44..48].copy_from_slice(&99u32.to_le_bytes());
        assert_eq!(decode(&key, &corrupt_length), None);
        let mut corrupt_payload = bytes;
        *corrupt_payload.last_mut().unwrap() ^= 0xff;
        assert_eq!(decode(&key, &corrupt_payload), None);
    }

    #[test]
    fn naga_compiles_wgsl_to_spirv() {
        let words = compile_wgsl_to_spirv("@compute @workgroup_size(1) fn main() {}").unwrap();
        assert_eq!(words.first().copied(), Some(SPIRV_MAGIC));
    }

    #[test]
    fn spirv_cache_does_not_flip_vertex_position_y() {
        let wgsl_src = "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 1.0, 0.0, 1.0); }";
        let words = compile_validated_wgsl_to_spirv(wgsl_src).unwrap();
        let module = naga::front::spv::Frontend::new(
            words.iter().copied(),
            &naga::front::spv::Options {
                adjust_coordinate_space: false,
                strict_capabilities: true,
                block_ctx_dump_prefix: None,
            },
        )
        .parse()
        .unwrap();
        let has_negate = module.entry_points[0]
            .function
            .expressions
            .iter()
            .any(|(_, expr)| {
                matches!(
                    expr,
                    naga::Expression::Unary {
                        op: naga::UnaryOperator::Negate,
                        ..
                    }
                )
            });
        assert!(
            !has_negate,
            "cached SPIR-V must not negate vertex Position.y via ADJUST_COORDINATE_SPACE"
        );
    }
}
