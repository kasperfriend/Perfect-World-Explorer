//! Versioned, checksummed persistent cache for harvested Raywatcher scenes.
use super::bvh::{Bounds, BvhNode, RayMaterial, RayTriangle, SceneGeometry};
use glam::Vec3;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const MAGIC: &[u8; 8] = b"PWERSC01";
const VERSION: u32 = 1;
const HEADER_BYTES: usize = 84;
const MAX_FILE_BYTES: u64 = 512 * 1024 * 1024;
const MAX_CACHE_DIR_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const MAX_TRIANGLES: usize = 1_200_000;
const MAX_MATERIALS: usize = 1_000_000;
const MAX_NODES: usize = 4_000_000;
static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

fn remove_cache_file_with_diagnostic(path: &Path, purpose: &str) {
    match fs::remove_file(path) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => eprintln!(
            "[Raywatcher] cannot remove {purpose} {}: {error}",
            path.display()
        ),
    }
}


pub(crate) fn key_from_input(input: &[u8]) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(b"PWE-RAYWATCHER-SCENE-CACHE-KEY");
    hash.update(VERSION.to_le_bytes());
    hash.update(input);
    hash.finalize().into()
}

fn hex(bytes: &[u8; 32]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(64);
    for byte in bytes {
        output.push(DIGITS[(byte >> 4) as usize] as char);
        output.push(DIGITS[(byte & 15) as usize] as char);
    }
    output
}

fn cache_path(root: &Path, key: &[u8; 32]) -> PathBuf {
    root.join(format!("{}.scene", hex(key)))
}

fn prune_cache_dir(root: &Path, protected: &Path) {
    prune_cache_dir_to(root, protected, MAX_CACHE_DIR_BYTES);
}

fn prune_cache_dir_to(root: &Path, protected: &Path, max_bytes: u64) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    let mut files = Vec::new();
    let mut total_bytes = 0u64;
    for entry in entries.flatten() {
        let path = entry.path();
        if path
            .extension()
            .map_or(true, |extension| extension != "scene")
        {
            continue;
        }
        let Ok(metadata) = entry.metadata() else {
            continue;
        };
        if !metadata.is_file() {
            continue;
        }
        let size = metadata.len();
        total_bytes = total_bytes.saturating_add(size);
        if path != protected {
            let modified = metadata.modified().unwrap_or(std::time::UNIX_EPOCH);
            files.push((modified, size, path));
        }
    }
    files.sort_by_key(|(modified, _, _)| *modified);
    for (_, size, path) in files {
        if total_bytes <= max_bytes {
            break;
        }
        if fs::remove_file(path).is_ok() {
            total_bytes = total_bytes.saturating_sub(size);
        }
    }
}

fn write_count(output: &mut Vec<u8>, count: usize) {
    output.extend_from_slice(&(count as u64).to_le_bytes());
}

fn encode_payload(scene: &SceneGeometry) -> Vec<u8> {
    let mut payload = Vec::new();
    write_count(&mut payload, scene.triangles.len());
    write_count(&mut payload, scene.materials.len());
    write_count(&mut payload, scene.nodes.len());
    write_count(&mut payload, scene.order.len());
    payload.extend_from_slice(bytemuck::cast_slice(&scene.triangles));
    payload.extend_from_slice(bytemuck::cast_slice(&scene.materials));
    payload.extend_from_slice(bytemuck::cast_slice(&scene.nodes));
    payload.extend_from_slice(bytemuck::cast_slice(&scene.order));
    payload.extend_from_slice(bytemuck::cast_slice(&scene.bounds.min.to_array()));
    payload.extend_from_slice(bytemuck::cast_slice(&scene.bounds.max.to_array()));
    payload.extend_from_slice(&scene.depth.to_le_bytes());
    payload.extend_from_slice(&scene.widest_leaf.to_le_bytes());
    payload
}

fn read_count(bytes: &[u8], offset: &mut usize) -> Option<usize> {
    let end = offset.checked_add(8)?;
    let raw = u64::from_le_bytes(bytes.get(*offset..end)?.try_into().ok()?);
    *offset = end;
    usize::try_from(raw).ok()
}

fn take_pod_vec<T: bytemuck::Pod + Copy>(
    bytes: &[u8],
    offset: &mut usize,
    count: usize,
) -> Option<Vec<T>> {
    let item_size = std::mem::size_of::<T>();
    let byte_len = item_size.checked_mul(count)?;
    let end = offset.checked_add(byte_len)?;
    let slice = bytes.get(*offset..end)?;
    let values = slice
        .chunks_exact(item_size)
        .map(bytemuck::pod_read_unaligned::<T>)
        .collect();
    *offset = end;
    Some(values)
}

fn decode_payload(payload: &[u8]) -> Option<SceneGeometry> {
    let mut offset = 0usize;
    let triangle_count = read_count(payload, &mut offset)?;
    let material_count = read_count(payload, &mut offset)?;
    let node_count = read_count(payload, &mut offset)?;
    let order_count = read_count(payload, &mut offset)?;
    if triangle_count > MAX_TRIANGLES
        || material_count > MAX_MATERIALS
        || node_count > MAX_NODES
        || (triangle_count > 0 && material_count == 0)
        || (node_count == 0 && order_count != 0)
        || (node_count > 0 && order_count != triangle_count)
    {
        return None;
    }

    let triangles = take_pod_vec::<RayTriangle>(payload, &mut offset, triangle_count)?;
    let materials = take_pod_vec::<RayMaterial>(payload, &mut offset, material_count)?;
    let nodes = take_pod_vec::<BvhNode>(payload, &mut offset, node_count)?;
    let order = take_pod_vec::<u32>(payload, &mut offset, order_count)?;
    let min = take_pod_vec::<f32>(payload, &mut offset, 3)?;
    let max = take_pod_vec::<f32>(payload, &mut offset, 3)?;
    let tail_end = offset.checked_add(8)?;
    let tail = payload.get(offset..tail_end)?;
    let depth = u32::from_le_bytes(tail[..4].try_into().ok()?);
    let widest_leaf = u32::from_le_bytes(tail[4..8].try_into().ok()?);
    if tail_end != payload.len()
        || order.iter().any(|index| *index as usize >= triangle_count)
        || triangles
            .iter()
            .any(|triangle| triangle.material() as usize >= material_count)
    {
        return None;
    }

    for (index, node) in nodes.iter().enumerate() {
        if node.is_leaf() {
            let count = node.leaf_count()? as usize;
            let first = node.max[3] as u32 as usize;
            if count == 0 || first.checked_add(count)? > order_count {
                return None;
            }
        } else {
            let left = index + 1;
            let right = node.right_child() as usize;
            if left >= node_count || right <= left || right >= node_count {
                return None;
            }
        }
    }

    Some(SceneGeometry {
        triangles,
        materials,
        nodes,
        order,
        bounds: Bounds {
            min: Vec3::new(min[0], min[1], min[2]),
            max: Vec3::new(max[0], max[1], max[2]),
        },
        depth,
        widest_leaf,
    })
}

fn encode_file(key: &[u8; 32], payload: &[u8]) -> Vec<u8> {
    let mut output = Vec::with_capacity(HEADER_BYTES + payload.len());
    output.extend_from_slice(MAGIC);
    output.extend_from_slice(&VERSION.to_le_bytes());
    output.extend_from_slice(key);
    output.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    output.extend_from_slice(&Sha256::digest(payload));
    output.extend_from_slice(payload);
    output
}

fn decode_file(key: &[u8; 32], bytes: &[u8]) -> Option<SceneGeometry> {
    if bytes.len() < HEADER_BYTES
        || &bytes[..8] != MAGIC
        || u32::from_le_bytes(bytes[8..12].try_into().ok()?) != VERSION
        || &bytes[12..44] != key
    {
        return None;
    }
    let payload_len = usize::try_from(u64::from_le_bytes(bytes[44..52].try_into().ok()?)).ok()?;
    if payload_len == 0 || HEADER_BYTES.checked_add(payload_len)? != bytes.len() {
        return None;
    }
    let payload = &bytes[HEADER_BYTES..];
    if Sha256::digest(payload).as_slice() != &bytes[52..84] {
        return None;
    }
    decode_payload(payload)
}

pub(crate) fn load(key: &[u8; 32]) -> Option<SceneGeometry> {
    let root = crate::app_paths::cache_root()
        .join("raywatcher")
        .join("scene-v1");
    load_from(&root, key)
}

fn load_from(root: &Path, key: &[u8; 32]) -> Option<SceneGeometry> {
    let path = cache_path(root, key);
    let metadata = match fs::metadata(&path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return None,
        Err(error) => {
            eprintln!(
                "[Raywatcher] cannot inspect scene cache {}: {error}",
                path.display()
            );
            return None;
        }
    };
    if metadata.len() > MAX_FILE_BYTES || metadata.len() < HEADER_BYTES as u64 {
        eprintln!(
            "[Raywatcher] discarded scene cache with invalid size {} ({} bytes)",
            path.display(),
            metadata.len()
        );
        remove_cache_file_with_diagnostic(&path, "invalid scene cache");
        return None;
    }
    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!(
                "[Raywatcher] cannot read scene cache {}: {error}",
                path.display()
            );
            return None;
        }
    };
    let scene = decode_file(key, &bytes);
    if scene.is_none() {
        eprintln!(
            "[Raywatcher] discarded invalid scene cache {}",
            path.display()
        );
        remove_cache_file_with_diagnostic(&path, "invalid scene cache");
    } else {
        eprintln!("[Raywatcher] scene cache hit {}", path.display());
    }
    scene
}

pub(crate) fn store(key: &[u8; 32], scene: &SceneGeometry) -> Result<(), String> {
    let root = crate::app_paths::cache_root()
        .join("raywatcher")
        .join("scene-v1");
    store_to(&root, key, scene)
}

fn store_to(root: &Path, key: &[u8; 32], scene: &SceneGeometry) -> Result<(), String> {
    fs::create_dir_all(root).map_err(|error| format!("{}: {error}", root.display()))?;
    let path = cache_path(root, key);
    let payload = encode_payload(scene);
    if payload.len().saturating_add(HEADER_BYTES) as u64 > MAX_FILE_BYTES {
        return Err("scene file exceeds the cache file size limit".into());
    }
    let bytes = encode_file(key, &payload);
    let temp = path.with_extension(format!(
        "tmp-{}-{}",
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
            Err(_) if path.is_file() => {
                remove_cache_file_with_diagnostic(&temp, "temporary scene cache");
                Ok(())
            }
            Err(error) => Err(error),
        }
    })();
    if let Err(error) = result {
        remove_cache_file_with_diagnostic(&temp, "failed temporary scene cache");
        return Err(format!("{}: {error}", path.display()));
    }
    prune_cache_dir(root, &path);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    fn temp_dir() -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "pwe-raywatcher-scene-cache-{}-{}",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        path
    }

    fn fixture() -> SceneGeometry {
        let triangle = RayTriangle::new(Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z, 0);
        SceneGeometry::build(vec![triangle], vec![RayMaterial::default()])
    }

    #[test]
    fn scene_cache_prunes_old_entries_but_keeps_the_new_entry() {
        let root = temp_dir();
        let keep = root.join("keep.scene");
        fs::write(&keep, [1u8; 8]).unwrap();
        fs::write(root.join("old-a.scene"), [2u8; 8]).unwrap();
        fs::write(root.join("old-b.scene"), [3u8; 8]).unwrap();
        prune_cache_dir_to(&root, &keep, 16);
        let total: u64 = fs::read_dir(&root)
            .unwrap()
            .flatten()
            .filter_map(|entry| entry.metadata().ok())
            .filter(|metadata| metadata.is_file())
            .map(|metadata| metadata.len())
            .sum();
        assert!(
            keep.exists(),
            "the cache entry being written must survive pruning"
        );
        assert!(
            total <= 16,
            "cache directory must obey its configured budget"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn scene_cache_round_trips_the_complete_bvh() {
        let root = temp_dir();
        let key = key_from_input(b"world/settings/geometry");
        let scene = fixture();
        store_to(&root, &key, &scene).unwrap();
        assert_eq!(load_from(&root, &key), Some(scene));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn scene_cache_rejects_wrong_keys_and_corrupt_payloads() {
        let root = temp_dir();
        let key = key_from_input(b"cache fixture");
        let wrong_key = key_from_input(b"different scene");
        let scene = fixture();
        store_to(&root, &key, &scene).unwrap();
        assert!(load_from(&root, &wrong_key).is_none());
        let path = cache_path(&root, &key);
        let mut bytes = fs::read(&path).unwrap();
        *bytes.last_mut().unwrap() ^= 0x80;
        fs::write(&path, bytes).unwrap();
        assert!(load_from(&root, &key).is_none());
        assert!(!path.exists(), "corrupt cache entry must be deleted");
        let _ = fs::remove_dir_all(root);
    }
}
