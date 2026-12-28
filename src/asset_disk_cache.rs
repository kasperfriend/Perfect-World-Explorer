//! Persistent cross-session disk cache for parsed BMD models and decoded/BC textures.
//!
//! Unlike `world_page_cache`, which is invalidated whenever world page packing or
//! shaders change, parsed BMDs and decoded textures depend only on the source
//! archive fingerprint (`namespace` + normalized asset name). Keeping them under
//! `app_paths::cache_root()/assets-v1` eliminates repeated PCK reads, zlib
//! inflations, and BMD/DDS parses after any world-page cache invalidation.

use crate::bmd::{
    self, BrushSide, CollisionBrush, Material, Mesh, Model, V300BranchCounters, V300ColorBranch,
    Vertex,
};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
};

const BMD_MAGIC: &[u8; 8] = b"PWEBMD01";
const TEX_MAGIC: &[u8; 8] = b"PWETEX01";
const FORMAT_VERSION: u32 = 1;
const ZSTD_LEVEL: i32 = 1;
const MAX_PAYLOAD_BYTES: usize = 128 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TexturePayloadFormat {
    Rgba8 = 0,
    Bc1 = 1,
    Bc3 = 2,
}

impl TexturePayloadFormat {
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Rgba8),
            1 => Some(Self::Bc1),
            2 => Some(Self::Bc3),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedTexture {
    pub width: u32,
    pub height: u32,
    pub mip_count: u32,
    pub format: TexturePayloadFormat,
    pub bytes: Vec<u8>,
}

pub fn enabled() -> bool {
    !std::env::var_os("PWE_DISABLE_ASSET_CACHE").is_some_and(|v| v == "1" || v == "true")
}

pub fn cache_root() -> PathBuf {
    crate::app_paths::cache_root().join("assets-v1")
}

fn entry_path(root: &Path, bucket: &str, key: &str, ext: &str) -> PathBuf {
    let digest = Sha256::digest(key.as_bytes());
    let hex = hex_digest(&digest);
    let shard = &hex[..2];
    root.join(bucket).join(shard).join(format!("{hex}.{ext}"))
}

fn hex_digest(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

fn write_framed(path: &Path, magic: &[u8; 8], raw_payload: &[u8]) -> io::Result<()> {
    if raw_payload.len() > MAX_PAYLOAD_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "asset cache payload exceeds safety limit",
        ));
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let compressed = zstd::bulk::compress(raw_payload, ZSTD_LEVEL)
        .map_err(|e| io::Error::new(io::ErrorKind::Other, format!("zstd compress: {e}")))?;
    let digest = Sha256::digest(raw_payload);

    let tmp_path = path.with_extension(format!("tmp.{}", std::process::id()));
    let mut file = File::create(&tmp_path)?;
    file.write_all(magic)?;
    file.write_all(&FORMAT_VERSION.to_le_bytes())?;
    file.write_all(&(raw_payload.len() as u32).to_le_bytes())?;
    file.write_all(&(compressed.len() as u32).to_le_bytes())?;
    file.write_all(&digest)?;
    file.write_all(&compressed)?;
    file.flush()?;
    drop(file);
    match fs::rename(&tmp_path, path) {
        Ok(()) => Ok(()),
        Err(err) => {
            let _ = fs::remove_file(&tmp_path);
            Err(err)
        }
    }
}

fn read_framed(path: &Path, expected_magic: &[u8; 8]) -> Option<Vec<u8>> {
    let mut file = File::open(path).ok()?;
    let mut header = [0u8; 8 + 4 + 4 + 4 + 32];
    file.read_exact(&mut header).ok()?;
    if &header[0..8] != expected_magic {
        return None;
    }
    let version = u32::from_le_bytes(header[8..12].try_into().ok()?);
    if version != FORMAT_VERSION {
        return None;
    }
    let raw_len = u32::from_le_bytes(header[12..16].try_into().ok()?) as usize;
    let comp_len = u32::from_le_bytes(header[16..20].try_into().ok()?) as usize;
    if raw_len > MAX_PAYLOAD_BYTES || comp_len > MAX_PAYLOAD_BYTES {
        return None;
    }
    let expected_hash = &header[20..52];
    let mut compressed = vec![0u8; comp_len];
    file.read_exact(&mut compressed).ok()?;
    let raw = zstd::bulk::decompress(&compressed, raw_len).ok()?;
    if raw.len() != raw_len {
        return None;
    }
    let actual_hash = Sha256::digest(&raw);
    if actual_hash.as_slice() != expected_hash {
        return None;
    }
    Some(raw)
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_vec3(out: &mut Vec<u8>, v: [f32; 3]) {
    for x in v {
        push_f32(out, x);
    }
}
fn push_vec4(out: &mut Vec<u8>, v: [f32; 4]) {
    for x in v {
        push_f32(out, x);
    }
}
fn push_str(out: &mut Vec<u8>, s: &str) {
    push_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}
impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let slice = self.data.get(self.pos..end)?;
        self.pos = end;
        Some(slice)
    }
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn bool(&mut self) -> Option<bool> {
        match self.u8()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn f32(&mut self) -> Option<f32> {
        Some(f32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn vec2(&mut self) -> Option<[f32; 2]> {
        Some([self.f32()?, self.f32()?])
    }
    fn vec3(&mut self) -> Option<[f32; 3]> {
        Some([self.f32()?, self.f32()?, self.f32()?])
    }
    fn vec4(&mut self) -> Option<[f32; 4]> {
        Some([self.f32()?, self.f32()?, self.f32()?, self.f32()?])
    }
    fn string(&mut self) -> Option<String> {
        let len = self.u32()? as usize;
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec()).ok()
    }
}

fn encode_model(model: &Model) -> Vec<u8> {
    let mut out = Vec::with_capacity(4096);
    push_vec3(&mut out, model.scale);
    push_vec3(&mut out, model.direction);
    push_vec3(&mut out, model.up);
    push_vec3(&mut out, model.position);

    push_u32(&mut out, model.v300_branch_counters.flags_read as u32);
    push_u32(&mut out, model.v300_branch_counters.uv_block_skipped as u32);
    push_u32(&mut out, model.v300_branch_counters.colours_read as u32);
    push_u32(&mut out, model.v300_branch_counters.neutral_fallback as u32);

    push_u32(&mut out, model.lossy_gbk_diagnostics.len() as u32);
    for line in &model.lossy_gbk_diagnostics {
        push_str(&mut out, line);
    }

    push_u32(&mut out, model.meshes.len() as u32);
    for mesh in &model.meshes {
        push_str(&mut out, &mesh.name);
        push_u32(&mut out, mesh.version);
        match &mesh.material {
            Some(mat) => {
                out.push(1);
                push_str(&mut out, &mat.name);
                push_vec4(&mut out, mat.ambient);
                push_vec4(&mut out, mat.diffuse);
                push_vec4(&mut out, mat.emissive);
                push_vec4(&mut out, mat.specular);
                push_f32(&mut out, mat.power);
                out.push(u8::from(mat.two_sided));
            }
            None => out.push(0),
        }
        push_str(&mut out, &mesh.texture);
        let branch_tag = match mesh.color_branch {
            None => 0u8,
            Some(V300ColorBranch::VertexColorsOnly) => 1,
            Some(V300ColorBranch::LightmapUvAndVertexColors) => 2,
            Some(V300ColorBranch::LightmapUvNeutralFallback) => 3,
        };
        out.push(branch_tag);
        out.push(u8::from(mesh.b_support_lightmap));
        out.push(u8::from(mesh.b_use_lightmap));
        push_u32(&mut out, mesh.opaque_day_words as u32);
        push_u32(&mut out, mesh.opaque_night_words as u32);
        out.push(u8::from(mesh.name_lossy_gbk));
        out.push(u8::from(mesh.texture_lossy_gbk));

        push_u32(&mut out, mesh.vertices.len() as u32);
        for v in &mesh.vertices {
            push_vec3(&mut out, v.position);
            push_f32(&mut out, v.uv[0]);
            push_f32(&mut out, v.uv[1]);
            push_vec3(&mut out, v.normal);
            push_u32(&mut out, v.diffuse);
            push_u32(&mut out, v.day_diffuse);
            push_u32(&mut out, v.night_diffuse);
        }
        push_u32(&mut out, mesh.indices.len() as u32);
        for &idx in &mesh.indices {
            push_u32(&mut out, idx);
        }
    }

    push_u32(&mut out, model.collision.len() as u32);
    for brush in &model.collision {
        push_vec3(&mut out, brush.center);
        push_vec3(&mut out, brush.extents);
        push_u32(&mut out, brush.flags);
        push_u32(&mut out, brush.sides.len() as u32);
        for side in &brush.sides {
            push_vec3(&mut out, side.normal);
            push_f32(&mut out, side.distance);
            out.push(u8::from(side.bevel));
        }
    }
    out
}

fn decode_model(bytes: &[u8]) -> Option<Model> {
    let mut c = Cursor::new(bytes);
    let scale = c.vec3()?;
    let direction = c.vec3()?;
    let up = c.vec3()?;
    let position = c.vec3()?;

    let v300_branch_counters = V300BranchCounters {
        flags_read: c.u32()? as usize,
        uv_block_skipped: c.u32()? as usize,
        colours_read: c.u32()? as usize,
        neutral_fallback: c.u32()? as usize,
    };

    let diag_count = c.u32()? as usize;
    let mut lossy_gbk_diagnostics = Vec::with_capacity(diag_count.min(4096));
    for _ in 0..diag_count {
        lossy_gbk_diagnostics.push(c.string()?);
    }

    let mesh_count = c.u32()? as usize;
    let mut meshes = Vec::with_capacity(mesh_count.min(4096));
    for _ in 0..mesh_count {
        let name = c.string()?;
        let version = c.u32()?;
        let material = match c.u8()? {
            0 => None,
            1 => Some(Material {
                name: c.string()?,
                ambient: c.vec4()?,
                diffuse: c.vec4()?,
                emissive: c.vec4()?,
                specular: c.vec4()?,
                power: c.f32()?,
                two_sided: c.bool()?,
            }),
            _ => return None,
        };
        let texture = c.string()?;
        let color_branch = match c.u8()? {
            0 => None,
            1 => Some(V300ColorBranch::VertexColorsOnly),
            2 => Some(V300ColorBranch::LightmapUvAndVertexColors),
            3 => Some(V300ColorBranch::LightmapUvNeutralFallback),
            _ => return None,
        };
        let b_support_lightmap = c.bool()?;
        let b_use_lightmap = c.bool()?;
        let opaque_day_words = c.u32()? as usize;
        let opaque_night_words = c.u32()? as usize;
        let name_lossy_gbk = c.bool()?;
        let texture_lossy_gbk = c.bool()?;

        let vert_count = c.u32()? as usize;
        let mut vertices = Vec::with_capacity(vert_count.min(262_144));
        for _ in 0..vert_count {
            vertices.push(Vertex {
                position: c.vec3()?,
                uv: c.vec2()?,
                normal: c.vec3()?,
                diffuse: c.u32()?,
                day_diffuse: c.u32()?,
                night_diffuse: c.u32()?,
            });
        }
        let idx_count = c.u32()? as usize;
        let mut indices = Vec::with_capacity(idx_count.min(1_048_576));
        for _ in 0..idx_count {
            indices.push(c.u32()?);
        }
        meshes.push(Mesh {
            name,
            version,
            material,
            texture,
            vertices,
            indices,
            color_branch,
            b_support_lightmap,
            b_use_lightmap,
            opaque_day_words,
            opaque_night_words,
            name_lossy_gbk,
            texture_lossy_gbk,
        });
    }

    let brush_count = c.u32()? as usize;
    let mut collision = Vec::with_capacity(brush_count.min(8192));
    for _ in 0..brush_count {
        let center = c.vec3()?;
        let extents = c.vec3()?;
        let flags = c.u32()?;
        let side_count = c.u32()? as usize;
        let mut sides = Vec::with_capacity(side_count.min(512));
        for _ in 0..side_count {
            sides.push(BrushSide {
                normal: c.vec3()?,
                distance: c.f32()?,
                bevel: c.bool()?,
            });
        }
        collision.push(CollisionBrush {
            center,
            extents,
            flags,
            sides,
        });
    }

    if c.pos != bytes.len() {
        return None;
    }

    Some(Model {
        scale,
        direction,
        up,
        position,
        meshes,
        collision,
        lossy_gbk_diagnostics,
        v300_branch_counters,
    })
}

pub fn load_model(key: &str) -> Option<bmd::Model> {
    if !enabled() {
        return None;
    }
    load_model_at(&cache_root(), key)
}

enum CacheWriteJob {
    Model { key: String, model: bmd::Model },
    Texture { key: String, texture: CachedTexture },
}

fn async_writer_tx() -> Option<&'static std::sync::mpsc::SyncSender<CacheWriteJob>> {
    use std::sync::{mpsc, OnceLock};
    static TX: OnceLock<Option<mpsc::SyncSender<CacheWriteJob>>> = OnceLock::new();
    TX.get_or_init(|| {
        if !enabled() {
            return None;
        }
        let (tx, rx) = mpsc::sync_channel::<CacheWriteJob>(1024);
        let root = cache_root();
        let spawned = std::thread::Builder::new()
            .name("asset-disk-cache-writer".into())
            .spawn(move || {
                for job in rx {
                    match job {
                        CacheWriteJob::Model { key, model } => {
                            let _ = store_model_at(&root, &key, &model);
                        }
                        CacheWriteJob::Texture { key, texture } => {
                            let _ = store_texture_at(&root, &key, &texture);
                        }
                    }
                }
            });
        spawned.ok().map(|_| tx)
    })
    .as_ref()
}

/// Queue a BMD model write to the background writer thread without blocking
/// PCK decompression, parsing, or atlas packing. Drops silently if the queue is
/// saturated or the cache is disabled.
pub fn store_model_async(key: String, model: bmd::Model) {
    if let Some(tx) = async_writer_tx() {
        let _ = tx.try_send(CacheWriteJob::Model { key, model });
    }
}

/// Queue a decoded/BC texture write to the background writer thread without
/// blocking asset loading.
pub fn store_texture_async(key: String, texture: CachedTexture) {
    if let Some(tx) = async_writer_tx() {
        let _ = tx.try_send(CacheWriteJob::Texture { key, texture });
    }
}

#[allow(dead_code)]
pub fn store_model(key: &str, model: &bmd::Model) {
    if !enabled() {
        return;
    }
    let _ = store_model_at(&cache_root(), key, model);
}

pub fn load_model_at(root: &Path, key: &str) -> Option<bmd::Model> {
    let path = entry_path(root, "bmd", key, "pwebmd");
    let raw = read_framed(&path, BMD_MAGIC)?;
    decode_model(&raw)
}

pub fn store_model_at(root: &Path, key: &str, model: &bmd::Model) -> io::Result<()> {
    let path = entry_path(root, "bmd", key, "pwebmd");
    let raw = encode_model(model);
    write_framed(&path, BMD_MAGIC, &raw)
}

#[allow(dead_code)]
pub fn load_texture(key: &str) -> Option<CachedTexture> {
    if !enabled() {
        return None;
    }
    load_texture_at(&cache_root(), key)
}

#[allow(dead_code)]
pub fn store_texture(key: &str, texture: &CachedTexture) {
    if !enabled() {
        return;
    }
    let _ = store_texture_at(&cache_root(), key, texture);
}

pub fn load_texture_at(root: &Path, key: &str) -> Option<CachedTexture> {
    let path = entry_path(root, "tex", key, "pwetex");
    let raw = read_framed(&path, TEX_MAGIC)?;
    let mut c = Cursor::new(&raw);
    let width = c.u32()?;
    let height = c.u32()?;
    let mip_count = c.u32()?;
    let format = TexturePayloadFormat::from_u8(c.u8()?)?;
    let byte_len = c.u32()? as usize;
    let bytes = c.take(byte_len)?.to_vec();
    if c.pos != raw.len() {
        return None;
    }
    Some(CachedTexture {
        width,
        height,
        mip_count,
        format,
        bytes,
    })
}

pub fn store_texture_at(root: &Path, key: &str, texture: &CachedTexture) -> io::Result<()> {
    let path = entry_path(root, "tex", key, "pwetex");
    let mut raw = Vec::with_capacity(17 + texture.bytes.len());
    push_u32(&mut raw, texture.width);
    push_u32(&mut raw, texture.height);
    push_u32(&mut raw, texture.mip_count);
    raw.push(texture.format as u8);
    push_u32(&mut raw, texture.bytes.len() as u32);
    raw.extend_from_slice(&texture.bytes);
    write_framed(&path, TEX_MAGIC, &raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("pwe-asset-cache-test-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn model_disk_cache_round_trips_and_rejects_corruption() {
        let root = temp_dir("model");
        let sample = Model {
            scale: [1.0, 2.0, 3.0],
            direction: [0.0, 0.0, 1.0],
            up: [0.0, 1.0, 0.0],
            position: [10.0, 20.0, 30.0],
            meshes: vec![Mesh {
                name: "wall_0".into(),
                version: 300,
                material: Some(Material {
                    name: "stone".into(),
                    ambient: [0.1, 0.2, 0.3, 1.0],
                    diffuse: [0.5, 0.6, 0.7, 1.0],
                    emissive: [0.0; 4],
                    specular: [0.2; 4],
                    power: 16.0,
                    two_sided: true,
                }),
                texture: "stone.dds".into(),
                vertices: vec![Vertex {
                    position: [1.0, 2.0, 3.0],
                    uv: [0.25, 0.75],
                    normal: [0.0, 1.0, 0.0],
                    diffuse: 0xff112233,
                    day_diffuse: 0xff445566,
                    night_diffuse: 0xff778899,
                }],
                indices: vec![0, 0, 0],
                color_branch: Some(V300ColorBranch::LightmapUvAndVertexColors),
                b_support_lightmap: true,
                b_use_lightmap: false,
                opaque_day_words: 1,
                opaque_night_words: 1,
                name_lossy_gbk: false,
                texture_lossy_gbk: false,
            }],
            collision: vec![CollisionBrush {
                center: [0.0, 1.0, 2.0],
                extents: [3.0, 4.0, 5.0],
                flags: 7,
                sides: vec![BrushSide {
                    normal: [0.0, 1.0, 0.0],
                    distance: 2.5,
                    bevel: true,
                }],
            }],
            lossy_gbk_diagnostics: vec!["diag".into()],
            v300_branch_counters: V300BranchCounters {
                flags_read: 1,
                uv_block_skipped: 1,
                colours_read: 1,
                neutral_fallback: 0,
            },
        };
        let key = "ns123|litmodels/a01/wall.bmd";
        store_model_at(&root, key, &sample).unwrap();
        let loaded = load_model_at(&root, key).expect("model should load");
        assert_eq!(loaded.scale, sample.scale);
        assert_eq!(loaded.meshes.len(), 1);
        assert_eq!(loaded.meshes[0].name, "wall_0");
        assert_eq!(
            loaded.meshes[0].color_branch,
            Some(V300ColorBranch::LightmapUvAndVertexColors)
        );
        assert_eq!(loaded.collision, sample.collision);

        // Corrupt a byte in the stored file and ensure SHA-256 check rejects it.
        let path = entry_path(&root, "bmd", key, "pwebmd");
        let mut bytes = fs::read(&path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x55;
        fs::write(&path, bytes).unwrap();
        assert!(load_model_at(&root, key).is_none());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn texture_disk_cache_round_trips_bc_payload() {
        let root = temp_dir("tex");
        let tex = CachedTexture {
            width: 1024,
            height: 1024,
            mip_count: 7,
            format: TexturePayloadFormat::Bc3,
            bytes: vec![0xab; 4096],
        };
        let key = "tex|stone.dds|bc3";
        store_texture_at(&root, key, &tex).unwrap();
        let loaded = load_texture_at(&root, key).expect("texture should load");
        assert_eq!(loaded, tex);
        let _ = fs::remove_dir_all(&root);
    }
}
