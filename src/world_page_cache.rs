//! Persistent disk cache of finished whole-world CPU pages.
//! Derived client data stays below the ignored runtime cache root.
use crate::{
    scene::Ornament,
    world_objects::{LodRange, Page, PlacementBounds, PlacementRange},
};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::UNIX_EPOCH,
};

const CACHE_MAGIC: &[u8; 8] = b"PWWPAGE2";
const PAGE_MAGIC: &[u8; 8] = b"PWWPG002";
const FORMAT: u64 = 15;
const MAX_CACHED_PAGES: usize = 100_000;
const MAX_CACHED_VERTICES: usize = 16_000_000;
const MAX_CACHED_INDICES: usize = 100_000_000;
const MAX_CACHED_PLACEMENTS: usize = 10_000_000;
const IO_CHUNK: usize = 4 * 1024 * 1024;
const GPU_PAGE_MAGIC: &[u8; 8] = b"PWWGPU02";
const GPU_UPLOAD_ALIGNMENT: usize = 256;
const MAX_GPU_PAGE_BYTES: usize = 256 * 1024 * 1024;

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(DIGITS[(byte >> 4) as usize] as char);
        out.push(DIGITS[(byte & 15) as usize] as char);
    }
    out
}

/// Cheap warm-start identity avoids hashing multi-gigabyte archives at launch.
/// Source archive metadata, ordered world placements, and builder settings
/// participate, so ordinary client patches invalidate the derived pages.
pub(crate) fn identity(
    element: &Path,
    ornaments: &[Ornament],
    order: &[usize],
    vertex_limit: usize,
) -> Option<[u8; 32]> {
    if [
        "PW_WORLD_KEEP_ORDER_TEST",
        "PW_WORLD_TEST_START",
        "PW_WORLD_TEST_LIMIT",
    ]
    .iter()
    .any(|name| std::env::var_os(name).is_some())
    {
        return None;
    }
    let root = element.canonicalize().ok()?;
    let mut hash = Sha256::new();
    hash.update(b"PWWORLD-FINAL-PAGES-V3");
    hash.update(FORMAT.to_le_bytes());
    // The same source world has different baked index streams in meshopt mode.
    hash.update([u8::from(crate::world_objects::meshopt_lods_enabled())]);
    hash.update((std::mem::size_of::<crate::gpu::Vertex>() as u64).to_le_bytes());
    hash.update(std::env::consts::ARCH.as_bytes());
    hash.update(root.to_string_lossy().as_bytes());
    hash.update((vertex_limit as u64).to_le_bytes());
    for name in ["litmodels.pck", "building.pck"] {
        let metadata = fs::metadata(root.join(name)).ok()?;
        hash.update(name.as_bytes());
        hash.update(metadata.len().to_le_bytes());
        let modified = metadata.modified().ok()?.duration_since(UNIX_EPOCH).ok()?;
        hash.update(modified.as_secs().to_le_bytes());
        hash.update(modified.subsec_nanos().to_le_bytes());
    }
    hash.update((order.len() as u64).to_le_bytes());
    for &index in order {
        let item = ornaments.get(index)?;
        hash.update(item.export_id.to_le_bytes());
        hash.update(item.offset.to_le_bytes());
        hash.update(item.extra.to_le_bytes());
        hash.update((item.path.len() as u64).to_le_bytes());
        hash.update(item.path.as_bytes());
        hash.update((item.map_id.len() as u64).to_le_bytes());
        hash.update(item.map_id.as_bytes());
        for value in item
            .position
            .into_iter()
            .chain(item.direction)
            .chain(item.up)
        {
            hash.update(value.to_bits().to_le_bytes());
        }
    }
    Some(hash.finalize().into())
}

fn cache_root() -> PathBuf {
    crate::app_paths::cache_root().join("world-pages-v2")
}
fn final_dir(key: &[u8; 32]) -> PathBuf {
    cache_root().join(hex(key))
}
fn write_hashed(file: &mut File, hash: &mut Sha256, bytes: &[u8]) -> std::io::Result<()> {
    file.write_all(bytes)?;
    hash.update(bytes);
    Ok(())
}
fn write_u64(file: &mut File, hash: &mut Sha256, value: u64) -> std::io::Result<()> {
    write_hashed(file, hash, &value.to_le_bytes())
}
fn write_u32(file: &mut File, hash: &mut Sha256, value: u32) -> std::io::Result<()> {
    write_hashed(file, hash, &value.to_le_bytes())
}
fn write_f32(file: &mut File, hash: &mut Sha256, value: f32) -> std::io::Result<()> {
    write_u32(file, hash, value.to_bits())
}

pub(crate) struct Writer {
    key: [u8; 32],
    temp: PathBuf,
    final_dir: PathBuf,
    pages_file: Option<File>,
    gpu_file: Option<File>,
    pages: usize,
    published: bool,
}
impl Writer {
    pub(crate) fn new(key: [u8; 32]) -> std::io::Result<Self> {
        let parent = cache_root();
        fs::create_dir_all(&parent)?;
        let final_dir = final_dir(&key);
        let nonce = std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let temp = parent.join(format!(
            "{}.{}.{}.tmp",
            hex(&key),
            std::process::id(),
            nonce
        ));
        fs::create_dir(&temp)?;
        let pages_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(temp.join("pages.bin"))?;
        let mut gpu_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(temp.join("gpu-pages.bin"))?;
        gpu_file.write_all(GPU_PAGE_MAGIC)?;
        Ok(Self {
            key,
            temp,
            final_dir,
            pages_file: Some(pages_file),
            gpu_file: Some(gpu_file),
            pages: 0,
            published: false,
        })
    }
    pub(crate) fn write_page(&mut self, page: &Page) -> std::io::Result<()> {
        // GPU upload payloads are optional sidecars. A page is mirrored only if
        // every 4 MiB segment compresses with the vendored GDeflate CPU codec;
        // otherwise the ordinary checksummed CPU page stream remains complete.
        let gpu_meta = if let Some(gpu_file) = self.gpu_file.as_mut() {
            append_gpu_page_payload(gpu_file, page)?
        } else {
            None
        };
        let file = self.pages_file.as_mut().expect("page cache file open");
        let mut hash = Sha256::new();
        write_hashed(file, &mut hash, PAGE_MAGIC)?;
        for value in [
            page.processed as u64,
            page.used_height as u64,
            page.shared_atlas.map(|n| n as u64).unwrap_or(u64::MAX),
            page.vertices.len() as u64,
            page.indices.len() as u64,
            page.atlas.len() as u64,
            page.mips.len() as u64,
            page.placements.len() as u64,
            page.bounds.len() as u64,
        ] {
            write_u64(file, &mut hash, value)?;
        }
        write_hashed(file, &mut hash, &[u8::from(page.page_has_sdr)])?;
        for value in page.page_min.into_iter().chain(page.page_max) {
            write_f32(file, &mut hash, value)?;
        }
        write_hashed(file, &mut hash, bytemuck::cast_slice(&page.vertices))?;
        write_hashed(file, &mut hash, bytemuck::cast_slice(&page.indices))?;
        write_hashed(file, &mut hash, &page.atlas)?;
        for mip in &page.mips {
            write_u64(file, &mut hash, mip.len() as u64)?;
            write_hashed(file, &mut hash, mip)?;
        }
        for placement in &page.placements {
            write_u32(file, &mut hash, placement.start)?;
            write_u32(file, &mut hash, placement.end)?;
            write_u32(file, &mut hash, placement.lod1.start)?;
            write_u32(file, &mut hash, placement.lod1.end)?;
            write_f32(file, &mut hash, placement.lod1.geometric_error)?;
            write_u32(file, &mut hash, placement.lod2.start)?;
            write_u32(file, &mut hash, placement.lod2.end)?;
            write_f32(file, &mut hash, placement.lod2.geometric_error)?;
            write_u32(file, &mut hash, placement.export_id)?;
            write_u64(file, &mut hash, placement.order)?;
            write_hashed(
                file,
                &mut hash,
                &[
                    u8::from(placement.visibility.reflect),
                    u8::from(placement.visibility.refract),
                ],
            )?;
        }
        for bound in &page.bounds {
            for value in bound.min.into_iter().chain(bound.max) {
                write_f32(file, &mut hash, value)?;
            }
            write_hashed(file, &mut hash, &[u8::from(bound.has_sdr)])?;
        }
        write_gpu_page_metadata(file, &mut hash, gpu_meta.as_ref())?;
        file.write_all(&hash.finalize())?;
        self.pages += 1;
        Ok(())
    }
    pub(crate) fn finish(
        mut self,
        processed: usize,
        skipped: usize,
        atlas_pages: usize,
        atlas_bytes: usize,
    ) -> std::io::Result<()> {
        let mut pages_file = self.pages_file.take().expect("page cache file open");
        pages_file.flush()?;
        pages_file.sync_all()?;
        drop(pages_file);
        if let Some(mut gpu_file) = self.gpu_file.take() {
            gpu_file.flush()?;
            gpu_file.sync_all()?;
        }
        encode_blocks(&self.temp.join("pages.bin"))?;
        let manifest_tmp = self.temp.join("manifest.tmp");
        let mut file = File::create(&manifest_tmp)?;
        let mut bytes = Vec::with_capacity(88);
        bytes.extend_from_slice(CACHE_MAGIC);
        bytes.extend_from_slice(&self.key);
        bytes.extend_from_slice(&FORMAT.to_le_bytes());
        bytes.extend_from_slice(&(self.pages as u64).to_le_bytes());
        bytes.extend_from_slice(&(processed as u64).to_le_bytes());
        bytes.extend_from_slice(&(skipped as u64).to_le_bytes());
        bytes.extend_from_slice(&(atlas_pages as u64).to_le_bytes());
        bytes.extend_from_slice(&(atlas_bytes as u64).to_le_bytes());
        let digest = Sha256::digest(&bytes);
        file.write_all(&bytes)?;
        file.write_all(&digest)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&manifest_tmp, self.temp.join("manifest.bin"))?;
        if self.final_dir.exists() {
            fs::remove_dir_all(&self.final_dir)?;
        }
        fs::rename(&self.temp, &self.final_dir)?;
        self.published = true;
        Ok(())
    }
}
impl Drop for Writer {
    fn drop(&mut self) {
        if !self.published {
            let _ = fs::remove_dir_all(&self.temp);
        }
    }
}

// A compact metadata-only descriptor stored in the checksummed CPU page record.
// Payload bytes live in gpu-pages.bin so DirectStorage can address each compressed
// page block by file offset without parsing the CPU page stream on the GPU path.
struct GpuPageUploadMeta {
    raw_size: u32,
    vertex_bytes: u32,
    index_bytes: u32,
    chunks: Vec<crate::world_objects::GpuPageUploadChunk>,
    atlas_regions: Vec<crate::world_objects::GpuPageUploadRegion>,
}

fn align_gpu(value: usize) -> Option<usize> {
    value
        .checked_add(GPU_UPLOAD_ALIGNMENT - 1)
        .map(|n| n & !(GPU_UPLOAD_ALIGNMENT - 1))
}

#[cfg(all(windows, pwe_directstorage))]
fn build_gpu_page_payload(
    page: &Page,
) -> std::io::Result<
    Option<(
        Vec<u8>,
        u32,
        u32,
        Vec<crate::world_objects::GpuPageUploadRegion>,
    )>,
> {
    let vertices = bytemuck::cast_slice::<crate::gpu::Vertex, u8>(&page.vertices);
    let indices = bytemuck::cast_slice::<u32, u8>(&page.indices);
    let vertex_bytes = u32::try_from(vertices.len()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "GPU page vertex payload exceeds u32",
        )
    })?;
    let index_bytes = u32::try_from(indices.len()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "GPU page index payload exceeds u32",
        )
    })?;

    let mut total = vertices.len().checked_add(indices.len()).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "GPU page payload size overflow",
        )
    })?;
    total = align_gpu(total).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "GPU page alignment overflow",
        )
    })?;
    let mut atlas_sources: Vec<(u32, u32, u32, &[u8])> = Vec::new();
    if page.shared_atlas.is_none() {
        atlas_sources.push((
            0,
            crate::world_objects::SIDE as u32,
            page.used_height as u32,
            &page.atlas,
        ));
        for (index, mip) in page.mips.iter().enumerate() {
            let level = index + 1;
            atlas_sources.push((
                level as u32,
                (crate::world_objects::SIDE >> level) as u32,
                (page.used_height >> level) as u32,
                mip,
            ));
        }
        if atlas_sources.len() != 8 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "GPU page atlas must have a base level and seven authored mips",
            ));
        }
        for (_, width, height, bytes) in &atlas_sources {
            let row_bytes = (*width as usize).checked_mul(4).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "GPU atlas row size overflow",
                )
            })?;
            let expected = row_bytes.checked_mul(*height as usize).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "GPU atlas mip size overflow",
                )
            })?;
            if bytes.len() != expected {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "GPU atlas mip payload does not match its extent",
                ));
            }
            let pitch = align_gpu(row_bytes).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "GPU atlas row pitch overflow",
                )
            })?;
            total = align_gpu(total)
                .and_then(|n| n.checked_add(pitch.checked_mul(*height as usize)?))
                .ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "GPU atlas payload size overflow",
                    )
                })?;
        }
    }
    if total == 0 || total > MAX_GPU_PAGE_BYTES {
        return Ok(None);
    }

    let mut raw = Vec::new();
    raw.try_reserve_exact(total).map_err(|e| {
        std::io::Error::new(
            std::io::ErrorKind::Other,
            format!("GPU page sidecar allocation failed: {e}"),
        )
    })?;
    raw.extend_from_slice(vertices);
    raw.extend_from_slice(indices);
    raw.resize(align_gpu(raw.len()).unwrap(), 0);

    let mut atlas_regions = Vec::with_capacity(atlas_sources.len());
    for (mip_level, width, height, bytes) in atlas_sources {
        raw.resize(align_gpu(raw.len()).unwrap(), 0);
        let offset = raw.len() as u64;
        let row_bytes = width as usize * 4;
        let row_pitch = align_gpu(row_bytes).unwrap();
        for row in bytes.chunks_exact(row_bytes) {
            raw.extend_from_slice(row);
            raw.resize(raw.len() + row_pitch - row_bytes, 0);
        }
        atlas_regions.push(crate::world_objects::GpuPageUploadRegion {
            mip_level,
            offset,
            row_pitch: row_pitch as u32,
            width,
            height,
        });
    }
    if raw.len() != total {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "GPU page sidecar size accounting mismatch",
        ));
    }
    Ok(Some((raw, vertex_bytes, index_bytes, atlas_regions)))
}

#[cfg(not(all(windows, pwe_directstorage)))]
fn build_gpu_page_payload(
    _page: &Page,
) -> std::io::Result<
    Option<(
        Vec<u8>,
        u32,
        u32,
        Vec<crate::world_objects::GpuPageUploadRegion>,
    )>,
> {
    Ok(None)
}

fn append_gpu_page_payload(
    gpu_file: &mut File,
    page: &Page,
) -> std::io::Result<Option<GpuPageUploadMeta>> {
    // This sidecar performs another full GDeflate encode of each page during
    // the cold build. It is useful only when a later warm load can use the
    // DirectStorage GPU destination path, so keep it opt-in instead of charging
    // every first load for an optional upload optimisation.
    let enabled = std::env::var("PW_WORLD_GPU_CACHE_UPLOAD")
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false);
    if !enabled {
        return Ok(None);
    }
    let start = gpu_file.seek(SeekFrom::End(0))?;
    let payload = match build_gpu_page_payload(page) {
        Ok(payload) => payload,
        Err(error) => {
            crate::diagnostics::session(&format!(
                "[WorldPageCache] GPU page mirror skipped ({error}); keeping the checksummed CPU page"
            ));
            return Ok(None);
        }
    };
    let Some((raw, vertex_bytes, index_bytes, atlas_regions)) = payload else {
        return Ok(None);
    };
    let mut chunks = Vec::new();
    let mut raw_offset = 0u64;
    for raw_chunk in raw.chunks(IO_CHUNK) {
        let Some(compressed) = crate::direct_storage::gdeflate_compress(raw_chunk) else {
            gpu_file.set_len(start)?;
            gpu_file.seek(SeekFrom::End(0))?;
            return Ok(None);
        };
        if compressed.len() >= raw_chunk.len() {
            gpu_file.set_len(start)?;
            gpu_file.seek(SeekFrom::End(0))?;
            return Ok(None);
        }
        let current_offset = gpu_file.seek(SeekFrom::End(0))?;
        let file_offset = current_offset
            .checked_add(15)
            .map(|offset| offset & !15)
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "GPU sidecar alignment overflow",
                )
            })?;
        if file_offset != current_offset {
            const ZERO_PAD: [u8; 16] = [0; 16];
            gpu_file.write_all(&ZERO_PAD[..(file_offset - current_offset) as usize])?;
        }
        let stored_size = u32::try_from(compressed.len()).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "GPU sidecar block exceeds u32",
            )
        })?;
        let raw_size = u32::try_from(raw_chunk.len()).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "GPU sidecar raw block exceeds u32",
            )
        })?;
        let checksum: [u8; 32] = Sha256::digest(&compressed).into();
        gpu_file.write_all(&compressed)?;
        chunks.push(crate::world_objects::GpuPageUploadChunk {
            file_offset,
            stored_size,
            raw_size,
            raw_offset,
            codec: 1,
            checksum,
        });
        raw_offset += u64::from(raw_size);
    }
    if chunks.is_empty() || raw_offset != raw.len() as u64 {
        gpu_file.set_len(start)?;
        gpu_file.seek(SeekFrom::End(0))?;
        return Ok(None);
    }
    Ok(Some(GpuPageUploadMeta {
        raw_size: u32::try_from(raw.len()).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "GPU page sidecar exceeds u32",
            )
        })?,
        vertex_bytes,
        index_bytes,
        chunks,
        atlas_regions,
    }))
}

fn write_gpu_page_metadata(
    file: &mut File,
    hash: &mut Sha256,
    meta: Option<&GpuPageUploadMeta>,
) -> std::io::Result<()> {
    let Some(meta) = meta else {
        for value in [0u64; 5] {
            write_u64(file, hash, value)?;
        }
        return Ok(());
    };
    write_u64(file, hash, u64::from(meta.raw_size))?;
    write_u64(file, hash, u64::from(meta.vertex_bytes))?;
    write_u64(file, hash, u64::from(meta.index_bytes))?;
    write_u64(file, hash, meta.chunks.len() as u64)?;
    for chunk in &meta.chunks {
        write_u64(file, hash, chunk.file_offset)?;
        write_u32(file, hash, chunk.stored_size)?;
        write_u32(file, hash, chunk.raw_size)?;
        write_u64(file, hash, chunk.raw_offset)?;
        write_hashed(file, hash, &[chunk.codec])?;
        write_hashed(file, hash, &chunk.checksum)?;
    }
    write_u64(file, hash, meta.atlas_regions.len() as u64)?;
    for region in &meta.atlas_regions {
        write_u32(file, hash, region.mip_level)?;
        write_u64(file, hash, region.offset)?;
        write_u32(file, hash, region.row_pitch)?;
        write_u32(file, hash, region.width)?;
        write_u32(file, hash, region.height)?;
    }
    Ok(())
}

fn read_gpu_page_metadata(
    file: &mut BlockReader,
    hash: &mut Sha256,
    gpu_path: &Path,
    gpu_file_len: u64,
    gpu_end: &mut u64,
    vertex_count: usize,
    index_count: usize,
    atlas_len: usize,
    used_height: usize,
    shared_atlas: bool,
) -> Result<Option<crate::world_objects::GpuPageUpload>, String> {
    let raw_size = checked_count(read_u64(file, hash)?, MAX_GPU_PAGE_BYTES)?;
    let vertex_bytes = checked_count(read_u64(file, hash)?, u32::MAX as usize)?;
    let index_bytes = checked_count(read_u64(file, hash)?, u32::MAX as usize)?;
    let chunk_count = checked_count(read_u64(file, hash)?, MAX_GPU_PAGE_BYTES.div_ceil(IO_CHUNK))?;
    if raw_size == 0 {
        if vertex_bytes != 0 || index_bytes != 0 || chunk_count != 0 {
            return Err("empty GPU page record contains payload metadata".into());
        }
        let region_count = checked_count(read_u64(file, hash)?, 8)?;
        if region_count != 0 {
            return Err("empty GPU page record contains atlas regions".into());
        }
        return Ok(None);
    }
    if vertex_bytes
        != vertex_count
            .checked_mul(std::mem::size_of::<crate::gpu::Vertex>())
            .ok_or("GPU vertex byte count overflow")?
        || index_bytes
            != index_count
                .checked_mul(std::mem::size_of::<u32>())
                .ok_or("GPU index byte count overflow")?
        || vertex_bytes
            .checked_add(index_bytes)
            .ok_or("GPU vertex/index byte count overflow")?
            > raw_size
    {
        return Err("GPU page vertex/index byte counts do not match CPU page metadata".into());
    }
    let mut chunks = Vec::with_capacity(chunk_count);
    let mut expected_raw_offset = 0u64;
    for _ in 0..chunk_count {
        let file_offset = read_u64(file, hash)?;
        let stored_size = read_u32(file, hash)?;
        let raw_size = read_u32(file, hash)?;
        let raw_offset = read_u64(file, hash)?;
        let mut codec = [0u8; 1];
        read_hashed(file, hash, &mut codec)?;
        let mut checksum = [0u8; 32];
        read_hashed(file, hash, &mut checksum)?;
        if codec[0] != 1
            || stored_size == 0
            || raw_size == 0
            || raw_size as usize > IO_CHUNK
            || raw_offset != expected_raw_offset
            || file_offset % 16 != 0
            || file_offset < *gpu_end
            || file_offset - *gpu_end >= 16
            || file_offset
                .checked_add(u64::from(stored_size))
                .map_or(true, |end| end > gpu_file_len)
        {
            return Err("invalid or non-contiguous/aligned GPU page sidecar block".into());
        }
        expected_raw_offset = expected_raw_offset
            .checked_add(u64::from(raw_size))
            .ok_or("GPU page raw offset overflow")?;
        *gpu_end = file_offset
            .checked_add(u64::from(stored_size))
            .ok_or("GPU file offset overflow")?;
        chunks.push(crate::world_objects::GpuPageUploadChunk {
            file_offset,
            stored_size,
            raw_size,
            raw_offset,
            codec: codec[0],
            checksum,
        });
    }
    if expected_raw_offset != raw_size as u64 {
        return Err("GPU page sidecar blocks do not cover the payload".into());
    }
    let region_count = checked_count(read_u64(file, hash)?, 8)?;
    if region_count != if shared_atlas { 0 } else { 8 } {
        return Err("GPU page atlas region count does not match page sharing state".into());
    }
    let mut regions = Vec::with_capacity(region_count);
    let mut previous_mip = None;
    let mut end_of_regions = u64::try_from(
        vertex_bytes
            .checked_add(index_bytes)
            .ok_or("GPU geometry length overflow")?,
    )
    .map_err(|_| "GPU geometry length overflow")?;
    for _ in 0..region_count {
        let mip_level = read_u32(file, hash)?;
        let offset = read_u64(file, hash)?;
        let row_pitch = read_u32(file, hash)?;
        let width = read_u32(file, hash)?;
        let height = read_u32(file, hash)?;
        if mip_level > 7 || previous_mip.is_some_and(|prev| mip_level != prev + 1) {
            return Err("GPU atlas mip regions are not ordered".into());
        }
        let expected_width = (crate::world_objects::SIDE >> mip_level) as u32;
        let expected_height = (used_height >> mip_level) as u32;
        let row_bytes = width.checked_mul(4).ok_or("GPU atlas row width overflow")?;
        let expected_pitch = row_bytes
            .checked_add((GPU_UPLOAD_ALIGNMENT - 1) as u32)
            .map(|n| n & !((GPU_UPLOAD_ALIGNMENT - 1) as u32))
            .ok_or("GPU atlas pitch overflow")?;
        let region_bytes = u64::from(row_pitch)
            .checked_mul(u64::from(height))
            .ok_or("GPU atlas region size overflow")?;
        let region_end = offset
            .checked_add(region_bytes)
            .ok_or("GPU atlas region end overflow")?;
        if width != expected_width
            || height != expected_height
            || height == 0
            || row_pitch != expected_pitch
            || offset % GPU_UPLOAD_ALIGNMENT as u64 != 0
            || offset < end_of_regions
            || region_end > raw_size as u64
        {
            return Err("invalid GPU atlas mip region".into());
        }
        end_of_regions = region_end;
        previous_mip = Some(mip_level);
        regions.push(crate::world_objects::GpuPageUploadRegion {
            mip_level,
            offset,
            row_pitch,
            width,
            height,
        });
    }
    if !shared_atlas {
        if atlas_len != crate::world_objects::SIDE * used_height * 4 {
            return Err("GPU atlas mirror disagrees with the CPU atlas size".into());
        }
    }
    Ok(Some(crate::world_objects::GpuPageUpload {
        path: gpu_path.to_path_buf(),
        raw_size: raw_size as u32,
        vertex_bytes: vertex_bytes as u32,
        index_bytes: index_bytes as u32,
        chunks,
        atlas_regions: regions,
    }))
}

const BLOCK_MAGIC: &[u8; 8] = b"PWWBLK02";
const MAX_STORED_BLOCK: usize = IO_CHUNK * 4;

fn encode_blocks(path: &Path) -> std::io::Result<()> {
    let mut input = File::open(path)?;
    let tmp = path.with_extension("blocks.tmp");
    let mut output = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
    output.write_all(BLOCK_MAGIC)?;
    let mut raw = vec![0u8; IO_CHUNK];
    let mut compressed_blocks = 0usize;
    let mut raw_blocks = 0usize;
    loop {
        let mut used = 0;
        while used < raw.len() {
            let n = input.read(&mut raw[used..])?;
            if n == 0 {
                break;
            }
            used += n;
        }
        if used == 0 {
            break;
        }
        let block = &raw[..used];
        let compressed = crate::direct_storage::gdeflate_compress(block);
        let (codec, payload) = match compressed {
            Some(bytes) if bytes.len() < block.len() => {
                compressed_blocks += 1;
                (1u8, bytes)
            }
            _ => {
                raw_blocks += 1;
                (0u8, block.to_vec())
            }
        };
        let stored_len = u32::try_from(payload.len()).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "stored block too large")
        })?;
        let raw_len = u32::try_from(used).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "raw block too large")
        })?;
        output.write_all(&raw_len.to_le_bytes())?;
        output.write_all(&stored_len.to_le_bytes())?;
        output.write_all(&[codec])?;
        output.write_all(&Sha256::digest(block))?;
        output.write_all(&payload)?;
        if used < raw.len() {
            break;
        }
    }
    output.sync_all()?;
    drop(output);
    drop(input);
    fs::remove_file(path)?;
    fs::rename(&tmp, path)?;
    crate::diagnostics::session(&format!(
        "[WorldPageCache] v2 blocks published: {compressed_blocks} GDeflate, {raw_blocks} raw fallback blocks"
    ));
    if raw_blocks > 0 {
        crate::diagnostics::session(
            "[WorldPageCache] raw blocks were retained when GDeflate was unavailable, failed, or did not reduce block size",
        );
    }
    Ok(())
}

struct BlockReader {
    file: File,
    block: Vec<u8>,
    offset: usize,
    eof: bool,
}
impl BlockReader {
    fn open(mut file: File) -> std::io::Result<Self> {
        let mut magic = [0u8; 8];
        file.read_exact(&mut magic)?;
        if &magic != BLOCK_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "bad world-page block stream",
            ));
        }
        Ok(Self {
            file,
            block: Vec::new(),
            offset: 0,
            eof: false,
        })
    }

    fn next_block(&mut self) -> std::io::Result<bool> {
        let mut raw_len = [0u8; 4];
        let first = self.file.read(&mut raw_len)?;
        if first == 0 {
            self.eof = true;
            return Ok(false);
        }
        if first != raw_len.len() {
            self.file.read_exact(&mut raw_len[first..])?;
        }
        let raw_len = u32::from_le_bytes(raw_len) as usize;
        let mut stored_len = [0u8; 4];
        self.file.read_exact(&mut stored_len)?;
        let stored_len = u32::from_le_bytes(stored_len) as usize;
        let mut codec = [0u8; 1];
        self.file.read_exact(&mut codec)?;
        let mut expected_hash = [0u8; 32];
        self.file.read_exact(&mut expected_hash)?;
        if raw_len == 0 || raw_len > IO_CHUNK || stored_len == 0 || stored_len > MAX_STORED_BLOCK {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid world-page block lengths",
            ));
        }
        let mut payload = vec![0u8; stored_len];
        self.file.read_exact(&mut payload)?;
        let decoded = match codec[0] {
            0 if stored_len == raw_len => payload,
            1 => crate::direct_storage::gdeflate_decompress(&payload, raw_len)
                .ok_or_else(|| {
                    crate::diagnostics::session("[WorldPageCache] GDeflate block decode failed; invalidating cache and rebuilding through normal world loading");
                    std::io::Error::new(std::io::ErrorKind::InvalidData, "GDeflate decode unavailable or failed")
                })?,
            _ => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "unknown world-page block codec",
                ))
            }
        };
        if Sha256::digest(&decoded).as_slice() != &expected_hash[..] {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "world-page block checksum mismatch",
            ));
        }
        self.block = decoded;
        self.offset = 0;
        Ok(true)
    }
}
impl Read for BlockReader {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        if self.offset == self.block.len() {
            if self.eof || !self.next_block()? {
                return Ok(0);
            }
        }
        let n = out.len().min(self.block.len() - self.offset);
        out[..n].copy_from_slice(&self.block[self.offset..self.offset + n]);
        self.offset += n;
        Ok(n)
    }
}

pub(crate) struct Reader {
    dir: PathBuf,
    gpu_path: PathBuf,
    gpu_file_len: u64,
    gpu_end: u64,
    pages_file: Option<BlockReader>,
    pages: usize,
    next_page: usize,
    pub(crate) processed: usize,
    pub(crate) skipped: usize,
    pub(crate) atlas_pages: usize,
    pub(crate) atlas_bytes: usize,
}
impl Reader {
    pub(crate) fn open(key: &[u8; 32]) -> Option<Self> {
        let dir = final_dir(key);
        let bytes = fs::read(dir.join("manifest.bin")).ok()?;
        if bytes.len() != 8 + 32 + 8 * 6 + 32 || &bytes[..8] != CACHE_MAGIC {
            return None;
        }
        let split = bytes.len() - 32;
        if Sha256::digest(&bytes[..split]).as_slice() != &bytes[split..] {
            return None;
        }
        if &bytes[8..40] != key || u64::from_le_bytes(bytes[40..48].try_into().ok()?) != FORMAT {
            return None;
        }
        let pages = usize::try_from(u64::from_le_bytes(bytes[48..56].try_into().ok()?)).ok()?;
        if pages > MAX_CACHED_PAGES {
            return None;
        }
        let processed = usize::try_from(u64::from_le_bytes(bytes[56..64].try_into().ok()?)).ok()?;
        let skipped = usize::try_from(u64::from_le_bytes(bytes[64..72].try_into().ok()?)).ok()?;
        let atlas_pages =
            usize::try_from(u64::from_le_bytes(bytes[72..80].try_into().ok()?)).ok()?;
        let atlas_bytes =
            usize::try_from(u64::from_le_bytes(bytes[80..88].try_into().ok()?)).ok()?;
        if atlas_pages > pages {
            return None;
        }
        let gpu_path = dir.join("gpu-pages.bin");
        let mut gpu_file = File::open(&gpu_path).ok()?;
        let mut gpu_magic = [0u8; 8];
        gpu_file.read_exact(&mut gpu_magic).ok()?;
        if &gpu_magic != GPU_PAGE_MAGIC {
            return None;
        }
        let gpu_file_len = gpu_file.metadata().ok()?.len();
        let pages_file = BlockReader::open(File::open(dir.join("pages.bin")).ok()?).ok()?;
        Some(Self {
            gpu_path,
            gpu_file_len,
            gpu_end: GPU_PAGE_MAGIC.len() as u64,
            dir,
            pages_file: Some(pages_file),
            pages,
            next_page: 0,
            processed,
            skipped,
            atlas_pages,
            atlas_bytes,
        })
    }
    pub(crate) fn page_count(&self) -> usize {
        self.pages
    }
    pub(crate) fn invalidate(&mut self) {
        self.pages_file = None;
        match fs::remove_dir_all(&self.dir) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => crate::diagnostics::session(&format!(
                "[WorldPageCache] failed to remove invalidated cache {}: {error}",
                self.dir.display()
            )),
        }
    }
    pub(crate) fn complete(&mut self) -> Result<(), String> {
        if self.next_page != self.pages {
            return Err("incomplete page-cache traversal".into());
        }
        let mut trailing = [0; 1];
        if self
            .pages_file
            .as_mut()
            .ok_or("page cache file closed")?
            .read(&mut trailing)
            .map_err(|e| e.to_string())?
            != 0
        {
            return Err("trailing bytes in cached world page stream".into());
        }
        if self.gpu_end != self.gpu_file_len {
            return Err("trailing or unreferenced bytes in GPU page sidecar".into());
        }
        Ok(())
    }
    pub(crate) fn read_page(&mut self, index: usize) -> Result<Page, String> {
        if index != self.next_page || index >= self.pages {
            return Err("page-cache read order mismatch".into());
        }
        let file = self.pages_file.as_mut().ok_or("page cache file closed")?;
        let mut hash = Sha256::new();
        let mut magic = [0; 8];
        read_hashed(file, &mut hash, &mut magic)?;
        if &magic != PAGE_MAGIC {
            return Err("bad page-cache record magic".into());
        }
        let processed =
            usize::try_from(read_u64(file, &mut hash)?).map_err(|_| "processed count overflow")?;
        let used_height =
            usize::try_from(read_u64(file, &mut hash)?).map_err(|_| "page height overflow")?;
        let shared = read_u64(file, &mut hash)?;
        let vertex_count = checked_count(read_u64(file, &mut hash)?, MAX_CACHED_VERTICES)?;
        let index_count = checked_count(read_u64(file, &mut hash)?, MAX_CACHED_INDICES)?;
        let atlas_len = checked_count(
            read_u64(file, &mut hash)?,
            crate::world_objects::SIDE * crate::world_objects::SIDE * 4,
        )?;
        let mip_count = checked_count(read_u64(file, &mut hash)?, 7)?;
        let placement_count = checked_count(read_u64(file, &mut hash)?, MAX_CACHED_PLACEMENTS)?;
        let bounds_count = checked_count(read_u64(file, &mut hash)?, MAX_CACHED_PLACEMENTS)?;
        if !(128..=crate::world_objects::SIDE).contains(&used_height)
            || mip_count != if shared == u64::MAX { 7 } else { 0 }
            || bounds_count != placement_count
        {
            return Err("invalid cached page dimensions".into());
        }
        let mut byte = [0; 1];
        read_hashed(file, &mut hash, &mut byte)?;
        let page_has_sdr = byte[0] != 0;
        let mut page_min = [0.; 3];
        let mut page_max = [0.; 3];
        for value in page_min.iter_mut().chain(page_max.iter_mut()) {
            *value = read_f32(file, &mut hash)?;
        }
        let vertices = read_pod_vec::<crate::gpu::Vertex>(file, &mut hash, vertex_count)?;
        let indices = read_pod_vec::<u32>(file, &mut hash, index_count)?;
        if indices.iter().any(|&index| index as usize >= vertex_count) {
            return Err("cached page contains an out-of-range vertex index".into());
        }
        let atlas = read_byte_vec(file, &mut hash, atlas_len)?;
        let mut mips = Vec::with_capacity(mip_count);
        for level in 1..=mip_count {
            let expected = (crate::world_objects::SIDE >> level) * (used_height >> level) * 4;
            let len = checked_count(read_u64(file, &mut hash)?, expected)?;
            if len != expected {
                return Err("invalid cached mip size".into());
            }
            mips.push(read_byte_vec(file, &mut hash, len)?);
        }
        let mut placements = Vec::with_capacity(placement_count);
        for _ in 0..placement_count {
            let start = read_u32(file, &mut hash)?;
            let end = read_u32(file, &mut hash)?;
            let lod1 = LodRange {
                start: read_u32(file, &mut hash)?,
                end: read_u32(file, &mut hash)?,
                geometric_error: read_f32(file, &mut hash)?,
            };
            let lod2 = LodRange {
                start: read_u32(file, &mut hash)?,
                end: read_u32(file, &mut hash)?,
                geometric_error: read_f32(file, &mut hash)?,
            };
            let export_id = read_u32(file, &mut hash)?;
            let order = read_u64(file, &mut hash)?;
            let mut flags = [0; 2];
            read_hashed(file, &mut hash, &mut flags)?;
            if start > end
                || end as usize > index_count
                || lod1.start > lod1.end
                || lod1.end as usize > index_count
                || lod2.start > lod2.end
                || lod2.end as usize > index_count
                || !lod1.geometric_error.is_finite()
                || lod1.geometric_error < 0.0
                || !lod2.geometric_error.is_finite()
                || lod2.geometric_error < 0.0
            {
                return Err("invalid cached placement/LOD index range or geometric error".into());
            }
            placements.push(PlacementRange {
                start,
                end,
                lod1,
                lod2,
                export_id,
                order,
                visibility: crate::scenery_visibility::Visibility {
                    reflect: flags[0] != 0,
                    refract: flags[1] != 0,
                },
            });
        }
        let mut bounds = Vec::with_capacity(bounds_count);
        for _ in 0..bounds_count {
            let mut min = [0.; 3];
            let mut max = [0.; 3];
            for value in min.iter_mut().chain(max.iter_mut()) {
                *value = read_f32(file, &mut hash)?;
            }
            read_hashed(file, &mut hash, &mut byte)?;
            bounds.push(PlacementBounds {
                min,
                max,
                has_sdr: byte[0] != 0,
            });
        }
        let gpu_upload = read_gpu_page_metadata(
            file,
            &mut hash,
            &self.gpu_path,
            self.gpu_file_len,
            &mut self.gpu_end,
            vertex_count,
            index_count,
            atlas_len,
            used_height,
            shared != u64::MAX,
        )?;
        let mut expected_hash = [0; 32];
        file.read_exact(&mut expected_hash)
            .map_err(|e| e.to_string())?;
        let actual_hash = hash.finalize();
        if expected_hash.as_slice() != actual_hash.as_slice() {
            return Err("cached world page checksum mismatch".into());
        }
        if shared == u64::MAX && atlas.len() != crate::world_objects::SIDE * used_height * 4 {
            return Err("cached atlas size mismatch".into());
        }
        if shared != u64::MAX && atlas_len != 0 {
            return Err("shared page contains an atlas copy".into());
        }
        let shared_atlas = if shared == u64::MAX {
            None
        } else {
            Some(usize::try_from(shared).map_err(|_| "shared atlas index overflow")?)
        };
        let rt_ranges = placements
            .iter()
            .map(|placement| (placement.start, placement.end))
            .collect();
        let page = Page {
            gpu_upload,
            vertices,
            indices,
            atlas,
            shared_atlas,
            processed,
            used_height,
            mips,
            placements,
            rt_ranges,
            bounds,
            page_min,
            page_max,
            page_has_sdr,
        };
        self.next_page += 1;
        Ok(page)
    }
}

fn checked_count(value: u64, max: usize) -> Result<usize, String> {
    let value = usize::try_from(value).map_err(|_| "page-cache length overflow")?;
    if value > max {
        return Err("page-cache allocation limit exceeded".into());
    }
    Ok(value)
}
fn read_hashed<R: Read>(file: &mut R, hash: &mut Sha256, bytes: &mut [u8]) -> Result<(), String> {
    file.read_exact(bytes).map_err(|e| e.to_string())?;
    hash.update(bytes);
    Ok(())
}
fn read_u64(file: &mut impl Read, hash: &mut Sha256) -> Result<u64, String> {
    let mut b = [0; 8];
    read_hashed(file, hash, &mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn read_u32(file: &mut impl Read, hash: &mut Sha256) -> Result<u32, String> {
    let mut b = [0; 4];
    read_hashed(file, hash, &mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_f32(file: &mut impl Read, hash: &mut Sha256) -> Result<f32, String> {
    Ok(f32::from_bits(read_u32(file, hash)?))
}
fn read_byte_vec(file: &mut impl Read, hash: &mut Sha256, len: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(len);
    let mut scratch = vec![0; IO_CHUNK.min(len.max(1))];
    let mut left = len;
    while left != 0 {
        let n = left.min(scratch.len());
        read_hashed(file, hash, &mut scratch[..n])?;
        out.extend_from_slice(&scratch[..n]);
        left -= n;
    }
    Ok(out)
}
fn read_pod_vec<T: bytemuck::Pod + bytemuck::Zeroable + Copy>(
    file: &mut impl Read,
    hash: &mut Sha256,
    count: usize,
) -> Result<Vec<T>, String> {
    let total = count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or("page-cache vector size overflow")?;
    let zero = <T as bytemuck::Zeroable>::zeroed();
    let mut out = vec![zero; count];
    let bytes = bytemuck::cast_slice_mut(&mut out);
    let size = std::mem::size_of::<T>();
    let chunk = (IO_CHUNK / size).max(1) * size;
    let mut offset = 0;
    while offset < total {
        let n = (total - offset).min(chunk);
        read_hashed(file, hash, &mut bytes[offset..offset + n])?;
        offset += n;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::Vertex;
    fn temp_cache_file() -> PathBuf {
        let nonce = std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("pwe-world-pages-v2-{nonce}.bin"))
    }

    #[test]
    fn v2_block_stream_round_trips_multiple_blocks() {
        let path = temp_cache_file();
        let original = vec![0x5au8; IO_CHUNK + 37];
        fs::write(&path, &original).unwrap();
        encode_blocks(&path).unwrap();
        let mut reader = BlockReader::open(File::open(&path).unwrap()).unwrap();
        let mut restored = Vec::new();
        reader.read_to_end(&mut restored).unwrap();
        assert_eq!(restored, original);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn v2_block_stream_rejects_a_corrupt_block_checksum() {
        let path = temp_cache_file();
        fs::write(&path, vec![0x33u8; 64]).unwrap();
        encode_blocks(&path).unwrap();
        let mut bytes = fs::read(&path).unwrap();
        // Header (8), raw length (4), stored length (4), codec (1), then SHA-256.
        bytes[17] ^= 0x80;
        fs::write(&path, bytes).unwrap();
        let mut reader = BlockReader::open(File::open(&path).unwrap()).unwrap();
        let mut restored = Vec::new();
        assert!(reader.read_to_end(&mut restored).is_err());
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn page_cache_round_trips_page_data_and_checksums() {
        let nonce = std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let digest = Sha256::digest(nonce.to_le_bytes());
        let mut key = [0; 32];
        key.copy_from_slice(&digest);
        let page = Page {
            gpu_upload: None,
            vertices: vec![Vertex {
                pos: [1., 2., 3.],
                normal: [0., 1., 0.],
                uv: [0.1, 0.2],
                color: [0.; 4],
                kind: 2.,
                diffuse: 7,
                night_diffuse: 9,
            }],
            indices: vec![0],
            atlas: vec![0; crate::world_objects::SIDE * 128 * 4],
            shared_atlas: None,
            processed: 5,
            used_height: 128,
            mips: Vec::new(),
            rt_ranges: Vec::new(),
            placements: vec![PlacementRange {
                start: 0,
                end: 1,
                lod1: LodRange {
                    start: 0,
                    end: 1,
                    geometric_error: 0.125,
                },
                lod2: LodRange {
                    start: 0,
                    end: 1,
                    geometric_error: 0.25,
                },
                export_id: 4,
                order: 12,
                visibility: crate::scenery_visibility::Visibility {
                    reflect: true,
                    refract: false,
                },
            }],
            bounds: Vec::new(),
            page_min: [f32::INFINITY; 3],
            page_max: [f32::NEG_INFINITY; 3],
            page_has_sdr: false,
        }
        .finish();
        let mut writer = Writer::new(key).unwrap();
        writer.write_page(&page).unwrap();
        writer.finish(5, 0, 0, 0).unwrap();
        let mut reader = Reader::open(&key).unwrap();
        let restored = reader.read_page(0).unwrap();
        reader.complete().unwrap();
        assert_eq!(restored.vertices[0].pos, page.vertices[0].pos);
        assert_eq!(restored.placements[0].order, 12);
        assert_eq!(restored.placements[0].lod1.geometric_error, 0.125);
        assert_eq!(restored.placements[0].lod2.geometric_error, 0.25);
        assert_eq!(restored.rt_ranges, vec![(0, 1)]);
        assert_eq!(restored.placements[0].visibility.reflect, true);
        reader.invalidate();
    }
}
