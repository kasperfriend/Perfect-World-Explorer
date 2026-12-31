//! Persistent disk cache of finished whole-world CPU pages.
//! Derived client data stays below the ignored runtime cache root.
use crate::{
    scene::Ornament,
    world_objects::{Page, PlacementBounds, PlacementRange},
};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    time::UNIX_EPOCH,
};

const CACHE_MAGIC: &[u8; 8] = b"PWWPAGE1";
const PAGE_MAGIC: &[u8; 8] = b"PWWPG001";
const INDEX_MAGIC: &[u8; 8] = b"PWWIDX01";
const FORMAT: u64 = 15;

/// Fast non-cryptographic 256-bit checksum (4 interleaved FNV-1a lanes) for
/// warm page-cache manifest and index verification on load.
fn fast_cache_checksum(bytes: &[u8]) -> [u8; 32] {
    let mut s = [
        0xcbf2_9ce4_8422_2325u64,
        0x8422_2325_cbf2_9ce4u64,
        0x517c_c1b7_2722_0a95u64,
        0x9e37_79b9_7f4a_7c15u64,
    ];
    for (i, chunk) in bytes.chunks(8).enumerate() {
        let mut word = [0u8; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        let v = u64::from_le_bytes(word);
        let lane = i & 3;
        s[lane] ^= v;
        s[lane] = s[lane].wrapping_mul(0x0100_0000_01b3);
    }
    let mut out = [0u8; 32];
    for (i, v) in s.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes());
    }
    out
}
const MAX_CACHED_PAGES: usize = 100_000;
const MAX_CACHED_RT_TRIS: usize = 512_000;
const RT_TRI_BYTES: usize = 72;

static GPU_BC_SUPPORTED: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_gpu_bc_supported(supported: bool) {
    GPU_BC_SUPPORTED.store(supported, Ordering::Relaxed);
}

pub(crate) fn gpu_bc_supported() -> bool {
    GPU_BC_SUPPORTED.load(Ordering::Relaxed)
}

fn cache_io<T>(operation: &str, path: &Path, result: std::io::Result<T>) -> Option<T> {
    match result {
        Ok(value) => Some(value),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => {
            eprintln!(
                "[WorldPageCache] {operation} {} failed: {error}",
                path.display()
            );
            None
        }
    }
}
const MAX_CACHED_VERTICES: usize = 16_000_000;
const MAX_CACHED_INDICES: usize = 100_000_000;
const MAX_CACHED_PLACEMENTS: usize = 10_000_000;
const IO_CHUNK: usize = 4 * 1024 * 1024;
const STREAM_BUFFER_BYTES: usize = 256 * 1024;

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
    let root = cache_io("canonicalizing world root", element, element.canonicalize())?;
    let mut hash = Sha256::new();
    hash.update(b"PWWORLD-FINAL-PAGES-V1");
    hash.update(FORMAT.to_le_bytes());
    hash.update((std::mem::size_of::<crate::gpu::Vertex>() as u64).to_le_bytes());
    hash.update(std::env::consts::ARCH.as_bytes());
    hash.update(root.to_string_lossy().as_bytes());
    hash.update((vertex_limit as u64).to_le_bytes());
    for name in ["litmodels.pck", "building.pck"] {
        let path = root.join(name);
        let metadata = cache_io("reading source metadata", &path, fs::metadata(&path))?;
        hash.update(name.as_bytes());
        hash.update(metadata.len().to_le_bytes());
        let modified = match metadata.modified() {
            Ok(modified) => modified,
            Err(error) => {
                eprintln!(
                    "[WorldPageCache] reading modification time for {} failed: {error}",
                    path.display()
                );
                return None;
            }
        };
        let modified = match modified.duration_since(UNIX_EPOCH) {
            Ok(modified) => modified,
            Err(error) => {
                eprintln!(
                    "[WorldPageCache] modification time for {} predates UNIX_EPOCH: {error}",
                    path.display()
                );
                return None;
            }
        };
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
    crate::app_paths::cache_root().join("world-pages-v1")
}
fn final_dir(key: &[u8; 32]) -> PathBuf {
    cache_root().join(hex(key))
}
fn write_hashed(file: &mut impl Write, hash: &mut Sha256, bytes: &[u8]) -> std::io::Result<()> {
    file.write_all(bytes)?;
    hash.update(bytes);
    Ok(())
}
fn write_u64(file: &mut impl Write, hash: &mut Sha256, value: u64) -> std::io::Result<()> {
    write_hashed(file, hash, &value.to_le_bytes())
}
fn write_u32(file: &mut impl Write, hash: &mut Sha256, value: u32) -> std::io::Result<()> {
    write_hashed(file, hash, &value.to_le_bytes())
}
fn write_f32(file: &mut impl Write, hash: &mut Sha256, value: f32) -> std::io::Result<()> {
    write_u32(file, hash, value.to_bits())
}

/// Cache sections are independently framed. If Zstandard is not smaller than
/// the source, retain the original bytes instead of growing incompressible BC
/// payloads. The raw length is already carried by each page's metadata.
fn write_compressed_section(
    file: &mut impl Write,
    hash: &mut Sha256,
    bytes: &[u8],
) -> std::io::Result<()> {
    if bytes.is_empty() {
        write_hashed(file, hash, &[0])?;
        return write_u64(file, hash, 0);
    }
    thread_local! {
        static COMPRESSOR: std::cell::RefCell<(Option<zstd::bulk::Compressor<'static>>, Vec<u8>)> =
            const { std::cell::RefCell::new((None, Vec::new())) };
    }
    // Reuse both the zstd CCtx and output scratch buffer per thread to avoid
    // 18+ multi-MiB heap allocations per cached world page.
    let bound = zstd::zstd_safe::compress_bound(bytes.len());
    COMPRESSOR.with(|cell| {
        let mut guard = cell.borrow_mut();
        let (compressor, scratch) = &mut *guard;
        if compressor.is_none() {
            *compressor = zstd::bulk::Compressor::new(1).ok();
        }
        if scratch.len() < bound {
            scratch.resize(bound, 0);
        }
        let written = match compressor.as_mut() {
            Some(c) => c.compress_to_buffer(bytes, scratch),
            None => zstd::bulk::compress_to_buffer(bytes, scratch, 1),
        }?;
        if written < bytes.len() {
            write_hashed(file, hash, &[1])?;
            write_u64(file, hash, written as u64)?;
            write_hashed(file, hash, &scratch[..written])
        } else {
            write_hashed(file, hash, &[0])?;
            write_u64(file, hash, bytes.len() as u64)?;
            write_hashed(file, hash, bytes)
        }
    })
}

pub(crate) fn encode_page_record(page: &Page) -> std::io::Result<Vec<u8>> {
    let mut out = Vec::with_capacity(256 * 1024);
    encode_page_record_into(page, &mut out)?;
    Ok(out)
}

fn encode_page_record_into(page: &Page, file: &mut impl Write) -> std::io::Result<()> {
    let mut hash = Sha256::new();
    // Slim GPU-ready cache record: when BC1/BC3 levels AND pre-extracted RT
    // triangles are both available on a BC-capable GPU, store only the mip-2
    // thumbnail instead of the full ~85 MiB RGBA8 atlas + 6 unused mips.
    let slim_bc = page.shared_atlas.is_none()
        && gpu_bc_supported()
        && page.compressed_atlas.is_some()
        && page.rt_triangles.is_some()
        && page.mips.len() == 7;
    let stored_atlas_len = if slim_bc { 0usize } else { page.atlas.len() };
    let stored_mip_count = if slim_bc { 1usize } else { page.mips.len() };
    write_hashed(file, &mut hash, PAGE_MAGIC)?;
    for value in [
        page.processed as u64,
        page.used_height as u64,
        page.shared_atlas.map(|n| n as u64).unwrap_or(u64::MAX),
        page.vertices.len() as u64,
        page.indices.len() as u64,
        stored_atlas_len as u64,
        stored_mip_count as u64,
        page.placements.len() as u64,
        page.bounds.len() as u64,
    ] {
        write_u64(file, &mut hash, value)?;
    }
    write_hashed(file, &mut hash, &[u8::from(page.page_has_sdr)])?;
    for value in page.page_min.into_iter().chain(page.page_max) {
        write_f32(file, &mut hash, value)?;
    }
    write_compressed_section(file, &mut hash, bytemuck::cast_slice(&page.vertices))?;
    write_compressed_section(file, &mut hash, bytemuck::cast_slice(&page.indices))?;
    if slim_bc {
        write_compressed_section(file, &mut hash, &[])?;
        let thumb = &page.mips[1];
        write_u64(file, &mut hash, thumb.len() as u64)?;
        write_compressed_section(file, &mut hash, thumb)?;
    } else {
        write_compressed_section(file, &mut hash, &page.atlas)?;
        for mip in &page.mips {
            write_u64(file, &mut hash, mip.len() as u64)?;
            write_compressed_section(file, &mut hash, mip)?;
        }
    }
    write_u64(file, &mut hash, page.pbr_atlas.len() as u64)?;
    write_compressed_section(file, &mut hash, &page.pbr_atlas)?;
    let compressed_tag = match page.compressed_atlas.as_ref().map(|c| c.format) {
        None => 0,
        Some(crate::scenery_bc::AtlasFormat::Bc1) => 1,
        Some(crate::scenery_bc::AtlasFormat::Bc3) => 2,
    };
    write_hashed(file, &mut hash, &[compressed_tag])?;
    if let Some(compressed) = &page.compressed_atlas {
        write_u64(file, &mut hash, compressed.levels.len() as u64)?;
        for level in &compressed.levels {
            write_u64(file, &mut hash, level.len() as u64)?;
            write_compressed_section(file, &mut hash, level)?;
        }
    } else {
        write_u64(file, &mut hash, 0)?;
    }
    for placement in &page.placements {
        write_u32(file, &mut hash, placement.start)?;
        write_u32(file, &mut hash, placement.end)?;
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
    if let Some((tris, diag)) = &page.rt_triangles {
        write_hashed(file, &mut hash, &[1])?;
        write_hashed(file, &mut hash, &[u8::from(diag.used_thumb_atlas)])?;
        for value in [
            diag.total_tris,
            diag.opaque_tris,
            diag.masked_tris,
            diag.semi_unmasked_tris,
            diag.dropped_transparent_tris,
            diag.degenerate_tris,
            diag.untextured_tris,
            tris.len(),
        ] {
            write_u64(file, &mut hash, value as u64)?;
        }
        let mut raw_tris = Vec::with_capacity(tris.len() * RT_TRI_BYTES);
        for tri in tris.iter() {
            for v in tri
                .a
                .into_iter()
                .chain(tri.b)
                .chain(tri.c)
                .chain(tri.normal)
                .chain(tri.albedo)
            {
                raw_tris.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            raw_tris.extend_from_slice(&tri.opacity.to_bits().to_le_bytes());
            raw_tris.extend_from_slice(&tri.alpha_mask.to_le_bytes());
        }
        write_compressed_section(file, &mut hash, &raw_tris)?;
    } else {
        write_hashed(file, &mut hash, &[0])?;
    }
    file.write_all(&hash.finalize())?;
    Ok(())
}

pub(crate) struct Writer {
    key: [u8; 32],
    temp: PathBuf,
    final_dir: PathBuf,
    pages_file: Option<BufWriter<File>>,
    offsets: Vec<(u64, u64)>,
    written_bytes: u64,
    pages: usize,
    published: bool,
}
impl Writer {
    pub(crate) fn new(key: [u8; 32]) -> std::io::Result<Self> {
        let parent = cache_root();
        fs::create_dir_all(&parent)?;
        let final_dir = final_dir(&key);
        let nonce = match std::time::SystemTime::now().duration_since(UNIX_EPOCH) {
            Ok(duration) => duration.as_nanos(),
            Err(error) => {
                eprintln!("[WorldPageCache] system clock is before UNIX_EPOCH; using process id and cache key only: {error}");
                0
            }
        };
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
        Ok(Self {
            key,
            temp,
            final_dir,
            pages_file: Some(BufWriter::with_capacity(STREAM_BUFFER_BYTES, pages_file)),
            offsets: Vec::new(),
            written_bytes: 0,
            pages: 0,
            published: false,
        })
    }
    pub(crate) fn write_encoded_record(&mut self, encoded: &[u8]) -> std::io::Result<()> {
        let file = self.pages_file.as_mut().expect("page cache file open");
        let record_start = self.written_bytes;
        file.write_all(encoded)?;
        let record_len = encoded.len() as u64;
        self.written_bytes = self.written_bytes.saturating_add(record_len);
        self.offsets.push((record_start, record_len));
        self.pages += 1;
        Ok(())
    }
    pub(crate) fn write_page(&mut self, page: &Page) -> std::io::Result<()> {
        let record_start = self.written_bytes;
        let record_len = {
            let file = self.pages_file.as_mut().expect("page cache file open");
            let mut counted = CountingWriter {
                inner: file,
                bytes: 0,
            };
            encode_page_record_into(page, &mut counted)?;
            counted.bytes
        };
        self.written_bytes = self.written_bytes.saturating_add(record_len);
        self.offsets.push((record_start, record_len));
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
        pages_file.get_ref().sync_all()?;
        drop(pages_file);
        // Sidecar offset table enables parallel random-access warm-cache reads
        // (including DirectStorage range reads on Windows) while staying 100%
        // compatible with legacy sequential readers.
        let index_tmp = self.temp.join("pages.idx.tmp");
        let mut index_file = BufWriter::new(File::create(&index_tmp)?);
        let mut index_bytes = Vec::with_capacity(16 + self.offsets.len() * 16 + 32);
        index_bytes.extend_from_slice(INDEX_MAGIC);
        index_bytes.extend_from_slice(&(self.offsets.len() as u64).to_le_bytes());
        for &(offset, len) in &self.offsets {
            index_bytes.extend_from_slice(&offset.to_le_bytes());
            index_bytes.extend_from_slice(&len.to_le_bytes());
        }
        let index_digest = fast_cache_checksum(&index_bytes);
        index_bytes.extend_from_slice(&index_digest);
        index_file.write_all(&index_bytes)?;
        index_file.flush()?;
        index_file.get_ref().sync_all()?;
        drop(index_file);
        fs::rename(&index_tmp, self.temp.join("pages.idx"))?;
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
        let digest = fast_cache_checksum(&bytes);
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
            match fs::remove_dir_all(&self.temp) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => eprintln!(
                    "[WorldPageCache] removing temporary cache directory {} failed: {error}",
                    self.temp.display()
                ),
            }
        }
    }
}

struct CountingWriter<'a, W> {
    inner: &'a mut W,
    bytes: u64,
}
impl<W: Write> Write for CountingWriter<'_, W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let written = self.inner.write(buf)?;
        self.bytes = self.bytes.saturating_add(written as u64);
        Ok(written)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

fn read_page_index(dir: &Path, expected_pages: usize, file_len: u64) -> Option<Vec<(u64, u64)>> {
    let idx_path = dir.join("pages.idx");
    let bytes = cache_io("reading page index", &idx_path, fs::read(&idx_path))?;
    let expected_len = 8 + 8 + expected_pages.checked_mul(16)? + 32;
    if bytes.len() != expected_len || &bytes[..8] != INDEX_MAGIC {
        return None;
    }
    let split = bytes.len() - 32;
    if fast_cache_checksum(&bytes[..split]).as_slice() != &bytes[split..] {
        return None;
    }
    let count = usize::try_from(u64::from_le_bytes(bytes[8..16].try_into().ok()?)).ok()?;
    if count != expected_pages {
        return None;
    }
    let mut offsets = Vec::with_capacity(count);
    let mut cursor = 16usize;
    let mut expected_offset = 0u64;
    for _ in 0..count {
        let offset = u64::from_le_bytes(bytes[cursor..cursor + 8].try_into().ok()?);
        let len = u64::from_le_bytes(bytes[cursor + 8..cursor + 16].try_into().ok()?);
        cursor += 16;
        if offset != expected_offset || offset.checked_add(len)? > file_len {
            return None;
        }
        expected_offset = offset.checked_add(len)?;
        offsets.push((offset, len));
    }
    if expected_offset != file_len {
        return None;
    }
    Some(offsets)
}

fn read_exact_at(file: &File, offset: u64, buf: &mut [u8]) -> Result<(), String> {
    #[cfg(windows)]
    {
        if buf.len() >= 16 * 1024 && crate::direct_storage::read_range(file, offset, buf) {
            return Ok(());
        }
        use std::os::windows::fs::FileExt;
        let mut pos = 0usize;
        while pos < buf.len() {
            let n = file
                .seek_read(&mut buf[pos..], offset + pos as u64)
                .map_err(|e| e.to_string())?;
            if n == 0 {
                return Err("unexpected EOF reading cached world page".into());
            }
            pos += n;
        }
        Ok(())
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset).map_err(|e| e.to_string())
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = (file, offset, buf);
        Err("positioned cache reads unavailable on this platform".into())
    }
}

pub(crate) struct Reader {
    dir: PathBuf,
    pages_file: Option<BufReader<File>>,
    offsets: Option<Vec<(u64, u64)>>,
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
        let manifest = dir.join("manifest.bin");
        let bytes = cache_io("reading cache manifest", &manifest, fs::read(&manifest))?;
        let reject = |reason: &str| {
            eprintln!(
                "[WorldPageCache] rejecting cache {}: {reason}",
                dir.display()
            );
            None
        };
        if bytes.len() != 8 + 32 + 8 * 6 + 32 {
            return reject("manifest has an invalid length");
        }
        if &bytes[..8] != CACHE_MAGIC {
            return reject("manifest magic does not match");
        }
        let split = bytes.len() - 32;
        if fast_cache_checksum(&bytes[..split]).as_slice() != &bytes[split..] {
            return reject("manifest checksum does not match");
        }
        if &bytes[8..40] != key {
            return reject("manifest belongs to a different world");
        }
        let read_u64 = |offset: usize| {
            u64::from_le_bytes(
                bytes[offset..offset + 8]
                    .try_into()
                    .expect("fixed manifest length was validated above"),
            )
        };
        if read_u64(40) != FORMAT {
            return reject("manifest format version is unsupported");
        }
        let read_usize = |offset: usize| usize::try_from(read_u64(offset));
        let pages = match read_usize(48) {
            Ok(value) => value,
            Err(_) => return reject("cached page count does not fit this build"),
        };
        if pages > MAX_CACHED_PAGES {
            return reject("cached page count exceeds the safety limit");
        }
        let processed = match read_usize(56) {
            Ok(value) => value,
            Err(_) => return reject("processed-page count does not fit this build"),
        };
        let skipped = match read_usize(64) {
            Ok(value) => value,
            Err(_) => return reject("skipped-page count does not fit this build"),
        };
        let atlas_pages = match read_usize(72) {
            Ok(value) => value,
            Err(_) => return reject("atlas-page count does not fit this build"),
        };
        let atlas_bytes = match read_usize(80) {
            Ok(value) => value,
            Err(_) => return reject("atlas byte count does not fit this build"),
        };
        if atlas_pages > pages {
            return reject("atlas-page count exceeds the total page count");
        }
        let pages_path = dir.join("pages.bin");
        let pages_file = cache_io(
            "opening cached page data",
            &pages_path,
            File::open(&pages_path),
        )?;
        let offsets = pages_file
            .metadata()
            .ok()
            .and_then(|meta| read_page_index(&dir, pages, meta.len()));
        Some(Self {
            dir,
            pages_file: Some(BufReader::with_capacity(STREAM_BUFFER_BYTES, pages_file)),
            offsets,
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
    /// Parallel random-access batch read using the `pages.idx` offset table
    /// (with DirectStorage range reads on Windows for records >= 64 KiB).
    /// Returns `None` if the cache lacks a valid sidecar index so the caller
    /// transparently falls back to sequential `read_page`.
    pub(crate) fn read_batch_parallel(
        &mut self,
        start: usize,
        end: usize,
    ) -> Option<Result<Vec<Page>, String>> {
        let offsets = self.offsets.as_ref()?;
        if start != self.next_page || start >= end || end > self.pages {
            return Some(Err("page-cache parallel batch range mismatch".into()));
        }
        let file = match self.pages_file.as_ref().map(|r| r.get_ref()) {
            Some(f) => f,
            None => return Some(Err("page cache file closed".into())),
        };
        let slice = &offsets[start..end];
        let results: Vec<Result<Page, String>> = std::thread::scope(|scope| {
            let handles: Vec<_> = slice
                .iter()
                .map(|&(offset, len)| {
                    scope.spawn(move || {
                        let byte_len =
                            usize::try_from(len).map_err(|_| "cached page length overflow")?;
                        let mut raw = vec![0u8; byte_len];
                        read_exact_at(file, offset, &mut raw)?;
                        let mut cursor = std::io::Cursor::new(raw.as_slice());
                        let page = decode_page_record(&mut cursor)?;
                        if cursor.position() as usize != byte_len {
                            return Err("trailing bytes in indexed cached page record".into());
                        }
                        Ok(page)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err("page cache worker panicked".into()))
                })
                .collect()
        });
        let mut pages = Vec::with_capacity(results.len());
        for result in results {
            match result {
                Ok(page) => pages.push(page),
                Err(error) => return Some(Err(error)),
            }
        }
        self.next_page = end;
        Some(Ok(pages))
    }
    /// Stream all cached pages using a persistent worker pool backed by
    /// `pages.idx` offsets (no per-batch thread spawn, no lockstep wave
    /// barriers). Yields pages in strict index order for `shared_atlas` safety.
    pub(crate) fn for_each_page_streaming(
        &mut self,
        workers: usize,
        mut on_page: impl FnMut(usize, Page) -> bool,
    ) -> Option<Result<(), String>> {
        let offsets = self.offsets.as_ref()?;
        let total = offsets.len();
        if self.next_page != 0 {
            return Some(Err("page-cache stream must start at page 0".into()));
        }
        if total == 0 {
            return Some(Ok(()));
        }
        let file = match self.pages_file.as_ref().map(|r| r.get_ref()) {
            Some(f) => f,
            None => return Some(Err("page cache file closed".into())),
        };
        let worker_count = workers.clamp(1, total);
        let cursor = AtomicUsize::new(0);
        let cancelled = AtomicBool::new(false);
        let (tx, rx) = mpsc::sync_channel::<(usize, Result<Page, String>)>(
            worker_count.saturating_mul(2).max(4),
        );
        let stream_result = std::thread::scope(|scope| -> Result<(), String> {
            for _ in 0..worker_count {
                let tx = tx.clone();
                let cursor_ref = &cursor;
                let cancelled_ref = &cancelled;
                scope.spawn(move || {
                    let mut scratch = Vec::new();
                    loop {
                        if cancelled_ref.load(Ordering::Relaxed) {
                            break;
                        }
                        let index = cursor_ref.fetch_add(1, Ordering::Relaxed);
                        if index >= total {
                            break;
                        }
                        let (offset, len) = offsets[index];
                        let result = (|| -> Result<Page, String> {
                            let byte_len = usize::try_from(len)
                                .map_err(|_| "cached page length overflow")?;
                            if scratch.len() < byte_len {
                                scratch.resize(byte_len, 0);
                            }
                            read_exact_at(file, offset, &mut scratch[..byte_len])?;
                            let mut cur = std::io::Cursor::new(&scratch[..byte_len]);
                            let mut page = decode_page_record(&mut cur)?;
                            if cur.position() as usize != byte_len {
                                return Err(
                                    "trailing bytes in indexed cached page record".into(),
                                );
                            }
                            if page.compressed_atlas.is_none() && !page.atlas.is_empty() {
                                if let Err(error) = page.prepare_compressed_atlas() {
                                    eprintln!(
                                        "Cached whole-world atlas BC compression unavailable; using RGBA8: {error}"
                                    );
                                }
                            }
                            if page.rt_triangles.is_none() && !page.atlas.is_empty() {
                                page.prepare_rt_triangles();
                            }
                            page.prepare_narrow_indices();
                            Ok(page)
                        })();
                        if tx.send((index, result)).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(tx);
            let mut pending: BTreeMap<usize, Page> = BTreeMap::new();
            let mut next_expected = 0usize;
            for (index, result) in rx {
                let page = match result {
                    Ok(page) => page,
                    Err(error) => {
                        cancelled.store(true, Ordering::Relaxed);
                        return Err(error);
                    }
                };
                pending.insert(index, page);
                while let Some(ready) = pending.remove(&next_expected) {
                    if !on_page(next_expected, ready) {
                        cancelled.store(true, Ordering::Relaxed);
                        self.next_page = next_expected;
                        return Ok(());
                    }
                    next_expected += 1;
                }
            }
            self.next_page = next_expected;
            if !cancelled.load(Ordering::Relaxed) && next_expected != total {
                return Err("page-cache streaming worker exited early".into());
            }
            Ok(())
        });
        Some(stream_result)
    }
    pub(crate) fn invalidate(&mut self) {
        self.pages_file = None;
        match fs::remove_dir_all(&self.dir) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => eprintln!(
                "[WorldPageCache] removing invalid cache directory {} failed: {error}",
                self.dir.display()
            ),
        }
    }
    pub(crate) fn complete(&mut self) -> Result<(), String> {
        if self.next_page != self.pages {
            return Err("incomplete page-cache traversal".into());
        }
        if self.offsets.is_some() {
            // Index validation already confirmed exact end-of-file coverage.
            return Ok(());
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
        Ok(())
    }
    pub(crate) fn read_page(&mut self, index: usize) -> Result<Page, String> {
        if index != self.next_page || index >= self.pages {
            return Err("page-cache read order mismatch".into());
        }
        let file = self.pages_file.as_mut().ok_or("page cache file closed")?;
        let page = decode_page_record(file)?;
        self.next_page += 1;
        Ok(page)
    }
}

fn decode_page_record(file: &mut impl Read) -> Result<Page, String> {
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
    let slim_bc = shared == u64::MAX && atlas_len == 0 && mip_count == 1;
    let valid_mips = if shared == u64::MAX {
        mip_count == 7 || slim_bc
    } else {
        mip_count == 0
    };
    if !(128..=crate::world_objects::SIDE).contains(&used_height)
        || !valid_mips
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
    let atlas = read_compressed_section(file, &mut hash, atlas_len)?;
    let mips = if slim_bc {
        let expected = (crate::world_objects::SIDE >> 2) * (used_height >> 2) * 4;
        let len = checked_count(read_u64(file, &mut hash)?, expected)?;
        if len != expected {
            return Err("invalid cached slim mip-2 thumbnail size".into());
        }
        let thumb = read_compressed_section(file, &mut hash, len)?;
        vec![Vec::new(), thumb]
    } else {
        let mut mips = Vec::with_capacity(mip_count);
        for level in 1..=mip_count {
            let expected = (crate::world_objects::SIDE >> level) * (used_height >> level) * 4;
            let len = checked_count(read_u64(file, &mut hash)?, expected)?;
            if len != expected {
                return Err("invalid cached mip size".into());
            }
            mips.push(read_compressed_section(file, &mut hash, len)?);
        }
        mips
    };
    let max_pbr = crate::world_objects::PBR_SIDE * (crate::world_objects::SIDE / 2) * 4;
    let pbr_len = checked_count(read_u64(file, &mut hash)?, max_pbr)?;
    let pbr_atlas = read_compressed_section(file, &mut hash, pbr_len)?;
    let mut compressed_tag = [0u8; 1];
    read_hashed(file, &mut hash, &mut compressed_tag)?;
    let compressed_count = checked_count(read_u64(file, &mut hash)?, 8)?;
    let compressed_atlas = match compressed_tag[0] {
        0 if compressed_count == 0 => None,
        1 | 2 if compressed_count == 8 => {
            let format = if compressed_tag[0] == 1 {
                crate::scenery_bc::AtlasFormat::Bc1
            } else {
                crate::scenery_bc::AtlasFormat::Bc3
            };
            let block_bytes = format.bytes_per_block();
            let mut levels = Vec::with_capacity(8);
            let mut total_bytes = 0usize;
            for level in 0..8u32 {
                let width = (crate::world_objects::SIDE as u32 >> level).max(1);
                let height = (used_height as u32 >> level).max(1);
                let expected =
                    width.div_ceil(4) as usize * height.div_ceil(4) as usize * block_bytes;
                let len = checked_count(read_u64(file, &mut hash)?, expected)?;
                if len != expected {
                    return Err("invalid cached compressed atlas mip size".into());
                }
                total_bytes = total_bytes
                    .checked_add(len)
                    .ok_or("cached compressed atlas size overflow")?;
                levels.push(read_compressed_section(file, &mut hash, len)?);
            }
            Some(crate::scenery_bc::CompressedAtlas {
                format,
                levels,
                total_bytes,
            })
        }
        _ => return Err("invalid cached compressed atlas marker/level count".into()),
    };
    let mut placements = Vec::with_capacity(placement_count);
    for _ in 0..placement_count {
        let start = read_u32(file, &mut hash)?;
        let end = read_u32(file, &mut hash)?;
        let export_id = read_u32(file, &mut hash)?;
        let order = read_u64(file, &mut hash)?;
        let mut flags = [0; 2];
        read_hashed(file, &mut hash, &mut flags)?;
        if start > end || end as usize > index_count {
            return Err("invalid cached placement index range".into());
        }
        placements.push(PlacementRange {
            start,
            end,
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
    let mut rt_tag = [0u8; 1];
    read_hashed(file, &mut hash, &mut rt_tag)?;
    let rt_triangles = match rt_tag[0] {
        0 => None,
        1 => {
            let mut thumb_flag = [0u8; 1];
            read_hashed(file, &mut hash, &mut thumb_flag)?;
            let total_tris = usize::try_from(read_u64(file, &mut hash)?)
                .map_err(|_| "rt total_tris overflow")?;
            let opaque_tris = usize::try_from(read_u64(file, &mut hash)?)
                .map_err(|_| "rt opaque_tris overflow")?;
            let masked_tris = usize::try_from(read_u64(file, &mut hash)?)
                .map_err(|_| "rt masked_tris overflow")?;
            let semi_unmasked_tris = usize::try_from(read_u64(file, &mut hash)?)
                .map_err(|_| "rt semi_unmasked_tris overflow")?;
            let dropped_transparent_tris = usize::try_from(read_u64(file, &mut hash)?)
                .map_err(|_| "rt dropped_transparent_tris overflow")?;
            let degenerate_tris = usize::try_from(read_u64(file, &mut hash)?)
                .map_err(|_| "rt degenerate_tris overflow")?;
            let untextured_tris = usize::try_from(read_u64(file, &mut hash)?)
                .map_err(|_| "rt untextured_tris overflow")?;
            let tri_count = checked_count(read_u64(file, &mut hash)?, MAX_CACHED_RT_TRIS)?;
            let raw_len = tri_count
                .checked_mul(RT_TRI_BYTES)
                .ok_or("rt triangle byte length overflow")?;
            let raw_tris = read_compressed_section(file, &mut hash, raw_len)?;
            let mut tris = Vec::with_capacity(tri_count);
            for chunk in raw_tris.chunks_exact(RT_TRI_BYTES) {
                let rf = |i: usize| {
                    f32::from_le_bytes(chunk[i..i + 4].try_into().expect("fixed 72-byte chunk"))
                };
                let alpha_mask =
                    u64::from_le_bytes(chunk[64..72].try_into().expect("fixed 72-byte chunk"));
                tris.push(crate::world_objects::RtMeshTriangle {
                    a: [rf(0), rf(4), rf(8)],
                    b: [rf(12), rf(16), rf(20)],
                    c: [rf(24), rf(28), rf(32)],
                    normal: [rf(36), rf(40), rf(44)],
                    albedo: [rf(48), rf(52), rf(56)],
                    opacity: rf(60),
                    alpha_mask,
                });
            }
            Some((
                tris.into(),
                crate::world_objects::RtPageDiag {
                    used_thumb_atlas: thumb_flag[0] != 0,
                    total_tris,
                    opaque_tris,
                    masked_tris,
                    semi_unmasked_tris,
                    dropped_transparent_tris,
                    degenerate_tris,
                    untextured_tris,
                },
            ))
        }
        _ => return Err("invalid cached rt triangle marker".into()),
    };
    let mut expected_hash = [0; 32];
    file.read_exact(&mut expected_hash)
        .map_err(|e| e.to_string())?;
    let actual_hash = hash.finalize();
    if expected_hash.as_slice() != actual_hash.as_slice() {
        return Err("cached world page checksum mismatch".into());
    }
    if shared == u64::MAX && !slim_bc && atlas.len() != crate::world_objects::SIDE * used_height * 4
    {
        return Err("cached atlas size mismatch".into());
    }
    if shared != u64::MAX && atlas_len != 0 {
        return Err("shared page contains an atlas copy".into());
    }
    let pbr_expected = crate::world_objects::PBR_SIDE * (used_height / 2).max(1) * 4;
    if shared == u64::MAX && !pbr_atlas.is_empty() && pbr_atlas.len() != pbr_expected {
        return Err("cached PBR atlas size mismatch".into());
    }
    if shared != u64::MAX && !pbr_atlas.is_empty() {
        return Err("shared page contains a PBR atlas copy".into());
    }
    let shared_atlas = if shared == u64::MAX {
        None
    } else {
        Some(usize::try_from(shared).map_err(|_| "shared atlas index overflow")?)
    };
    let page = Page {
        vertices,
        indices,
        atlas,
        pbr_atlas,
        pbr_mips: Vec::new(),
        compressed_atlas,
        shared_atlas,
        processed,
        used_height,
        mips,
        placements,
        bounds,
        page_min,
        page_max,
        page_has_sdr,
        rt_triangles,
        narrow_indices: None,
    };
    Ok(page)
}

fn checked_count(value: u64, max: usize) -> Result<usize, String> {
    let value = usize::try_from(value).map_err(|_| "page-cache length overflow")?;
    if value > max {
        return Err("page-cache allocation limit exceeded".into());
    }
    Ok(value)
}
fn read_hashed(file: &mut impl Read, hash: &mut Sha256, bytes: &mut [u8]) -> Result<(), String> {
    file.read_exact(bytes).map_err(|e| e.to_string())?;
    hash.update(bytes);
    Ok(())
}
fn read_compressed_section_into(
    file: &mut impl Read,
    hash: &mut Sha256,
    out: &mut [u8],
) -> Result<(), String> {
    let expected_len = out.len();
    let mut tag = [0u8; 1];
    read_hashed(file, hash, &mut tag)?;
    // The writer only chooses Zstandard when it is smaller than the original.
    // This bounds allocations for corrupt or untrusted cache records.
    let stored_len = checked_count(read_u64(file, hash)?, expected_len)?;
    match tag[0] {
        0 if stored_len == expected_len => read_into_slice(file, hash, out),
        1 => {
            thread_local! {
                static DECOMPRESSOR: std::cell::RefCell<(Option<zstd::bulk::Decompressor<'static>>, Vec<u8>)> =
                    const { std::cell::RefCell::new((None, Vec::new())) };
            }
            // Reuse both the zstd DCtx and compressed input scratch buffer per
            // thread, decoding straight into `out` with zero extra allocations.
            let written = DECOMPRESSOR.with(|cell| -> Result<usize, String> {
                let mut guard = cell.borrow_mut();
                let (decompressor, scratch) = &mut *guard;
                if scratch.len() < stored_len {
                    scratch.resize(stored_len, 0);
                }
                read_into_slice(file, hash, &mut scratch[..stored_len])?;
                if decompressor.is_none() {
                    *decompressor = zstd::bulk::Decompressor::new().ok();
                }
                match decompressor.as_mut() {
                    Some(d) => d.decompress_to_buffer(&scratch[..stored_len], out),
                    None => Err(std::io::Error::other(
                        "could not initialize zstd decompressor",
                    )),
                }
                .map_err(|e| format!("invalid Zstandard page-cache section: {e}"))
            })?;
            if written != expected_len {
                return Err("Zstandard page-cache section expanded to an unexpected size".into());
            }
            Ok(())
        }
        0 => Err("raw page-cache section has an unexpected size".into()),
        _ => Err("unknown page-cache section encoding".into()),
    }
}
fn read_compressed_section(
    file: &mut impl Read,
    hash: &mut Sha256,
    expected_len: usize,
) -> Result<Vec<u8>, String> {
    if expected_len == 0 {
        let mut empty = [];
        read_compressed_section_into(file, hash, &mut empty)?;
        return Ok(Vec::new());
    }
    let mut out = vec![0u8; expected_len];
    read_compressed_section_into(file, hash, &mut out)?;
    Ok(out)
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
fn read_into_slice(file: &mut impl Read, hash: &mut Sha256, out: &mut [u8]) -> Result<(), String> {
    let mut pos = 0usize;
    while pos < out.len() {
        let end = (pos + IO_CHUNK).min(out.len());
        read_hashed(file, hash, &mut out[pos..end])?;
        pos = end;
    }
    Ok(())
}
fn read_pod_vec<T: bytemuck::Pod + bytemuck::Zeroable + Copy>(
    file: &mut impl Read,
    hash: &mut Sha256,
    count: usize,
) -> Result<Vec<T>, String> {
    let _byte_len = count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or("page-cache vector size overflow")?;
    let mut out = vec![<T as bytemuck::Zeroable>::zeroed(); count];
    read_compressed_section_into(file, hash, bytemuck::cast_slice_mut(&mut out))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::Vertex;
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
            pbr_atlas: Vec::new(),
            pbr_mips: Vec::new(),
            compressed_atlas: None,
            shared_atlas: None,
            processed: 5,
            used_height: 128,
            mips: Vec::new(),
            placements: vec![PlacementRange {
                start: 0,
                end: 1,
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
            rt_triangles: None,
            narrow_indices: None,
        }
        .finish();
        let mut page = page;
        page.prepare_compressed_atlas().unwrap();
        let mut writer = Writer::new(key).unwrap();
        writer.write_page(&page).unwrap();
        writer.finish(5, 0, 0, 0).unwrap();
        let mut reader = Reader::open(&key).unwrap();
        let restored = reader.read_page(0).unwrap();
        reader.complete().unwrap();
        assert_eq!(restored.vertices[0].pos, page.vertices[0].pos);
        assert_eq!(restored.placements[0].order, 12);
        assert_eq!(restored.placements[0].visibility.reflect, true);
        assert_eq!(
            restored.compressed_atlas.as_ref().unwrap().format,
            crate::scenery_bc::AtlasFormat::Bc1
        );
        reader.invalidate();
    }

    #[test]
    fn page_cache_parallel_indexed_reader_round_trips() {
        let nonce = std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let digest = Sha256::digest((nonce ^ 0x55aa_1234).to_le_bytes());
        let mut key = [0; 32];
        key.copy_from_slice(&digest);
        let make_page = |export_id: u32, order: u64| {
            let mut p = Page {
                vertices: vec![Vertex {
                    pos: [export_id as f32, 2., 3.],
                    normal: [0., 1., 0.],
                    uv: [0.1, 0.2],
                    color: [0.; 4],
                    kind: 2.,
                    diffuse: 7,
                    night_diffuse: 9,
                }],
                indices: vec![0],
                atlas: vec![export_id as u8; crate::world_objects::SIDE * 128 * 4],
                pbr_atlas: Vec::new(),
                pbr_mips: Vec::new(),
                compressed_atlas: None,
                shared_atlas: None,
                processed: export_id as usize,
                used_height: 128,
                mips: Vec::new(),
                placements: vec![PlacementRange {
                    start: 0,
                    end: 1,
                    export_id,
                    order,
                    visibility: crate::scenery_visibility::Visibility {
                        reflect: true,
                        refract: false,
                    },
                }],
                bounds: Vec::new(),
                page_min: [f32::INFINITY; 3],
                page_max: [f32::NEG_INFINITY; 3],
                page_has_sdr: false,
                rt_triangles: None,
                narrow_indices: None,
            }
            .finish();
            p.prepare_compressed_atlas().unwrap();
            p
        };
        let mut writer = Writer::new(key).unwrap();
        writer.write_page(&make_page(1, 10)).unwrap();
        writer.write_page(&make_page(2, 20)).unwrap();
        writer.write_page(&make_page(3, 30)).unwrap();
        writer.finish(3, 0, 3, 0).unwrap();
        let mut reader = Reader::open(&key).unwrap();
        let batch = reader
            .read_batch_parallel(0, 3)
            .expect("indexed parallel reader should be active")
            .unwrap();
        reader.complete().unwrap();
        assert_eq!(batch.len(), 3);
        assert_eq!(batch[0].placements[0].export_id, 1);
        assert_eq!(batch[1].placements[0].export_id, 2);
        assert_eq!(batch[2].placements[0].export_id, 3);
        reader.invalidate();
    }

    #[test]
    fn cache_section_codec_round_trips_compressed_and_raw_fallback_frames() {
        let nonce = std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "pw-world-page-section-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("sections.bin");

        let compressible = vec![0x5au8; 128 * 1024];
        let mut seed = 0x91e1_0da5u32;
        let mut incompressible = vec![0u8; 128 * 1024];
        for byte in &mut incompressible {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            *byte = (seed >> 24) as u8;
        }

        let mut writer = File::create(&path).unwrap();
        let mut write_hash = Sha256::new();
        write_compressed_section(&mut writer, &mut write_hash, &compressible).unwrap();
        let raw_fallback_offset = writer.metadata().unwrap().len() as usize;
        write_compressed_section(&mut writer, &mut write_hash, &incompressible).unwrap();
        writer.sync_all().unwrap();
        drop(writer);

        let encoded = fs::read(&path).unwrap();
        assert_eq!(encoded[0], 1, "compressible section should use Zstandard");
        assert_eq!(
            encoded[raw_fallback_offset], 0,
            "incompressible section should retain original bytes"
        );

        let mut reader = File::open(&path).unwrap();
        let mut read_hash = Sha256::new();
        let decoded_compressed =
            read_compressed_section(&mut reader, &mut read_hash, compressible.len()).unwrap();
        let decoded_raw =
            read_compressed_section(&mut reader, &mut read_hash, incompressible.len()).unwrap();
        assert_eq!(decoded_compressed, compressible);
        assert_eq!(decoded_raw, incompressible);
        assert_eq!(
            write_hash.finalize().as_slice(),
            read_hash.finalize().as_slice(),
            "section framing and stored bytes must remain covered by the record checksum"
        );

        fs::remove_dir_all(&dir).unwrap();
    }
    #[test]
    fn page_cache_slim_bc_and_streaming_reader_preserve_rt_and_thumb() {
        let nonce = std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let digest = Sha256::digest((nonce ^ 0xa5a5_9911).to_le_bytes());
        let mut key = [0; 32];
        key.copy_from_slice(&digest);
        set_gpu_bc_supported(true);
        let mut page = Page {
            vertices: vec![Vertex {
                pos: [1., 2., 3.],
                normal: [0., 1., 0.],
                uv: [0.1, 0.2],
                color: [0.; 4],
                kind: 2.,
                diffuse: 7,
                night_diffuse: 9,
            }],
            indices: vec![0, 0, 0],
            atlas: vec![42u8; crate::world_objects::SIDE * 128 * 4],
            pbr_atlas: Vec::new(),
            pbr_mips: Vec::new(),
            compressed_atlas: None,
            shared_atlas: None,
            processed: 7,
            used_height: 128,
            mips: Vec::new(),
            placements: vec![PlacementRange {
                start: 0,
                end: 3,
                export_id: 9,
                order: 44,
                visibility: crate::scenery_visibility::Visibility {
                    reflect: true,
                    refract: false,
                },
            }],
            bounds: Vec::new(),
            page_min: [1., 2., 3.],
            page_max: [1., 2., 3.],
            page_has_sdr: false,
            rt_triangles: None,
            narrow_indices: None,
        }
        .finish();
        page.prepare_compressed_atlas().unwrap();
        let expected_thumb = page.mips[1].clone();
        let expected_tri = crate::world_objects::RtMeshTriangle {
            a: [0.0, 1.0, 2.0],
            b: [3.0, 4.0, 5.0],
            c: [6.0, 7.0, 8.0],
            normal: [0.0, 1.0, 0.0],
            albedo: [0.5, 0.6, 0.7],
            opacity: 1.0,
            alpha_mask: 0x0123_4567_89ab_cdef,
        };
        let expected_diag = crate::world_objects::RtPageDiag {
            used_thumb_atlas: false,
            total_tris: 1,
            opaque_tris: 1,
            masked_tris: 0,
            semi_unmasked_tris: 0,
            dropped_transparent_tris: 0,
            degenerate_tris: 0,
            untextured_tris: 0,
        };
        page.rt_triangles = Some((vec![expected_tri.clone()].into(), expected_diag));
        let encoded = encode_page_record(&page).unwrap();
        let mut writer = Writer::new(key).unwrap();
        writer.write_encoded_record(&encoded).unwrap();
        writer.finish(7, 0, 1, 0).unwrap();
        set_gpu_bc_supported(false);

        let mut reader = Reader::open(&key).unwrap();
        let mut streamed = Vec::new();
        reader
            .for_each_page_streaming(2, |idx, pg| {
                streamed.push((idx, pg));
                true
            })
            .expect("indexed streaming reader should activate")
            .unwrap();
        reader.complete().unwrap();
        assert_eq!(streamed.len(), 1);
        let (idx, restored) = streamed.pop().unwrap();
        assert_eq!(idx, 0);
        assert!(
            restored.atlas.is_empty(),
            "slim BC record must omit full RGBA8 base atlas"
        );
        assert_eq!(
            restored.mips.len(),
            2,
            "slim record must keep mip-2 slot at index 1"
        );
        assert_eq!(restored.mips[1], expected_thumb);
        let (tris, diag) = restored
            .rt_triangles
            .expect("cached rt_triangles should round-trip");
        assert_eq!(tris.len(), 1);
        assert_eq!(tris[0].alpha_mask, expected_tri.alpha_mask);
        assert_eq!(tris[0].albedo, expected_tri.albedo);
        assert_eq!(diag.opaque_tris, 1);
        assert!(restored.narrow_indices.is_some());
        reader.invalidate();
    }
}
