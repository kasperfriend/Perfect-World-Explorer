//! Lossless terrain paging: XOR byte planes on disk, a bounded decoded hot set
//! in RAM. Source floats are never quantized. Navigation and mesh workers share
//! one cache, and cursors pin just their current block outside the hot set.
use ahash::AHashMap as HashMap;
use flate2::{write::ZlibEncoder, Compression, Decompress, FlushDecompress, Status};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex, OnceLock,
    },
};
/// Decoded hot-set budget in bytes when `PW_TERRAIN_RAM_MIB` is unset.
///
/// The largest recovered block window (`radius` 12) is 25 x 25 blocks of
/// `(grid + 1)^2` cells, i.e. about 10 MiB of decoded pages, so 32 MiB holds a
/// whole window plus its neighbours and the in-viewer rebuild stops decoding
/// the same blocks again. Smaller budgets trade RAM for I/O stalls; the
/// environment override still accepts 1..256 MiB.
const DEFAULT_BUDGET: usize = 16 * 1024 * 1024;
static NEXT: AtomicU64 = AtomicU64::new(0);
type VerifiedPagesStamp = (u64, u64, u32, [u8; 32]);
static VERIFIED_PAGES: OnceLock<Mutex<HashMap<PathBuf, VerifiedPagesStamp>>> = OnceLock::new();

fn metadata_modified(metadata: &fs::Metadata) -> Result<std::time::Duration, std::io::Error> {
    metadata.modified().and_then(|time| {
        time.duration_since(std::time::UNIX_EPOCH)
            .map_err(std::io::Error::other)
    })
}

fn verified_pages_stamp(path: &Path, file: &File, digest: &[u8; 32]) -> Option<VerifiedPagesStamp> {
    let metadata = match file.metadata() {
        Ok(metadata) => metadata,
        Err(error) => {
            eprintln!(
                "[TerrainCache] cannot read {} metadata; disabling page-stamp shortcut: {error}",
                path.display()
            );
            return None;
        }
    };
    let modified = match metadata_modified(&metadata) {
        Ok(modified) => modified,
        Err(error) => {
            eprintln!(
                "[TerrainCache] cannot read {} modification time; disabling page-stamp shortcut: {error}",
                path.display()
            );
            return None;
        }
    };
    Some((
        metadata.len(),
        modified.as_secs(),
        modified.subsec_nanos(),
        *digest,
    ))
}
fn verified_sidecar_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".verified");
    PathBuf::from(name)
}

fn read_persisted_stamp(path: &Path) -> Option<VerifiedPagesStamp> {
    let raw = fs::read(verified_sidecar_path(path)).ok()?;
    if raw.len() != 52 {
        return None;
    }
    let len = u64::from_le_bytes(raw[0..8].try_into().ok()?);
    let secs = u64::from_le_bytes(raw[8..16].try_into().ok()?);
    let nanos = u32::from_le_bytes(raw[16..20].try_into().ok()?);
    let digest: [u8; 32] = raw[20..52].try_into().ok()?;
    Some((len, secs, nanos, digest))
}

fn write_persisted_stamp(path: &Path, stamp: VerifiedPagesStamp) {
    let mut buf = [0u8; 52];
    buf[0..8].copy_from_slice(&stamp.0.to_le_bytes());
    buf[8..16].copy_from_slice(&stamp.1.to_le_bytes());
    buf[16..20].copy_from_slice(&stamp.2.to_le_bytes());
    buf[20..52].copy_from_slice(&stamp.3);
    let sidecar = verified_sidecar_path(path);
    let tmp = sidecar.with_extension("verified.tmp");
    if let Err(error) = fs::write(&tmp, &buf) {
        eprintln!(
            "[TerrainCache] could not write verified stamp {}: {error}",
            tmp.display()
        );
        return;
    }
    if let Err(error) = fs::rename(&tmp, &sidecar) {
        eprintln!(
            "[TerrainCache] could not publish verified stamp {}: {error}",
            sidecar.display()
        );
        if let Err(rm_err) = fs::remove_file(&tmp) {
            eprintln!(
                "[TerrainCache] could not clean up temp stamp {}: {rm_err}",
                tmp.display()
            );
        }
    }
}

fn pages_verified_this_session(path: &Path, file: &File, digest: &[u8; 32]) -> bool {
    let Some(stamp) = verified_pages_stamp(path, file, digest) else {
        return false;
    };
    let in_memory = VERIFIED_PAGES
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .map(|verified| verified.get(path) == Some(&stamp))
        .unwrap_or(false);
    if in_memory {
        return true;
    }
    // Check persisted sidecar so fresh launches skip reading and SHA-256
    // hashing the full terrain cache file when size, mtime, and digest match.
    if read_persisted_stamp(path) == Some(stamp) {
        if let Ok(mut verified) = VERIFIED_PAGES
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
        {
            verified.insert(path.to_path_buf(), stamp);
        }
        return true;
    }
    false
}
fn remember_verified_pages(path: &Path, file: &File, digest: &[u8; 32]) {
    if let Some(stamp) = verified_pages_stamp(path, file, digest) {
        if let Ok(mut verified) = VERIFIED_PAGES
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
        {
            verified.insert(path.to_path_buf(), stamp);
        }
        write_persisted_stamp(path, stamp);
    }
}

#[derive(Clone)]
struct Record {
    offset: u64,
    size: usize,
    crc32: u32,
}
struct Page {
    heights: Vec<f32>,
    normals: Vec<[i8; 3]>,
}
impl Page {
    fn bytes(&self) -> usize {
        self.heights.capacity() * 4
            + self.normals.capacity() * 3
            + std::mem::size_of::<Page>()
            + 2 * std::mem::size_of::<usize>()
    }
}
/// The whole decoded grid, kept instead of paged. This is the resident mode the
/// optimization work replaced: no disk object, no zlib block decode and no
/// per-block SHA-256 at read time.
struct Resident {
    heights: Vec<f32>,
    normals: Vec<[i8; 3]>,
}
impl Resident {
    fn bytes(&self) -> usize {
        self.heights.capacity() * 4 + self.normals.capacity() * 3 + std::mem::size_of::<Resident>()
    }
}
struct Entry {
    page: Arc<Page>,
    previous: Option<usize>,
    next: Option<usize>,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub resident_bytes: usize,
    pub peak_bytes: usize,
    pub budget_bytes: usize,
    pub reads: usize,
    pub evictions: usize,
    pub metadata_bytes: usize,
}
struct Hot {
    pages: HashMap<usize, Entry>,
    oldest: Option<usize>,
    newest: Option<usize>,
    stats: Stats,
}
impl Hot {
    fn touch(&mut self, id: usize) {
        if self.newest == Some(id) {
            return;
        }
        let Some((previous, next)) = self.pages.get(&id).map(|e| (e.previous, e.next)) else {
            return;
        };
        if let Some(p) = previous {
            self.pages.get_mut(&p).unwrap().next = next;
        } else {
            self.oldest = next;
        }
        if let Some(n) = next {
            self.pages.get_mut(&n).unwrap().previous = previous;
        }
        let tail = self.newest;
        let e = self.pages.get_mut(&id).unwrap();
        e.previous = tail;
        e.next = None;
        if let Some(tail) = tail {
            self.pages.get_mut(&tail).unwrap().next = Some(id);
        } else {
            self.oldest = Some(id);
        }
        self.newest = Some(id);
    }
    fn insert_mru(&mut self, id: usize, page: Arc<Page>) {
        let previous = self.newest;
        self.pages.insert(
            id,
            Entry {
                page,
                previous,
                next: None,
            },
        );
        if let Some(p) = previous {
            self.pages.get_mut(&p).unwrap().next = Some(id);
        } else {
            self.oldest = Some(id);
        }
        self.newest = Some(id);
    }
    fn pop_lru(&mut self) -> Option<Entry> {
        let id = self.oldest?;
        let entry = self.pages.remove(&id)?;
        self.oldest = entry.next;
        if let Some(n) = self.oldest {
            self.pages.get_mut(&n).unwrap().previous = None;
        } else {
            self.newest = None;
        }
        Some(entry)
    }
}
#[cfg(unix)]
fn read_exact_at(file: &File, offset: u64, buffer: &mut [u8]) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buffer, offset)
}

#[cfg(windows)]
fn read_exact_at(file: &File, offset: u64, buffer: &mut [u8]) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut filled = 0usize;
    while filled < buffer.len() {
        let count = file.seek_read(&mut buffer[filled..], offset + filled as u64)?;
        if count == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected end of terrain page data",
            ));
        }
        filled += count;
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn read_exact_at(file: &File, offset: u64, buffer: &mut [u8]) -> std::io::Result<()> {
    let mut reader = file.try_clone()?;
    reader.seek(SeekFrom::Start(offset))?;
    reader.read_exact(buffer)
}

struct Disk {
    file: Arc<File>,
    path: PathBuf,
    side: usize,
    records: Vec<Record>,
    hot: Hot,
}
enum Data {
    /// Heights only; used by small fixtures and diagnostics.
    Memory(Vec<f32>),
    /// Heights and normals fully decoded and resident.
    Resident(Resident),
    Disk(Mutex<Disk>),
}
struct Store {
    len: usize,
    width: usize,
    side: usize,
    data: Data,
}
#[derive(Clone)]
pub struct Heights(Arc<Store>);
pub struct Normals(Arc<Store>);
pub struct Reader {
    store: Arc<Store>,
    current: Option<(usize, Arc<Page>)>,
}
impl From<Vec<f32>> for Heights {
    fn from(values: Vec<f32>) -> Self {
        Self(Arc::new(Store {
            len: values.len(),
            width: values.len(),
            side: 1,
            data: Data::Memory(values),
        }))
    }
}
impl Heights {
    pub fn reader(&self) -> Reader {
        Reader {
            store: Arc::clone(&self.0),
            current: None,
        }
    }
    pub fn at(&self, index: usize) -> f32 {
        match &self.0.data {
            Data::Memory(v) => v[index],
            Data::Resident(grid) => grid.heights[index],
            Data::Disk(_) => self.reader().height(index),
        }
    }
    pub fn stats(&self) -> Stats {
        match &self.0.data {
            Data::Memory(v) => Stats {
                resident_bytes: v.len() * 4,
                ..Stats::default()
            },
            Data::Resident(grid) => Stats {
                resident_bytes: grid.bytes(),
                budget_bytes: grid.bytes(),
                ..Stats::default()
            },
            Data::Disk(d) => {
                let d = d.lock().unwrap();
                Stats {
                    metadata_bytes: d.records.len() * std::mem::size_of::<Record>(),
                    ..d.hot.stats
                }
            }
        }
    }
    /// Release even the hot set after an exhaustive initialization/export scan.
    /// The resident grid is the point of that mode, so it is never released.
    pub fn trim(&self) {
        if let Data::Disk(d) = &self.0.data {
            let mut d = d.lock().unwrap();
            d.hot.pages.clear();
            d.hot.oldest = None;
            d.hot.newest = None;
            d.hot.stats.resident_bytes = 0;
        }
    }
    /// Whether this store holds the whole grid instead of paging it.
    pub fn is_resident(&self) -> bool {
        matches!(self.0.data, Data::Resident(_) | Data::Memory(_))
    }
}
impl Normals {
    pub fn at(&self, index: usize) -> [i8; 3] {
        if let Data::Resident(grid) = &self.0.data {
            return grid.normals[index];
        }
        Reader {
            store: Arc::clone(&self.0),
            current: None,
        }
        .normal(index)
    }
}
impl Reader {
    fn page(&mut self, index: usize) -> Result<usize, String> {
        if index >= self.store.len {
            return Err(format!("terrain cell {index} out of bounds"));
        }
        let width = self.store.width;
        let side = self.store.side;
        let x = index % width;
        let y = index / width;
        let id = (y / side) * (width / side) + x / side;
        let local = (y % side) * side + x % side;
        if let Some((last, _)) = &self.current {
            if *last == id {
                return Ok(local);
            }
        }
        let Data::Disk(disk) = &self.store.data else {
            return Err("memory fixture has no disk pages".into());
        };

        // Keep the shared lock to the cache lookup and metadata snapshot only.
        // Positional file reads and decompression are independent per page and
        // can safely run concurrently for different terrain meshing workers.
        let (file, path, record, side, cached) = {
            let mut d = disk
                .lock()
                .map_err(|_| "terrain page cache lock poisoned")?;
            if let Some(entry) = d.hot.pages.get(&id) {
                let page = Arc::clone(&entry.page);
                d.hot.touch(id);
                self.current = Some((id, page));
                return Ok(local);
            }
            (
                Arc::clone(&d.file),
                d.path.clone(),
                d.records[id].clone(),
                d.side,
                d.hot.pages.contains_key(&id),
            )
        };
        debug_assert!(!cached);
        let mut packed = vec![0; record.size];
        read_exact_at(&file, record.offset, &mut packed)
            .map_err(|error| format!("terrain cache {}: {error}", path.display()))?;
        let cells = side * side;
        let expected = cells * 7;
        thread_local! {
            static PAGE_DECOMP: std::cell::RefCell<Option<zstd::bulk::Decompressor<'static>>> =
                const { std::cell::RefCell::new(None) };
        }
        let bytes = PAGE_DECOMP
            .with(|cell| {
                let mut guard = cell.borrow_mut();
                if guard.is_none() {
                    *guard = zstd::bulk::Decompressor::new().ok();
                }
                match guard.as_mut() {
                    Some(dc) => dc.decompress(&packed, expected),
                    None => zstd::bulk::decompress(&packed, expected),
                }
            })
            .map_err(|error| {
                format!("terrain cache block {id}: {error}; restart to rebuild cache")
            })?;
        if bytes.len() != cells * 7 || page_crc32(&bytes) != record.crc32 {
            return Err(format!(
                "corrupt terrain cache block {id}; restart to rebuild cache"
            ));
        }
        let page = Arc::new(decode(bytes, side));
        let size = page.bytes();

        // Another worker may have decoded this same page while this one was
        // outside the lock. Prefer its resident copy and only account one LRU
        // entry, otherwise publish our decoded page under the same key.
        let mut d = disk
            .lock()
            .map_err(|_| "terrain page cache lock poisoned")?;
        if let Some(entry) = d.hot.pages.get(&id) {
            let page = Arc::clone(&entry.page);
            d.hot.touch(id);
            self.current = Some((id, page));
            return Ok(local);
        }
        while d.hot.stats.resident_bytes.saturating_add(size) > d.hot.stats.budget_bytes
            && !d.hot.pages.is_empty()
        {
            let removed = d.hot.pop_lru().unwrap();
            d.hot.stats.resident_bytes -= removed.page.bytes();
            d.hot.stats.evictions += 1;
        }
        if size <= d.hot.stats.budget_bytes {
            d.hot.insert_mru(id, Arc::clone(&page));
            d.hot.stats.resident_bytes += size;
            d.hot.stats.peak_bytes = d.hot.stats.peak_bytes.max(d.hot.stats.resident_bytes);
        }
        d.hot.stats.reads += 1;
        self.current = Some((id, page));
        Ok(local)
    }
    pub fn cell(&mut self, index: usize) -> Result<(f32, [i8; 3]), String> {
        match &self.store.data {
            Data::Memory(values) => {
                return values
                    .get(index)
                    .copied()
                    .map(|h| (h, [0, 127, 0]))
                    .ok_or_else(|| format!("terrain cell {index} out of bounds"));
            }
            Data::Resident(grid) => {
                return grid
                    .heights
                    .get(index)
                    .zip(grid.normals.get(index))
                    .map(|(h, n)| (*h, *n))
                    .ok_or_else(|| format!("terrain cell {index} out of bounds"));
            }
            Data::Disk(_) => {}
        }
        let local = self.page(index)?;
        let page = &self.current.as_ref().unwrap().1;
        Ok((page.heights[local], page.normals[local]))
    }
    pub fn height(&mut self, index: usize) -> f32 {
        match &self.store.data {
            Data::Memory(values) => return values[index],
            Data::Resident(grid) => return grid.heights[index],
            Data::Disk(_) => {}
        }
        let local = self
            .page(index)
            .expect("lossless terrain backing store read failed");
        self.current.as_ref().unwrap().1.heights[local]
    }
    pub fn normal(&mut self, index: usize) -> [i8; 3] {
        match &self.store.data {
            Data::Memory(_) => {
                assert!(index < self.store.len);
                return [0, 127, 0];
            }
            Data::Resident(grid) => return grid.normals[index],
            Data::Disk(_) => {}
        }
        let local = self
            .page(index)
            .expect("lossless terrain backing store read failed");
        self.current.as_ref().unwrap().1.normals[local]
    }
}
// Deinterleaving plus row-local XOR exposes equal float exponent bytes and
// correlated normals to the compressor without discarding a single source bit.
fn encode(heights: &[f32], normals: &[[i8; 3]], side: usize) -> Vec<u8> {
    let cells = side * side;
    let mut out = vec![0; cells * 7];
    for plane in 0..7 {
        for y in 0..side {
            let mut previous = 0;
            for x in 0..side {
                let i = y * side + x;
                let value = if plane < 4 {
                    heights[i].to_bits().to_le_bytes()[plane]
                } else {
                    normals[i][plane - 4] as u8
                };
                out[plane * cells + i] = value ^ previous;
                previous = value;
            }
        }
    }
    out
}
/// IEEE CRC-32 used for per-page corruption detection. SHA-256 remains the
/// durable source/cache identity; CRC keeps the hot page-read path inexpensive.
fn page_crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in bytes {
        crc ^= byte as u32;
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & 0u32.wrapping_sub(crc & 1));
        }
    }
    !crc
}

fn decode(mut raw: Vec<u8>, side: usize) -> Page {
    let cells = side * side;
    for plane in 0..7 {
        for y in 0..side {
            let mut previous = 0;
            for x in 0..side {
                let i = plane * cells + y * side + x;
                raw[i] ^= previous;
                previous = raw[i];
            }
        }
    }
    let mut heights = Vec::with_capacity(cells);
    let mut normals = Vec::with_capacity(cells);
    for i in 0..cells {
        heights.push(f32::from_bits(u32::from_le_bytes([
            raw[i],
            raw[cells + i],
            raw[2 * cells + i],
            raw[3 * cells + i],
        ])));
        normals.push([
            raw[4 * cells + i] as i8,
            raw[5 * cells + i] as i8,
            raw[6 * cells + i] as i8,
        ]);
    }
    Page { heights, normals }
}
/// Pre-compressed terrain cache block with a fast integrity tag, produced on worker threads
/// so the sequential writer never blocks on single-threaded zlib/SHA-256.
pub struct EncodedBlock {
    packed: Vec<u8>,
    crc32: u32,
}

/// Pure per-block XOR plane encoding + CRC32 integrity tag + fast zlib compression.
/// Safe to invoke across worker threads before ordered sequential writes.
pub fn encode_block(
    heights: &[f32],
    normals: &[[i8; 3]],
    side: usize,
) -> Result<EncodedBlock, String> {
    if heights.len() != side * side || normals.len() != heights.len() {
        return Err("invalid terrain cache block".into());
    }
    let raw = encode(heights, normals, side);
    let crc32 = page_crc32(&raw);
    thread_local! {
        static BLOCK_COMP: std::cell::RefCell<Option<zstd::bulk::Compressor<'static>>> =
            const { std::cell::RefCell::new(None) };
    }
    let packed = BLOCK_COMP
        .with(|cell| {
            let mut guard = cell.borrow_mut();
            if guard.is_none() {
                *guard = zstd::bulk::Compressor::new(1).ok();
            }
            match guard.as_mut() {
                Some(comp) => comp.compress(&raw),
                None => zstd::bulk::compress(&raw, 1),
            }
        })
        .map_err(|e| e.to_string())?;
    Ok(EncodedBlock { packed, crc32 })
}

pub struct Builder {
    file: Option<BufWriter<File>>,
    written: u64,
    path: PathBuf,
    root: PathBuf,
    width: usize,
    height: usize,
    side: usize,
    records: Vec<Option<Record>>,
    hash: Sha256,
    /// `Some` in resident mode: the decoded grid replaces the disk object.
    resident: Option<Resident>,
    /// Which resident pages have been written, for duplicate/missing checks.
    filled: Vec<bool>,
    /// Source-content identity of the client files this grid came from.
    identity: Option<String>,
}
impl Builder {
    fn validate(width: usize, height: usize, side: usize) -> Result<(), String> {
        if side == 0
            || side > 256
            || width == 0
            || height == 0
            || width % side != 0
            || height % side != 0
            || width
                .checked_mul(height)
                .is_none_or(|cells| cells > 100_000_000)
            || (width / side)
                .checked_mul(height / side)
                .is_none_or(|pages| pages > 1_000_000)
        {
            return Err("invalid paged terrain dimensions".into());
        }
        Ok(())
    }
    pub fn new(root: &Path, width: usize, height: usize, side: usize) -> Result<Self, String> {
        Self::validate(width, height, side)?;
        fs::create_dir_all(root).map_err(|e| format!("terrain cache {}: {e}", root.display()))?;
        let timestamp = match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
            Ok(duration) => duration.as_nanos(),
            Err(error) => {
                eprintln!("[TerrainStore] system clock predates UNIX_EPOCH while naming a cache file: {error}");
                0
            }
        };
        let path = root.join(format!(
            "session-{}-{}-{}.tmp",
            std::process::id(),
            timestamp,
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|e| e.to_string())?;
        let mut header = [0u8; 32];
        header[..8].copy_from_slice(b"PWTGRID1");
        header[8..16].copy_from_slice(&(width as u64).to_le_bytes());
        header[16..24].copy_from_slice(&(height as u64).to_le_bytes());
        header[24..32].copy_from_slice(&(side as u64).to_le_bytes());
        let mut file = BufWriter::with_capacity(1024 * 1024, file);
        file.write_all(&header).map_err(|e| e.to_string())?;
        let mut hash = Sha256::new();
        hash.update(&header);
        Ok(Self {
            file: Some(file),
            written: header.len() as u64,
            path,
            root: root.to_path_buf(),
            width,
            height,
            side,
            records: vec![None; (width / side) * (height / side)],
            hash,
            resident: None,
            filled: Vec::new(),
            identity: None,
        })
    }
    /// Resident mode: keep the whole decoded grid in memory and never touch the
    /// disk. This is the fast path the paged cache replaced; it exists as an
    /// explicit option because it costs the full 7 bytes per cell
    /// (`width * height * 7` — 154 MiB for a 4096 x 5632 world).
    pub fn new_resident(width: usize, height: usize, side: usize) -> Result<Self, String> {
        Self::validate(width, height, side)?;
        let cells = width * height;
        let pages = (width / side) * (height / side);
        Ok(Self {
            file: None,
            written: 0,
            path: PathBuf::new(),
            root: PathBuf::new(),
            width,
            height,
            side,
            records: vec![None; pages],
            hash: Sha256::new(),
            resident: Some(Resident {
                heights: vec![0.; cells],
                normals: vec![[0; 3]; cells],
            }),
            filled: vec![false; pages],
            identity: None,
        })
    }
    /// Attach the source-content identity that names this grid's manifest, so a
    /// warm start can skip the block decode and recompression entirely. Only the
    /// paged mode writes a manifest; the resident mode has nothing to cache.
    pub fn with_identity(mut self, identity: &str) -> Self {
        self.identity = Some(identity.to_string());
        self
    }
    /// Drop everything and remove a half-written session object.
    fn abandon(&mut self) {
        self.resident = None;
        if self.file.take().is_some() && !self.path.as_os_str().is_empty() {
            match fs::remove_file(&self.path) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => eprintln!(
                    "[TerrainStore] removing abandoned session file {} failed: {error}",
                    self.path.display()
                ),
            }
        }
    }
    pub fn block(
        &mut self,
        bx: usize,
        by: usize,
        heights: &[f32],
        normals: &[[i8; 3]],
    ) -> Result<(), String> {
        if bx >= self.width / self.side
            || by >= self.height / self.side
            || heights.len() != self.side * self.side
            || normals.len() != heights.len()
        {
            return Err("invalid terrain cache block".into());
        }
        let id = by * (self.width / self.side) + bx;
        if self.resident.is_some() {
            if self.filled[id] {
                return Err("duplicate terrain cache block".into());
            }
            self.filled[id] = true;
            let (side, width) = (self.side, self.width);
            let grid = self.resident.as_mut().unwrap();
            for y in 0..side {
                for x in 0..side {
                    let source = y * side + x;
                    let target = (by * side + y) * width + bx * side + x;
                    grid.heights[target] = heights[source];
                    grid.normals[target] = normals[source];
                }
            }
            return Ok(());
        }
        let encoded = encode_block(heights, normals, self.side)?;
        self.write_encoded_block(bx, by, encoded)
    }
    /// True when this builder writes compressed blocks to the paged disk cache.
    pub fn is_paged(&self) -> bool {
        self.resident.is_none()
    }
    /// Write a block already XOR-encoded, hashed, and zlib-compressed on a
    /// worker thread, using buffered I/O and a tracked file offset.
    pub fn write_encoded_block(
        &mut self,
        bx: usize,
        by: usize,
        encoded: EncodedBlock,
    ) -> Result<(), String> {
        if bx >= self.width / self.side || by >= self.height / self.side {
            return Err("invalid terrain cache block".into());
        }
        let id = by * (self.width / self.side) + bx;
        if self.records[id].is_some() {
            return Err("duplicate terrain cache block".into());
        }
        let file = self.file.as_mut().ok_or("terrain cache file closed")?;
        let mut header = [0u8; 16];
        header[..8].copy_from_slice(&(id as u64).to_le_bytes());
        header[8..16].copy_from_slice(&(encoded.packed.len() as u64).to_le_bytes());
        file.write_all(&header)
            .and_then(|_| file.write_all(&encoded.packed))
            .map_err(|e| format!("terrain cache write: {e}"))?;
        self.hash.update(&header);
        self.hash.update(&encoded.packed);
        let offset = self.written + header.len() as u64;
        self.written = offset + encoded.packed.len() as u64;
        self.records[id] = Some(Record {
            offset,
            size: encoded.packed.len(),
            crc32: encoded.crc32,
        });
        Ok(())
    }
    pub fn finish(mut self, budget: usize) -> Result<(Heights, Normals), String> {
        if let Some(grid) = self.resident.take() {
            if self.filled.iter().any(|written| !*written) {
                self.abandon();
                return Err("incomplete terrain resident grid".into());
            }
            let len = self.width * self.height;
            eprintln!(
                "Resident terrain (All to VRAM): {} cells, {}+{} MiB decoded grid held in memory; no disk cache, no block decode",
                len,
                self.width * self.height * 4 >> 20,
                self.width * self.height * 3 >> 20
            );
            let store = Arc::new(Store {
                len,
                width: self.width,
                side: self.side,
                data: Data::Resident(grid),
            });
            return Ok((Heights(Arc::clone(&store)), Normals(store)));
        }
        if self.records.iter().any(Option::is_none) {
            self.abandon();
            return Err("incomplete terrain page cache".into());
        }
        let mut writer = self.file.take().unwrap();
        writer.flush().map_err(|e| e.to_string())?;
        let file = writer
            .into_inner()
            .map_err(|e| e.into_error().to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
        drop(file);
        let digest = self.hash.clone().finalize();
        let name = format!("{:x}.pages", digest);
        let target = self.root.join(name);
        // Never trust existence, timestamps or client filenames as identity.
        // Stream-verify old content before reusing an immutable cache object.
        let valid = match File::open(&target) {
            Ok(mut file) => {
                let mut hash = Sha256::new();
                let mut buf = [0u8; 65536];
                let mut readable = true;
                loop {
                    match file.read(&mut buf) {
                        Ok(0) => break,
                        Ok(count) => hash.update(&buf[..count]),
                        Err(error) => {
                            eprintln!(
                                "[TerrainStore] verifying existing cache object {} failed: {error}; keeping the newly built session file",
                                target.display()
                            );
                            readable = false;
                            break;
                        }
                    }
                }
                readable && hash.finalize() == digest
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
            Err(error) => {
                eprintln!(
                    "[TerrainStore] opening existing cache object {} for verification failed: {error}; keeping the newly built session file",
                    target.display()
                );
                false
            }
        };
        if valid {
            fs::remove_file(&self.path).map_err(|error| {
                format!(
                    "removing duplicate terrain session {}: {error}",
                    self.path.display()
                )
            })?;
            self.path = target;
        } else {
            match fs::rename(&self.path, &target) {
                Ok(()) => self.path = target,
                Err(error) => eprintln!(
                    "[TerrainStore] publishing {} as {} failed: {error}; continuing with the verified session file",
                    self.path.display(),
                    target.display()
                ),
            }
        }
        // On Windows a corrupt old file may be held open by another process.
        // In that case keep our verified new session file, never overwrite it.
        let file = File::open(&self.path).map_err(|e| e.to_string())?;
        let records: Vec<Record> = std::mem::take(&mut self.records)
            .into_iter()
            .map(Option::unwrap)
            .collect();
        let disk_bytes = file.metadata().map_err(|e| e.to_string())?.len();
        eprintln!("Lossless terrain paging: {} cells, {:.2} MiB source grids -> {:.2} MiB disk; decoded hot-set budget {:.2} MiB (plus one block per reader)",
            self.width*self.height,(self.width*self.height*7) as f64/1048576.,disk_bytes as f64/1048576.,budget as f64/1048576.);
        // Publish the index that lets the next start skip the block decode and
        // the whole recompression pass. A failure here only costs that warm
        // start; this session's verified pages file stays usable and correct.
        if let Some(identity) = self.identity.clone() {
            let pages_name = self
                .path
                .file_name()
                .ok_or_else(|| {
                    format!(
                        "terrain cache path {} has no file name",
                        self.path.display()
                    )
                })?
                .to_string_lossy()
                .into_owned();
            match write_manifest(
                &self.root,
                &identity,
                self.width,
                self.height,
                self.side,
                &pages_name,
                digest.as_slice(),
                &records,
            ) {
                Ok(()) => eprintln!(
                    "Terrain cache index: {} (warm starts reuse it instead of rebuilding)",
                    identity
                ),
                Err(e) => eprintln!(
                    "Terrain cache index unavailable ({e}); the next start rebuilds the pages from the client"
                ),
            }
        }
        let store = Arc::new(Store {
            len: self.width * self.height,
            width: self.width,
            side: self.side,
            data: Data::Disk(Mutex::new(Disk {
                file: Arc::new(file),
                path: self.path.clone(),
                side: self.side,
                records,
                hot: Hot {
                    pages: HashMap::new(),
                    oldest: None,
                    newest: None,
                    stats: Stats {
                        budget_bytes: budget,
                        ..Stats::default()
                    },
                },
            })),
        });
        Ok((Heights(Arc::clone(&store)), Normals(store)))
    }
}
impl Drop for Builder {
    fn drop(&mut self) {
        if self.file.take().is_some() {
            match fs::remove_file(&self.path) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => eprintln!(
                    "[TerrainStore] removing unfinished session file {} failed: {error}",
                    self.path.display()
                ),
            }
        }
    }
}
/// Magic of the warm-start index that sits beside a pages object.
const MANIFEST_MAGIC: &[u8; 8] = b"PWTIDX01";
/// Index layout version. A bump invalidates old indexes (pages are rebuilt).
const MANIFEST_VERSION: u64 = 3;

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(out, "{byte:02x}").expect("writing hexadecimal bytes into String is infallible");
    }
    out
}

fn safe_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 256
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains("..")
}

/// Content identity of the client terrain sources for one world.
///
/// Every input that can change the decoded grid enters the digest: the whole
/// `world.trn2` header, each subterrain name, and the full bytes of every
/// `*.t2bk`. The resulting hex string names the warm-start index, so a client
/// patch, a repacked archive or a different world cannot resolve to the wrong
/// cached grid. Reading the sources is one sequential pass; it replaces the
/// per-block zlib decode, XOR plane encode, SHA-256 and write of a cold build.
pub fn source_identity(header: &[u8], dir: &Path, names: &[String]) -> Result<String, String> {
    source_identity_with_stamp_dir(header, dir, names, dir)
}

/// Calculate source identity while storing the metadata stamp beside the
/// terrain cache index. The full content identity remains the index key.
pub fn source_identity_with_stamp_dir(
    header: &[u8],
    dir: &Path,
    names: &[String],
    stamp_dir: &Path,
) -> Result<String, String> {
    source_identity_with_cancel_and_stamp_dir(header, dir, names, stamp_dir, || false)
}

/// Cancellation-aware identity calculation; the compatibility wrapper keeps
/// its stamp beside the source, while map load/prefetch stores it beside the index.
pub fn source_identity_with_cancel(
    header: &[u8],
    dir: &Path,
    names: &[String],
    cancelled: impl Fn() -> bool,
) -> Result<String, String> {
    source_identity_with_cancel_and_stamp_dir(header, dir, names, dir, cancelled)
}

/// Full cancellation-aware source identity with its stamp in the cache-index directory.
pub fn source_identity_with_cancel_and_stamp_dir(
    header: &[u8],
    dir: &Path,
    names: &[String],
    stamp_dir: &Path,
    cancelled: impl Fn() -> bool,
) -> Result<String, String> {
    if cancelled() {
        return Err("terrain prefetch superseded".into());
    }
    let map_dir = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let mut stamp_hash = Sha256::new();
    stamp_hash.update(b"PWTSRC-STAMP-01");
    stamp_hash.update(Sha256::digest(header));
    stamp_hash.update(map_dir.to_string_lossy().as_bytes());
    let mut metadata_ok = true;
    for name in names {
        if cancelled() {
            return Err("terrain prefetch superseded".into());
        }
        let path = dir.join(format!("{name}.t2bk"));
        let metadata = fs::metadata(&path).map_err(|e| format!("{name}: {e}"))?;
        stamp_hash.update((name.len() as u64).to_le_bytes());
        stamp_hash.update(name.as_bytes());
        stamp_hash.update(metadata.len().to_le_bytes());
        match metadata_modified(&metadata) {
            Ok(modified) => {
                stamp_hash.update(modified.as_secs().to_le_bytes());
                stamp_hash.update(modified.subsec_nanos().to_le_bytes());
            }
            Err(error) => {
                eprintln!(
                    "[TerrainCache] {name} modification time unavailable; skipping source-stamp reuse: {error}"
                );
                metadata_ok = false;
            }
        }
    }
    let stamp_signature = stamp_hash.finalize();
    let stamp_id = hex(stamp_signature.as_slice());
    let stamp_path = stamp_dir.join(format!("{stamp_id}.stamp"));
    if metadata_ok {
        if let Ok(stamp) = fs::read(&stamp_path) {
            if stamp.len() == 96 && stamp[..32] == stamp_signature[..] {
                return Ok(String::from_utf8_lossy(&stamp[32..]).into_owned());
            }
        }
    }

    // Only a cold or invalidated stamp pays for reading and hashing every source
    // block. The full digest remains the durable cache identity.
    let mut hash = Sha256::new();
    hash.update(b"PWTSRC01");
    hash.update((header.len() as u64).to_le_bytes());
    hash.update(header);
    hash.update(b"PWTMAPDIR");
    hash.update(map_dir.to_string_lossy().as_bytes());
    // Read and pre-hash cold .t2bk blocks in parallel waves to saturate SSD
    // queue depth while preserving the exact ordered SHA-256 identity digest.
    let io_workers = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 16))
        .unwrap_or(1);
    for wave in names.chunks(io_workers) {
        if cancelled() {
            return Err("terrain prefetch superseded".into());
        }
        let wave_results: Vec<Result<Vec<u8>, String>> = if wave.len() > 1 {
            std::thread::scope(|scope| {
                let handles: Vec<_> = wave
                    .iter()
                    .map(|name| {
                        let path = dir.join(format!("{name}.t2bk"));
                        scope.spawn(move || fs::read(&path).map_err(|e| format!("{name}: {e}")))
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join()
                            .unwrap_or_else(|_| Err("terrain source reader panicked".into()))
                    })
                    .collect()
            })
        } else {
            let name = &wave[0];
            vec![fs::read(dir.join(format!("{name}.t2bk"))).map_err(|e| format!("{name}: {e}"))]
        };
        for (name, bytes) in wave.iter().zip(wave_results) {
            let bytes = bytes?;
            hash.update((name.len() as u64).to_le_bytes());
            hash.update(name.as_bytes());
            hash.update((bytes.len() as u64).to_le_bytes());
            hash.update(&bytes);
        }
    }
    if cancelled() {
        return Err("terrain prefetch superseded".into());
    }
    let identity = hex(hash.finalize().as_slice());
    if cancelled() {
        return Err("terrain prefetch superseded".into());
    }
    if metadata_ok {
        let mut stamp = Vec::with_capacity(96);
        stamp.extend_from_slice(stamp_signature.as_slice());
        stamp.extend_from_slice(identity.as_bytes());
        match fs::create_dir_all(stamp_dir) {
            Ok(()) => {
                let temp = stamp_dir.join(format!(
                    "{stamp_id}-{}.stamp.tmp",
                    NEXT.fetch_add(1, Ordering::Relaxed)
                ));
                let write_result = (|| -> std::io::Result<()> {
                    let mut file = fs::OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(&temp)?;
                    file.write_all(&stamp)?;
                    file.sync_all()?;
                    drop(file);
                    fs::rename(&temp, &stamp_path)
                })();
                if let Err(error) = write_result {
                    let _ = fs::remove_file(&temp);
                    if error.kind() != std::io::ErrorKind::AlreadyExists {
                        eprintln!(
                            "[TerrainStore] publishing source identity stamp {} failed: {error}",
                            stamp_path.display()
                        );
                    }
                }
            }
            Err(error) => eprintln!(
                "[TerrainStore] creating source identity stamp directory {} failed: {error}",
                stamp_dir.display()
            ),
        }
    }
    Ok(identity)
}

fn take_u64(bytes: &[u8], pos: &mut usize) -> Option<u64> {
    let end = pos.checked_add(8)?;
    let value = u64::from_le_bytes(bytes.get(*pos..end)?.try_into().ok()?);
    *pos = end;
    Some(value)
}

fn take_u32(bytes: &[u8], pos: &mut usize) -> Option<u32> {
    let end = pos.checked_add(4)?;
    let value = u32::from_le_bytes(bytes.get(*pos..end)?.try_into().ok()?);
    *pos = end;
    Some(value)
}

type Manifest = (Vec<Record>, String, Vec<u8>);

fn parse_manifest(bytes: &[u8], width: usize, height: usize, side: usize) -> Option<Manifest> {
    if bytes.len() < MANIFEST_MAGIC.len() + 32 + 8 {
        return None;
    }
    // The trailing SHA-256 covers everything before it: a truncated or edited
    // index is rejected instead of being trusted.
    let split = bytes.len() - 32;
    if Sha256::digest(&bytes[..split]).as_slice() != &bytes[split..] {
        return None;
    }
    let body = &bytes[..split];
    if &body[..MANIFEST_MAGIC.len()] != MANIFEST_MAGIC.as_slice() {
        return None;
    }
    let mut pos = MANIFEST_MAGIC.len();
    if take_u64(body, &mut pos)? != MANIFEST_VERSION {
        return None;
    }
    if take_u64(body, &mut pos)? != width as u64
        || take_u64(body, &mut pos)? != height as u64
        || take_u64(body, &mut pos)? != side as u64
    {
        return None;
    }
    let pages = take_u64(body, &mut pos)?;
    let name_len = take_u32(body, &mut pos)? as usize;
    let name_end = pos.checked_add(name_len)?;
    let pages_name = std::str::from_utf8(body.get(pos..name_end)?)
        .ok()?
        .to_string();
    pos = name_end;
    if !safe_name(&pages_name) || !pages_name.ends_with(".pages") {
        return None;
    }
    let digest_len = take_u32(body, &mut pos)? as usize;
    if digest_len != 32 {
        return None;
    }
    let digest_end = pos.checked_add(digest_len)?;
    let pages_digest = body.get(pos..digest_end)?.to_vec();
    pos = digest_end;
    let expected = (width / side).checked_mul(height / side)?;
    if pages != expected as u64 {
        return None;
    }
    let mut records = Vec::with_capacity(expected);
    for _ in 0..expected {
        let offset = take_u64(body, &mut pos)?;
        let size = take_u64(body, &mut pos)?;
        let crc_end = pos.checked_add(4)?;
        let crc32 = u32::from_le_bytes(body.get(pos..crc_end)?.try_into().ok()?);
        pos = crc_end;
        if size == 0 || size > usize::MAX as u64 {
            return None;
        }
        records.push(Record {
            offset,
            size: size as usize,
            crc32,
        });
    }
    if pos != body.len() {
        return None;
    }
    Some((records, pages_name, pages_digest))
}

fn write_manifest(
    root: &Path,
    identity: &str,
    width: usize,
    height: usize,
    side: usize,
    pages_name: &str,
    pages_digest: &[u8],
    records: &[Record],
) -> Result<(), String> {
    if !safe_name(identity) || !safe_name(pages_name) || !pages_name.ends_with(".pages") {
        return Err("invalid terrain cache names".into());
    }
    let mut out = Vec::with_capacity(
        MANIFEST_MAGIC.len() + 44 + pages_name.len() + pages_digest.len() + records.len() * 20,
    );
    out.extend_from_slice(MANIFEST_MAGIC);
    out.extend_from_slice(&MANIFEST_VERSION.to_le_bytes());
    for value in [
        width as u64,
        height as u64,
        side as u64,
        records.len() as u64,
    ] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.extend_from_slice(&(pages_name.len() as u32).to_le_bytes());
    out.extend_from_slice(pages_name.as_bytes());
    out.extend_from_slice(&(pages_digest.len() as u32).to_le_bytes());
    out.extend_from_slice(pages_digest);
    for record in records {
        out.extend_from_slice(&record.offset.to_le_bytes());
        out.extend_from_slice(&(record.size as u64).to_le_bytes());
        out.extend_from_slice(&record.crc32.to_le_bytes());
    }
    let digest = Sha256::digest(&out);
    out.extend_from_slice(digest.as_slice());
    let target = root.join(format!("{identity}.index"));
    let temp = root.join(format!("{identity}.index.tmp"));
    fs::write(&temp, &out).map_err(|e| format!("{}: {e}", temp.display()))?;
    if let Err(first_error) = fs::rename(&temp, &target) {
        // Windows refuses to replace an existing file; only remove the target
        // when it is actually present. Do not hide permission or I/O failures.
        match fs::remove_file(&target) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                match fs::remove_file(&temp) {
                    Ok(()) => {}
                    Err(cleanup) if cleanup.kind() == std::io::ErrorKind::NotFound => {}
                    Err(cleanup) => eprintln!(
                        "[TerrainStore] removing failed temporary index {} failed: {cleanup}",
                        temp.display()
                    ),
                }
                return Err(format!("{}: {first_error}", target.display()));
            }
            Err(error) => {
                match fs::remove_file(&temp) {
                    Ok(()) => {}
                    Err(cleanup) if cleanup.kind() == std::io::ErrorKind::NotFound => {}
                    Err(cleanup) => eprintln!(
                        "[TerrainStore] removing failed temporary index {} failed: {cleanup}",
                        temp.display()
                    ),
                }
                return Err(format!(
                    "replacing {} failed ({first_error}); removing the old index also failed ({error})",
                    target.display()
                ));
            }
        }
        if let Err(error) = fs::rename(&temp, &target) {
            match fs::remove_file(&temp) {
                Ok(()) => {}
                Err(cleanup) if cleanup.kind() == std::io::ErrorKind::NotFound => {}
                Err(cleanup) => eprintln!(
                    "[TerrainStore] removing failed temporary index {} failed: {cleanup}",
                    temp.display()
                ),
            }
            return Err(format!("{}: {error}", target.display()));
        }
    }
    Ok(())
}

/// Open a previously built pages object by source identity.
///
/// This is the warm start: when the index matches the client sources, the
/// caller can skip reading and decoding every T2BK block, re-encoding the XOR
/// planes, hashing the result and rewriting the pages file. Everything is
/// re-verified first — the index digest, the dimensions, every record's extent
/// against the file, and the pages file's own SHA-256 — and any failure returns
/// `Ok(None)` so the caller rebuilds from the client instead of drawing damaged
/// terrain.
pub fn restore(
    root: &Path,
    identity: &str,
    width: usize,
    height: usize,
    side: usize,
    budget: usize,
) -> Result<Option<(Heights, Normals)>, String> {
    if !safe_name(identity) {
        return Ok(None);
    }
    let index = root.join(format!("{identity}.index"));
    let bytes = match fs::read(&index) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("{}: {e}", index.display())),
    };
    let Some((records, pages_name, pages_digest)) = parse_manifest(&bytes, width, height, side)
    else {
        eprintln!(
            "Terrain cache index {} does not match this world; rebuilding from the client",
            index.display()
        );
        return Ok(None);
    };
    let pages_path = root.join(&pages_name);
    let mut file = match File::open(&pages_path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            eprintln!(
                "[TerrainStore] cache index {} references missing page data {}; rebuilding from the client",
                index.display(),
                pages_path.display()
            );
            return Ok(None);
        }
        Err(error) => {
            return Err(format!(
                "opening terrain cache page data {}: {error}",
                pages_path.display()
            ));
        }
    };
    let pages_digest: [u8; 32] = pages_digest.as_slice().try_into().unwrap();
    if !pages_verified_this_session(&pages_path, &file, &pages_digest) {
        // Double-buffer 4 MiB reads with SHA-256 hashing so SSD I/O and CPU
        // hashing overlap instead of stalling sequentially on each chunk.
        let mut hasher = Sha256::new();
        let (filled_tx, filled_rx) =
            std::sync::mpsc::sync_channel::<Result<Vec<u8>, std::io::Error>>(2);
        let (free_tx, free_rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(2);
        let _ = free_tx.send(vec![0u8; 4 * 1024 * 1024]);
        let _ = free_tx.send(vec![0u8; 4 * 1024 * 1024]);
        let reader_result: Result<(), String> = std::thread::scope(|scope| {
            let reader_file = &mut file;
            let reader = scope.spawn(move || {
                while let Ok(mut buf) = free_rx.recv() {
                    if buf.len() != 4 * 1024 * 1024 {
                        buf.resize(4 * 1024 * 1024, 0);
                    }
                    match reader_file.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            buf.truncate(n);
                            if filled_tx.send(Ok(buf)).is_err() {
                                break;
                            }
                        }
                        Err(error) => {
                            let _ = filled_tx.send(Err(error));
                            break;
                        }
                    }
                }
            });
            for chunk in filled_rx {
                match chunk {
                    Ok(buf) => {
                        hasher.update(&buf);
                        let _ = free_tx.send(buf);
                    }
                    Err(error) => {
                        drop(free_tx);
                        let _ = reader.join();
                        return Err(format!(
                            "reading terrain cache page data {}: {error}",
                            pages_path.display()
                        ));
                    }
                }
            }
            drop(free_tx);
            let _ = reader.join();
            Ok(())
        });
        reader_result?;
        if hasher.finalize().as_slice() != pages_digest.as_slice() {
            eprintln!(
                "Terrain cache {} failed its content check; rebuilding from the client",
                pages_path.display()
            );
            return Ok(None);
        }
        remember_verified_pages(&pages_path, &file, &pages_digest);
    }
    let file_len = file.metadata().map_err(|e| e.to_string())?.len();
    if records.iter().any(|record| {
        record
            .offset
            .checked_add(record.size as u64)
            .is_none_or(|end| end > file_len)
    }) {
        eprintln!(
            "[TerrainStore] cache index {} references page data beyond {} bytes in {}; rebuilding from the client",
            index.display(),
            file_len,
            pages_path.display()
        );
        return Ok(None);
    }
    file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    let pages = records.len();
    let store = Arc::new(Store {
        len: width * height,
        width,
        side,
        data: Data::Disk(Mutex::new(Disk {
            file: Arc::new(file),
            path: pages_path,
            side,
            records,
            hot: Hot {
                pages: HashMap::new(),
                oldest: None,
                newest: None,
                stats: Stats {
                    budget_bytes: budget,
                    ..Stats::default()
                },
            },
        })),
    });
    eprintln!(
        "Terrain cache: warm start, {pages} verified blocks reused from {} (source decode and recompression skipped), decoded hot-set budget {:.2} MiB",
        pages_name,
        budget as f64 / 1048576.
    );
    Ok(Some((Heights(Arc::clone(&store)), Normals(store))))
}

pub fn budget() -> usize {
    std::env::var("PW_TERRAIN_RAM_MIB")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .map(|n| n.clamp(1, 256) * 1024 * 1024)
        .unwrap_or(DEFAULT_BUDGET)
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Temp(PathBuf);
    impl Temp {
        fn new() -> Self {
            let p = std::env::temp_dir().join(format!(
                "pw-terrain-pages-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    fn height(x: usize, y: usize) -> f32 {
        ((x as i32 - 37) * 127 + (y as i32 - 13) * 31) as f32 / 17.
    }
    fn normal(x: usize, y: usize) -> [i8; 3] {
        [x as i8, (x ^ y) as i8, y as i8]
    }
    fn fixture(root: &Path, budget: usize, change: bool) -> (Heights, Normals) {
        let mut b = Builder::new(root, 32, 24, 4).unwrap();
        // Source order need not be the final row-major grid order.
        for bx in (0..8).rev() {
            for by in 0..6 {
                let mut h = Vec::new();
                let mut n = Vec::new();
                for y in 0..4 {
                    for x in 0..4 {
                        h.push(height(bx * 4 + x, by * 4 + y) + if change { 1. } else { 0. });
                        n.push(normal(bx * 4 + x, by * 4 + y));
                    }
                }
                b.block(bx, by, &h, &n).unwrap();
            }
        }
        b.finish(budget).unwrap()
    }
    #[test]
    fn intrusive_lru_keeps_the_same_oldest_first_eviction_order() {
        let page = |id: usize| {
            Arc::new(Page {
                heights: vec![id as f32],
                normals: vec![[0, 127, 0]],
            })
        };
        let mut hot = Hot {
            pages: HashMap::new(),
            oldest: None,
            newest: None,
            stats: Stats::default(),
        };
        hot.insert_mru(1, page(1));
        hot.insert_mru(2, page(2));
        hot.insert_mru(3, page(3));
        hot.touch(1);
        assert_eq!(hot.pop_lru().unwrap().page.heights[0], 2.0);
        assert_eq!(hot.pop_lru().unwrap().page.heights[0], 3.0);
        assert_eq!(hot.pop_lru().unwrap().page.heights[0], 1.0);
        assert!(hot.pop_lru().is_none());
        assert_eq!(hot.oldest, None);
        assert_eq!(hot.newest, None);
    }

    #[test]
    fn verified_page_stamp_is_reused_only_while_file_metadata_and_digest_match() {
        let dir = Temp::new();
        let path = dir.0.join("terrain.pages");
        fs::write(&path, b"first page payload").unwrap();
        let digest = [7u8; 32];
        let file = File::open(&path).unwrap();
        assert!(!pages_verified_this_session(&path, &file, &digest));
        remember_verified_pages(&path, &file, &digest);
        assert!(pages_verified_this_session(&path, &file, &digest));
        assert!(!pages_verified_this_session(&path, &file, &[8u8; 32]));
        drop(file);
        fs::write(&path, b"a different and longer page payload").unwrap();
        let changed = File::open(&path).unwrap();
        assert!(!pages_verified_this_session(&path, &changed, &digest));
    }

    #[test]
    fn page_crc32_matches_ieee_vector_and_detects_corruption() {
        assert_eq!(page_crc32(b"123456789"), 0xcbf4_3926);
        let original = b"terrain page bytes";
        let expected = page_crc32(original);
        let mut damaged = original.to_vec();
        damaged[3] ^= 0x80;
        assert_ne!(page_crc32(&damaged), expected);
    }

    #[test]
    fn preencoded_block_writes_match_the_normal_paged_builder_path() {
        let dir = Temp::new();
        let mut builder = Builder::new(&dir.0, 32, 24, 4).unwrap();
        // Match the production fast path: workers may finish out of order,
        // but the writer receives their encoded pages and records them by
        // their original grid coordinates.
        for bx in (0..8).rev() {
            for by in 0..6 {
                let mut heights = Vec::new();
                let mut normals = Vec::new();
                for y in 0..4 {
                    for x in 0..4 {
                        heights.push(height(bx * 4 + x, by * 4 + y));
                        normals.push(normal(bx * 4 + x, by * 4 + y));
                    }
                }
                let encoded = encode_block(&heights, &normals, 4).unwrap();
                builder.write_encoded_block(bx, by, encoded).unwrap();
            }
        }
        let (heights, normals) = builder.finish(224).unwrap();
        assert_grid(&heights, &normals);
    }

    #[test]
    fn codec_preserves_all_float_and_signed_normal_bits() {
        let bits = [
            0, 0x80000000, 0x7fc12345, 0x7f800000, 0xff800000, 0x3f800001, 0x00000001, 0xffffffff,
        ];
        let h: Vec<_> = (0..16)
            .map(|i| f32::from_bits(bits[i % bits.len()]))
            .collect();
        let n: Vec<_> = (0..16).map(|i| [i as i8 - 8, -128, 127]).collect();
        let p = decode(encode(&h, &n, 4), 4);
        assert_eq!(
            p.heights.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
            h.iter().map(|f| f.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(p.normals, n);
    }
    #[test]
    fn source_identity_cancellation_returns_before_touching_map_files() {
        let dir = Temp::new();
        let error =
            source_identity_with_cancel(b"header", &dir.0, &["not-present".to_string()], || true)
                .unwrap_err();
        assert_eq!(error, "terrain prefetch superseded");
    }

    #[test]
    fn cancelled_source_hash_leaves_no_partial_stamp_or_temporary_file() {
        let dir = Temp::new();
        fs::write(dir.0.join("first.t2bk"), b"first terrain block").unwrap();
        fs::write(dir.0.join("second.t2bk"), b"second terrain block").unwrap();
        let probes = std::cell::Cell::new(0usize);
        let cancelled = || {
            let probe = probes.get();
            probes.set(probe + 1);
            // Let the identity metadata pass complete, hash the first member,
            // then cancel before reading the second member.
            probe >= 4
        };
        let error = source_identity_with_cancel(
            b"terrain header",
            &dir.0,
            &["first".to_string(), "second".to_string()],
            cancelled,
        )
        .unwrap_err();
        assert_eq!(error, "terrain prefetch superseded");

        let names: Vec<_> = fs::read_dir(&dir.0)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert!(names.iter().any(|name| name == "first.t2bk"));
        assert!(names.iter().any(|name| name == "second.t2bk"));
        assert!(
            names
                .iter()
                .all(|name| !name.ends_with(".stamp") && !name.ends_with(".tmp")),
            "cancelled prefetch left derived files behind: {names:?}"
        );
    }

    #[test]
    fn source_identity_separates_identical_bytes_in_different_map_folders() {
        let a = Temp::new();
        let b = Temp::new();
        let first = source_identity(b"same-header", &a.0, &[]).unwrap();
        let second = source_identity(b"same-header", &b.0, &[]).unwrap();
        assert_ne!(first, second);
    }

    #[test]
    fn paging_is_exact_across_edges_evictions_and_shared_views() {
        let dir = Temp::new();
        let (h, n) = fixture(&dir.0, 4 * 4 * 7 * 2, false);
        let mut reader = h.reader();
        for pass in 0..3 {
            for i in 0..32 * 24 {
                let index = (i * 173 + pass * 47) % (32 * 24);
                let x = index % 32;
                let y = index / 32;
                assert_eq!(reader.height(index).to_bits(), height(x, y).to_bits());
                assert_eq!(reader.normal(index), normal(x, y));
            }
        }
        assert_eq!(n.at(0), normal(0, 0));
        let stats = h.stats();
        assert!(stats.evictions > 100);
        assert!(stats.reads > 100);
        assert!(stats.peak_bytes <= stats.budget_bytes);
        assert!(stats.resident_bytes <= 224);
        h.trim();
        assert_eq!(h.stats().resident_bytes, 0);
        assert_eq!(h.at(767).to_bits(), height(31, 23).to_bits());
    }
    #[test]
    fn current_block_cursor_does_not_lock_or_read_again() {
        let dir = Temp::new();
        let (h, _) = fixture(&dir.0, 224, false);
        let mut r = h.reader();
        for _ in 0..100 {
            for y in 0..4 {
                for x in 0..4 {
                    r.height(y * 32 + x);
                    r.normal(y * 32 + x);
                }
            }
        }
        assert_eq!(h.stats().reads, 1);
    }
    #[test]
    fn cache_identity_reuse_source_changes_and_corruption_repair() {
        let dir = Temp::new();
        drop(fixture(&dir.0, 224, false));
        let paths = || {
            fs::read_dir(&dir.0)
                .unwrap()
                .map(|p| p.unwrap().path())
                .collect::<Vec<_>>()
        };
        assert_eq!(paths().len(), 1);
        drop(fixture(&dir.0, 224, false));
        assert_eq!(paths().len(), 1);
        let path = paths().pop().unwrap();
        fs::write(&path, b"damaged").unwrap();
        let (h, n) = fixture(&dir.0, 224, false);
        assert_eq!(h.at(0), height(0, 0));
        drop((h, n));
        let (h, _) = fixture(&dir.0, 224, true);
        assert_eq!(h.at(0), height(0, 0) + 1.);
        assert_eq!(paths().len(), 2);
    }
    #[test]
    fn damaged_page_never_silently_becomes_geometry() {
        let dir = Temp::new();
        let (h, _) = fixture(&dir.0, 224, false);
        let Data::Disk(d) = &h.0.data else { panic!() };
        let d = d.lock().unwrap();
        let path = d.path.clone();
        let offset = d.records[0].offset;
        drop(d);
        let mut f = OpenOptions::new().write(true).open(path).unwrap();
        f.seek(SeekFrom::Start(offset)).unwrap();
        f.write_all(&[0xff; 8]).unwrap();
        drop(f);
        assert!(h.reader().page(0).is_err());
    }
    #[test]
    fn shared_readers_stay_exact_under_concurrent_eviction() {
        let dir = Temp::new();
        let (h, _) = fixture(&dir.0, 224, false);
        std::thread::scope(|s| {
            for thread in 0..4 {
                let h = h.clone();
                s.spawn(move || {
                    let mut r = h.reader();
                    for i in 0..500 {
                        let index = (i * 31 + thread * 47) % 768;
                        assert_eq!(
                            r.height(index).to_bits(),
                            height(index % 32, index / 32).to_bits()
                        );
                    }
                });
            }
        });
        assert!(h.stats().peak_bytes <= 224);
    }
    /// Fill a paged fixture under an explicit source identity.
    fn fixture_with_identity(root: &Path, identity: &str) -> (Heights, Normals) {
        let mut b = Builder::new(root, 32, 24, 4)
            .unwrap()
            .with_identity(identity);
        for bx in 0..8 {
            for by in 0..6 {
                let mut h = Vec::new();
                let mut n = Vec::new();
                for y in 0..4 {
                    for x in 0..4 {
                        h.push(height(bx * 4 + x, by * 4 + y));
                        n.push(normal(bx * 4 + x, by * 4 + y));
                    }
                }
                b.block(bx, by, &h, &n).unwrap();
            }
        }
        b.finish(224).unwrap()
    }

    fn assert_grid(heights: &Heights, normals: &Normals) {
        let mut reader = heights.reader();
        for y in 0..24 {
            for x in 0..32 {
                let index = y * 32 + x;
                assert_eq!(reader.height(index).to_bits(), height(x, y).to_bits());
                assert_eq!(reader.normal(index), normal(x, y));
                assert_eq!(normals.at(index), normal(x, y));
            }
        }
    }

    #[test]
    fn resident_mode_keeps_every_cell_without_a_disk_object() {
        let cells = 32 * 24;
        let mut b = Builder::new_resident(32, 24, 4).unwrap();
        // Source order need not be the final row-major order, exactly as the
        // client's subterrain files are not ordered by block position.
        for bx in (0..8).rev() {
            for by in 0..6 {
                let mut h = Vec::new();
                let mut n = Vec::new();
                for y in 0..4 {
                    for x in 0..4 {
                        h.push(height(bx * 4 + x, by * 4 + y));
                        n.push(normal(bx * 4 + x, by * 4 + y));
                    }
                }
                b.block(bx, by, &h, &n).unwrap();
            }
        }
        let (h, n) = b.finish(0).unwrap();
        assert!(h.is_resident());
        assert_grid(&h, &n);
        // No eviction, no read accounting: the grid is simply held.
        let stats = h.stats();
        assert_eq!(stats.reads, 0);
        assert_eq!(stats.evictions, 0);
        assert_eq!(
            stats.resident_bytes,
            cells * 7 + std::mem::size_of::<Resident>()
        );
        // An exhaustive scan must not release it, unlike the paged hot set.
        h.trim();
        assert_eq!(
            h.stats().resident_bytes,
            cells * 7 + std::mem::size_of::<Resident>()
        );
        assert_grid(&h, &n);
    }

    #[test]
    fn resident_mode_rejects_duplicate_and_incomplete_grids() {
        let mut b = Builder::new_resident(8, 8, 4).unwrap();
        b.block(0, 0, &[1.; 16], &[[0; 3]; 16]).unwrap();
        assert!(b.block(0, 0, &[1.; 16], &[[0; 3]; 16]).is_err());
        assert!(b.block(2, 0, &[1.; 16], &[[0; 3]; 16]).is_err());
        assert!(b.finish(0).is_err());
        assert!(Builder::new_resident(7, 8, 4).is_err());
        assert!(Builder::new_resident(0, 8, 4).is_err());
    }

    #[test]
    fn warm_start_reuses_the_index_and_checks_every_input() {
        let dir = Temp::new();
        let (h, n) = fixture_with_identity(&dir.0, "source-one");
        assert_grid(&h, &n);
        drop(h);
        drop(n);
        assert!(
            dir.0.join("source-one.index").is_file(),
            "the index must be published next to the pages object"
        );
        // A second start resolves the same grid through the index alone.
        let (h, n) = restore(&dir.0, "source-one", 32, 24, 4, 224)
            .unwrap()
            .expect("warm start");
        assert_grid(&h, &n);
        assert!(!h.is_resident(), "a warm start still pages");
        // A different source identity must never resolve to this grid.
        assert!(restore(&dir.0, "source-two", 32, 24, 4, 224)
            .unwrap()
            .is_none());
        // Dimensions that disagree with the index are rejected.
        assert!(restore(&dir.0, "source-one", 16, 24, 4, 224)
            .unwrap()
            .is_none());
        // An unsafe identity never touches the disk.
        assert!(restore(&dir.0, "../source", 32, 24, 4, 224)
            .unwrap()
            .is_none());
    }

    #[test]
    fn a_damaged_index_or_pages_object_is_never_silently_used() {
        let dir = Temp::new();
        let _ = fixture_with_identity(&dir.0, "source-damaged");
        let index = dir.0.join("source-damaged.index");
        let original = fs::read(&index).unwrap();

        // One flipped byte in the index body fails its own SHA-256.
        let mut edited = original.clone();
        edited[16] ^= 0xff;
        fs::write(&index, &edited).unwrap();
        assert!(restore(&dir.0, "source-damaged", 32, 24, 4, 224)
            .unwrap()
            .is_none());

        // Truncation is rejected too.
        fs::write(&index, &original[..original.len() / 2]).unwrap();
        assert!(restore(&dir.0, "source-damaged", 32, 24, 4, 224)
            .unwrap()
            .is_none());
        fs::write(&index, &original).unwrap();

        // A good index over a damaged pages object fails the stream hash.
        let pages = fs::read_dir(&dir.0)
            .unwrap()
            .filter_map(|entry| {
                let path = entry.unwrap().path();
                (path.extension().and_then(|e| e.to_str()) == Some("pages")).then_some(path)
            })
            .next()
            .expect("pages object");
        let mut bytes = fs::read(&pages).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        fs::write(&pages, &bytes).unwrap();
        assert!(restore(&dir.0, "source-damaged", 32, 24, 4, 224)
            .unwrap()
            .is_none());
        // And the intact object still restores once it is written back.
        bytes[last] ^= 0xff;
        fs::write(&pages, &bytes).unwrap();
        assert!(restore(&dir.0, "source-damaged", 32, 24, 4, 224)
            .unwrap()
            .is_some());
    }

    #[test]
    fn source_identity_covers_the_header_names_and_bytes() {
        let dir = Temp::new();
        let header = b"world.trn2 header";
        let sub = dir.0.join("sub");
        fs::create_dir_all(&sub).unwrap();
        let write = |bytes: &[u8]| fs::write(sub.join("a.t2bk"), bytes).unwrap();
        let names = vec!["a".to_string()];
        write(b"first payload");
        let one = source_identity(header, &sub, &names).unwrap();
        assert_eq!(one.len(), 64, "sha-256 as hex");
        assert!(one.chars().all(|c| c.is_ascii_hexdigit()));
        assert_eq!(
            source_identity(header, &sub, &names).unwrap(),
            one,
            "an unchanged metadata stamp must reuse the full source identity"
        );
        assert!(
            fs::read_dir(&sub).unwrap().any(|entry| {
                entry
                    .unwrap()
                    .path()
                    .extension()
                    .is_some_and(|extension| extension == "stamp")
            }),
            "the fast identity stamp must be persisted beside the source"
        );
        write(b"second payload");
        let two = source_identity(header, &sub, &names).unwrap();
        assert_ne!(one, two, "the subterrain bytes must change the identity");
        write(b"first payload");
        assert_eq!(source_identity(header, &sub, &names).unwrap(), one);
        // The header and the name list are inputs as well.
        assert_ne!(
            source_identity(b"another header", &sub, &names).unwrap(),
            one
        );
        // A different name list is a different world even with identical bytes.
        fs::write(sub.join("b.t2bk"), b"first payload").unwrap();
        assert_ne!(
            source_identity(header, &sub, &["b".to_string()]).unwrap(),
            one
        );
        assert!(source_identity(header, &sub, &["missing".to_string()]).is_err());
    }

    #[test]
    fn source_identity_stamp_is_stored_next_to_the_cache_index() {
        let source = Temp::new();
        let cache = Temp::new();
        let header = b"world.trn2 header";
        fs::write(source.0.join("a.t2bk"), b"terrain payload").unwrap();
        let names = vec!["a".to_string()];

        let identity = source_identity_with_stamp_dir(header, &source.0, &names, &cache.0).unwrap();
        assert_eq!(identity.len(), 64);
        assert!(
            cache.0.read_dir().unwrap().any(|entry| {
                entry
                    .unwrap()
                    .path()
                    .extension()
                    .is_some_and(|extension| extension == "stamp")
            }),
            "the stamp must live beside the cache index"
        );
        assert!(
            !source.0.read_dir().unwrap().any(|entry| {
                entry
                    .unwrap()
                    .path()
                    .extension()
                    .is_some_and(|extension| extension == "stamp")
            }),
            "production identity stamps must not be written beside client terrain files"
        );
        assert_eq!(
            source_identity_with_stamp_dir(header, &source.0, &names, &cache.0).unwrap(),
            identity
        );
    }

    #[test]
    fn serial_and_parallel_synthetic_grid_builds_write_byte_identical_cache_files() {
        fn build(root: &Path, parallel: bool) -> Vec<(std::ffi::OsString, Vec<u8>)> {
            let mut blocks = Vec::new();
            for by in 0..2 {
                for bx in 0..2 {
                    let mut heights = Vec::with_capacity(16);
                    let mut normals = Vec::with_capacity(16);
                    for y in 0..4 {
                        for x in 0..4 {
                            heights.push(height(bx * 4 + x, by * 4 + y));
                            normals.push(normal(bx * 4 + x, by * 4 + y));
                        }
                    }
                    blocks.push((bx, by, heights, normals));
                }
            }

            let mut builder = Builder::new(root, 8, 8, 4)
                .unwrap()
                .with_identity("serial-parallel-parity");
            if parallel {
                // Encode independent blocks concurrently, then commit them in
                // row-major order so the on-disk page stream is deterministic.
                let encoded = std::thread::scope(|scope| {
                    let jobs: Vec<_> = blocks
                        .iter()
                        .map(|(bx, by, heights, normals)| {
                            let (bx, by) = (*bx, *by);
                            (
                                bx,
                                by,
                                scope.spawn(move || encode_block(heights, normals, 4)),
                            )
                        })
                        .collect();
                    jobs.into_iter()
                        .map(|(bx, by, job)| {
                            let encoded = job.join().expect("terrain encoder worker panicked")?;
                            Ok((bx, by, encoded))
                        })
                        .collect::<Result<Vec<_>, String>>()
                })
                .unwrap();
                for (bx, by, encoded) in encoded {
                    builder.write_encoded_block(bx, by, encoded).unwrap();
                }
            } else {
                for (bx, by, heights, normals) in &blocks {
                    builder.block(*bx, *by, heights, normals).unwrap();
                }
            }

            let (heights, normals) = builder.finish(1024).unwrap();
            drop(heights);
            drop(normals);
            let mut files: Vec<_> = fs::read_dir(root)
                .unwrap()
                .map(|entry| {
                    let path = entry.unwrap().path();
                    (
                        path.file_name().unwrap().to_os_string(),
                        fs::read(path).unwrap(),
                    )
                })
                .collect();
            files.sort_by(|left, right| left.0.cmp(&right.0));
            files
        }

        let serial = Temp::new();
        let parallel = Temp::new();
        assert_eq!(build(&serial.0, false), build(&parallel.0, true));
    }

    #[test]
    fn incomplete_duplicate_and_out_of_bounds_builds_fail_cleanly() {
        let dir = Temp::new();
        let mut b = Builder::new(&dir.0, 8, 8, 4).unwrap();
        assert!(b.block(2, 0, &[0.; 16], &[[0; 3]; 16]).is_err());
        b.block(0, 0, &[0.; 16], &[[0; 3]; 16]).unwrap();
        assert!(b.block(0, 0, &[0.; 16], &[[0; 3]; 16]).is_err());
        assert!(b.finish(224).is_err());
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 0);
        assert!(Builder::new(&dir.0, 7, 8, 4).is_err());
    }
}
