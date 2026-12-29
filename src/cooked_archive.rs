//! Offline-cooked container format (`PWECOOK1`) for DirectStorage GPU decompression.
//!
//! Retail Perfect World PCK archives use zlib, which DirectStorage 1.4 cannot
//! decompress on the GPU. `cooked_archive` packs assets into a single aligned
//! container with a sorted 64-bit hash index, SHA-256 integrity tags, and
//! per-entry compression format tags (`None`, `Zstd`, or `GDeflate`). On Windows
//! with DirectStorage 1.4 and an `ID3D12Device`-backed queue, `GDeflate` and
//! `Zstd` entries can stream directly into D3D12 buffers/VRAM; on CPU or
//! non-Windows hosts, `Zstd` and uncompressed entries fall back transparently.

use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
};

const MAGIC: &[u8; 8] = b"PWECOOK1";
const FORMAT_VERSION: u32 = 1;
const HEADER_BYTES: usize = 24;
const INDEX_ENTRY_BYTES: usize = 8 + 8 + 4 + 4 + 4 + 32; // 60 bytes

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum CompressionKind {
    None = 0,
    GDeflate = 1,
    Zstd = 2,
}

impl CompressionKind {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::None),
            1 => Some(Self::GDeflate),
            2 => Some(Self::Zstd),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CookedEntry {
    pub key_hash: u64,
    pub offset: u64,
    pub compressed_size: u32,
    pub uncompressed_size: u32,
    pub compression: CompressionKind,
    pub sha256: [u8; 32],
}

pub fn hash_key(key: &str) -> u64 {
    let digest = Sha256::digest(key.as_bytes());
    u64::from_le_bytes(digest[0..8].try_into().expect("8 bytes"))
}

pub struct Writer {
    out: BufWriter<File>,
    entries: Vec<CookedEntry>,
    cursor: u64,
    zstd_level: i32,
}

impl Writer {
    pub fn create(path: &Path, zstd_level: i32) -> io::Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut out = BufWriter::new(File::create(path)?);
        out.write_all(&[0u8; HEADER_BYTES])?;
        Ok(Self {
            out,
            entries: Vec::new(),
            cursor: HEADER_BYTES as u64,
            zstd_level,
        })
    }

    /// Add an entry using automatic Zstd compression (stored uncompressed when
    /// compression does not shrink the payload).
    pub fn add_entry(&mut self, key: &str, raw: &[u8]) -> io::Result<()> {
        let uncompressed_size = u32::try_from(raw.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "entry exceeds 4 GiB"))?;
        let sha: [u8; 32] = Sha256::digest(raw).into();
        let (payload, compression) = if raw.len() >= 1024 {
            match zstd::bulk::compress(raw, self.zstd_level) {
                Ok(comp) if comp.len() < raw.len() => (comp, CompressionKind::Zstd),
                _ => (raw.to_vec(), CompressionKind::None),
            }
        } else {
            (raw.to_vec(), CompressionKind::None)
        };
        self.add_precompressed(hash_key(key), &payload, uncompressed_size, compression, sha)
    }

    /// Add an already-encoded payload (e.g., offline GDeflate bytes for
    /// DirectStorage GPU decompression).
    pub fn add_precompressed(
        &mut self,
        key_hash: u64,
        payload: &[u8],
        uncompressed_size: u32,
        compression: CompressionKind,
        sha256: [u8; 32],
    ) -> io::Result<()> {
        // Align each payload to 16 bytes for DirectStorage / GPU copy efficiency.
        let pad = ((16 - (self.cursor % 16)) % 16) as usize;
        if pad > 0 {
            let zeros = [0u8; 16];
            self.out.write_all(&zeros[..pad])?;
            self.cursor += pad as u64;
        }
        let compressed_size = u32::try_from(payload.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "payload exceeds 4 GiB"))?;
        let offset = self.cursor;
        self.out.write_all(payload)?;
        self.cursor += payload.len() as u64;
        self.entries.push(CookedEntry {
            key_hash,
            offset,
            compressed_size,
            uncompressed_size,
            compression,
            sha256,
        });
        Ok(())
    }

    pub fn finish(mut self) -> io::Result<u64> {
        self.entries.sort_by_key(|e| e.key_hash);
        let index_offset = self.cursor;
        for e in &self.entries {
            self.out.write_all(&e.key_hash.to_le_bytes())?;
            self.out.write_all(&e.offset.to_le_bytes())?;
            self.out.write_all(&e.compressed_size.to_le_bytes())?;
            self.out.write_all(&e.uncompressed_size.to_le_bytes())?;
            self.out.write_all(&(e.compression as u32).to_le_bytes())?;
            self.out.write_all(&e.sha256)?;
        }
        let count = self.entries.len() as u32;
        self.out.flush()?;
        let mut file = self.out.into_inner()?;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(MAGIC)?;
        file.write_all(&FORMAT_VERSION.to_le_bytes())?;
        file.write_all(&count.to_le_bytes())?;
        file.write_all(&index_offset.to_le_bytes())?;
        file.flush()?;
        Ok(index_offset + (count as u64) * (INDEX_ENTRY_BYTES as u64))
    }
}

pub struct Reader {
    file: File,
    entries: Vec<CookedEntry>,
}

impl Reader {
    pub fn open(path: &Path) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let mut header = [0u8; HEADER_BYTES];
        file.read_exact(&mut header)?;
        if &header[0..8] != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid cooked archive magic",
            ));
        }
        let version = u32::from_le_bytes(header[8..12].try_into().expect("4 bytes"));
        if version != FORMAT_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported cooked archive version {version}"),
            ));
        }
        let count = u32::from_le_bytes(header[12..16].try_into().expect("4 bytes")) as usize;
        let index_offset = u64::from_le_bytes(header[16..24].try_into().expect("8 bytes"));
        file.seek(SeekFrom::Start(index_offset))?;
        let mut entries = Vec::with_capacity(count);
        let mut buf = [0u8; INDEX_ENTRY_BYTES];
        for _ in 0..count {
            file.read_exact(&mut buf)?;
            let key_hash = u64::from_le_bytes(buf[0..8].try_into().expect("8 bytes"));
            let offset = u64::from_le_bytes(buf[8..16].try_into().expect("8 bytes"));
            let compressed_size = u32::from_le_bytes(buf[16..20].try_into().expect("4 bytes"));
            let uncompressed_size = u32::from_le_bytes(buf[20..24].try_into().expect("4 bytes"));
            let comp_tag = u32::from_le_bytes(buf[24..28].try_into().expect("4 bytes"));
            let compression = CompressionKind::from_u32(comp_tag).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "unknown compression tag")
            })?;
            let mut sha256 = [0u8; 32];
            sha256.copy_from_slice(&buf[28..60]);
            entries.push(CookedEntry {
                key_hash,
                offset,
                compressed_size,
                uncompressed_size,
                compression,
                sha256,
            });
        }
        Ok(Self { file, entries })
    }

    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    pub fn find(&self, key: &str) -> Option<&CookedEntry> {
        let h = hash_key(key);
        self.entries
            .binary_search_by_key(&h, |e| e.key_hash)
            .ok()
            .map(|idx| &self.entries[idx])
    }

    pub fn file(&self) -> &File {
        &self.file
    }

    /// Read and verify an entry to CPU memory (using DirectStorage range reads
    /// on Windows when eligible, with standard positioned I/O fallback).
    pub fn read_entry(&mut self, entry: &CookedEntry) -> io::Result<Vec<u8>> {
        let mut raw_payload = vec![0u8; entry.compressed_size as usize];
        #[cfg(windows)]
        let used_ds = entry.compressed_size as usize >= 16 * 1024
            && crate::pck::direct_storage::read_range(&self.file, entry.offset, &mut raw_payload);
        #[cfg(not(windows))]
        let used_ds = false;
        if !used_ds {
            self.file.seek(SeekFrom::Start(entry.offset))?;
            self.file.read_exact(&mut raw_payload)?;
        }
        let decoded = match entry.compression {
            CompressionKind::None => raw_payload,
            CompressionKind::Zstd => {
                zstd::bulk::decompress(&raw_payload, entry.uncompressed_size as usize).map_err(
                    |e| io::Error::new(io::ErrorKind::InvalidData, format!("zstd decompress: {e}")),
                )?
            }
            CompressionKind::GDeflate => {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "GDeflate entries require the Windows DirectStorage GPU queue",
                ));
            }
        };
        let actual: [u8; 32] = Sha256::digest(&decoded).into();
        if actual != entry.sha256 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "cooked entry SHA-256 mismatch",
            ));
        }
        Ok(decoded)
    }

    /// Lock-free positioned read for concurrent workers sharing an `Arc<Reader>`.
    pub fn read_entry_positional(&self, entry: &CookedEntry) -> io::Result<Vec<u8>> {
        let mut raw_payload = vec![0u8; entry.compressed_size as usize];
        #[cfg(windows)]
        let used_ds = entry.compressed_size as usize >= 16 * 1024
            && crate::pck::direct_storage::read_range(&self.file, entry.offset, &mut raw_payload);
        #[cfg(not(windows))]
        let used_ds = false;
        if !used_ds {
            read_exact_at_file(&self.file, entry.offset, &mut raw_payload)?;
        }
        let decoded = match entry.compression {
            CompressionKind::None => raw_payload,
            CompressionKind::Zstd => {
                zstd::bulk::decompress(&raw_payload, entry.uncompressed_size as usize).map_err(
                    |e| io::Error::new(io::ErrorKind::InvalidData, format!("zstd decompress: {e}")),
                )?
            }
            CompressionKind::GDeflate => {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "GDeflate entries require the Windows DirectStorage GPU queue",
                ));
            }
        };
        let actual: [u8; 32] = Sha256::digest(&decoded).into();
        if actual != entry.sha256 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "cooked entry SHA-256 mismatch",
            ));
        }
        Ok(decoded)
    }

    /// Submit a batch of cooked entries directly into DX12 buffers via
    /// DirectStorage 1.4 GPU decompression when the GPU queue is ready.
    #[cfg(windows)]
    pub fn read_batch_to_d3d12(
        &self,
        entries: &[(CookedEntry, *mut core::ffi::c_void, u64)],
    ) -> bool {
        if entries.is_empty() || !crate::pck::direct_storage::gpu_queue_ready() {
            return false;
        }
        let requests: Vec<crate::pck::direct_storage::GpuReadRequest> = entries
            .iter()
            .map(
                |(entry, resource, dst_offset)| crate::pck::direct_storage::GpuReadRequest {
                    src_offset: entry.offset,
                    compressed_size: entry.compressed_size,
                    uncompressed_size: entry.uncompressed_size,
                    compression_format: entry.compression as u32,
                    dst_resource: *resource,
                    dst_offset: *dst_offset,
                },
            )
            .collect();
        crate::pck::direct_storage::read_batch_to_d3d12(&self.file, &requests)
    }

    #[cfg(not(windows))]
    pub fn read_batch_to_d3d12(
        &self,
        _entries: &[(CookedEntry, *mut core::ffi::c_void, u64)],
    ) -> bool {
        false
    }

    /// Submit a cooked entry straight into a DX12 `ID3D12Resource*` buffer via
    /// DirectStorage 1.4 GPU decompression when available on Windows.
    #[cfg(windows)]
    #[allow(dead_code)]
    pub fn read_entry_to_d3d12_buffer(
        &self,
        entry: &CookedEntry,
        d3d12_resource: *mut core::ffi::c_void,
        dst_offset: u64,
    ) -> bool {
        crate::pck::direct_storage::read_to_d3d12_buffer(
            &self.file,
            entry.offset,
            entry.compressed_size,
            entry.uncompressed_size,
            entry.compression as u32,
            d3d12_resource,
            dst_offset,
        )
    }
}

fn read_exact_at_file(file: &File, mut offset: u64, mut buf: &mut [u8]) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        while !buf.is_empty() {
            let n = file.read_at(buf, offset)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected EOF reading cooked archive",
                ));
            }
            offset = offset.saturating_add(n as u64);
            let (_, rest) = std::mem::take(&mut buf).split_at_mut(n);
            buf = rest;
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        while !buf.is_empty() {
            let n = file.seek_read(buf, offset)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected EOF reading cooked archive",
                ));
            }
            offset = offset.saturating_add(n as u64);
            let (_, rest) = std::mem::take(&mut buf).split_at_mut(n);
            buf = rest;
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, offset, buf);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "positional reads unsupported on this platform",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cooked_archive_round_trips_aligned_entries_and_verifies_sha256() {
        let path = std::env::temp_dir().join(format!(
            "pwe-cooked-archive-test-{}.cook",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        let small = b"hello world".to_vec();
        let big: Vec<u8> = (0..16_384).map(|i| (i % 64) as u8).collect();
        let mut writer = Writer::create(&path, 1).unwrap();
        writer.add_entry("small", &small).unwrap();
        writer.add_entry("big", &big).unwrap();
        let size = writer.finish().unwrap();
        assert!(size > 0);

        let mut reader = Reader::open(&path).unwrap();
        assert_eq!(reader.entry_count(), 2);
        let small_entry = reader.find("small").unwrap().clone();
        let big_entry = reader.find("big").unwrap().clone();
        assert_eq!(small_entry.offset % 16, 0);
        assert_eq!(big_entry.offset % 16, 0);
        assert_eq!(big_entry.compression, CompressionKind::Zstd);
        assert_eq!(reader.read_entry(&small_entry).unwrap(), small);
        assert_eq!(reader.read_entry(&big_entry).unwrap(), big);

        let _ = std::fs::remove_file(&path);
    }
}
