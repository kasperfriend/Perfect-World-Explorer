//! Optional DirectStorage range reads for large archive payloads.
//!
//! This is deliberately a best-effort accelerator: the Microsoft SDK is
//! optional, the runtime may be bundled with a Windows package when available,
//! and calls fall back to ordinary positioned reads when it is absent or rejects
//! a request. The current client formats still require CPU-side
//! parsing/decompression; this does not claim GPU decompression or instant startup.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

static ATTEMPTS: AtomicU64 = AtomicU64::new(0);
static SUCCESSES: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static BYTES_READ: AtomicU64 = AtomicU64::new(0);
static ACTIVE_READS: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ReadStats {
    pub attempts: u64,
    pub successes: u64,
    pub fallbacks: u64,
    pub bytes: u64,
    pub active: usize,
}

/// A process-wide telemetry snapshot for the loading window. Only successfully
/// completed DirectStorage reads contribute to bytes/throughput; failed
/// attempts are counted separately because PCK falls back to ordinary I/O.
pub(crate) fn read_stats() -> ReadStats {
    ReadStats {
        attempts: ATTEMPTS.load(Ordering::Relaxed),
        successes: SUCCESSES.load(Ordering::Relaxed),
        fallbacks: FALLBACKS.load(Ordering::Relaxed),
        bytes: BYTES_READ.load(Ordering::Relaxed),
        active: ACTIVE_READS.load(Ordering::Relaxed),
    }
}

pub(crate) const fn compiled_in() -> bool {
    cfg!(pwe_directstorage)
}

/// One sentence describing what DirectStorage is doing right now.
///
/// Lives beside the counters rather than in the Windows window so the in-viewer
/// loading overlay, which is compiled on every host, can print the same line the
/// standalone window prints. A divergence between the two would be a bug the
/// screenshots would show but nothing would catch.
pub(crate) fn state_line(stats: ReadStats) -> String {
    if !compiled_in() {
        return "DirectStorage not built in; standard file I/O is in use".into();
    }
    if stats.successes > 0 {
        return format!(
            "Using DirectStorage in loading — ACTIVE ({} successful reads)",
            stats.successes
        );
    }
    if stats.fallbacks > 0 {
        return format!(
            "DirectStorage attempts fell back to standard I/O ({} so far)",
            stats.fallbacks
        );
    }
    if stats.active > 0 {
        return format!("DirectStorage read in progress ({} active)", stats.active);
    }
    "DirectStorage ready; waiting for eligible archive reads (16 KiB+)".into()
}

#[cfg(all(windows, pwe_directstorage))]
mod enabled {
    use std::{
        fs::File,
        os::windows::{ffi::OsStrExt, io::AsRawHandle},
        path::PathBuf,
        sync::Once,
    };

    #[link(name = "kernel32")]
    extern "system" {
        fn GetFinalPathNameByHandleW(
            file: *mut core::ffi::c_void,
            path: *mut u16,
            size: u32,
            flags: u32,
        ) -> u32;
    }

    #[repr(C)]
    struct DirectStorageRange {
        offset: u64,
        size: u32,
        output: *mut core::ffi::c_void,
    }

    extern "C" {
        fn pwe_dstorage_set_runtime_dir(directory: *const u16);
        fn pwe_dstorage_clear_file_cache();
        fn pwe_dstorage_read_batch(
            path: *const u16,
            ranges: *const DirectStorageRange,
            count: u32,
        ) -> i32;
        fn pwe_dstorage_set_d3d12_device(d3d12_device: *mut core::ffi::c_void);
        fn pwe_dstorage_gpu_queue_ready() -> i32;
        fn pwe_dstorage_read_to_d3d12_buffer(
            path: *const u16,
            offset: u64,
            compressed_size: u32,
            uncompressed_size: u32,
            compression_format: u32,
            dst_resource: *mut core::ffi::c_void,
            dst_offset: u64,
        ) -> i32;
        fn pwe_dstorage_read_batch_to_d3d12(
            path: *const u16,
            ranges: *const DirectStorageGpuRange,
            count: u32,
        ) -> i32;
    }

    #[repr(C)]
    pub struct DirectStorageGpuRange {
        pub src_offset: u64,
        pub compressed_size: u32,
        pub uncompressed_size: u32,
        pub compression_format: u32,
        pub reserved: u32,
        pub dst_resource: *mut core::ffi::c_void,
        pub dst_offset: u64,
    }

    pub fn clear_file_cache() {
        unsafe { pwe_dstorage_clear_file_cache() };
    }

    pub fn read_batch_to_d3d12(
        path: *const u16,
        ranges: *const DirectStorageGpuRange,
        count: u32,
    ) -> bool {
        unsafe { pwe_dstorage_read_batch_to_d3d12(path, ranges, count) != 0 }
    }

    pub fn set_d3d12_device(device: *mut core::ffi::c_void) {
        configure_runtime_directory();
        unsafe { pwe_dstorage_set_d3d12_device(device) };
    }

    pub fn gpu_queue_ready() -> bool {
        configure_runtime_directory();
        unsafe { pwe_dstorage_gpu_queue_ready() != 0 }
    }

    pub fn read_to_d3d12_buffer(
        file: &File,
        offset: u64,
        compressed_size: u32,
        uncompressed_size: u32,
        compression_format: u32,
        dst_resource: *mut core::ffi::c_void,
        dst_offset: u64,
    ) -> bool {
        if compressed_size == 0 || uncompressed_size == 0 || dst_resource.is_null() {
            return false;
        }
        configure_runtime_directory();
        let handle = file.as_raw_handle();
        let mut stack_path = [0u16; 512];
        let written = unsafe {
            GetFinalPathNameByHandleW(handle, stack_path.as_mut_ptr(), stack_path.len() as u32, 0)
        };
        if written > 0 && (written as usize) < stack_path.len() {
            stack_path[written as usize] = 0;
            return unsafe {
                pwe_dstorage_read_to_d3d12_buffer(
                    stack_path.as_ptr(),
                    offset,
                    compressed_size,
                    uncompressed_size,
                    compression_format,
                    dst_resource,
                    dst_offset,
                ) != 0
            };
        }
        false
    }

    fn configure_runtime_directory() {
        static CONFIGURED: Once = Once::new();
        CONFIGURED.call_once(|| {
            let runtime_dir = std::env::var_os("DIRECTSTORAGE_RUNTIME_DIR")
                .map(PathBuf::from)
                .or_else(|| {
                    std::env::var_os("DIRECTSTORAGE_SDK_DIR")
                        .map(|sdk| PathBuf::from(sdk).join("native").join("bin").join("x64"))
                })
                .unwrap_or_else(|| PathBuf::from(env!("PWE_DIRECTSTORAGE_RUNTIME_DIR")));
            let mut wide: Vec<u16> = runtime_dir.as_os_str().encode_wide().collect();
            wide.push(0);
            unsafe { pwe_dstorage_set_runtime_dir(wide.as_ptr()) };
        });
    }

    pub fn read_ranges(file: &File, ranges: &mut [(u64, &mut [u8])]) -> bool {
        if ranges.is_empty() || ranges.len() > 1024 {
            return false;
        }
        configure_runtime_directory();
        let mut descriptors = Vec::with_capacity(ranges.len());
        for (offset, output) in ranges.iter_mut() {
            let Ok(size) = u32::try_from(output.len()) else {
                return false;
            };
            if size == 0 {
                return false;
            }
            descriptors.push(DirectStorageRange {
                offset: *offset,
                size,
                output: output.as_mut_ptr().cast(),
            });
        }
        let handle = file.as_raw_handle();
        // Fast path: resolve the canonical handle path into a stack buffer in a
        // single syscall, falling back to a heap query only for long paths.
        let mut stack_path = [0u16; 512];
        let written = unsafe {
            GetFinalPathNameByHandleW(handle, stack_path.as_mut_ptr(), stack_path.len() as u32, 0)
        };
        if written > 0 && (written as usize) < stack_path.len() {
            stack_path[written as usize] = 0;
            return unsafe {
                pwe_dstorage_read_batch(
                    stack_path.as_ptr(),
                    descriptors.as_ptr(),
                    descriptors.len() as u32,
                ) != 0
            };
        }
        if written == 0 || written > 32767 {
            return false;
        }
        let mut path = vec![0u16; written as usize + 1];
        let written =
            unsafe { GetFinalPathNameByHandleW(handle, path.as_mut_ptr(), path.len() as u32, 0) };
        if written == 0 || written as usize >= path.len() {
            return false;
        }
        path.truncate(written as usize);
        path.push(0);
        unsafe {
            pwe_dstorage_read_batch(
                path.as_ptr(),
                descriptors.as_ptr(),
                descriptors.len() as u32,
            ) != 0
        }
    }
}

/// Read several ranges from one archive in a single DirectStorage submit/wait.
/// `false` means the caller should use its regular file-I/O path instead.
#[cfg(windows)]
pub fn read_ranges(file: &std::fs::File, ranges: &mut [(u64, &mut [u8])]) -> bool {
    #[cfg(pwe_directstorage)]
    {
        static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *DISABLED.get_or_init(|| {
            std::env::var("PW_DISABLE_DIRECTSTORAGE")
                .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
                .unwrap_or(false)
        }) {
            return false;
        }
        if ranges.is_empty() {
            return false;
        }
        if ranges.len() > 1024 {
            return false;
        }
        let bytes = ranges.iter().map(|(_, output)| output.len() as u64).sum();
        let count = ranges.len() as u64;
        ATTEMPTS.fetch_add(count, Ordering::Relaxed);
        ACTIVE_READS.fetch_add(count as usize, Ordering::Relaxed);
        let succeeded = enabled::read_ranges(file, ranges);
        ACTIVE_READS.fetch_sub(count as usize, Ordering::Relaxed);
        if succeeded {
            SUCCESSES.fetch_add(count, Ordering::Relaxed);
            BYTES_READ.fetch_add(bytes, Ordering::Relaxed);
        } else {
            FALLBACKS.fetch_add(count, Ordering::Relaxed);
        }
        succeeded
    }
    #[cfg(not(pwe_directstorage))]
    {
        drop((file, ranges));
        false
    }
}

/// Release cached `IDStorageFile*` handles (e.g., when switching clients).
#[cfg(windows)]
#[allow(dead_code)]
pub fn clear_file_cache() {
    #[cfg(pwe_directstorage)]
    enabled::clear_file_cache();
}

/// Convenience wrapper for callers with one large range.
#[cfg(windows)]
pub fn read_range(file: &std::fs::File, offset: u64, output: &mut [u8]) -> bool {
    let mut ranges = [(offset, output)];
    read_ranges(file, &mut ranges)
}

/// Bind an `ID3D12Device*` so DirectStorage can create its GPU decompression queue.
#[cfg(windows)]
#[allow(dead_code)]
pub fn set_d3d12_device(device: *mut core::ffi::c_void) {
    #[cfg(pwe_directstorage)]
    enabled::set_d3d12_device(device);
    #[cfg(not(pwe_directstorage))]
    let _ = device;
}

/// Returns true when the DX12 DirectStorage GPU decompression queue is active.
#[cfg(windows)]
#[allow(dead_code)]
pub fn gpu_queue_ready() -> bool {
    #[cfg(pwe_directstorage)]
    {
        enabled::gpu_queue_ready()
    }
    #[cfg(not(pwe_directstorage))]
    {
        false
    }
}

/// Batched GPU decompression descriptor for `read_batch_to_d3d12`.
#[cfg(windows)]
#[allow(dead_code)]
pub struct GpuReadRequest {
    pub src_offset: u64,
    pub compressed_size: u32,
    pub uncompressed_size: u32,
    /// Matches `cooked_archive::CompressionKind as u32` (0=None, 1=GDeflate, 2=Zstd).
    pub compression_format: u32,
    pub dst_resource: *mut core::ffi::c_void,
    pub dst_offset: u64,
}

/// Submit a batch of cooked payloads straight into `ID3D12Resource*` buffers
/// in a single DirectStorage GPU queue `Submit()` + wait.
#[cfg(windows)]
#[allow(dead_code)]
pub fn read_batch_to_d3d12(file: &std::fs::File, requests: &[GpuReadRequest]) -> bool {
    #[cfg(pwe_directstorage)]
    {
        if requests.is_empty() || requests.len() > 1024 {
            return false;
        }
        let descriptors: Vec<enabled::DirectStorageGpuRange> = requests
            .iter()
            .map(|r| enabled::DirectStorageGpuRange {
                src_offset: r.src_offset,
                compressed_size: r.compressed_size,
                uncompressed_size: r.uncompressed_size,
                compression_format: r.compression_format,
                reserved: 0,
                dst_resource: r.dst_resource,
                dst_offset: r.dst_offset,
            })
            .collect();
        use std::os::windows::io::AsRawHandle;
        #[link(name = "kernel32")]
        extern "system" {
            fn GetFinalPathNameByHandleW(
                file: *mut core::ffi::c_void,
                path: *mut u16,
                size: u32,
                flags: u32,
            ) -> u32;
        }
        let mut stack_path = [0u16; 512];
        let written = unsafe {
            GetFinalPathNameByHandleW(
                file.as_raw_handle(),
                stack_path.as_mut_ptr(),
                stack_path.len() as u32,
                0,
            )
        };
        if written > 0 && (written as usize) < stack_path.len() {
            stack_path[written as usize] = 0;
            return enabled::read_batch_to_d3d12(
                stack_path.as_ptr(),
                descriptors.as_ptr(),
                descriptors.len() as u32,
            );
        }
        false
    }
    #[cfg(not(pwe_directstorage))]
    {
        let _ = (file, requests);
        false
    }
}

/// Stream a cooked payload straight into an `ID3D12Resource*` buffer using
/// DirectStorage GPU decompression.
#[cfg(windows)]
#[allow(dead_code)]
pub fn read_to_d3d12_buffer(
    file: &std::fs::File,
    offset: u64,
    compressed_size: u32,
    uncompressed_size: u32,
    compression_format: u32,
    dst_resource: *mut core::ffi::c_void,
    dst_offset: u64,
) -> bool {
    #[cfg(pwe_directstorage)]
    {
        enabled::read_to_d3d12_buffer(
            file,
            offset,
            compressed_size,
            uncompressed_size,
            compression_format,
            dst_resource,
            dst_offset,
        )
    }
    #[cfg(not(pwe_directstorage))]
    {
        let _ = (
            file,
            offset,
            compressed_size,
            uncompressed_size,
            compression_format,
            dst_resource,
            dst_offset,
        );
        false
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn build_configuration_is_optional() {
        // The Linux CI path, and Windows builds without the proprietary SDK,
        // intentionally compile without linking or loading DirectStorage.
        assert!(cfg!(not(pwe_directstorage)) || cfg!(windows));
    }
}
