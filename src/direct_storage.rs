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
    "DirectStorage ready; waiting for eligible archive reads (64 KiB+)".into()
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
        fn pwe_dstorage_read_batch(
            path: *const u16,
            ranges: *const DirectStorageRange,
            count: u32,
        ) -> i32;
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
        if ranges.is_empty() || ranges.len() > 64 {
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
        // First query the required capacity, then obtain the canonical path
        // from the already-open handle. Never reconstruct a path from archive
        // metadata or trust an entry name for filesystem access.
        let needed = unsafe { GetFinalPathNameByHandleW(handle, core::ptr::null_mut(), 0, 0) };
        if needed == 0 || needed > 32767 {
            return false;
        }
        let mut path = vec![0u16; needed as usize + 1];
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
        if ranges.is_empty() {
            return false;
        }
        if ranges.len() > 64 {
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
        let _ = (file, ranges);
        false
    }
}

/// Convenience wrapper for callers with one large range.
#[cfg(windows)]
pub fn read_range(file: &std::fs::File, offset: u64, output: &mut [u8]) -> bool {
    let mut ranges = [(offset, output)];
    read_ranges(file, &mut ranges)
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

/// Compress a byte block with the vendored DirectStorage GDeflate CPU codec.
/// A missing result means the optional SDK/runtime is unavailable or rejected
/// the data; callers must retain their existing cache representation.
#[cfg(all(windows, pwe_directstorage))]
pub(crate) fn gdeflate_compress(input: &[u8]) -> Option<Vec<u8>> {
    use std::ffi::c_void;
    extern "C" {
        fn pwe_dstorage_gdeflate_bound(size: usize) -> usize;
        fn pwe_dstorage_gdeflate_compress(
            source: *const c_void,
            source_size: usize,
            destination: *mut c_void,
            destination_capacity: usize,
            destination_size: *mut usize,
        ) -> i32;
    }
    if input.is_empty() {
        return None;
    }
    let capacity = unsafe { pwe_dstorage_gdeflate_bound(input.len()) };
    if capacity == 0 {
        eprintln!("[DirectStorage] GDeflate codec unavailable; retaining uncompressed cache block");
        return None;
    }
    let mut output = vec![0u8; capacity];
    let mut written = 0usize;
    let ok = unsafe {
        pwe_dstorage_gdeflate_compress(
            input.as_ptr().cast(),
            input.len(),
            output.as_mut_ptr().cast(),
            output.len(),
            &mut written,
        )
    };
    if ok == 0 || written == 0 || written > output.len() {
        eprintln!(
            "[DirectStorage] GDeflate CPU compression failed; retaining uncompressed cache block"
        );
        return None;
    }
    output.truncate(written);
    Some(output)
}

/// Decode one GDeflate block; the expected size comes from the page record.
#[cfg(all(windows, pwe_directstorage))]
pub(crate) fn gdeflate_decompress(input: &[u8], expected_size: usize) -> Option<Vec<u8>> {
    use std::ffi::c_void;
    extern "C" {
        fn pwe_dstorage_gdeflate_decompress(
            source: *const c_void,
            source_size: usize,
            destination: *mut c_void,
            destination_capacity: usize,
            destination_size: *mut usize,
        ) -> i32;
    }
    if input.is_empty() || expected_size == 0 {
        return None;
    }
    let mut output = vec![0u8; expected_size];
    let mut written = 0usize;
    let ok = unsafe {
        pwe_dstorage_gdeflate_decompress(
            input.as_ptr().cast(),
            input.len(),
            output.as_mut_ptr().cast(),
            output.len(),
            &mut written,
        )
    };
    if ok == 0 || written != expected_size {
        eprintln!(
            "[DirectStorage] GDeflate CPU decompression failed or returned an unexpected size"
        );
        return None;
    }
    Some(output)
}

#[cfg(not(all(windows, pwe_directstorage)))]
pub(crate) fn gdeflate_compress(_input: &[u8]) -> Option<Vec<u8>> {
    None
}

#[cfg(not(all(windows, pwe_directstorage)))]
pub(crate) fn gdeflate_decompress(_input: &[u8], _expected_size: usize) -> Option<Vec<u8>> {
    None
}


/// Native D3D12 buffer that DirectStorage can write, imported into the same
/// wgpu device as a COPY_SRC buffer. The D3D12 resource is kept alive because
/// the DirectStorage request and subsequent wgpu copy both address it.
#[cfg(all(windows, pwe_directstorage))]
pub(crate) struct GpuDestinationBuffer {
    buffer: wgpu::Buffer,
    resource: d3d12::Resource,
}

#[cfg(all(windows, pwe_directstorage))]
impl GpuDestinationBuffer {
    pub(crate) fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }
}

#[cfg(all(windows, pwe_directstorage))]
pub(crate) fn create_gpu_destination_buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
) -> Result<GpuDestinationBuffer, String> {
    use std::{ffi::c_void, mem};
    use winapi::{
        shared::{dxgiformat::DXGI_FORMAT_UNKNOWN, dxgitype::DXGI_SAMPLE_DESC},
        um::d3d12 as d3d12_ty,
        Interface,
    };

    if size == 0 || size > device.limits().max_buffer_size {
        return Err(format!("DirectStorage destination buffer size {size} is invalid for this device"));
    }

    // Use the same native device that owns wgpu's DX12 queue. DirectStorage
    // validates this identity when the queue and destination are created.
    let (raw_device, _raw_queue) = crate::fsr::raw_dx12(device)?;
    let desc = d3d12_ty::D3D12_RESOURCE_DESC {
        Dimension: d3d12_ty::D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: d3d12_ty::D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: d3d12_ty::D3D12_RESOURCE_FLAG_NONE,
    };
    let heap = d3d12_ty::D3D12_HEAP_PROPERTIES {
        Type: d3d12_ty::D3D12_HEAP_TYPE_DEFAULT,
        CPUPageProperty: d3d12_ty::D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: d3d12_ty::D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
    };
    let mut resource_ptr: *mut d3d12_ty::ID3D12Resource = std::ptr::null_mut();
    let hr = unsafe {
        raw_device.CreateCommittedResource(
            &heap,
            d3d12_ty::D3D12_HEAP_FLAG_NONE,
            &desc,
            d3d12_ty::D3D12_RESOURCE_STATE_COMMON,
            std::ptr::null(),
            &d3d12_ty::ID3D12Resource::uuidof(),
            &mut resource_ptr as *mut *mut d3d12_ty::ID3D12Resource as *mut *mut c_void,
        )
    };
    if hr < 0 || resource_ptr.is_null() {
        return Err(format!(
            "DirectStorage destination CreateCommittedResource failed (HRESULT 0x{:08x})",
            hr as u32
        ));
    }

    // Adopt the reference returned by CreateCommittedResource. The HAL wrapper
    // and the Rust owner each retain a COM reference to the same resource.
    let resource: d3d12::Resource = unsafe { mem::transmute(resource_ptr) };
    let hal_buffer = unsafe {
        device
            .as_hal::<wgpu_hal::dx12::Api, _, _>(|maybe| {
                maybe.map(|_hal_device| {
                    wgpu_hal::dx12::Device::buffer_from_raw(resource.clone(), size)
                })
            })
            .ok_or_else(|| format!("wgpu device is not DX12 while importing {label}"))?
            .ok_or_else(|| format!("wgpu device is not DX12 while importing {label}"))?
    };
    let buffer = unsafe {
        device.create_buffer_from_hal::<wgpu_hal::dx12::Api>(
            hal_buffer,
            &wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            },
        )
    };
    Ok(GpuDestinationBuffer { buffer, resource })
}

#[cfg(all(windows, pwe_directstorage))]
pub(crate) fn gpu_decompress_file_to_buffer(
    file: &std::fs::File,
    source_offset: u64,
    compressed_size: u32,
    destination: &GpuDestinationBuffer,
    destination_offset: u64,
    uncompressed_size: u32,
) -> Result<u32, String> {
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
    extern "C" {
        fn pwe_dstorage_gpu_decompress_file(
            path: *const u16,
            destination: *mut core::ffi::c_void,
            source_offset: u64,
            source_size: u32,
            destination_offset: u64,
            uncompressed_size: u32,
            support_flags: *mut u32,
            result_hresult: *mut i32,
        ) -> i32;
    }

    if compressed_size == 0 || uncompressed_size == 0 ||
        destination_offset > destination.buffer.size() ||
        u64::from(uncompressed_size) > destination.buffer.size() - destination_offset {
        return Err("DirectStorage GPU decompression range is outside its destination buffer".into());
    }
    let handle = file.as_raw_handle();
    let needed = unsafe { GetFinalPathNameByHandleW(handle, std::ptr::null_mut(), 0, 0) };
    if needed == 0 || needed > 32767 {
        return Err("DirectStorage could not resolve the cache file path from its open handle".into());
    }
    let mut path = vec![0u16; needed as usize + 1];
    let written =
        unsafe { GetFinalPathNameByHandleW(handle, path.as_mut_ptr(), path.len() as u32, 0) };
    if written == 0 || written as usize >= path.len() {
        return Err("DirectStorage could not resolve the complete cache file path".into());
    }
    path.truncate(written as usize);
    path.push(0);

    let mut support = 0u32;
    let mut hr = 0i32;
    let ok = unsafe {
        pwe_dstorage_gpu_decompress_file(
            path.as_ptr(),
            destination.resource.as_mut_ptr().cast(),
            source_offset,
            compressed_size,
            destination_offset,
            uncompressed_size,
            &mut support,
            &mut hr,
        )
    };
    if ok == 0 {
        let reason = format!(
            "DirectStorage GPU GDeflate request failed (support=0x{support:08x}, HRESULT=0x{:08x})",
            hr as u32
        );
        crate::diagnostics::session(&format!("[WorldPageCache] {reason}; using CPU decode/upload"));
        return Err(reason);
    }
    Ok(support)
}

#[cfg(not(all(windows, pwe_directstorage)))]
pub(crate) struct GpuDestinationBuffer;

#[cfg(not(all(windows, pwe_directstorage)))]
pub(crate) fn create_gpu_destination_buffer(
    _device: &wgpu::Device,
    _label: &str,
    _size: u64,
) -> Result<GpuDestinationBuffer, String> {
    Err("DirectStorage GPU decompression is unavailable in this build".into())
}

#[cfg(not(all(windows, pwe_directstorage)))]
pub(crate) fn gpu_decompress_file_to_buffer(
    _file: &std::fs::File,
    _source_offset: u64,
    _compressed_size: u32,
    _destination: &GpuDestinationBuffer,
    _destination_offset: u64,
    _uncompressed_size: u32,
) -> Result<u32, String> {
    Err("DirectStorage GPU decompression is unavailable in this build".into())
}


#[cfg(all(windows, pwe_directstorage))]
#[repr(C)]
struct DirectStorageGpuRange {
    source_offset: u64,
    source_size: u32,
    destination_offset: u64,
    uncompressed_size: u32,
}

#[cfg(all(windows, pwe_directstorage))]
pub(crate) fn gpu_decompress_file_chunks(
    file: &std::fs::File,
    destination: &GpuDestinationBuffer,
    chunks: &[(u64, u32, u64, u32)],
) -> Result<u32, String> {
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
    extern "C" {
        fn pwe_dstorage_gpu_decompress_file_batch(
            path: *const u16,
            destination: *mut core::ffi::c_void,
            ranges: *const DirectStorageGpuRange,
            count: u32,
            support_flags: *mut u32,
            result_hresult: *mut i32,
        ) -> i32;
    }

    if chunks.is_empty() || chunks.len() > 64 {
        return Err("DirectStorage GPU page batch must contain between 1 and 64 blocks".into());
    }
    let destination_size = destination.buffer.size();
    let mut ranges = Vec::with_capacity(chunks.len());
    for &(source_offset, source_size, destination_offset, uncompressed_size) in chunks {
        if source_size == 0 || uncompressed_size == 0
            || destination_offset > destination_size
            || u64::from(uncompressed_size) > destination_size - destination_offset {
            return Err("DirectStorage GPU page block exceeds its destination buffer".into());
        }
        ranges.push(DirectStorageGpuRange {
            source_offset,
            source_size,
            destination_offset,
            uncompressed_size,
        });
    }

    let handle = file.as_raw_handle();
    let needed = unsafe { GetFinalPathNameByHandleW(handle, std::ptr::null_mut(), 0, 0) };
    if needed == 0 || needed > 32767 {
        return Err("DirectStorage could not resolve the cache file path from its open handle".into());
    }
    let mut path = vec![0u16; needed as usize + 1];
    let written =
        unsafe { GetFinalPathNameByHandleW(handle, path.as_mut_ptr(), path.len() as u32, 0) };
    if written == 0 || written as usize >= path.len() {
        return Err("DirectStorage could not resolve the complete cache file path".into());
    }
    path.truncate(written as usize);
    path.push(0);

    let mut support = 0u32;
    let mut hr = 0i32;
    let ok = unsafe {
        pwe_dstorage_gpu_decompress_file_batch(
            path.as_ptr(),
            destination.resource.as_mut_ptr().cast(),
            ranges.as_ptr(),
            ranges.len() as u32,
            &mut support,
            &mut hr,
        )
    };
    if ok == 0 {
        let reason = format!(
            "DirectStorage GPU GDeflate page batch failed (support=0x{support:08x}, HRESULT=0x{:08x})",
            hr as u32
        );
        crate::diagnostics::session(&format!(
            "[WorldPageCache] {reason}; using the checksummed CPU page upload"
        ));
        return Err(reason);
    }
    crate::diagnostics::session(&format!(
        "[WorldPageCache] DirectStorage GPU GDeflate completed {} page blocks (support=0x{support:08x})",
        ranges.len()
    ));
    Ok(support)
}

#[cfg(not(all(windows, pwe_directstorage)))]
pub(crate) fn gpu_decompress_file_chunks(
    _file: &std::fs::File,
    _destination: &GpuDestinationBuffer,
    _chunks: &[(u64, u32, u64, u32)],
) -> Result<u32, String> {
    Err("DirectStorage GPU decompression is unavailable in this build".into())
}
