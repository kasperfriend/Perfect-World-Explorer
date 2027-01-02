//! Hardware ray tracing backend using DirectX 12 DXR Tier 1.1 (`RayQuery`).
//!
//! Runs directly on GPU RT cores (NVIDIA RTX 20/30/40/50, AMD RDNA2+, Intel
//! Arc) through `wgpu-hal`'s underlying `ID3D12Device` and `ID3D12CommandQueue`
//! — without needing `wgpu` 0.20+ or any extra crate dependencies.
//!
//! * [`probe_hardware_rt`] queries `D3D12_FEATURE_D3D12_OPTIONS5` for
//!   `D3D12_RAYTRACING_TIER_1_1` (`11`) and checks that `ID3D12Device5` and the
//!   compiled `cs_6_5` DXIL shader (`pwe_dxr_shader`) are present.
//! * [`DxrTracer`] builds a hardware BLAS + TLAS from [`super::bvh::SceneGeometry`]
//!   via `ID3D12GraphicsCommandList4::BuildRaytracingAccelerationStructure` and
//!   dispatches `dxr_trace.hlsl` (`RayQuery<RAY_FLAG_NONE>`) into five shared
//!   `NativeTexture2D` planes (`colour`, `guide`, `reflection`, `normals`,
//!   `albedo`).

// Versioned envelope for the opaque D3D12 driver PSO cache blob.
const DXR_PSO_CACHE_MAGIC: &[u8; 8] = b"PWEDXRP2";
const DXR_PSO_CACHE_VERSION: u32 = 2;
const DXR_PSO_CACHE_HEADER_BYTES: usize = 28;
const DXR_PSO_CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;
const DXR_TRACE_SOURCE: &[u8] = include_bytes!("dxr_trace.hlsl");
const PIPELINE_LIBRARY_MAGIC: &[u8; 8] = b"PWEPLIB1";
const PIPELINE_LIBRARY_VERSION: u32 = 1;
const PIPELINE_LIBRARY_HEADER_BYTES: usize = 36;
const PIPELINE_LIBRARY_MAX_BYTES: usize = 256 * 1024 * 1024;

/// Persistent D3D12 PSO caching is opt-in. Some driver pipeline-library
/// implementations can stall or misbehave during first-use startup.
fn pipeline_library_enabled_for_setting(value: Option<&str>) -> bool {
    value.is_some_and(|value| {
        value.eq_ignore_ascii_case("1")
            || value.eq_ignore_ascii_case("true")
            || value.eq_ignore_ascii_case("on")
    })
}

/// Whether an imported DXR input needs a wgpu copy before native D3D12 use.
/// The first call must initialize every input even when its optional effect
/// is disabled, because the native trace path transitions the entire input
/// set from COPY_DEST after this function marks the shared state as tracked.
#[inline]
fn should_copy_dxr_input(wgpu_tracked_copy_dst: bool, requested: bool) -> bool {
    !wgpu_tracked_copy_dst || requested
}

fn encode_pipeline_library(
    adapter_luid: [u8; 8],
    driver_version: u64,
    payload: &[u8],
) -> Option<Vec<u8>> {
    if payload.is_empty() || payload.len() > PIPELINE_LIBRARY_MAX_BYTES {
        return None;
    }
    let mut encoded = Vec::with_capacity(PIPELINE_LIBRARY_HEADER_BYTES + payload.len());
    encoded.extend_from_slice(PIPELINE_LIBRARY_MAGIC);
    encoded.extend_from_slice(&PIPELINE_LIBRARY_VERSION.to_le_bytes());
    encoded.extend_from_slice(&adapter_luid);
    encoded.extend_from_slice(&driver_version.to_le_bytes());
    encoded.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    encoded.extend_from_slice(payload);
    Some(encoded)
}

fn decode_pipeline_library(
    adapter_luid: [u8; 8],
    driver_version: u64,
    bytes: &[u8],
) -> Option<&[u8]> {
    if bytes.len() < PIPELINE_LIBRARY_HEADER_BYTES
        || &bytes[..8] != PIPELINE_LIBRARY_MAGIC
        || u32::from_le_bytes(bytes[8..12].try_into().ok()?) != PIPELINE_LIBRARY_VERSION
        || bytes[12..20] != adapter_luid[..]
        || u64::from_le_bytes(bytes[20..28].try_into().ok()?) != driver_version
    {
        return None;
    }
    let payload_len = usize::try_from(u64::from_le_bytes(bytes[28..36].try_into().ok()?)).ok()?;
    if payload_len == 0
        || payload_len > PIPELINE_LIBRARY_MAX_BYTES
        || bytes.len() != PIPELINE_LIBRARY_HEADER_BYTES.checked_add(payload_len)?
    {
        return None;
    }
    Some(&bytes[PIPELINE_LIBRARY_HEADER_BYTES..])
}

fn dxr_pso_cache_key(
    shader_source: &[u8],
    shader_bytecode: &[u8],
    root_signature: &[u8],
    adapter_luid: [u8; 8],
    driver_version: u64,
) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in b"pwe-dxr-pso-cache-v2"
        .iter()
        .chain(adapter_luid.iter())
        .chain(driver_version.to_le_bytes().iter())
        .chain(root_signature.iter())
        .chain(shader_source.iter())
        .chain(shader_bytecode.iter())
    {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn encode_dxr_pso_cache(key: u64, payload: &[u8]) -> Option<Vec<u8>> {
    if payload.is_empty() || payload.len() > DXR_PSO_CACHE_MAX_BYTES {
        return None;
    }
    let mut encoded = Vec::with_capacity(DXR_PSO_CACHE_HEADER_BYTES + payload.len());
    encoded.extend_from_slice(DXR_PSO_CACHE_MAGIC);
    encoded.extend_from_slice(&DXR_PSO_CACHE_VERSION.to_le_bytes());
    encoded.extend_from_slice(&key.to_le_bytes());
    encoded.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    encoded.extend_from_slice(payload);
    Some(encoded)
}

fn decode_dxr_pso_cache(key: u64, bytes: &[u8]) -> Option<&[u8]> {
    if bytes.len() < DXR_PSO_CACHE_HEADER_BYTES
        || &bytes[..8] != DXR_PSO_CACHE_MAGIC
        || u32::from_le_bytes(bytes[8..12].try_into().ok()?) != DXR_PSO_CACHE_VERSION
        || u64::from_le_bytes(bytes[12..20].try_into().ok()?) != key
    {
        return None;
    }
    let payload_len = usize::try_from(u64::from_le_bytes(bytes[20..28].try_into().ok()?)).ok()?;
    if payload_len == 0
        || payload_len > DXR_PSO_CACHE_MAX_BYTES
        || bytes.len() != DXR_PSO_CACHE_HEADER_BYTES.checked_add(payload_len)?
    {
        return None;
    }
    Some(&bytes[DXR_PSO_CACHE_HEADER_BYTES..])
}

use std::sync::Arc;

#[cfg(not(windows))]
use super::bvh::SceneGeometry;
#[cfg(not(windows))]
use super::gpu::RayParams;

/// Probe whether the active `wgpu::Device` supports real DXR Tier 1.1 hardware
/// ray tracing on RT cores. Returns `(supported, optional_reason)`.
pub fn probe_hardware_rt(_device: &wgpu::Device) -> (bool, Option<String>) {
    #[cfg(windows)]
    {
        imp::probe_hardware_rt(_device)
    }
    #[cfg(not(windows))]
    {
        (
            false,
            Some(
                "DXR 1.1 hardware ray tracing requires Windows + DX12; Software mode runs instead"
                    .into(),
            ),
        )
    }
}

#[cfg(windows)]
pub use imp::DxrTracer;

#[cfg(not(windows))]
pub struct DxrTracer;

#[cfg(not(windows))]
impl DxrTracer {
    pub fn new(
        _device: &wgpu::Device,
        _scene: &Arc<SceneGeometry>,
        _grid_extent: (u32, u32),
        _render_extent: (u32, u32),
    ) -> Result<Self, String> {
        Err("DXR 1.1 hardware ray tracing requires Windows + DX12".into())
    }

    pub fn set_scene(&mut self, _scene: &Arc<SceneGeometry>) -> Result<(), String> {
        Err("DXR 1.1 hardware ray tracing requires Windows + DX12".into())
    }

    pub fn update_dynamic_character(&mut self, _verts: &[[f32; 3]]) -> Result<(), String> {
        Ok(())
    }

    /// The non-Windows stub has no persistent DXR history to invalidate.
    pub fn invalidate_restir_history(&mut self) {}

    pub fn resize(
        &mut self,
        _device: &wgpu::Device,
        _grid_extent: (u32, u32),
        _render_extent: (u32, u32),
    ) -> Result<(), String> {
        Err("DXR 1.1 hardware ray tracing requires Windows + DX12".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn copy_gbuf_inputs(
        &mut self,
        _encoder: &mut wgpu::CommandEncoder,
        _src_pos: &wgpu::Texture,
        _src_norm: &wgpu::Texture,
        _src_raster: &wgpu::Texture,
        _src_screen_raster: &wgpu::Texture,
        _copy_screen_raster: bool,
        _src_sky_env: &wgpu::Texture,
        _copy_sky_env: bool,
        _src_terrain_map: &wgpu::Texture,
        _copy_terrain_map: bool,
    ) {
    }

    #[allow(clippy::too_many_arguments)]
    pub fn trace(
        &mut self,
        _encoder: &mut wgpu::CommandEncoder,
        _params: &RayParams,
        _grid_extent: (u32, u32),
        _dst_colour: &wgpu::Texture,
        _dst_guide: Option<&wgpu::Texture>,
        _dst_reflection: &wgpu::Texture,
        _dst_normals: &wgpu::Texture,
        _dst_albedo: Option<&wgpu::Texture>,
    ) -> Result<(), String> {
        Err("DXR 1.1 hardware ray tracing requires Windows + DX12".into())
    }
}

#[cfg(windows)]
mod imp {
    use std::ffi::c_void;
    use std::io::Write;
    use std::mem::{size_of, zeroed};
    use std::ptr::{null, null_mut};
    use std::sync::Arc;
    use windows::core::Interface as _;

    use winapi::shared::dxgiformat::{
        DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT,
        DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_UNKNOWN,
    };
    use winapi::shared::dxgitype::DXGI_SAMPLE_DESC;
    use winapi::shared::guiddef::GUID;
    use winapi::shared::minwindef::{BOOL, UINT};
    use winapi::shared::winerror::HRESULT;
    use winapi::um::d3d12 as d12;
    use winapi::um::d3dcommon::ID3DBlob;

    use crate::fsr::{NativeCommandRing, NativeTexture2D};
    use crate::mem_stats::{dynamic_reallocated, Allocation, Category, DynamicBufferKind};
    use crate::modules::raywatcher::bvh::{RayMaterial, RayTriangle, SceneGeometry};
    use crate::modules::raywatcher::gpu::{
        RayParams, RestirReservoir, COLOUR_FORMAT, GUIDE_FORMAT, SKY_ENV_HEIGHT, SKY_ENV_WIDTH,
        TERRAIN_MAP_SIZE,
    };

    /// The driver-managed D3D12 pipeline library is enabled by default. Its
    /// blobs are adapter/driver keyed, size-limited, and rejected blobs are
    /// discarded with a cold-create fallback.
    macro_rules! pipeline_cache_diag {
        ($($arg:tt)*) => {{
            let message = format!($($arg)*);
            eprintln!("{message}");
            crate::diagnostics::session(&message);
        }};
    }

    fn pipeline_library_enabled() -> bool {
        let setting = std::env::var("PWE_PIPELINE_LIBRARY").ok();
        super::pipeline_library_enabled_for_setting(setting.as_deref())
    }

    fn pso_cache_path(key: u64) -> std::path::PathBuf {
        crate::app_paths::cache_root()
            .join("raywatcher")
            .join(format!("dxr-pso-v2-{key:016x}.bin"))
    }

    fn pipeline_library_path() -> std::path::PathBuf {
        crate::app_paths::cache_root()
            .join("raywatcher")
            .join("pipeline_library.bin")
    }

    fn remove_cache_file(path: &std::path::Path, operation: &str) {
        match std::fs::remove_file(path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => pipeline_cache_diag!(
                "[Raywatcher] {operation} {} failed: {error}",
                path.display()
            ),
        }
    }

    fn load_pso_cache(key: u64) -> Option<Vec<u8>> {
        let path = pso_cache_path(key);
        let metadata = match std::fs::metadata(&path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return None,
            Err(error) => {
                pipeline_cache_diag!(
                    "[Raywatcher] reading DXR PSO cache metadata {} failed: {error}",
                    path.display()
                );
                return None;
            }
        };
        if metadata.len()
            > (super::DXR_PSO_CACHE_HEADER_BYTES + super::DXR_PSO_CACHE_MAX_BYTES) as u64
            || metadata.len() < super::DXR_PSO_CACHE_HEADER_BYTES as u64
        {
            remove_cache_file(&path, "removing invalid DXR PSO cache");
            return None;
        }
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) => {
                pipeline_cache_diag!(
                    "[Raywatcher] reading DXR PSO cache {} failed: {error}",
                    path.display()
                );
                remove_cache_file(&path, "removing unreadable DXR PSO cache");
                return None;
            }
        };
        match super::decode_dxr_pso_cache(key, &bytes) {
            Some(payload) => Some(payload.to_vec()),
            None => {
                remove_cache_file(&path, "removing invalid DXR PSO cache");
                None
            }
        }
    }

    fn remove_pso_cache(key: u64) {
        remove_cache_file(&pso_cache_path(key), "removing DXR PSO cache");
    }

    fn store_pso_cache(key: u64, payload: &[u8]) {
        let Some(encoded) = super::encode_dxr_pso_cache(key, payload) else {
            return;
        };
        let path = pso_cache_path(key);
        let Some(parent) = path.parent() else {
            return;
        };
        if let Err(err) = std::fs::create_dir_all(parent) {
            pipeline_cache_diag!(
                "[Raywatcher] Could not create DXR PSO cache folder ({}): {err}",
                parent.display()
            );
            return;
        }
        static NEXT_TEMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let temp = path.with_file_name(format!(
            "dxr-pso-{key:016x}-{}-{}.tmp",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let write_result = (|| -> std::io::Result<()> {
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temp)?;
            file.write_all(&encoded)?;
            file.sync_all()?;
            drop(file);
            atomic_replace_file(&temp, &path)
        })();
        if let Err(err) = write_result {
            remove_cache_file(&temp, "removing temporary DXR PSO cache");
            pipeline_cache_diag!(
                "[Raywatcher] Could not write DXR PSO cache ({}): {err}",
                path.display()
            );
        }
    }

    fn load_pipeline_library_blob(adapter_luid: [u8; 8], driver_version: u64) -> Option<Vec<u8>> {
        let path = pipeline_library_path();
        let metadata = match std::fs::metadata(&path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return None,
            Err(error) => {
                pipeline_cache_diag!(
                    "[Raywatcher] reading D3D12 pipeline library metadata {} failed: {error}",
                    path.display()
                );
                return None;
            }
        };
        if metadata.len()
            > (super::PIPELINE_LIBRARY_HEADER_BYTES + super::PIPELINE_LIBRARY_MAX_BYTES) as u64
            || metadata.len() < super::PIPELINE_LIBRARY_HEADER_BYTES as u64
        {
            remove_cache_file(&path, "removing invalid D3D12 pipeline library");
            return None;
        }
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) => {
                pipeline_cache_diag!(
                    "[Raywatcher] reading D3D12 pipeline library {} failed: {error}",
                    path.display()
                );
                remove_cache_file(&path, "removing unreadable D3D12 pipeline library");
                return None;
            }
        };
        match super::decode_pipeline_library(adapter_luid, driver_version, &bytes) {
            Some(payload) => Some(payload.to_vec()),
            None => {
                pipeline_cache_diag!(
                    "[Raywatcher] D3D12 pipeline library identity/version mismatch; rebuilding empty library"
                );
                remove_cache_file(&path, "removing incompatible D3D12 pipeline library");
                None
            }
        }
    }

    fn atomic_replace_file(temp: &std::path::Path, path: &std::path::Path) -> std::io::Result<()> {
        use std::os::windows::ffi::OsStrExt;
        use winapi::um::winbase::{MoveFileExW, MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH};

        let from: Vec<u16> = temp
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let to: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let result = unsafe {
            MoveFileExW(
                from.as_ptr(),
                to.as_ptr(),
                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
            )
        };
        if result == 0 {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(())
        }
    }

    fn store_pipeline_library_blob(adapter_luid: [u8; 8], driver_version: u64, payload: &[u8]) {
        let Some(encoded) = super::encode_pipeline_library(adapter_luid, driver_version, payload)
        else {
            eprintln!(
                "[Raywatcher] serialized D3D12 pipeline library exceeded the cache size limit"
            );
            return;
        };
        let path = pipeline_library_path();
        let Some(parent) = path.parent() else {
            return;
        };
        if let Err(error) = std::fs::create_dir_all(parent) {
            eprintln!(
                "[Raywatcher] creating D3D12 pipeline library folder {} failed: {error}",
                parent.display()
            );
            return;
        }

        static NEXT_TEMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let temp = path.with_file_name(format!(
            "pipeline_library-{}-{}.tmp",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let result = (|| -> std::io::Result<()> {
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temp)?;
            file.write_all(&encoded)?;
            file.sync_all()?;
            drop(file);
            atomic_replace_file(&temp, &path)
        })();
        if let Err(error) = result {
            remove_cache_file(&temp, "removing temporary D3D12 pipeline library");
            eprintln!(
                "[Raywatcher] atomically writing D3D12 pipeline library {} failed: {error}",
                path.display()
            );
        }
    }

    const IID_ID3D12_DEVICE1: GUID = GUID {
        Data1: 0x77acce80,
        Data2: 0x638e,
        Data3: 0x4e65,
        Data4: [0x88, 0x95, 0xc1, 0xf2, 0x33, 0x86, 0x86, 0x3e],
    };
    const IID_ID3D12_PIPELINE_LIBRARY: GUID = GUID {
        Data1: 0xc64226a8,
        Data2: 0x9201,
        Data3: 0x46af,
        Data4: [0xb4, 0xcc, 0x53, 0xfb, 0x9f, 0xf7, 0x41, 0x4f],
    };

    const IID_ID3D12_DEVICE_FOR_DRIVER_VERSION: GUID = GUID {
        Data1: 0x189819f1,
        Data2: 0x1db6,
        Data3: 0x4b57,
        Data4: [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7],
    };

    /// Return DXGI's driver-version integer for the adapter backing this D3D12
    /// device. A missing version disables persistent blob reuse rather than
    /// allowing one driver build to consume another build's opaque PSO.
    unsafe fn dxgi_driver_version(target: winapi::shared::ntdef::LUID) -> Option<u64> {
        use winapi::shared::dxgi::{
            CreateDXGIFactory, IDXGIAdapter, IDXGIFactory, IID_IDXGIFactory,
        };

        let mut factory: *mut IDXGIFactory = null_mut();
        let hr = CreateDXGIFactory(
            &IID_IDXGIFactory,
            &mut factory as *mut *mut IDXGIFactory as *mut *mut c_void,
        );
        if hr < 0 || factory.is_null() {
            return None;
        }

        let mut found = None;
        for index in 0..64u32 {
            let mut adapter: *mut IDXGIAdapter = null_mut();
            let hr = (*factory).EnumAdapters(index, &mut adapter);
            if hr < 0 || adapter.is_null() {
                break;
            }
            let mut desc: winapi::shared::dxgi::DXGI_ADAPTER_DESC = zeroed();
            let desc_hr = (*adapter).GetDesc(&mut desc);
            if desc_hr >= 0
                && desc.AdapterLuid.LowPart == target.LowPart
                && desc.AdapterLuid.HighPart == target.HighPart
            {
                let mut version = 0i64;
                let mut version_hr = (*adapter).CheckInterfaceSupport(
                    &IID_ID3D12_DEVICE_FOR_DRIVER_VERSION,
                    &mut version as *mut i64 as *mut _,
                );
                if version_hr < 0 || version <= 0 {
                    // IDXGIAdapter::CheckInterfaceSupport is documented for
                    // IDXGIDevice; many drivers reject ID3D12Device here.
                    const IID_IDXGI_DEVICE: GUID = GUID {
                        Data1: 0x54ec_77fa,
                        Data2: 0x1377,
                        Data3: 0x44e6,
                        Data4: [0x8c, 0x32, 0x88, 0xfd, 0x5f, 0x44, 0xc8, 0x4c],
                    };
                    version = 0;
                    version_hr = (*adapter).CheckInterfaceSupport(
                        &IID_IDXGI_DEVICE,
                        &mut version as *mut i64 as *mut _,
                    );
                }
                if version_hr >= 0 && version > 0 {
                    found = Some(version as u64);
                } else {
                    pipeline_cache_diag!(
                        "[Raywatcher] IDXGIAdapter::CheckInterfaceSupport returned 0x{version_hr:08x} (version={version})"
                    );
                }
                com_release(adapter as *mut c_void);
                break;
            }
            com_release(adapter as *mut c_void);
        }
        com_release(factory as *mut c_void);
        found
    }

    const D3D12_FEATURE_D3D12_OPTIONS5: u32 = 27;
    const D3D12_RAYTRACING_TIER_1_1: u32 = 11;
    const D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE: u32 = 0x40_0000;
    const D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE: u32 = 11;

    const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL: u32 = 0;
    const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL: u32 = 1;
    const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE: u32 = 0x1;
    const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION: u32 = 0x2;
    const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_MINIMIZE_MEMORY: u32 = 0x10;
    const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE: u32 = 0x20;
    const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE: u32 = 0x4;
    const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD: u32 = 0x8;
    const D3D12_ELEMENTS_LAYOUT_ARRAY: u32 = 0;
    const D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES: u32 = 0;
    const D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE: u32 = 0x1;
    const D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION: u32 = 0x2;

    // `MIDL_INTERFACE("8b4f173b-2fea-4b80-8f58-4307191ab95d")`
    const IID_ID3D12_DEVICE5: GUID = GUID {
        Data1: 0x8b4f_173b,
        Data2: 0x2fea,
        Data3: 0x4b80,
        Data4: [0x8f, 0x58, 0x43, 0x07, 0x19, 0x1a, 0xb9, 0x5d],
    };

    // `MIDL_INTERFACE("8754318e-d3a9-4541-98cf-645b50dc4874")`
    const IID_ID3D12_GRAPHICS_COMMAND_LIST4: GUID = GUID {
        Data1: 0x8754_318e,
        Data2: 0xd3a9,
        Data3: 0x4541,
        Data4: [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    };

    // `MIDL_INTERFACE("c54a6b66-72df-4ee8-8be5-a946a1429214")` — ID3D12RootSignature
    const IID_ID3D12_ROOT_SIGNATURE: GUID = GUID {
        Data1: 0xc54a_6b66,
        Data2: 0x72df,
        Data3: 0x4ee8,
        Data4: [0x8b, 0xe5, 0xa9, 0x46, 0xa1, 0x42, 0x92, 0x14],
    };

    // `MIDL_INTERFACE("765a30f3-f624-4c6f-a828-ace948622445")` — ID3D12PipelineState
    const IID_ID3D12_PIPELINE_STATE: GUID = GUID {
        Data1: 0x765a_30f3,
        Data2: 0xf624,
        Data3: 0x4c6f,
        Data4: [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    };

    // `MIDL_INTERFACE("8efb471d-616c-4f49-90f7-127bb763fa51")` — ID3D12DescriptorHeap
    const IID_ID3D12_DESCRIPTOR_HEAP: GUID = GUID {
        Data1: 0x8efb_471d,
        Data2: 0x616c,
        Data3: 0x4f49,
        Data4: [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    };

    // `MIDL_INTERFACE("696442be-a72e-4059-bc79-5b5c98040fad")` — ID3D12Resource
    const IID_ID3D12_RESOURCE: GUID = GUID {
        Data1: 0x6964_42be,
        Data2: 0xa72e,
        Data3: 0x4059,
        Data4: [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    };

    // Exact COM vtable indices verified against Microsoft DirectX-Headers `d3d12.h`.
    const DEVICE5_SLOT_GET_PREBUILD_INFO: usize = 63;
    const CMDLIST4_SLOT_BUILD_AS: usize = 72;
    // ID3D12GraphicsCommandList4 appends EmitPostbuildInfo at slot 73 and
    // CopyRaytracingAccelerationStructure at slot 74.
    const CMDLIST4_SLOT_COPY_AS: usize = 74;
    const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE: u32 = 0;
    const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT: u32 = 1;

    #[repr(C)]
    #[derive(Default)]
    struct D3d12Options5 {
        srv_only_tiled_resource_tier3: BOOL,
        render_passes_tier: u32,
        raytracing_tier: u32,
    }

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct PrebuildInfo {
        result_data_max_size_in_bytes: u64,
        scratch_data_size_in_bytes: u64,
        update_scratch_data_size_in_bytes: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GpuVaAndStride {
        start_address: u64,
        stride_in_bytes: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GeometryTrianglesDesc {
        transform3x4: u64,
        index_format: u32,
        vertex_format: u32,
        index_count: UINT,
        vertex_count: UINT,
        index_buffer: u64,
        vertex_buffer: GpuVaAndStride,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GeometryDesc {
        ty: u32,
        flags: u32,
        triangles: GeometryTrianglesDesc,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    union BuildInputsUnion {
        instance_descs: u64,
        p_geometry_descs: *const GeometryDesc,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct BuildAsInputs {
        ty: u32,
        flags: u32,
        num_descs: UINT,
        descs_layout: u32,
        u: BuildInputsUnion,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct BuildAsDesc {
        dest_as_data: u64,
        inputs: BuildAsInputs,
        source_as_data: u64,
        scratch_as_data: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PostbuildInfoDesc {
        dest_buffer: u64,
        info_type: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct InstanceDesc {
        transform: [[f32; 4]; 3],
        instance_id_and_mask: u32,
        hit_group_and_flags: u32,
        acceleration_structure: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RawSrvDesc {
        format: u32,
        view_dimension: u32,
        shader4_component_mapping: u32,
        u: [u64; 3],
    }

    const _: () = {
        assert!(size_of::<RawSrvDesc>() == size_of::<d12::D3D12_SHADER_RESOURCE_VIEW_DESC>());
        assert!(size_of::<InstanceDesc>() == 64);
        assert!(size_of::<PrebuildInfo>() == 24);
        assert!(size_of::<PostbuildInfoDesc>() == 16);
    };

    #[cfg(pwe_dxr_shader)]
    const DXR_TRACE_DXIL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dxr_trace.dxil"));

    #[cfg(not(pwe_dxr_shader))]
    const DXR_TRACE_DXIL: &[u8] = &[];

    #[inline]
    unsafe fn com_release(ptr: *mut c_void) {
        if !ptr.is_null() {
            let vtbl = *(ptr as *const *const usize);
            let release: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*vtbl.add(2));
            release(ptr);
        }
    }

    #[inline]
    unsafe fn com_query_interface(ptr: *mut c_void, iid: &GUID) -> Result<*mut c_void, HRESULT> {
        let mut out: *mut c_void = null_mut();
        let vtbl = *(ptr as *const *const usize);
        let qi: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT =
            std::mem::transmute(*vtbl);
        let hr = qi(ptr, iid as *const GUID, &mut out);
        if hr >= 0 && !out.is_null() {
            Ok(out)
        } else {
            Err(hr)
        }
    }

    #[inline]
    unsafe fn device5_get_prebuild_info(
        device5: *mut c_void,
        inputs: &BuildAsInputs,
    ) -> PrebuildInfo {
        let mut info = PrebuildInfo::default();
        let vtbl = *(device5 as *const *const usize);
        let f: unsafe extern "system" fn(*mut c_void, *const BuildAsInputs, *mut PrebuildInfo) =
            std::mem::transmute(*vtbl.add(DEVICE5_SLOT_GET_PREBUILD_INFO));
        f(device5, inputs as *const BuildAsInputs, &mut info);
        info
    }

    #[inline]
    unsafe fn cmdlist4_build_as(cmdlist4: *mut c_void, desc: &BuildAsDesc) {
        let vtbl = *(cmdlist4 as *const *const usize);
        let f: unsafe extern "system" fn(*mut c_void, *const BuildAsDesc, UINT, *const c_void) =
            std::mem::transmute(*vtbl.add(CMDLIST4_SLOT_BUILD_AS));
        f(cmdlist4, desc as *const BuildAsDesc, 0, null());
    }

    /// Build an AS and ask DXR to write its compacted byte count immediately
    /// after the build. Supplying postbuild info to the build itself avoids an
    /// extra barrier between the AS build and its size query.
    #[inline]
    unsafe fn cmdlist4_build_as_with_postbuild(
        cmdlist4: *mut c_void,
        desc: &BuildAsDesc,
        postbuild: &PostbuildInfoDesc,
    ) {
        let vtbl = *(cmdlist4 as *const *const usize);
        let f: unsafe extern "system" fn(
            *mut c_void,
            *const BuildAsDesc,
            UINT,
            *const PostbuildInfoDesc,
        ) = std::mem::transmute(*vtbl.add(CMDLIST4_SLOT_BUILD_AS));
        f(
            cmdlist4,
            desc as *const BuildAsDesc,
            1,
            postbuild as *const PostbuildInfoDesc,
        );
    }

    #[inline]
    unsafe fn cmdlist4_copy_as(cmdlist4: *mut c_void, dest: u64, src: u64) {
        let vtbl = *(cmdlist4 as *const *const usize);
        let f: unsafe extern "system" fn(*mut c_void, u64, u64, u32) =
            std::mem::transmute(*vtbl.add(CMDLIST4_SLOT_COPY_AS));
        f(
            cmdlist4,
            dest,
            src,
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT,
        );
    }

    pub fn probe_hardware_rt(device: &wgpu::Device) -> (bool, Option<String>) {
        if DXR_TRACE_DXIL.is_empty() {
            return (
                false,
                Some("DXR 1.1 shader was not compiled into this build (dxc.exe missing); Software mode runs instead".into()),
            );
        }
        let raw_device = unsafe {
            device
                .as_hal::<wgpu_hal::dx12::Api>()
                .map(|hal_device| hal_device.raw_device().clone())
        };
        let Some(raw_device) = raw_device else {
            return (
                false,
                Some(
                    "DXR requires the wgpu Direct3D 12 backend; Software mode runs instead".into(),
                ),
            );
        };
        let mut opts5 = D3d12Options5::default();
        let hr = unsafe {
            (*(raw_device.as_raw() as *mut d12::ID3D12Device)).CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5,
                &mut opts5 as *mut D3d12Options5 as *mut c_void,
                size_of::<D3d12Options5>() as UINT,
            )
        };
        if hr < 0 {
            return (
                false,
                Some(format!(
                    "DX12 CheckFeatureSupport(OPTIONS5) failed (0x{hr:08x}); Software mode runs instead"
                )),
            );
        }
        if opts5.raytracing_tier < D3D12_RAYTRACING_TIER_1_1 {
            return (
                false,
                Some(format!(
                    "adapter reports DXR tier {} (Tier 1.1 required for RT cores); Software mode runs instead",
                    opts5.raytracing_tier
                )),
            );
        }
        match unsafe { com_query_interface(raw_device.as_raw(), &IID_ID3D12_DEVICE5) } {
            Ok(dev5) => {
                unsafe { com_release(dev5) };
                (true, None)
            }
            Err(hr) => (
                false,
                Some(format!(
                    "ID3D12Device5 unavailable (0x{hr:08x}); Software mode runs instead"
                )),
            ),
        }
    }

    struct RawBuffer {
        resource: *mut d12::ID3D12Resource,
        gpu_va: u64,
        size: u64,
        mapped: *mut u8,
        category: Category,
        /// True only for DXR AS-build scratch allocations, so fence retirement
        /// can report the memory actually released without counting staging.
        is_scratch: bool,
        _allocation: Allocation,
    }

    impl Drop for RawBuffer {
        fn drop(&mut self) {
            unsafe {
                if !self.mapped.is_null() {
                    (*self.resource).Unmap(0, null());
                }
                com_release(self.resource as *mut c_void);
            }
        }
    }

    impl RawBuffer {
        unsafe fn create(
            device: *mut d12::ID3D12Device,
            size: u64,
            heap_type: d12::D3D12_HEAP_TYPE,
            flags: d12::D3D12_RESOURCE_FLAGS,
            initial_state: d12::D3D12_RESOURCE_STATES,
        ) -> Result<Self, String> {
            Self::create_with_category(
                device,
                size,
                heap_type,
                flags,
                initial_state,
                Category::Other,
            )
        }

        unsafe fn create_with_category(
            device: *mut d12::ID3D12Device,
            size: u64,
            heap_type: d12::D3D12_HEAP_TYPE,
            flags: d12::D3D12_RESOURCE_FLAGS,
            initial_state: d12::D3D12_RESOURCE_STATES,
            category: Category,
        ) -> Result<Self, String> {
            let size = size.max(256);
            let heap = d12::D3D12_HEAP_PROPERTIES {
                Type: heap_type,
                CPUPageProperty: d12::D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
                MemoryPoolPreference: d12::D3D12_MEMORY_POOL_UNKNOWN,
                CreationNodeMask: 1,
                VisibleNodeMask: 1,
            };
            let desc = d12::D3D12_RESOURCE_DESC {
                Dimension: d12::D3D12_RESOURCE_DIMENSION_BUFFER,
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
                Layout: d12::D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
            };
            let mut resource: *mut d12::ID3D12Resource = null_mut();
            let hr = (*device).CreateCommittedResource(
                &heap,
                d12::D3D12_HEAP_FLAG_NONE,
                &desc,
                initial_state,
                null(),
                &IID_ID3D12_RESOURCE,
                &mut resource as *mut *mut d12::ID3D12Resource as *mut *mut c_void,
            );
            if hr < 0 || resource.is_null() {
                return Err(format!(
                    "DXR CreateCommittedResource(size={size}) failed (0x{hr:08x})"
                ));
            }
            let gpu_va = (*resource).GetGPUVirtualAddress();
            Ok(Self {
                resource,
                gpu_va,
                size,
                mapped: null_mut(),
                category,
                is_scratch: false,
                _allocation: Allocation::new(category, size),
            })
        }

        /// Boost #11: Persistently map an upload heap buffer once to eliminate
        /// per-frame Map/Unmap kernel transitions on CBVs.
        unsafe fn map_persistent(&mut self) -> Result<(), String> {
            if !self.mapped.is_null() {
                return Ok(());
            }
            let mut ptr: *mut c_void = null_mut();
            let read_range = d12::D3D12_RANGE { Begin: 0, End: 0 };
            let hr = (*self.resource).Map(0, &read_range, &mut ptr);
            if hr < 0 || ptr.is_null() {
                return Err(format!("DXR persistent Map failed (0x{hr:08x})"));
            }
            self.mapped = ptr as *mut u8;
            Ok(())
        }

        unsafe fn write_upload(&self, bytes: &[u8]) -> Result<(), String> {
            if bytes.is_empty() {
                return Ok(());
            }
            if (bytes.len() as u64) > self.size {
                return Err(format!(
                    "DXR upload buffer overflow ({} > {})",
                    bytes.len(),
                    self.size
                ));
            }
            if !self.mapped.is_null() {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.mapped, bytes.len());
                return Ok(());
            }
            let mut mapped: *mut c_void = null_mut();
            let read_range = d12::D3D12_RANGE { Begin: 0, End: 0 };
            let hr = (*self.resource).Map(0, &read_range, &mut mapped);
            if hr < 0 || mapped.is_null() {
                return Err(format!("DXR upload buffer Map failed (0x{hr:08x})"));
            }
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped as *mut u8, bytes.len());
            (*self.resource).Unmap(0, null());
            Ok(())
        }

        /// Read the compacted-size UINT64 from a completed D3D12 readback buffer.
        unsafe fn readback_u64(&self) -> Result<u64, String> {
            let read_range = d12::D3D12_RANGE { Begin: 0, End: 8 };
            let mut mapped: *mut c_void = null_mut();
            let hr = (*self.resource).Map(0, &read_range, &mut mapped);
            if hr < 0 || mapped.is_null() {
                return Err(format!(
                    "DXR compacted-size readback Map failed (0x{hr:08x})"
                ));
            }
            let value = std::ptr::read_unaligned(mapped as *const u64);
            let no_writes = d12::D3D12_RANGE { Begin: 0, End: 0 };
            (*self.resource).Unmap(0, &no_writes);
            Ok(value)
        }
    }

    struct DxrScene {
        tris: RawBuffer,
        materials: RawBuffer,
        _blas: RawBuffer,
        tlas: RawBuffer,
        tri_count: u32,
        opaque_tri_count: u32,
        mat_count: u32,
    }

    #[inline]
    fn align256(n: u64) -> u64 {
        (n.max(256) + 255) & !255
    }

    /// Small RAII guard for raw COM pointers during `DxrTracer::new` so early
    /// errors never leak D3D12 objects.
    struct ComGuard(*mut c_void);

    impl ComGuard {
        fn take(mut self) -> *mut c_void {
            let p = self.0;
            self.0 = null_mut();
            p
        }
    }

    impl Drop for ComGuard {
        fn drop(&mut self) {
            unsafe { com_release(self.0) };
        }
    }

    struct DxrTargets {
        in_pos: NativeTexture2D,
        in_norm: NativeTexture2D,
        in_raster: NativeTexture2D,
        in_screen_raster: NativeTexture2D,
        in_sky_env: NativeTexture2D,
        in_terrain_map: NativeTexture2D,
        colour: NativeTexture2D,
        guide: NativeTexture2D,
        reflection: NativeTexture2D,
        normals: NativeTexture2D,
        albedo: NativeTexture2D,
        extent: (u32, u32),
        screen_extent: (u32, u32),
        /// True once `wgpu` has copied from the corresponding output target,
        /// leaving wgpu's DX12 state tracker expecting `COPY_SOURCE`.
        wgpu_tracked_copy_src: [bool; 5],
        /// True when an output plane is already resident in `UNORDERED_ACCESS`
        /// (unused planes stay in UAV across frames with zero pre/post barriers).
        uav_resident: [bool; 5],
        /// True once `wgpu` has copied into the G-buffer input targets,
        /// leaving wgpu's DX12 state tracker expecting `COPY_DEST`.
        wgpu_tracked_copy_dst: bool,
    }

    impl DxrTargets {
        fn new(
            device: &wgpu::Device,
            raw_device: &d3d12::Device,
            extent: (u32, u32),
            screen_extent: (u32, u32),
        ) -> Result<Self, String> {
            let (w, h) = (extent.0.max(1), extent.1.max(1));
            let (sw, sh) = (screen_extent.0.max(1), screen_extent.1.max(1));
            let state = d12::D3D12_RESOURCE_STATE_COMMON;
            let in_usage = wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING;
            let in_pos = unsafe {
                NativeTexture2D::create(
                    device,
                    raw_device,
                    "raywatcher dxr in_pos",
                    wgpu::TextureFormat::Rgba32Float,
                    DXGI_FORMAT_R32G32B32A32_FLOAT,
                    (w, h),
                    d12::D3D12_RESOURCE_FLAG_NONE,
                    in_usage,
                    state,
                    false,
                )?
            };
            let in_norm = unsafe {
                NativeTexture2D::create(
                    device,
                    raw_device,
                    "raywatcher dxr in_norm",
                    GUIDE_FORMAT,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                    (w, h),
                    d12::D3D12_RESOURCE_FLAG_NONE,
                    in_usage,
                    state,
                    false,
                )?
            };
            let in_raster = unsafe {
                NativeTexture2D::create(
                    device,
                    raw_device,
                    "raywatcher dxr in_raster",
                    COLOUR_FORMAT,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                    (w, h),
                    d12::D3D12_RESOURCE_FLAG_NONE,
                    in_usage,
                    state,
                    false,
                )?
            };
            let in_screen_raster = unsafe {
                NativeTexture2D::create(
                    device,
                    raw_device,
                    "raywatcher dxr in full-resolution screen raster",
                    COLOUR_FORMAT,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                    (sw, sh),
                    d12::D3D12_RESOURCE_FLAG_NONE,
                    in_usage,
                    state,
                    false,
                )?
            };
            let in_sky_env = unsafe {
                NativeTexture2D::create(
                    device,
                    raw_device,
                    "raywatcher dxr in sky env",
                    COLOUR_FORMAT,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                    (SKY_ENV_WIDTH, SKY_ENV_HEIGHT),
                    d12::D3D12_RESOURCE_FLAG_NONE,
                    in_usage,
                    state,
                    false,
                )?
            };
            let in_terrain_map = unsafe {
                NativeTexture2D::create(
                    device,
                    raw_device,
                    "raywatcher dxr in terrain map",
                    COLOUR_FORMAT,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                    (TERRAIN_MAP_SIZE, TERRAIN_MAP_SIZE),
                    d12::D3D12_RESOURCE_FLAG_NONE,
                    in_usage,
                    state,
                    false,
                )?
            };
            let flags = d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            let usage = wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING;
            let mk = |label: &str, fmt: wgpu::TextureFormat| unsafe {
                NativeTexture2D::create(
                    device,
                    raw_device,
                    label,
                    fmt,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                    (w, h),
                    flags,
                    usage,
                    state,
                    false,
                )
            };
            let colour = mk("raywatcher dxr colour", COLOUR_FORMAT)?;
            let guide = mk("raywatcher dxr guide", GUIDE_FORMAT)?;
            let reflection = mk("raywatcher dxr reflection", COLOUR_FORMAT)?;
            let normals = mk("raywatcher dxr normals", GUIDE_FORMAT)?;
            let albedo = mk("raywatcher dxr albedo", COLOUR_FORMAT)?;
            Ok(Self {
                in_pos,
                in_norm,
                in_raster,
                in_screen_raster,
                in_sky_env,
                in_terrain_map,
                colour,
                guide,
                reflection,
                normals,
                albedo,
                extent: (w, h),
                screen_extent: (sw, sh),
                wgpu_tracked_copy_src: [false; 5],
                uav_resident: [false; 5],
                wgpu_tracked_copy_dst: false,
            })
        }
    }

    /// Real DXR Tier 1.1 hardware ray tracer running on GPU RT cores.
    pub struct DxrTracer {
        raw_device: d3d12::Device,
        device5: *mut c_void,
        raw_queue: d3d12::CommandQueue,
        ring: NativeCommandRing,
        root_sig: *mut d12::ID3D12RootSignature,
        pso: *mut d12::ID3D12PipelineState,
        desc_heap: *mut d12::ID3D12DescriptorHeap,
        desc_stride: u32,
        /// One parameter upload buffer per native command-ring slot. The ring
        /// is six slots deep; deriving this vector from `slot_count()` keeps
        /// acquire() indices and CBV storage in lockstep.
        cbvs: Vec<RawBuffer>,
        scene: DxrScene,
        /// Weak identity of the CPU scene snapshot backing the static world BLAS.
        /// Avoids rebuilding an identical BLAS/TLAS when the same Arc is submitted again.
        scene_source: std::sync::Weak<SceneGeometry>,
        /// Deferred retirement lists freed once `ring.completed_fence() >= fence`.
        retired_scenes: Vec<(u64, DxrScene)>,
        retired_buffers: Vec<(u64, Vec<RawBuffer>)>,
        /// Persistent 65,536-cell additive atomic world-space radiance cache (`u5`, 1 MB VRAM)
        /// updated and queried by hardware RT cores for low-noise multi-bounce GI.
        radiance_cache: RawBuffer,
        /// Two-frame ReSTIR GI reservoir history, shared with the DXR compute shader at u6.
        restir_reservoirs: RawBuffer,
        restir_reservoirs_enabled: bool,
        restir_history_valid: bool,
        targets: DxrTargets,
        /// Opt #22: Reusable grow-only DXR AS scratch buffer (avoids per-rebuild WDDM allocs).
        reusable_scratch: Option<(u64, RawBuffer)>,
        /// Opt #22: Reusable persistent TLAS instance descriptor upload buffer (2 instances).
        reusable_instance_desc: Option<RawBuffer>,
        /// Feature #1: 3-slot race-free ring of reusable dynamic character/NPC buffers
        /// (Walker + Populator) avoiding per-frame WDDM allocations and CPU/GPU races.
        dyn_verts: [Option<(u64, RawBuffer)>; 3],
        dyn_blas: [Option<(u64, RawBuffer)>; 3],
        dyn_blas_vertex_counts: [u32; 3],
        /// D3D12 prebuild sizes depend only on the dynamic triangle count and
        /// fixed geometry flags. Cache them instead of querying the driver twice
        /// on every animated frame.
        dyn_blas_prebuild: Option<(u32, u64, u64, u64)>,
        /// The dynamic TLAS always contains the static + actor instances.
        dyn_tlas_prebuild: Option<(u64, u64, u64)>,
        dyn_tlas: [Option<(u64, RawBuffer)>; 3],
        dyn_inst_desc: [Option<RawBuffer>; 3],
        dyn_slot: usize,
        dyn_active_tlas_va: Option<u64>,
        dyn_last_hash: u64,
        has_dyn_instance: bool,
    }

    // SAFETY: DxrTracer is constructed on a worker and moved exactly once to
    // the render thread before use. D3D12 device/queue/resource interfaces are
    // free-threaded; the COM pointers remain uniquely owned by this value.
    unsafe impl Send for DxrTracer {}

    // Descriptor heap slots:
    // 0: t0 TLAS SRV; 1: t1 triangles; 2: t2 materials
    // 3: t3 world position; 4: t4 normal; 5: t5 ray-grid raster colour
    // 6: t6 sky/cloud atlas; 7: t7 terrain albedo; 8: t8 full-resolution raster colour
    // 9..13: u0..u4 output planes; 14: u5 radiance cache; 15: u6 ReSTIR reservoirs
    const RADIANCE_CACHE_CELLS: u32 = 1;
    const HEAP_SLOTS: u32 = 16;

    impl Drop for DxrTracer {
        fn drop(&mut self) {
            self.ring.wait_idle();
            unsafe {
                com_release(self.desc_heap as *mut c_void);
                com_release(self.pso as *mut c_void);
                com_release(self.root_sig as *mut c_void);
                com_release(self.device5);
            }
        }
    }

    impl DxrTracer {
        pub fn new(
            device: &wgpu::Device,
            scene: &Arc<SceneGeometry>,
            grid_extent: (u32, u32),
            render_extent: (u32, u32),
        ) -> Result<Self, String> {
            let startup_started = std::time::Instant::now();
            let (ok, reason) = probe_hardware_rt(device);
            if !ok {
                return Err(reason.unwrap_or_else(|| "DXR 1.1 unavailable".into()));
            }
            // Acquire the exact D3D12 device/queue wgpu created for this device.
            // wgpu 0.19 exposes HAL handles through its callback-based as_hal API.
            let (raw_device, raw_queue) = unsafe {
                device
                    .as_hal::<wgpu_hal::dx12::Api>()
                    .map(|hal_device| unsafe {
                        (
                            d3d12::Device::from_raw(
                                hal_device.raw_device().as_raw() as *mut d12::ID3D12Device
                            ),
                            d3d12::CommandQueue::from_raw(
                                hal_device.raw_queue().as_raw() as *mut d12::ID3D12CommandQueue
                            ),
                        )
                    })
            }
            .ok_or_else(|| "DXR requires a wgpu DX12 device".to_string())?;
            let dev_ptr = raw_device.as_mut_ptr() as *mut d12::ID3D12Device;
            let device5_guard = ComGuard(unsafe {
                com_query_interface(dev_ptr as *mut c_void, &IID_ID3D12_DEVICE5)
                    .map_err(|hr| format!("ID3D12Device5 QueryInterface failed (0x{hr:08x})"))?
            });
            let mut ring = NativeCommandRing::new(&raw_device, "DXR")?;
            let pipeline_started = std::time::Instant::now();
            let (root_sig, pso, desc_heap, desc_stride) =
                unsafe { Self::create_pipeline(dev_ptr)? };
            let pipeline_ms = pipeline_started.elapsed().as_millis();
            let root_sig_guard = ComGuard(root_sig as *mut c_void);
            let pso_guard = ComGuard(pso as *mut c_void);
            let desc_heap_guard = ComGuard(desc_heap as *mut c_void);
            let cbv_size = align256(size_of::<RayParams>() as u64);
            let mk_cbv = || unsafe {
                let mut buf = RawBuffer::create(
                    dev_ptr,
                    cbv_size,
                    d12::D3D12_HEAP_TYPE_UPLOAD,
                    d12::D3D12_RESOURCE_FLAG_NONE,
                    d12::D3D12_RESOURCE_STATE_GENERIC_READ,
                )?;
                buf.map_persistent()?;
                Ok::<RawBuffer, String>(buf)
            };
            let mut cbvs = Vec::with_capacity(ring.slot_count());
            for _ in 0..ring.slot_count() {
                cbvs.push(mk_cbv()?);
            }
            let mut reusable_scratch: Option<(u64, RawBuffer)> = None;
            let mut reusable_instance_desc: Option<RawBuffer> = None;
            let scene_build_started = std::time::Instant::now();
            pipeline_cache_diag!(
                "[Raywatcher] DXR build_scene starting ({} triangles)",
                scene.triangles.len()
            );
            let (dxr_scene, staging, build_fence, compacted_source) = Self::build_scene(
                dev_ptr,
                device5_guard.0,
                &mut ring,
                &raw_queue,
                scene,
                &mut reusable_scratch,
                &mut reusable_instance_desc,
            )?;
            let scene_build_ms = scene_build_started.elapsed().as_millis();
            pipeline_cache_diag!(
                "[Raywatcher] DXR build_scene completed in {scene_build_ms}ms (fence={build_fence})"
            );
            let mut retired_buffers = vec![(build_fence, staging)];
            if let Some((copy_fence, source)) = compacted_source {
                retired_buffers.push((copy_fence, vec![source]));
            }
            let resources_started = std::time::Instant::now();
            let radiance_cache = unsafe {
                RawBuffer::create(
                    dev_ptr,
                    (RADIANCE_CACHE_CELLS as u64) * 16,
                    d12::D3D12_HEAP_TYPE_DEFAULT,
                    d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    d12::D3D12_RESOURCE_STATE_COPY_DEST,
                )?
            };
            let targets = DxrTargets::new(device, &raw_device, grid_extent, render_extent)?;
            let reservoir_bytes = u64::from(grid_extent.0.max(1))
                .saturating_mul(u64::from(grid_extent.1.max(1)))
                .saturating_mul(2)
                .saturating_mul(size_of::<RestirReservoir>() as u64);
            let restir_reservoirs_enabled = reservoir_bytes <= device.limits().max_buffer_size;
            let restir_buffer_bytes = if restir_reservoirs_enabled {
                reservoir_bytes.max(64)
            } else {
                64
            };
            let restir_reservoirs = unsafe {
                RawBuffer::create_with_category(
                    dev_ptr,
                    restir_buffer_bytes,
                    d12::D3D12_HEAP_TYPE_DEFAULT,
                    d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    d12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    Category::RenderTarget,
                )?
            };

            let mut tracer = Self {
                raw_device,
                device5: device5_guard.take(),
                raw_queue,
                ring,
                root_sig: root_sig_guard.take() as *mut d12::ID3D12RootSignature,
                pso: pso_guard.take() as *mut d12::ID3D12PipelineState,
                desc_heap: desc_heap_guard.take() as *mut d12::ID3D12DescriptorHeap,
                desc_stride,
                cbvs,
                scene: dxr_scene,
                scene_source: Arc::downgrade(scene),
                retired_scenes: Vec::new(),
                retired_buffers,
                radiance_cache,
                restir_reservoirs,
                restir_reservoirs_enabled,
                restir_history_valid: false,
                targets,
                reusable_scratch,
                reusable_instance_desc,
                dyn_verts: [None, None, None],
                dyn_blas: [None, None, None],
                dyn_blas_vertex_counts: [0; 3],
                dyn_blas_prebuild: None,
                dyn_tlas_prebuild: None,
                dyn_tlas: [None, None, None],
                dyn_inst_desc: [None, None, None],
                dyn_slot: 0,
                dyn_active_tlas_va: None,
                dyn_last_hash: 0,
                has_dyn_instance: false,
            };
            tracer.write_scene_descriptors();
            tracer.write_target_descriptors();
            pipeline_cache_diag!(
                "[Raywatcher] DXR init profile: pipeline={}ms, scene+AS={}ms ({} triangles), targets/cache={}ms, total={}ms",
                pipeline_ms,
                scene_build_ms,
                scene.triangles.len(),
                resources_started.elapsed().as_millis(),
                startup_started.elapsed().as_millis(),
            );
            Ok(tracer)
        }

        unsafe fn create_pipeline(
            dev_ptr: *mut d12::ID3D12Device,
        ) -> Result<
            (
                *mut d12::ID3D12RootSignature,
                *mut d12::ID3D12PipelineState,
                *mut d12::ID3D12DescriptorHeap,
                u32,
            ),
            String,
        > {
            // Root parameter 0: CBV at b0
            // Root parameter 1: Descriptor table with 9 SRVs (t0..t8)
            // Root parameter 2: Descriptor table with 7 UAVs (u0..u6)
            let srv_range = d12::D3D12_DESCRIPTOR_RANGE {
                RangeType: d12::D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 9,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            };
            let uav_range = d12::D3D12_DESCRIPTOR_RANGE {
                RangeType: d12::D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: 7,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            };
            let mut params: [d12::D3D12_ROOT_PARAMETER; 3] = zeroed();
            params[0].ParameterType = d12::D3D12_ROOT_PARAMETER_TYPE_CBV;
            params[0].ShaderVisibility = d12::D3D12_SHADER_VISIBILITY_ALL;
            *params[0].u.Descriptor_mut() = d12::D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: 0,
                RegisterSpace: 0,
            };
            params[1].ParameterType = d12::D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            params[1].ShaderVisibility = d12::D3D12_SHADER_VISIBILITY_ALL;
            *params[1].u.DescriptorTable_mut() = d12::D3D12_ROOT_DESCRIPTOR_TABLE {
                NumDescriptorRanges: 1,
                pDescriptorRanges: &srv_range,
            };
            params[2].ParameterType = d12::D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            params[2].ShaderVisibility = d12::D3D12_SHADER_VISIBILITY_ALL;
            *params[2].u.DescriptorTable_mut() = d12::D3D12_ROOT_DESCRIPTOR_TABLE {
                NumDescriptorRanges: 1,
                pDescriptorRanges: &uav_range,
            };

            let rs_desc = d12::D3D12_ROOT_SIGNATURE_DESC {
                NumParameters: params.len() as UINT,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: null(),
                Flags: d12::D3D12_ROOT_SIGNATURE_FLAG_NONE,
            };
            let mut blob: *mut ID3DBlob = null_mut();
            let mut err_blob: *mut ID3DBlob = null_mut();
            let hr = d12::D3D12SerializeRootSignature(
                &rs_desc,
                d12::D3D_ROOT_SIGNATURE_VERSION_1_0,
                &mut blob,
                &mut err_blob,
            );
            if !err_blob.is_null() {
                com_release(err_blob as *mut c_void);
            }
            if hr < 0 || blob.is_null() {
                return Err(format!(
                    "DXR D3D12SerializeRootSignature failed (0x{hr:08x})"
                ));
            }
            // Capture the serialized signature before releasing the D3D blob
            // below. The cache key must never read from a released COM object.
            let adapter_luid: winapi::shared::ntdef::LUID = (*dev_ptr).GetAdapterLuid();
            let mut adapter_luid_bytes = [0u8; 8];
            adapter_luid_bytes[..4].copy_from_slice(&adapter_luid.LowPart.to_le_bytes());
            adapter_luid_bytes[4..].copy_from_slice(&adapter_luid.HighPart.to_le_bytes());
            let root_signature_bytes = std::slice::from_raw_parts(
                (*blob).GetBufferPointer() as *const u8,
                (*blob).GetBufferSize(),
            );
            let driver_version = dxgi_driver_version(adapter_luid);
            let cache_key = super::dxr_pso_cache_key(
                super::DXR_TRACE_SOURCE,
                DXR_TRACE_DXIL,
                root_signature_bytes,
                adapter_luid_bytes,
                driver_version.unwrap_or(0),
            );
            let pipeline_library_enabled = pipeline_library_enabled();
            if let Some(version) = driver_version {
                pipeline_cache_diag!(
                    "[Raywatcher] DXR PSO cache identity: adapter {:02x?}, driver {version:016x}, key {cache_key:016x}",
                    adapter_luid_bytes
                );
            } else {
                pipeline_cache_diag!(
                    "[Raywatcher] DXGI driver version unavailable; persistent DXR PSO cache disabled for this adapter"
                );
            }
            let mut root_sig: *mut d12::ID3D12RootSignature = null_mut();
            let hr = (*dev_ptr).CreateRootSignature(
                0,
                (*blob).GetBufferPointer(),
                (*blob).GetBufferSize(),
                &IID_ID3D12_ROOT_SIGNATURE,
                &mut root_sig as *mut *mut d12::ID3D12RootSignature as *mut *mut c_void,
            );
            com_release(blob as *mut c_void);
            if hr < 0 || root_sig.is_null() {
                return Err(format!("DXR CreateRootSignature failed (0x{hr:08x})"));
            }

            if !pipeline_library_enabled {
                pipeline_cache_diag!(
                    "[Raywatcher] D3D12 pipeline library disabled (default); set PWE_PIPELINE_LIBRARY=1 to opt in. Using cold PSO creation."
                );
            }
            let cached_pso = if pipeline_library_enabled && driver_version.is_some() {
                load_pso_cache(cache_key)
            } else {
                None
            };
            let mut cache_rejected = false;
            if cached_pso.is_some() {
                pipeline_cache_diag!("[Raywatcher] DXR driver PSO cache hit ({cache_key:016x})");
            }
            let mut pso_desc = d12::D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: root_sig,
                CS: d12::D3D12_SHADER_BYTECODE {
                    pShaderBytecode: DXR_TRACE_DXIL.as_ptr() as *const c_void,
                    BytecodeLength: DXR_TRACE_DXIL.len(),
                },
                NodeMask: 0,
                CachedPSO: d12::D3D12_CACHED_PIPELINE_STATE {
                    pCachedBlob: cached_pso
                        .as_ref()
                        .map_or(null(), |bytes| bytes.as_ptr() as *const c_void),
                    CachedBlobSizeInBytes: cached_pso.as_ref().map_or(0, |bytes| bytes.len()),
                },
                Flags: d12::D3D12_PIPELINE_STATE_FLAG_NONE,
            };
            let mut device1_guard: Option<ComGuard> = None;
            let mut pipeline_library_guard: Option<ComGuard> = None;
            let mut pipeline_library_name = Vec::<u16>::new();
            if pipeline_library_enabled {
                if let Some(version) = driver_version {
                    pipeline_library_name = format!("pwe-dxr-{cache_key:016x}")
                        .encode_utf16()
                        .chain(std::iter::once(0))
                        .collect();
                    match com_query_interface(dev_ptr as *mut c_void, &IID_ID3D12_DEVICE1) {
                        Ok(device1) => {
                            device1_guard = Some(ComGuard(device1));
                            let cached_library =
                                load_pipeline_library_blob(adapter_luid_bytes, version);
                            let mut library: *mut d12::ID3D12PipelineLibrary = null_mut();
                            let blob_ptr = cached_library
                                .as_ref()
                                .map_or(null(), |bytes| bytes.as_ptr() as *const c_void);
                            let blob_len = cached_library.as_ref().map_or(0, |bytes| bytes.len());
                            let mut library_hr = (*(device1 as *mut d12::ID3D12Device1))
                                .CreatePipelineLibrary(
                                    blob_ptr,
                                    blob_len,
                                    &IID_ID3D12_PIPELINE_LIBRARY,
                                    &mut library as *mut *mut d12::ID3D12PipelineLibrary
                                        as *mut *mut c_void,
                                );
                            if (library_hr < 0 || library.is_null())
                                && cached_library.is_some()
                            {
                                pipeline_cache_diag!(
                                    "[Raywatcher] D3D12 rejected pipeline_library.bin (0x{library_hr:08x}); starting with an empty library"
                                );
                                remove_cache_file(
                                    &pipeline_library_path(),
                                    "discarding rejected D3D12 pipeline library",
                                );
                                if !library.is_null() {
                                    com_release(library as *mut c_void);
                                    library = null_mut();
                                }
                                library_hr = (*(device1 as *mut d12::ID3D12Device1))
                                    .CreatePipelineLibrary(
                                        null(),
                                        0,
                                        &IID_ID3D12_PIPELINE_LIBRARY,
                                        &mut library as *mut *mut d12::ID3D12PipelineLibrary
                                            as *mut *mut c_void,
                                    );
                            }
                            if library_hr >= 0 && !library.is_null() {
                                pipeline_cache_diag!(
                                    "[Raywatcher] D3D12 pipeline library {}",
                                    if cached_library.is_some() { "loaded" } else { "created" }
                                );
                                pipeline_library_guard =
                                    Some(ComGuard(library as *mut c_void));
                            } else {
                                pipeline_cache_diag!(
                                    "[Raywatcher] D3D12 pipeline library unavailable (0x{library_hr:08x}); falling back to CachedPSO/cold creation"
                                );
                            }
                        }
                        Err(hr) => pipeline_cache_diag!(
                            "[Raywatcher] ID3D12Device1 unavailable (0x{hr:08x}); pipeline library disabled for this device"
                        ),
                    }
                }
            }

            let mut pso: *mut d12::ID3D12PipelineState = null_mut();
            let mut pso_from_library = false;
            if let Some(library) = pipeline_library_guard.as_ref() {
                let mut loaded: *mut c_void = null_mut();
                // The pipeline library stores its own driver-managed state.
                // Keep CachedPSO only for the CreateComputePipelineState
                // fallback, not as part of the library load descriptor.
                let mut library_desc = pso_desc;
                library_desc.CachedPSO = d12::D3D12_CACHED_PIPELINE_STATE {
                    pCachedBlob: null(),
                    CachedBlobSizeInBytes: 0,
                };
                let library_hr = (*(library.0 as *mut d12::ID3D12PipelineLibrary))
                    .LoadComputePipeline(
                        pipeline_library_name.as_ptr(),
                        &library_desc,
                        &IID_ID3D12_PIPELINE_STATE,
                        &mut loaded,
                    );
                if library_hr >= 0 && !loaded.is_null() {
                    pso = loaded as *mut d12::ID3D12PipelineState;
                    pso_from_library = true;
                    pipeline_cache_diag!(
                        "[Raywatcher] D3D12 pipeline library hit ({cache_key:016x})"
                    );
                } else {
                    pipeline_cache_diag!(
                        "[Raywatcher] D3D12 pipeline library miss/reject (0x{library_hr:08x}); trying CachedPSO"
                    );
                }
            }

            let mut hr = 0;
            if pso.is_null() {
                let pso_compile_started = std::time::Instant::now();
                pipeline_cache_diag!(
                    "[Raywatcher] DXR CreateComputePipelineState starting (dxil={} bytes, cached_blob={})",
                    DXR_TRACE_DXIL.len(),
                    pso_desc.CachedPSO.CachedBlobSizeInBytes
                );
                hr = (*dev_ptr).CreateComputePipelineState(
                    &pso_desc,
                    &IID_ID3D12_PIPELINE_STATE,
                    &mut pso as *mut *mut d12::ID3D12PipelineState as *mut *mut c_void,
                );
                pipeline_cache_diag!(
                    "[Raywatcher] DXR CreateComputePipelineState returned 0x{hr:08x} in {}ms",
                    pso_compile_started.elapsed().as_millis()
                );
                if (hr < 0 || pso.is_null()) && cached_pso.is_some() {
                    // Cached blobs can become stale after a driver update. Discard
                    // the entry and retry once with a normal cold compilation.
                    if !pso.is_null() {
                        com_release(pso as *mut c_void);
                        pso = null_mut();
                    }
                    pipeline_cache_diag!(
                        "[Raywatcher] DXR CachedPSO blob rejected by driver; recompiling without cache"
                    );
                    cache_rejected = true;
                    remove_pso_cache(cache_key);
                    pso_desc.CachedPSO = d12::D3D12_CACHED_PIPELINE_STATE {
                        pCachedBlob: null(),
                        CachedBlobSizeInBytes: 0,
                    };
                    hr = (*dev_ptr).CreateComputePipelineState(
                        &pso_desc,
                        &IID_ID3D12_PIPELINE_STATE,
                        &mut pso as *mut *mut d12::ID3D12PipelineState as *mut *mut c_void,
                    );
                }
            }
            if hr < 0 || pso.is_null() {
                if !pso.is_null() {
                    com_release(pso as *mut c_void);
                }
                com_release(root_sig as *mut c_void);
                return Err(format!(
                    "DXR CreateComputePipelineState failed (0x{hr:08x})"
                ));
            }
            // A stale driver blob was removed above; save the freshly
            // compiled replacement now instead of forcing another cold compile
            // on the next launch.
            if !pso_from_library {
                if let (Some(library), Some(version)) =
                    (pipeline_library_guard.as_ref(), driver_version)
                {
                    let library = library.0 as *mut d12::ID3D12PipelineLibrary;
                    let store_hr = (*library).StorePipeline(pipeline_library_name.as_ptr(), pso);
                    if store_hr >= 0 {
                        let serialized_size = (*library).GetSerializedSize();
                        if serialized_size > 0
                            && serialized_size <= super::PIPELINE_LIBRARY_MAX_BYTES
                        {
                            let mut serialized = vec![0u8; serialized_size];
                            let serialize_hr = (*library)
                                .Serialize(serialized.as_mut_ptr() as *mut c_void, serialized_size);
                            if serialize_hr >= 0 {
                                store_pipeline_library_blob(
                                    adapter_luid_bytes,
                                    version,
                                    &serialized,
                                );
                                pipeline_cache_diag!(
                                    "[Raywatcher] D3D12 pipeline library stored ({cache_key:016x}, {} bytes)",
                                    serialized.len()
                                );
                            } else {
                                pipeline_cache_diag!(
                                    "[Raywatcher] serializing D3D12 pipeline library failed (0x{serialize_hr:08x}); current process keeps the compiled pipeline"
                                );
                            }
                        } else {
                            pipeline_cache_diag!(
                                "[Raywatcher] D3D12 pipeline library size {serialized_size} is outside the persistent cache limit"
                            );
                        }
                    } else {
                        pipeline_cache_diag!(
                            "[Raywatcher] storing DXR compute pipeline in library failed (0x{store_hr:08x})"
                        );
                    }
                }
            }

            if pipeline_library_enabled
                && driver_version.is_some()
                && (cached_pso.is_none() || cache_rejected)
            {
                let mut cached_blob: *mut ID3DBlob = null_mut();
                let cache_hr = (*pso).GetCachedBlob(&mut cached_blob);
                if cache_hr >= 0 && !cached_blob.is_null() {
                    let blob_len = (*cached_blob).GetBufferSize();
                    if blob_len > 0 && blob_len <= super::DXR_PSO_CACHE_MAX_BYTES {
                        let blob_bytes = std::slice::from_raw_parts(
                            (*cached_blob).GetBufferPointer() as *const u8,
                            blob_len,
                        );
                        store_pso_cache(cache_key, blob_bytes);
                    }
                    com_release(cached_blob as *mut c_void);
                }
            }

            let heap_desc = d12::D3D12_DESCRIPTOR_HEAP_DESC {
                Type: d12::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: HEAP_SLOTS,
                Flags: d12::D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            };
            let mut desc_heap: *mut d12::ID3D12DescriptorHeap = null_mut();
            let hr = (*dev_ptr).CreateDescriptorHeap(
                &heap_desc,
                &IID_ID3D12_DESCRIPTOR_HEAP,
                &mut desc_heap as *mut *mut d12::ID3D12DescriptorHeap as *mut *mut c_void,
            );
            if hr < 0 || desc_heap.is_null() {
                com_release(pso as *mut c_void);
                com_release(root_sig as *mut c_void);
                return Err(format!("DXR CreateDescriptorHeap failed (0x{hr:08x})"));
            }
            let stride = (*dev_ptr)
                .GetDescriptorHandleIncrementSize(d12::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            Ok((root_sig, pso, desc_heap, stride))
        }

        fn build_scene(
            dev_ptr: *mut d12::ID3D12Device,
            device5: *mut c_void,
            ring: &mut NativeCommandRing,
            raw_queue: &d3d12::CommandQueue,
            scene: &Arc<SceneGeometry>,
            reusable_scratch: &mut Option<(u64, RawBuffer)>,
            reusable_instance_desc: &mut Option<RawBuffer>,
        ) -> Result<(DxrScene, Vec<RawBuffer>, u64, Option<(u64, RawBuffer)>), String> {
            // Ensure at least 1 degenerate triangle so BLAS/TLAS build always
            // succeeds even on an empty scene.
            let dummy_tri = [RayTriangle {
                a: [0.0, 0.0, 0.0, 0.0],
                b: [0.0, 0.0, 0.0, 0.0],
                c: [0.0, 0.0, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0, 0.0],
            }];
            let dummy_mat = [RayMaterial {
                albedo: [0.5, 0.5, 0.5, 1.0],
                surface: [0.8, 0.0, 0.0, 0.0],
            }];
            let raw_tris: &[RayTriangle] = if scene.triangles.is_empty() {
                &dummy_tri
            } else {
                &scene.triangles
            };
            let mats_data: &[RayMaterial] = if scene.materials.is_empty() {
                &dummy_mat
            } else {
                &scene.materials
            };
            // Count opaque vs alpha-tested triangles in one pass, then write
            // partitioned RayTriangles and flat [f32; 3] BLAS vertices directly
            // into mapped DX12 upload heaps (zero intermediate Vec allocations).
            // Boost #12: Precompute opaque-material table once + integer cast per tri.
            let mat_max = mats_data.len().saturating_sub(1);
            let mat_opaque: Vec<bool> = mats_data.iter().map(|m| m.surface[3] >= 0.99).collect();
            // Keep the first pass's classification for the upload pass. This
            // avoids repeating the float-to-index conversion and material-table
            // lookup for every triangle. A byte per triangle is temporary and
            // is released immediately after the mapped upload is populated.
            let mut tri_is_opaque = vec![0u8; raw_tris.len()];
            let max_workers = std::thread::available_parallelism()
                .map(|count| count.get())
                .unwrap_or(1)
                .min(4);
            let opaque_tri_count = if raw_tris.len() >= 65_536 && max_workers > 1 {
                // Classification is independent per triangle. For large scenes,
                // split the flag array into disjoint mutable chunks so workers
                // can fill it without locks or per-worker temporary allocations.
                // Keep chunks large enough to amortize thread startup.
                let worker_count = max_workers.min(raw_tris.len().div_ceil(16_384));
                let chunk_size = raw_tris.len().div_ceil(worker_count);
                // Every worker reads the same immutable material table.
                let mat_opaque = &mat_opaque;
                std::thread::scope(|scope| -> Result<u32, String> {
                    let mut workers = Vec::with_capacity(worker_count);
                    for (tri_chunk, flag_chunk) in raw_tris
                        .chunks(chunk_size)
                        .zip(tri_is_opaque.chunks_mut(chunk_size))
                    {
                        workers.push(scope.spawn(move || {
                            let mut opaque_count = 0u32;
                            for (&tri, flag) in tri_chunk.iter().zip(flag_chunk.iter_mut()) {
                                let mat_idx = ((tri.b[3] + 0.5).max(0.0) as usize).min(mat_max);
                                let is_opaque = mat_opaque[mat_idx]
                                    && tri.c[3].to_bits() == 0
                                    && tri.normal[3].to_bits() == 0;
                                *flag = u8::from(is_opaque);
                                if is_opaque {
                                    opaque_count += 1;
                                }
                            }
                            opaque_count
                        }));
                    }
                    workers.into_iter().try_fold(0u32, |total, worker| {
                        let count = worker.join().map_err(|_| {
                            "DXR triangle-opacity classification worker panicked".to_string()
                        })?;
                        Ok(total + count)
                    })
                })?
            } else {
                let mut opaque_count = 0u32;
                for (tri, flag) in raw_tris.iter().zip(tri_is_opaque.iter_mut()) {
                    let mat_idx = ((tri.b[3] + 0.5).max(0.0) as usize).min(mat_max);
                    let is_opaque = mat_opaque[mat_idx]
                        && tri.c[3].to_bits() == 0
                        && tri.normal[3].to_bits() == 0;
                    *flag = u8::from(is_opaque);
                    if is_opaque {
                        opaque_count += 1;
                    }
                }
                opaque_count
            };
            let tri_count = raw_tris.len() as u32;
            let alpha_tri_count = tri_count - opaque_tri_count;
            let mat_count = mats_data.len() as u32;

            unsafe {
                let verts_bytes = (raw_tris.len() * 3 * size_of::<[f32; 3]>()) as u64;
                let vertices = RawBuffer::create_with_category(
                    dev_ptr,
                    verts_bytes,
                    d12::D3D12_HEAP_TYPE_UPLOAD,
                    d12::D3D12_RESOURCE_FLAG_NONE,
                    d12::D3D12_RESOURCE_STATE_GENERIC_READ,
                    Category::Blas,
                )?;
                let tris_bytes = (raw_tris.len() * size_of::<RayTriangle>()) as u64;
                let tris_upload = RawBuffer::create_with_category(
                    dev_ptr,
                    tris_bytes,
                    d12::D3D12_HEAP_TYPE_UPLOAD,
                    d12::D3D12_RESOURCE_FLAG_NONE,
                    d12::D3D12_RESOURCE_STATE_GENERIC_READ,
                    Category::Blas,
                )?;
                {
                    let read_range = d12::D3D12_RANGE { Begin: 0, End: 0 };
                    let mut v_mapped: *mut c_void = null_mut();
                    let hr_v = (*vertices.resource).Map(0, &read_range, &mut v_mapped);
                    if hr_v < 0 || v_mapped.is_null() {
                        return Err(format!("DXR vertex upload Map failed (0x{hr_v:08x})"));
                    }
                    let mut t_mapped: *mut c_void = null_mut();
                    let hr_t = (*tris_upload.resource).Map(0, &read_range, &mut t_mapped);
                    if hr_t < 0 || t_mapped.is_null() {
                        (*vertices.resource).Unmap(0, null());
                        return Err(format!("DXR tri upload Map failed (0x{hr_t:08x})"));
                    }
                    let v_out = v_mapped as *mut [f32; 3];
                    let t_out = t_mapped as *mut RayTriangle;
                    if raw_tris.len() >= 65_536 && max_workers > 1 {
                        // Compute disjoint output ranges for each source chunk.
                        // Opaque and alpha-tested triangles each retain their
                        // original relative order, exactly as in the serial path.
                        let worker_count = max_workers.min(raw_tris.len().div_ceil(16_384));
                        let chunk_size = raw_tris.len().div_ceil(worker_count);
                        let mut ranges = Vec::with_capacity(worker_count);
                        let mut opaque_base = 0usize;
                        let mut alpha_base = opaque_tri_count as usize;
                        for (tri_chunk, flag_chunk) in raw_tris
                            .chunks(chunk_size)
                            .zip(tri_is_opaque.chunks(chunk_size))
                        {
                            let opaque_count = flag_chunk.iter().filter(|&&flag| flag != 0).count();
                            let alpha_count = flag_chunk.len() - opaque_count;
                            ranges.push((opaque_base, alpha_base));
                            opaque_base += opaque_count;
                            alpha_base += alpha_count;
                        }
                        let tri_out_addr = t_out as usize;
                        let vert_out_addr = v_out as usize;
                        std::thread::scope(|scope| -> Result<(), String> {
                            let mut workers = Vec::with_capacity(ranges.len());
                            for ((tri_chunk, flag_chunk), &(opaque_start, alpha_start)) in raw_tris
                                .chunks(chunk_size)
                                .zip(tri_is_opaque.chunks(chunk_size))
                                .zip(ranges.iter())
                            {
                                workers.push(scope.spawn(move || {
                                    // The prefix ranges above prove each worker
                                    // writes unique elements in both mapped heaps.
                                    let tri_dst = tri_out_addr as *mut RayTriangle;
                                    let vert_dst = vert_out_addr as *mut [f32; 3];
                                    let mut opaque_idx = opaque_start;
                                    let mut alpha_idx = alpha_start;
                                    for (&tri, &opaque) in tri_chunk.iter().zip(flag_chunk.iter()) {
                                        let dst = if opaque != 0 {
                                            let index = opaque_idx;
                                            opaque_idx += 1;
                                            index
                                        } else {
                                            let index = alpha_idx;
                                            alpha_idx += 1;
                                            index
                                        };
                                        unsafe {
                                            tri_dst.add(dst).write(tri);
                                            let vertex = dst * 3;
                                            vert_dst
                                                .add(vertex)
                                                .write([tri.a[0], tri.a[1], tri.a[2]]);
                                            vert_dst
                                                .add(vertex + 1)
                                                .write([tri.b[0], tri.b[1], tri.b[2]]);
                                            vert_dst
                                                .add(vertex + 2)
                                                .write([tri.c[0], tri.c[1], tri.c[2]]);
                                        }
                                    }
                                }));
                            }
                            for worker in workers {
                                worker
                                    .join()
                                    .map_err(|_| "DXR mapped-upload worker panicked".to_string())?;
                            }
                            Ok(())
                        })?;
                    } else {
                        let mut o_idx = 0usize;
                        let mut a_idx = opaque_tri_count as usize;
                        for (tri_index, &t) in raw_tris.iter().enumerate() {
                            let is_op = tri_is_opaque[tri_index] != 0;
                            let dst = if is_op {
                                let i = o_idx;
                                o_idx += 1;
                                i
                            } else {
                                let i = a_idx;
                                a_idx += 1;
                                i
                            };
                            t_out.add(dst).write(t);
                            let vbase = dst * 3;
                            v_out.add(vbase).write([t.a[0], t.a[1], t.a[2]]);
                            v_out.add(vbase + 1).write([t.b[0], t.b[1], t.b[2]]);
                            v_out.add(vbase + 2).write([t.c[0], t.c[1], t.c[2]]);
                        }
                    }
                    (*tris_upload.resource).Unmap(0, null());
                    (*vertices.resource).Unmap(0, null());
                }
                drop(tri_is_opaque);
                let tris = RawBuffer::create_with_category(
                    dev_ptr,
                    tris_bytes,
                    d12::D3D12_HEAP_TYPE_DEFAULT,
                    d12::D3D12_RESOURCE_FLAG_NONE,
                    d12::D3D12_RESOURCE_STATE_COPY_DEST,
                    Category::Blas,
                )?;

                let mats_bytes = (mats_data.len() * size_of::<RayMaterial>()) as u64;
                let mats_upload = RawBuffer::create_with_category(
                    dev_ptr,
                    mats_bytes,
                    d12::D3D12_HEAP_TYPE_UPLOAD,
                    d12::D3D12_RESOURCE_FLAG_NONE,
                    d12::D3D12_RESOURCE_STATE_GENERIC_READ,
                    Category::Blas,
                )?;
                mats_upload.write_upload(bytemuck::cast_slice(&mats_data))?;
                let materials = RawBuffer::create_with_category(
                    dev_ptr,
                    mats_bytes,
                    d12::D3D12_HEAP_TYPE_DEFAULT,
                    d12::D3D12_RESOURCE_FLAG_NONE,
                    d12::D3D12_RESOURCE_STATE_COPY_DEST,
                    Category::Blas,
                )?;

                let vert_stride = size_of::<[f32; 3]>() as u64;
                // A BLAS contains at most two geometry descriptors (opaque and
                // alpha-tested triangles). Keep them inline: this path runs on
                // scene rebuilds, but should not need a tiny heap allocation.
                let empty_geometry = GeometryDesc {
                    ty: 0,
                    flags: 0,
                    triangles: GeometryTrianglesDesc {
                        transform3x4: 0,
                        index_format: 0,
                        vertex_format: 0,
                        index_count: 0,
                        vertex_count: 0,
                        index_buffer: 0,
                        vertex_buffer: GpuVaAndStride {
                            start_address: 0,
                            stride_in_bytes: 0,
                        },
                    },
                };
                let mut geoms = [empty_geometry; 2];
                let mut geom_count = 0usize;
                if opaque_tri_count > 0 {
                    geoms[geom_count] = GeometryDesc {
                        ty: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                        flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
                        triangles: GeometryTrianglesDesc {
                            transform3x4: 0,
                            index_format: DXGI_FORMAT_UNKNOWN,
                            vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
                            index_count: 0,
                            vertex_count: opaque_tri_count * 3,
                            index_buffer: 0,
                            vertex_buffer: GpuVaAndStride {
                                start_address: vertices.gpu_va,
                                stride_in_bytes: vert_stride,
                            },
                        },
                    };
                    geom_count += 1;
                }
                if alpha_tri_count > 0 {
                    geoms[geom_count] = GeometryDesc {
                        ty: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                        flags: D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION, // Alpha-tested foliage only (1 any-hit max)
                        triangles: GeometryTrianglesDesc {
                            transform3x4: 0,
                            index_format: DXGI_FORMAT_UNKNOWN,
                            vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
                            index_count: 0,
                            vertex_count: alpha_tri_count * 3,
                            index_buffer: 0,
                            vertex_buffer: GpuVaAndStride {
                                start_address: vertices.gpu_va
                                    + (opaque_tri_count as u64) * 3 * vert_stride,
                                stride_in_bytes: vert_stride,
                            },
                        },
                    };
                    geom_count += 1;
                }
                let blas_inputs = BuildAsInputs {
                    ty: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                    // This world BLAS is rebuilt as a static snapshot. Retain
                    // the compaction metadata so the post-build copy can strip
                    // unused BVH allocation without changing traversal results.
                    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD
                        | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION
                        | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_MINIMIZE_MEMORY,
                    num_descs: geom_count as UINT,
                    descs_layout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                    u: BuildInputsUnion {
                        p_geometry_descs: geoms.as_ptr(),
                    },
                };
                let blas_info = device5_get_prebuild_info(device5, &blas_inputs);
                if blas_info.result_data_max_size_in_bytes == 0 {
                    return Err(
                        "DXR BLAS GetRaytracingAccelerationStructurePrebuildInfo returned 0 bytes"
                            .into(),
                    );
                }
                let blas = RawBuffer::create_with_category(
                    dev_ptr,
                    align256(blas_info.result_data_max_size_in_bytes),
                    d12::D3D12_HEAP_TYPE_DEFAULT,
                    d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                    Category::Blas,
                )?;

                // Opt #22: Reuse persistent mapped instance_desc upload buffer across rebuilds.
                if reusable_instance_desc.is_none() {
                    let mut buf = RawBuffer::create_with_category(
                        dev_ptr,
                        (size_of::<InstanceDesc>() * 2) as u64,
                        d12::D3D12_HEAP_TYPE_UPLOAD,
                        d12::D3D12_RESOURCE_FLAG_NONE,
                        d12::D3D12_RESOURCE_STATE_GENERIC_READ,
                        Category::Tlas,
                    )?;
                    buf.map_persistent()?;
                    *reusable_instance_desc = Some(buf);
                }
                let instance_desc_ref = reusable_instance_desc
                    .as_ref()
                    .ok_or("DXR instance desc buffer missing")?;
                let tlas_inputs = BuildAsInputs {
                    ty: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD
                        | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_MINIMIZE_MEMORY,
                    num_descs: 1,
                    descs_layout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                    u: BuildInputsUnion {
                        instance_descs: instance_desc_ref.gpu_va,
                    },
                };
                let tlas_info = device5_get_prebuild_info(device5, &tlas_inputs);
                if tlas_info.result_data_max_size_in_bytes == 0 {
                    return Err(
                        "DXR TLAS GetRaytracingAccelerationStructurePrebuildInfo returned 0 bytes"
                            .into(),
                    );
                }
                let tlas = RawBuffer::create_with_category(
                    dev_ptr,
                    align256(tlas_info.result_data_max_size_in_bytes),
                    d12::D3D12_HEAP_TYPE_DEFAULT,
                    d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                    Category::Tlas,
                )?;

                let compacted_size_buffer = RawBuffer::create_with_category(
                    dev_ptr,
                    8,
                    d12::D3D12_HEAP_TYPE_DEFAULT,
                    d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    d12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    Category::Blas,
                )?;
                let compacted_size_readback = RawBuffer::create_with_category(
                    dev_ptr,
                    8,
                    d12::D3D12_HEAP_TYPE_READBACK,
                    d12::D3D12_RESOURCE_FLAG_NONE,
                    d12::D3D12_RESOURCE_STATE_COPY_DEST,
                    Category::Blas,
                )?;
                let postbuild_info = PostbuildInfoDesc {
                    dest_buffer: compacted_size_buffer.gpu_va,
                    info_type:
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
                };

                let scratch_size = align256(
                    blas_info
                        .scratch_data_size_in_bytes
                        .max(tlas_info.scratch_data_size_in_bytes),
                );
                let mut staging = vec![vertices, tris_upload, mats_upload];
                // This scratch buffer is needed only through the static BLAS/TLAS
                // submissions. It is retired with the other staging resources at
                // build_fence below; dynamic character/NPC builds allocate lazily.
                let scratch_before_bytes =
                    reusable_scratch.as_ref().map(|(cap, _)| *cap).unwrap_or(0);
                let need_new_scratch = reusable_scratch
                    .as_ref()
                    .is_none_or(|(cap, _)| *cap < scratch_size);
                if need_new_scratch {
                    if let Some((_, old_scratch)) = reusable_scratch.take() {
                        staging.push(old_scratch);
                    }
                    // scratch_size is already 256-byte aligned; avoid keeping
                    // an unused growth cushion in this long-lived GPU allocation.
                    let new_cap = scratch_size;
                    let mut buf = RawBuffer::create_with_category(
                        dev_ptr,
                        new_cap,
                        d12::D3D12_HEAP_TYPE_DEFAULT,
                        d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        d12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        Category::Dynamic,
                    )?;
                    buf.is_scratch = true;
                    *reusable_scratch = Some((new_cap, buf));
                }
                let scratch_after_bytes = reusable_scratch
                    .as_ref()
                    .ok_or("DXR static scratch buffer missing")?
                    .0;
                eprintln!(
                    "[MEM] DXR reusable_scratch static before={:.1} MiB after={:.1} MiB required={:.1} MiB",
                    scratch_before_bytes as f64 / (1024.0 * 1024.0),
                    scratch_after_bytes as f64 / (1024.0 * 1024.0),
                    scratch_size as f64 / (1024.0 * 1024.0),
                );
                let scratch_gpu_va = reusable_scratch
                    .as_ref()
                    .ok_or("DXR static scratch buffer missing")?
                    .1
                    .gpu_va;

                // First submit: upload scene buffers, build the BLAS, and emit
                // the compacted-size UINT64 as part of that build. D3D12's
                // integrated postbuild output needs no intervening AS barrier.
                let size_slot = ring.acquire("DXR-BLAS-size")?;
                let size_list_ptr = ring.slot_mut(size_slot).list.as_mut_ptr();
                let size_list4 = com_query_interface(
                    size_list_ptr as *mut c_void,
                    &IID_ID3D12_GRAPHICS_COMMAND_LIST4,
                )
                .map_err(|hr| format!("ID3D12GraphicsCommandList4 unavailable (0x{hr:08x})"))?;

                (*size_list_ptr).CopyBufferRegion(
                    tris.resource,
                    0,
                    staging[1].resource,
                    0,
                    tris_bytes,
                );
                (*size_list_ptr).CopyBufferRegion(
                    materials.resource,
                    0,
                    staging[2].resource,
                    0,
                    mats_bytes,
                );

                let blas_desc = BuildAsDesc {
                    dest_as_data: blas.gpu_va,
                    inputs: blas_inputs,
                    source_as_data: 0,
                    scratch_as_data: scratch_gpu_va,
                };
                cmdlist4_build_as_with_postbuild(size_list4, &blas_desc, &postbuild_info);

                // The postbuild descriptor writes a UINT64 into an UAV. Move
                // that result to COPY_SOURCE before copying it to readback.
                let mut size_barrier: d12::D3D12_RESOURCE_BARRIER = zeroed();
                size_barrier.Type = d12::D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                *size_barrier.u.Transition_mut() = d12::D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: compacted_size_buffer.resource,
                    Subresource: d12::D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: d12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    StateAfter: d12::D3D12_RESOURCE_STATE_COPY_SOURCE,
                };
                (*size_list_ptr).ResourceBarrier(1, &size_barrier);
                (*size_list_ptr).CopyBufferRegion(
                    compacted_size_readback.resource,
                    0,
                    compacted_size_buffer.resource,
                    0,
                    8,
                );

                com_release(size_list4);
                ring.retire(size_slot, raw_queue, "DXR-BLAS-size")?;
                let size_fence = ring.current_fence();
                pipeline_cache_diag!(
                    "[Raywatcher] DXR BLAS size query submitted (fence={size_fence}); waiting for GPU idle"
                );
                let wait_started = std::time::Instant::now();
                ring.wait_idle();
                pipeline_cache_diag!(
                    "[Raywatcher] DXR BLAS size query wait returned in {}ms (completed={})",
                    wait_started.elapsed().as_millis(),
                    ring.completed_fence()
                );
                if ring.completed_fence() < size_fence {
                    return Err(
                        "DXR compacted-size query did not complete within the fence wait window"
                            .into(),
                    );
                }
                let compacted_size = compacted_size_readback.readback_u64()?;

                let (blas_for_scene, compacted_from) = if compacted_size > 0
                    && compacted_size < blas.size
                {
                    let compacted = RawBuffer::create_with_category(
                        dev_ptr,
                        align256(compacted_size),
                        d12::D3D12_HEAP_TYPE_DEFAULT,
                        d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                        Category::Blas,
                    )?;
                    eprintln!(
                        "[Raywatcher] Static BLAS compaction: {} -> {} bytes ({:.1}% smaller)",
                        blas.size,
                        compacted.size,
                        (1.0 - compacted.size as f64 / blas.size as f64) * 100.0,
                    );
                    (compacted, Some(blas))
                } else {
                    eprintln!(
                        "[Raywatcher] Static BLAS compaction skipped (reported {} bytes for {}-byte source)",
                        compacted_size,
                        blas.size,
                    );
                    (blas, None)
                };
                drop(compacted_size_readback);
                drop(compacted_size_buffer);

                // Now that the final BLAS address is known, publish the single
                // TLAS instance. The instance descriptor is persistent and its
                // upload heap stays alive for the tracer lifetime.
                let instance = InstanceDesc {
                    transform: [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                    ],
                    instance_id_and_mask: 0xffu32 << 24,
                    hit_group_and_flags: 0,
                    acceleration_structure: blas_for_scene.gpu_va,
                };
                let inst_bytes = std::slice::from_raw_parts(
                    &instance as *const InstanceDesc as *const u8,
                    size_of::<InstanceDesc>(),
                );
                instance_desc_ref.write_upload(inst_bytes)?;

                // Submit the compact-copy separately so its source BLAS can be
                // retired at the copy fence rather than waiting for the later TLAS fence.
                let compact_copy_fence = if let Some(source) = compacted_from.as_ref() {
                    let copy_slot = ring.acquire("DXR-BLAS-compact-copy")?;
                    let copy_list_ptr = ring.slot_mut(copy_slot).list.as_mut_ptr();
                    let copy_list4 = com_query_interface(
                        copy_list_ptr as *mut c_void,
                        &IID_ID3D12_GRAPHICS_COMMAND_LIST4,
                    )
                    .map_err(|hr| {
                        format!("DXR compact-copy command list QueryInterface failed (0x{hr:08x})")
                    })?;
                    cmdlist4_copy_as(copy_list4, blas_for_scene.gpu_va, source.gpu_va);
                    let mut copy_barrier: d12::D3D12_RESOURCE_BARRIER = zeroed();
                    copy_barrier.Type = d12::D3D12_RESOURCE_BARRIER_TYPE_UAV;
                    copy_barrier.u.UAV_mut().pResource = null_mut();
                    (*copy_list_ptr).ResourceBarrier(1, &copy_barrier);
                    com_release(copy_list4);
                    ring.retire(copy_slot, raw_queue, "DXR-BLAS-compact-copy")?;
                    let fence = ring.current_fence();
                    eprintln!(
                        "[MEM] compacted_source_blas_retire_queued={:.1} MiB copy_fence={fence}",
                        source.size as f64 / (1024.0 * 1024.0)
                    );
                    Some(fence)
                } else {
                    None
                };

                // The queue preserves submission order: TLAS construction starts
                // only after the prior compact-copy list has been submitted.
                let slot_idx = ring.acquire("DXR-AS")?;
                let list_ptr = ring.slot_mut(slot_idx).list.as_mut_ptr();
                let list4 = com_query_interface(
                    list_ptr as *mut c_void,
                    &IID_ID3D12_GRAPHICS_COMMAND_LIST4,
                )
                .map_err(|hr| format!("ID3D12GraphicsCommandList4 unavailable (0x{hr:08x})"))?;

                let mut uav_barrier: d12::D3D12_RESOURCE_BARRIER = zeroed();
                uav_barrier.Type = d12::D3D12_RESOURCE_BARRIER_TYPE_UAV;
                uav_barrier.u.UAV_mut().pResource = null_mut();
                // Also order an uncompacted BLAS built in the preceding submit.
                (*list_ptr).ResourceBarrier(1, &uav_barrier);

                let tlas_desc = BuildAsDesc {
                    dest_as_data: tlas.gpu_va,
                    inputs: tlas_inputs,
                    source_as_data: 0,
                    scratch_as_data: scratch_gpu_va,
                };
                cmdlist4_build_as(list4, &tlas_desc);

                let mut final_barriers: [d12::D3D12_RESOURCE_BARRIER; 3] = zeroed();
                final_barriers[0].Type = d12::D3D12_RESOURCE_BARRIER_TYPE_UAV;
                final_barriers[0].u.UAV_mut().pResource = tlas.resource;
                for (b, res) in final_barriers[1..]
                    .iter_mut()
                    .zip([tris.resource, materials.resource])
                {
                    b.Type = d12::D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                    *b.u.Transition_mut() = d12::D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: res,
                        Subresource: d12::D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: d12::D3D12_RESOURCE_STATE_COPY_DEST,
                        StateAfter: d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    };
                }
                (*list_ptr).ResourceBarrier(3, final_barriers.as_ptr());

                com_release(list4);
                ring.retire(slot_idx, raw_queue, "DXR-AS")?;
                let build_fence = ring.current_fence();
                let compacted_source = match (compacted_from, compact_copy_fence) {
                    (Some(source), Some(copy_fence)) => Some((copy_fence, source)),
                    (None, None) => None,
                    _ => unreachable!("compacted BLAS source and copy fence must agree"),
                };

                // Static BLAS and TLAS builds have both consumed this scratch
                // allocation by build_fence. Retire it with staging rather than
                // keeping it resident for the tracer lifetime. The dynamic path
                // recreates a correctly-sized reusable buffer only when needed.
                if let Some((static_scratch_bytes, static_scratch)) = reusable_scratch.take() {
                    eprintln!(
                        "[MEM] DXR static scratch queued for release bytes={} fence={build_fence}",
                        static_scratch_bytes
                    );
                    staging.push(static_scratch);
                }

                Ok((
                    DxrScene {
                        tris,
                        materials,
                        _blas: blas_for_scene,
                        tlas,
                        tri_count,
                        opaque_tri_count,
                        mat_count,
                    },
                    staging,
                    build_fence,
                    compacted_source,
                ))
            }
        }

        fn cpu_handle(&self, slot: u32) -> d12::D3D12_CPU_DESCRIPTOR_HANDLE {
            let base = unsafe { (*self.desc_heap).GetCPUDescriptorHandleForHeapStart() };
            d12::D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: base.ptr + (slot as usize) * (self.desc_stride as usize),
            }
        }

        fn gpu_handle(&self, slot: u32) -> d12::D3D12_GPU_DESCRIPTOR_HANDLE {
            let base = unsafe { (*self.desc_heap).GetGPUDescriptorHandleForHeapStart() };
            d12::D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: base.ptr + (slot as u64) * (self.desc_stride as u64),
            }
        }

        /// Update only the changing TLAS SRV at descriptor slot 0.
        /// The static triangle/material SRVs at slots 1 and 2 are unchanged by actor updates.
        fn write_tlas_descriptor(&self) {
            unsafe {
                let active_tlas_va = self.dyn_active_tlas_va.unwrap_or(self.scene.tlas.gpu_va);
                let tlas_srv = RawSrvDesc {
                    format: DXGI_FORMAT_UNKNOWN,
                    view_dimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
                    shader4_component_mapping: 0x0000_1688,
                    u: [active_tlas_va, 0, 0],
                };
                (*(self.raw_device.as_mut_ptr() as *mut d12::ID3D12Device))
                    .CreateShaderResourceView(
                        null_mut(),
                        &tlas_srv as *const RawSrvDesc
                            as *const d12::D3D12_SHADER_RESOURCE_VIEW_DESC,
                        self.cpu_handle(0),
                    );
            }
        }

        fn write_scene_descriptors(&self) {
            self.write_tlas_descriptor();
            unsafe {
                let dev = self.raw_device.as_mut_ptr() as *mut d12::ID3D12Device;
                // Slot 1: tris StructuredBuffer SRV.
                let mut tri_srv: d12::D3D12_SHADER_RESOURCE_VIEW_DESC = zeroed();
                tri_srv.Format = DXGI_FORMAT_UNKNOWN;
                tri_srv.ViewDimension = d12::D3D12_SRV_DIMENSION_BUFFER;
                tri_srv.Shader4ComponentMapping = 0x0000_1688;
                *tri_srv.u.Buffer_mut() = d12::D3D12_BUFFER_SRV {
                    FirstElement: 0,
                    NumElements: self.scene.tri_count,
                    StructureByteStride: size_of::<RayTriangle>() as UINT,
                    Flags: d12::D3D12_BUFFER_SRV_FLAG_NONE,
                };
                (*dev).CreateShaderResourceView(
                    self.scene.tris.resource,
                    &tri_srv,
                    self.cpu_handle(1),
                );

                // Slot 2: materials StructuredBuffer SRV.
                let mut mat_srv: d12::D3D12_SHADER_RESOURCE_VIEW_DESC = zeroed();
                mat_srv.Format = DXGI_FORMAT_UNKNOWN;
                mat_srv.ViewDimension = d12::D3D12_SRV_DIMENSION_BUFFER;
                mat_srv.Shader4ComponentMapping = 0x0000_1688;
                *mat_srv.u.Buffer_mut() = d12::D3D12_BUFFER_SRV {
                    FirstElement: 0,
                    NumElements: self.scene.mat_count,
                    StructureByteStride: size_of::<RayMaterial>() as UINT,
                    Flags: d12::D3D12_BUFFER_SRV_FLAG_NONE,
                };
                (*dev).CreateShaderResourceView(
                    self.scene.materials.resource,
                    &mat_srv,
                    self.cpu_handle(2),
                );
            }
        }

        fn write_target_descriptors(&self) {
            unsafe {
                let dev = self.raw_device.as_mut_ptr() as *mut d12::ID3D12Device;
                // Slots 3..8: t3..t8 G-buffer, environment and full-res raster SRVs.
                let in_specs = [
                    (
                        self.targets.in_pos.resource.as_mut_ptr(),
                        DXGI_FORMAT_R32G32B32A32_FLOAT,
                    ),
                    (
                        self.targets.in_norm.resource.as_mut_ptr(),
                        DXGI_FORMAT_R16G16B16A16_FLOAT,
                    ),
                    (
                        self.targets.in_raster.resource.as_mut_ptr(),
                        DXGI_FORMAT_R16G16B16A16_FLOAT,
                    ),
                    (
                        self.targets.in_sky_env.resource.as_mut_ptr(),
                        DXGI_FORMAT_R16G16B16A16_FLOAT,
                    ),
                    (
                        self.targets.in_terrain_map.resource.as_mut_ptr(),
                        DXGI_FORMAT_R16G16B16A16_FLOAT,
                    ),
                    (
                        self.targets.in_screen_raster.resource.as_mut_ptr(),
                        DXGI_FORMAT_R16G16B16A16_FLOAT,
                    ),
                ];
                for (i, (res, fmt)) in in_specs.into_iter().enumerate() {
                    let mut srv: d12::D3D12_SHADER_RESOURCE_VIEW_DESC = zeroed();
                    srv.Format = fmt;
                    srv.ViewDimension = d12::D3D12_SRV_DIMENSION_TEXTURE2D;
                    srv.Shader4ComponentMapping = 0x0000_1688;
                    *srv.u.Texture2D_mut() = d12::D3D12_TEX2D_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        PlaneSlice: 0,
                        ResourceMinLODClamp: 0.0,
                    };
                    (*dev).CreateShaderResourceView(res, &srv, self.cpu_handle(3 + i as u32));
                }

                // Slots 9..13: u0..u4 output Texture2D UAVs.
                let mut uav: d12::D3D12_UNORDERED_ACCESS_VIEW_DESC = zeroed();
                uav.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
                uav.ViewDimension = d12::D3D12_UAV_DIMENSION_TEXTURE2D;
                let resources = [
                    self.targets.colour.resource.as_mut_ptr(),
                    self.targets.guide.resource.as_mut_ptr(),
                    self.targets.reflection.resource.as_mut_ptr(),
                    self.targets.normals.resource.as_mut_ptr(),
                    self.targets.albedo.resource.as_mut_ptr(),
                ];
                for (i, res) in resources.into_iter().enumerate() {
                    (*dev).CreateUnorderedAccessView(
                        res,
                        null_mut(),
                        &uav,
                        self.cpu_handle(9 + i as u32),
                    );
                }

                // Slot 14: u5 additive atomic radiance cache (`RWStructuredBuffer<uint4>`).
                let mut rc_uav: d12::D3D12_UNORDERED_ACCESS_VIEW_DESC = zeroed();
                rc_uav.Format = DXGI_FORMAT_UNKNOWN;
                rc_uav.ViewDimension = d12::D3D12_UAV_DIMENSION_BUFFER;
                *rc_uav.u.Buffer_mut() = d12::D3D12_BUFFER_UAV {
                    FirstElement: 0,
                    NumElements: RADIANCE_CACHE_CELLS,
                    StructureByteStride: 16,
                    CounterOffsetInBytes: 0,
                    Flags: d12::D3D12_BUFFER_UAV_FLAG_NONE,
                };
                (*dev).CreateUnorderedAccessView(
                    self.radiance_cache.resource,
                    null_mut(),
                    &rc_uav,
                    self.cpu_handle(14),
                );

                // Slot 15: u6 ReSTIR GI reservoirs (two pixel-sized frames, 64-byte records).
                let mut restir_uav: d12::D3D12_UNORDERED_ACCESS_VIEW_DESC = zeroed();
                restir_uav.Format = DXGI_FORMAT_UNKNOWN;
                restir_uav.ViewDimension = d12::D3D12_UAV_DIMENSION_BUFFER;
                *restir_uav.u.Buffer_mut() = d12::D3D12_BUFFER_UAV {
                    FirstElement: 0,
                    NumElements: if self.restir_reservoirs_enabled {
                        (self.targets.extent.0 as u64 * self.targets.extent.1 as u64 * 2) as u32
                    } else {
                        1
                    },
                    StructureByteStride: size_of::<RestirReservoir>() as UINT,
                    CounterOffsetInBytes: 0,
                    Flags: d12::D3D12_BUFFER_UAV_FLAG_NONE,
                };
                (*dev).CreateUnorderedAccessView(
                    self.restir_reservoirs.resource,
                    null_mut(),
                    &restir_uav,
                    self.cpu_handle(15),
                );
            }
        }

        /// Copy the wgpu-generated 1:1 depth-derived G-buffer planes into the
        /// shared DX12 input textures. Call on `encoder` and submit `encoder`
        /// to `queue` before calling [`Self::trace`].
        #[allow(clippy::too_many_arguments)]
        pub fn copy_gbuf_inputs(
            &mut self,
            encoder: &mut wgpu::CommandEncoder,
            src_pos: &wgpu::Texture,
            src_norm: &wgpu::Texture,
            src_raster: &wgpu::Texture,
            src_screen_raster: &wgpu::Texture,
            copy_screen_raster: bool,
            src_sky_env: &wgpu::Texture,
            copy_sky_env: bool,
            src_terrain_map: &wgpu::Texture,
            copy_terrain_map: bool,
        ) {
            let (tw, th) = self.targets.extent;
            // The shared state flag below means every imported input has been
            // put into COPY_DEST by wgpu at least once. Force the screen-raster
            // copy on the first call just like the sky and terrain inputs;
            // otherwise trace() would incorrectly transition this COMMON
            // resource from COPY_DEST even when reflections and GI start off.
            let force_screen = super::should_copy_dxr_input(
                self.targets.wgpu_tracked_copy_dst,
                copy_screen_raster,
            );
            let force_sky =
                super::should_copy_dxr_input(self.targets.wgpu_tracked_copy_dst, copy_sky_env);
            let force_terrain =
                super::should_copy_dxr_input(self.targets.wgpu_tracked_copy_dst, copy_terrain_map);
            let pairs = [
                (src_pos, &self.targets.in_pos.texture, tw, th, true),
                (src_norm, &self.targets.in_norm.texture, tw, th, true),
                (src_raster, &self.targets.in_raster.texture, tw, th, true),
                (
                    src_screen_raster,
                    &self.targets.in_screen_raster.texture,
                    self.targets.screen_extent.0,
                    self.targets.screen_extent.1,
                    force_screen,
                ),
                (
                    src_sky_env,
                    &self.targets.in_sky_env.texture,
                    SKY_ENV_WIDTH,
                    SKY_ENV_HEIGHT,
                    force_sky,
                ),
                (
                    src_terrain_map,
                    &self.targets.in_terrain_map.texture,
                    TERRAIN_MAP_SIZE,
                    TERRAIN_MAP_SIZE,
                    force_terrain,
                ),
            ];
            for (src, dst, mw, mh, should_copy) in pairs {
                if !should_copy {
                    continue;
                }
                let copy_extent = wgpu::Extent3d {
                    width: mw.min(src.width()).min(dst.width()),
                    height: mh.min(src.height()).min(dst.height()),
                    depth_or_array_layers: 1,
                };
                encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: src,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: dst,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    copy_extent,
                );
            }
            self.targets.wgpu_tracked_copy_dst = true;
        }

        fn gc_retired(&mut self) {
            // Opt #24: Skip DX12 ID3D12Fence::GetCompletedValue COM call when no retired resources exist.
            if self.retired_buffers.is_empty() && self.retired_scenes.is_empty() {
                return;
            }
            let done = self.ring.completed_fence();
            let freed_scratch = self
                .retired_buffers
                .iter()
                .filter(|(fence, _)| *fence <= done)
                .flat_map(|(_, buffers)| buffers.iter())
                .filter(|buffer| buffer.is_scratch)
                .map(|buffer| buffer.size)
                .sum::<u64>();
            let freed_compacted_blas = self
                .retired_buffers
                .iter()
                .filter(|(fence, _)| *fence <= done)
                .flat_map(|(_, buffers)| buffers.iter())
                .filter(|buffer| buffer.category == Category::Blas)
                .map(|buffer| buffer.size)
                .sum::<u64>();
            if freed_compacted_blas > 0 {
                eprintln!(
                    "[MEM] compacted_source_blas_freed={:.1} MiB fence={done}",
                    freed_compacted_blas as f64 / (1024.0 * 1024.0)
                );
            }
            // Drop completed-fence resources before reporting the released
            // bytes; no scratch allocation is freed while the GPU may use it.
            self.retired_buffers.retain(|(f, _)| *f > done);
            self.retired_scenes.retain(|(f, _)| *f > done);
            if freed_scratch > 0 {
                eprintln!(
                    "[MEM] scratch freed {:.1} MiB fence={done}",
                    freed_scratch as f64 / (1024.0 * 1024.0)
                );
            }
        }

        pub fn set_scene(&mut self, scene: &Arc<SceneGeometry>) -> Result<(), String> {
            self.gc_retired();
            // Harvest reuses Arc<SceneGeometry> for an unchanged resident snapshot.
            // Pointer identity is exact here (not a lossy content hash), and the
            // weak reference does not keep an obsolete CPU scene alive.
            if self
                .scene_source
                .upgrade()
                .is_some_and(|current| Arc::ptr_eq(&current, scene))
            {
                return Ok(());
            }
            let prev_fence = self.ring.current_fence();
            let (new_scene, staging, build_fence, compacted_source) = Self::build_scene(
                self.raw_device.as_mut_ptr() as *mut d12::ID3D12Device,
                self.device5,
                &mut self.ring,
                &self.raw_queue,
                scene,
                &mut self.reusable_scratch,
                &mut self.reusable_instance_desc,
            )?;
            let old_scene = std::mem::replace(&mut self.scene, new_scene);
            self.scene_source = Arc::downgrade(scene);
            self.retired_scenes.push((prev_fence, old_scene));
            self.retired_buffers.push((build_fence, staging));
            if let Some((copy_fence, source)) = compacted_source {
                self.retired_buffers.push((copy_fence, vec![source]));
            }
            self.has_dyn_instance = false;
            self.dyn_active_tlas_va = None;
            self.dyn_last_hash = 0;
            self.write_scene_descriptors();
            Ok(())
        }

        /// Feature #1: Stream posed dynamic character & Populator NPC triangles into a
        /// race-free 3-slot fast-build dynamic BLAS + 2-instance TLAS (`InstanceID = 1`)
        /// without rebuilding the static world BLAS or allocating per-frame D3D12 buffers.
        pub fn update_dynamic_character(&mut self, verts: &[[f32; 3]]) -> Result<(), String> {
            let tri_count = (verts.len() / 3) as u32;
            if tri_count == 0 {
                if self.has_dyn_instance {
                    self.has_dyn_instance = false;
                    self.dyn_active_tlas_va = None;
                    self.dyn_last_hash = 0;
                    self.write_tlas_descriptor();
                }
                return Ok(());
            }

            // Fast fingerprint of dynamic vertices: skip BLAS/TLAS rebuild if unchanged.
            let vcount = (tri_count * 3) as usize;
            let step = (vcount / 64).max(1);
            let mut h: u64 = (vcount as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let mut idx = 0usize;
            while idx < vcount {
                let v = verts[idx];
                h ^= (v[0].to_bits() as u64)
                    | ((v[1].to_bits() as u64) << 21)
                    | ((v[2].to_bits() as u64) << 42);
                h = h.rotate_left(13).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                idx += step;
            }
            if self.has_dyn_instance && h == self.dyn_last_hash {
                return Ok(());
            }

            let dev_ptr = self.raw_device.as_mut_ptr() as *mut d12::ID3D12Device;
            let s = self.dyn_slot;
            self.dyn_slot = (self.dyn_slot + 1) % 3;

            unsafe {
                self.gc_retired();
                let mut retired_now: Vec<RawBuffer> = Vec::new();
                if self.dyn_inst_desc[s].is_none() {
                    let mut buf = RawBuffer::create_with_category(
                        dev_ptr,
                        (size_of::<InstanceDesc>() * 2) as u64,
                        d12::D3D12_HEAP_TYPE_UPLOAD,
                        d12::D3D12_RESOURCE_FLAG_NONE,
                        d12::D3D12_RESOURCE_STATE_GENERIC_READ,
                        Category::Tlas,
                    )?;
                    buf.map_persistent()?;
                    self.dyn_inst_desc[s] = Some(buf);
                }

                let vbytes = (vcount * size_of::<[f32; 3]>()) as u64;
                if self.dyn_verts[s]
                    .as_ref()
                    .is_none_or(|(cap, _)| *cap < vbytes)
                {
                    if let Some((_, old)) = self.dyn_verts[s].take() {
                        dynamic_reallocated(DynamicBufferKind::Vertex);
                        retired_now.push(old);
                    }
                    // The character's vertex count is normally stable. Grow
                    // exactly when it changes instead of reserving 25% slack in
                    // each of the three upload buffers.
                    let cap = align256(vbytes.max(32 * 1024));
                    let mut buf = RawBuffer::create_with_category(
                        dev_ptr,
                        cap,
                        d12::D3D12_HEAP_TYPE_UPLOAD,
                        d12::D3D12_RESOURCE_FLAG_NONE,
                        d12::D3D12_RESOURCE_STATE_GENERIC_READ,
                        Category::Dynamic,
                    )?;
                    buf.map_persistent()?;
                    self.dyn_verts[s] = Some((cap, buf));
                }
                let vbuf = &self.dyn_verts[s]
                    .as_ref()
                    .ok_or("DXR dynamic vertex buffer missing")?
                    .1;
                vbuf.write_upload(bytemuck::cast_slice(&verts[..vcount]))?;

                let geom = GeometryDesc {
                    ty: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                    flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
                    triangles: GeometryTrianglesDesc {
                        transform3x4: 0,
                        index_format: DXGI_FORMAT_UNKNOWN,
                        vertex_format: DXGI_FORMAT_R32G32B32_FLOAT,
                        index_count: 0,
                        vertex_count: tri_count * 3,
                        index_buffer: 0,
                        vertex_buffer: GpuVaAndStride {
                            start_address: vbuf.gpu_va,
                            stride_in_bytes: size_of::<[f32; 3]>() as u64,
                        },
                    },
                };
                // Dynamic meshes keep a per-slot updateable BLAS. Refit the
                // existing structure instead of rebuilding its hierarchy every
                // animated frame; the three slots keep in-flight GPU reads isolated.
                let mut blas_inputs = BuildAsInputs {
                    ty: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE
                        | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD
                        | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_MINIMIZE_MEMORY,
                    num_descs: 1,
                    descs_layout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                    u: BuildInputsUnion {
                        p_geometry_descs: &geom as *const GeometryDesc,
                    },
                };
                let (blas_result_bytes, blas_scratch_bytes, blas_update_scratch_bytes) =
                    if let Some((cached_count, result, scratch, update_scratch)) =
                        self.dyn_blas_prebuild
                    {
                        if cached_count == tri_count {
                            (result, scratch, update_scratch)
                        } else {
                            let info = device5_get_prebuild_info(self.device5, &blas_inputs);
                            let values = (
                                info.result_data_max_size_in_bytes,
                                info.scratch_data_size_in_bytes,
                                info.update_scratch_data_size_in_bytes,
                            );
                            self.dyn_blas_prebuild =
                                Some((tri_count, values.0, values.1, values.2));
                            values
                        }
                    } else {
                        let info = device5_get_prebuild_info(self.device5, &blas_inputs);
                        let values = (
                            info.result_data_max_size_in_bytes,
                            info.scratch_data_size_in_bytes,
                            info.update_scratch_data_size_in_bytes,
                        );
                        self.dyn_blas_prebuild = Some((tri_count, values.0, values.1, values.2));
                        values
                    };
                if blas_result_bytes == 0 {
                    return Ok(());
                }
                let bsize = align256(blas_result_bytes);
                let update_blas = self.dyn_blas_vertex_counts[s] == tri_count
                    && self.dyn_blas[s]
                        .as_ref()
                        .is_some_and(|(cap, _)| *cap >= bsize)
                    && self.has_dyn_instance;
                if self.dyn_blas[s]
                    .as_ref()
                    .is_none_or(|(cap, _)| *cap < bsize)
                {
                    if let Some((_, old)) = self.dyn_blas[s].take() {
                        dynamic_reallocated(DynamicBufferKind::Blas);
                        retired_now.push(old);
                    }
                    // bsize is already aligned; avoid retaining unused growth slack.
                    let cap = bsize;
                    let buf = RawBuffer::create_with_category(
                        dev_ptr,
                        cap,
                        d12::D3D12_HEAP_TYPE_DEFAULT,
                        d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                        Category::Dynamic,
                    )?;
                    self.dyn_blas[s] = Some((cap, buf));
                }
                let blas_gpu_va = self.dyn_blas[s]
                    .as_ref()
                    .ok_or("DXR dynamic BLAS buffer missing")?
                    .1
                    .gpu_va;
                if update_blas {
                    blas_inputs.flags |=
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
                }
                let mut scratch_needed =
                    align256(blas_scratch_bytes.max(blas_update_scratch_bytes));

                let inst0 = InstanceDesc {
                    transform: [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                    ],
                    instance_id_and_mask: 0xffu32 << 24,
                    hit_group_and_flags: 0,
                    acceleration_structure: self.scene._blas.gpu_va,
                };
                let inst1 = InstanceDesc {
                    transform: [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                    ],
                    instance_id_and_mask: (0xffu32 << 24) | 1u32,
                    hit_group_and_flags: 0,
                    acceleration_structure: blas_gpu_va,
                };
                let insts = [inst0, inst1];
                let inst_bytes = std::slice::from_raw_parts(
                    insts.as_ptr() as *const u8,
                    size_of::<InstanceDesc>() * 2,
                );
                let inst_ref = self.dyn_inst_desc[s]
                    .as_ref()
                    .ok_or("DXR dynamic instance desc buffer missing")?;
                inst_ref.write_upload(inst_bytes)?;

                let mut tlas_inputs = BuildAsInputs {
                    ty: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE
                        | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD
                        | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_MINIMIZE_MEMORY,
                    num_descs: 2,
                    descs_layout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                    u: BuildInputsUnion {
                        instance_descs: inst_ref.gpu_va,
                    },
                };
                let (tlas_result_bytes, tlas_scratch_bytes, tlas_update_scratch_bytes) =
                    if let Some(cached) = self.dyn_tlas_prebuild {
                        cached
                    } else {
                        let info = device5_get_prebuild_info(self.device5, &tlas_inputs);
                        let values = (
                            info.result_data_max_size_in_bytes,
                            info.scratch_data_size_in_bytes,
                            info.update_scratch_data_size_in_bytes,
                        );
                        self.dyn_tlas_prebuild = Some(values);
                        values
                    };
                if tlas_result_bytes == 0 {
                    return Ok(());
                }
                scratch_needed =
                    scratch_needed.max(align256(tlas_scratch_bytes.max(tlas_update_scratch_bytes)));
                let scratch_before_bytes = self
                    .reusable_scratch
                    .as_ref()
                    .map(|(cap, _)| *cap)
                    .unwrap_or(0);
                if self
                    .reusable_scratch
                    .as_ref()
                    .is_none_or(|(cap, _)| *cap < scratch_needed)
                {
                    if let Some((_, old)) = self.reusable_scratch.take() {
                        retired_now.push(old);
                    }
                    // scratch_needed is already aligned to the DXR requirement.
                    let cap = scratch_needed;
                    let mut buf = RawBuffer::create_with_category(
                        dev_ptr,
                        cap,
                        d12::D3D12_HEAP_TYPE_DEFAULT,
                        d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        d12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        Category::Dynamic,
                    )?;
                    buf.is_scratch = true;
                    self.reusable_scratch = Some((cap, buf));
                }
                let scratch_after_bytes = self
                    .reusable_scratch
                    .as_ref()
                    .ok_or("DXR dynamic scratch buffer missing")?
                    .0;
                eprintln!(
                    "[MEM] DXR reusable_scratch dynamic before={:.1} MiB after={:.1} MiB required={:.1} MiB",
                    scratch_before_bytes as f64 / (1024.0 * 1024.0),
                    scratch_after_bytes as f64 / (1024.0 * 1024.0),
                    scratch_needed as f64 / (1024.0 * 1024.0),
                );
                let tsize = align256(tlas_result_bytes);
                let update_tlas = update_blas
                    && self.dyn_tlas[s]
                        .as_ref()
                        .is_some_and(|(cap, _)| *cap >= tsize)
                    && self.has_dyn_instance;
                if self.dyn_tlas[s]
                    .as_ref()
                    .is_none_or(|(cap, _)| *cap < tsize)
                {
                    if let Some((_, old)) = self.dyn_tlas[s].take() {
                        dynamic_reallocated(DynamicBufferKind::Tlas);
                        retired_now.push(old);
                    }
                    // tsize is already aligned; avoid retaining unused growth slack.
                    let cap = tsize;
                    let buf = RawBuffer::create_with_category(
                        dev_ptr,
                        cap,
                        d12::D3D12_HEAP_TYPE_DEFAULT,
                        d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
                        Category::Dynamic,
                    )?;
                    self.dyn_tlas[s] = Some((cap, buf));
                }
                let tlas_gpu_va = self.dyn_tlas[s]
                    .as_ref()
                    .ok_or("DXR dynamic TLAS buffer missing")?
                    .1
                    .gpu_va;
                if update_tlas {
                    tlas_inputs.flags |=
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
                }
                let scratch_va = self
                    .reusable_scratch
                    .as_ref()
                    .ok_or("DXR dynamic scratch buffer missing")?
                    .1
                    .gpu_va;

                let slot_idx = match self.ring.try_acquire("DXR-DynAS")? {
                    Some(index) => index,
                    None => {
                        // The dynamic character is optional for this frame.
                        // Keep the previous TLAS instance active rather than
                        // blocking the render thread on a busy DXR fence.
                        let fence = self.ring.current_fence();
                        if !retired_now.is_empty() {
                            self.retired_buffers.push((fence, retired_now));
                        }
                        return Ok(());
                    }
                };
                let list_ptr = self.ring.slot_mut(slot_idx).list.as_mut_ptr();
                let list4 = com_query_interface(
                    list_ptr as *mut c_void,
                    &IID_ID3D12_GRAPHICS_COMMAND_LIST4,
                )
                .map_err(|hr| format!("ID3D12GraphicsCommandList4 unavailable (0x{hr:08x})"))?;

                let blas_desc = BuildAsDesc {
                    dest_as_data: blas_gpu_va,
                    inputs: blas_inputs,
                    source_as_data: if update_blas { blas_gpu_va } else { 0 },
                    scratch_as_data: scratch_va,
                };
                cmdlist4_build_as(list4, &blas_desc);

                let mut uav_b: d12::D3D12_RESOURCE_BARRIER = zeroed();
                uav_b.Type = d12::D3D12_RESOURCE_BARRIER_TYPE_UAV;
                uav_b.u.UAV_mut().pResource = null_mut();
                (*list_ptr).ResourceBarrier(1, &uav_b);

                let tlas_desc = BuildAsDesc {
                    dest_as_data: tlas_gpu_va,
                    inputs: tlas_inputs,
                    source_as_data: if update_tlas { tlas_gpu_va } else { 0 },
                    scratch_as_data: scratch_va,
                };
                cmdlist4_build_as(list4, &tlas_desc);
                (*list_ptr).ResourceBarrier(1, &uav_b);

                com_release(list4);
                self.ring.retire(slot_idx, &self.raw_queue, "DXR-DynAS")?;
                let fence = self.ring.current_fence();
                if !retired_now.is_empty() {
                    self.retired_buffers.push((fence, retired_now));
                }
                self.has_dyn_instance = true;
                self.dyn_blas_vertex_counts[s] = tri_count;
                self.dyn_active_tlas_va = Some(tlas_gpu_va);
                self.dyn_last_hash = h;
                self.write_tlas_descriptor();
            }
            Ok(())
        }

        /// Invalidate temporal ReSTIR history when the renderer switches tracing backends.
        pub fn invalidate_restir_history(&mut self) {
            self.restir_history_valid = false;
        }

        pub fn resize(
            &mut self,
            device: &wgpu::Device,
            grid_extent: (u32, u32),
            render_extent: (u32, u32),
        ) -> Result<(), String> {
            let target = (grid_extent.0.max(1), grid_extent.1.max(1));
            let screen_target = (render_extent.0.max(1), render_extent.1.max(1));
            if self.targets.extent == target && self.targets.screen_extent == screen_target {
                return Ok(());
            }
            let grid_changed = self.targets.extent != target;
            self.ring.wait_idle();
            self.targets = DxrTargets::new(device, &self.raw_device, target, screen_target)?;
            if grid_changed {
                let reservoir_bytes = u64::from(target.0)
                    .saturating_mul(u64::from(target.1))
                    .saturating_mul(2)
                    .saturating_mul(size_of::<RestirReservoir>() as u64);
                self.restir_reservoirs_enabled = reservoir_bytes <= device.limits().max_buffer_size;
                self.restir_reservoirs = unsafe {
                    RawBuffer::create_with_category(
                        self.raw_device.as_mut_ptr() as *mut d12::ID3D12Device,
                        if self.restir_reservoirs_enabled {
                            reservoir_bytes.max(64)
                        } else {
                            64
                        },
                        d12::D3D12_HEAP_TYPE_DEFAULT,
                        d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        d12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        Category::RenderTarget,
                    )?
                };
            }
            self.restir_history_valid = false;
            self.write_target_descriptors();
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        pub fn trace(
            &mut self,
            encoder: &mut wgpu::CommandEncoder,
            params: &RayParams,
            grid_extent: (u32, u32),
            dst_colour: &wgpu::Texture,
            dst_guide: Option<&wgpu::Texture>,
            dst_reflection: &wgpu::Texture,
            dst_normals: &wgpu::Texture,
            dst_albedo: Option<&wgpu::Texture>,
        ) -> Result<(), String> {
            let (w, h) = (grid_extent.0.max(1), grid_extent.1.max(1));
            unsafe {
                self.gc_retired();
                let slot_idx = self.ring.acquire("DXR-Trace")?;
                let mut dxr_params = *params;
                dxr_params.fog[3] = self.scene.opaque_tri_count as f32;
                dxr_params.restir[0] = if self.restir_reservoirs_enabled {
                    1.0
                } else {
                    0.0
                };
                dxr_params.frame[3] = if self.restir_history_valid && params.frame[3] > 0.5 {
                    1.0
                } else {
                    0.0
                };
                self.cbvs[slot_idx].write_upload(bytemuck::bytes_of(&dxr_params))?;
                let list = self.ring.slot_mut(slot_idx).list.as_mut_ptr();

                let in_resources = [
                    self.targets.in_pos.resource.as_mut_ptr(),
                    self.targets.in_norm.resource.as_mut_ptr(),
                    self.targets.in_raster.resource.as_mut_ptr(),
                    self.targets.in_screen_raster.resource.as_mut_ptr(),
                    self.targets.in_sky_env.resource.as_mut_ptr(),
                    self.targets.in_terrain_map.resource.as_mut_ptr(),
                ];
                let in_wgpu_state = if self.targets.wgpu_tracked_copy_dst {
                    d12::D3D12_RESOURCE_STATE_COPY_DEST
                } else {
                    d12::D3D12_RESOURCE_STATE_COMMON
                };
                let resources = [
                    self.targets.colour.resource.as_mut_ptr(),
                    self.targets.guide.resource.as_mut_ptr(),
                    self.targets.reflection.resource.as_mut_ptr(),
                    self.targets.normals.resource.as_mut_ptr(),
                    self.targets.albedo.resource.as_mut_ptr(),
                ];
                // Boost #10: Only transition output UAV planes that will actually be copied
                // back to wgpu; unused planes stay in COMMON/UAV without barrier flushes.
                let out_used = [true, dst_guide.is_some(), true, true, dst_albedo.is_some()];
                let mut pre_barriers: [d12::D3D12_RESOURCE_BARRIER; 12] = zeroed();
                let mut pre_count = 0usize;
                for res in in_resources {
                    let b = &mut pre_barriers[pre_count];
                    b.Type = d12::D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                    *b.u.Transition_mut() = d12::D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: res,
                        Subresource: d12::D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: in_wgpu_state,
                        StateAfter: d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    };
                    pre_count += 1;
                }
                for i in 0..5 {
                    if self.targets.uav_resident[i] {
                        continue;
                    }
                    let b = &mut pre_barriers[pre_count];
                    b.Type = d12::D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                    *b.u.Transition_mut() = d12::D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: resources[i],
                        Subresource: d12::D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: if self.targets.wgpu_tracked_copy_src[i] {
                            d12::D3D12_RESOURCE_STATE_COPY_SOURCE
                        } else {
                            d12::D3D12_RESOURCE_STATE_COMMON
                        },
                        StateAfter: d12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    };
                    self.targets.uav_resident[i] = true;
                    pre_count += 1;
                }
                // Order the previous frame's UAV writes before the next dispatch
                // reads the previous parity and overwrites the current one.
                let reservoir_barrier = &mut pre_barriers[pre_count];
                reservoir_barrier.Type = d12::D3D12_RESOURCE_BARRIER_TYPE_UAV;
                *reservoir_barrier.u.UAV_mut() = d12::D3D12_RESOURCE_UAV_BARRIER {
                    pResource: self.restir_reservoirs.resource,
                };
                pre_count += 1;
                (*list).ResourceBarrier(pre_count as UINT, pre_barriers.as_ptr());

                let mut heaps = [self.desc_heap];
                (*list).SetDescriptorHeaps(1, heaps.as_mut_ptr());
                (*list).SetComputeRootSignature(self.root_sig);
                (*list).SetPipelineState(self.pso);
                (*list).SetComputeRootConstantBufferView(0, self.cbvs[slot_idx].gpu_va);
                (*list).SetComputeRootDescriptorTable(1, self.gpu_handle(0));
                (*list).SetComputeRootDescriptorTable(2, self.gpu_handle(9));
                (*list).Dispatch(w.div_ceil(8), h.div_ceil(8), 1); // Opt #13: 8x8 threadgroup

                let mut post_barriers: [d12::D3D12_RESOURCE_BARRIER; 11] = zeroed();
                let mut post_count = 0usize;
                for res in in_resources {
                    let b = &mut post_barriers[post_count];
                    b.Type = d12::D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                    *b.u.Transition_mut() = d12::D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: res,
                        Subresource: d12::D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        StateAfter: in_wgpu_state,
                    };
                    post_count += 1;
                }
                for i in 0..5 {
                    if !out_used[i] {
                        // Leave unused plane in UNORDERED_ACCESS so future frames skip
                        // both pre- and post-barriers until a mode toggle copies it.
                        continue;
                    }
                    let b = &mut post_barriers[post_count];
                    b.Type = d12::D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                    *b.u.Transition_mut() = d12::D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: resources[i],
                        Subresource: d12::D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: d12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        // Return to whatever state wgpu's DX12 tracker expects:
                        // COMMON until wgpu has copied from this target once,
                        // COPY_SOURCE thereafter.
                        StateAfter: if self.targets.wgpu_tracked_copy_src[i] {
                            d12::D3D12_RESOURCE_STATE_COPY_SOURCE
                        } else {
                            d12::D3D12_RESOURCE_STATE_COMMON
                        },
                    };
                    self.targets.uav_resident[i] = false;
                    post_count += 1;
                }
                (*list).ResourceBarrier(post_count as UINT, post_barriers.as_ptr());

                self.ring.retire(slot_idx, &self.raw_queue, "DXR-Trace")?;
            }
            self.restir_history_valid = self.restir_reservoirs_enabled;

            let copy_extent = wgpu::Extent3d {
                width: w.min(self.targets.extent.0).min(dst_colour.width()),
                height: h.min(self.targets.extent.1).min(dst_colour.height()),
                depth_or_array_layers: 1,
            };
            // Copy only the planes the active denoiser/reconstructor consumes,
            // marking each copied plane as tracked in COPY_SOURCE by wgpu.
            let pairs = [
                (&self.targets.colour.texture, Some(dst_colour)),
                (&self.targets.guide.texture, dst_guide),
                (&self.targets.reflection.texture, Some(dst_reflection)),
                (&self.targets.normals.texture, Some(dst_normals)),
                (&self.targets.albedo.texture, dst_albedo),
            ];
            for (idx, (src, dst_opt)) in pairs.into_iter().enumerate() {
                let Some(dst) = dst_opt else { continue };
                self.targets.wgpu_tracked_copy_src[idx] = true;
                encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: src,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: dst,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    copy_extent,
                );
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod input_state_tracking_tests {
    use super::should_copy_dxr_input;

    #[test]
    fn every_imported_input_is_initialized_before_shared_copy_state_is_set() {
        // Screen raster can be unused on the first frame when both reflections
        // and GI are disabled, but trace() still transitions all six inputs.
        assert!(should_copy_dxr_input(false, false));
        assert!(should_copy_dxr_input(false, true));
    }

    #[test]
    fn optional_input_copy_can_be_skipped_after_it_has_a_tracked_state() {
        assert!(!should_copy_dxr_input(true, false));
        assert!(should_copy_dxr_input(true, true));
    }
}

#[cfg(test)]
mod dxr_pso_cache_tests {
    use super::{decode_dxr_pso_cache, dxr_pso_cache_key, encode_dxr_pso_cache};

    #[test]
    fn pipeline_library_envelope_binds_blob_to_adapter_and_driver() {
        let luid = [1, 2, 3, 4, 5, 6, 7, 8];
        let encoded =
            super::encode_pipeline_library(luid, 0x1234, b"serialized d3d12 library").unwrap();
        assert_eq!(
            super::decode_pipeline_library(luid, 0x1234, &encoded),
            Some(&b"serialized d3d12 library"[..])
        );
        assert!(super::decode_pipeline_library([0; 8], 0x1234, &encoded).is_none());
        assert!(super::decode_pipeline_library(luid, 0x5678, &encoded).is_none());
        assert!(super::decode_pipeline_library(luid, 0x1234, &encoded[..35]).is_none());
        let mut corrupt = encoded;
        corrupt[8] ^= 0xff;
        assert!(super::decode_pipeline_library(luid, 0x1234, &corrupt).is_none());
    }

    #[test]
    fn cached_pso_round_trips_and_is_bound_to_its_key() {
        let key = dxr_pso_cache_key(
            b"shader-source",
            b"shader-bytecode",
            b"root-signature",
            [1, 2, 3, 4, 5, 6, 7, 8],
            0x1234_5678,
        );
        let encoded = encode_dxr_pso_cache(key, b"driver-pso").unwrap();
        assert_eq!(
            decode_dxr_pso_cache(key, &encoded),
            Some(&b"driver-pso"[..])
        );
        assert_eq!(decode_dxr_pso_cache(key.wrapping_add(1), &encoded), None);
    }

    #[test]
    fn cached_pso_rejects_corrupt_headers_and_payload_lengths() {
        let encoded = encode_dxr_pso_cache(7, b"driver-pso").unwrap();
        let mut bad_magic = encoded.clone();
        bad_magic[0] ^= 0xff;
        assert_eq!(decode_dxr_pso_cache(7, &bad_magic), None);
        let mut bad_length = encoded;
        bad_length[20..28].copy_from_slice(&u64::MAX.to_le_bytes());
        assert_eq!(decode_dxr_pso_cache(7, &bad_length), None);
    }

    #[test]
    fn cached_pso_key_changes_with_shader_root_signature_or_adapter() {
        let base = dxr_pso_cache_key(b"source", b"shader", b"root", [0; 8], 1);
        assert_ne!(
            base,
            dxr_pso_cache_key(b"source2", b"shader", b"root", [0; 8], 1)
        );
        assert_ne!(
            base,
            dxr_pso_cache_key(b"source", b"shader2", b"root", [0; 8], 1)
        );
        assert_ne!(
            base,
            dxr_pso_cache_key(b"source", b"shader", b"root2", [0; 8], 1)
        );
        assert_ne!(
            base,
            dxr_pso_cache_key(b"source", b"shader", b"root", [1; 8], 1)
        );
        assert_ne!(
            base,
            dxr_pso_cache_key(b"source", b"shader", b"root", [0; 8], 2)
        );
    }
}

#[cfg(test)]
mod pipeline_library_policy_tests {
    use super::pipeline_library_enabled_for_setting;

    #[test]
    fn persistent_d3d12_pipeline_library_is_disabled_by_default() {
        assert!(!pipeline_library_enabled_for_setting(None));
        assert!(pipeline_library_enabled_for_setting(Some("1")));
        assert!(pipeline_library_enabled_for_setting(Some("true")));
        assert!(pipeline_library_enabled_for_setting(Some("ON")));
    }

    #[test]
    fn pipeline_library_is_disabled_unless_explicitly_opted_in() {
        assert!(!pipeline_library_enabled_for_setting(Some("0")));
        assert!(!pipeline_library_enabled_for_setting(Some("false")));
        assert!(!pipeline_library_enabled_for_setting(Some("OFF")));
        assert!(!pipeline_library_enabled_for_setting(Some("yes")));
    }
}
