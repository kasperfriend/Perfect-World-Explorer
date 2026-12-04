//! Lightweight GPU allocation counters and Windows process/adapter memory telemetry.
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(usize)]
pub enum Category {
    ScenerAtlas = 0,
    ModelTexture = 1,
    Blas = 2,
    Tlas = 3,
    RenderTarget = 4,
    Dynamic = 5,
    Other = 6,
}

const NAMES: [&str; 7] = [
    "scenery_atlas",
    "model_texture",
    "blas",
    "tlas",
    "render_target",
    "dynamic",
    "other",
];
static COUNTERS: [AtomicU64; 7] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static DYNAMIC_REALLOCS: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

#[derive(Clone, Copy, Debug)]
pub enum DynamicBufferKind {
    Vertex = 0,
    Blas = 1,
    Tlas = 2,
}

pub fn add(category: Category, bytes: u64) {
    COUNTERS[category as usize].fetch_add(bytes, Ordering::Relaxed);
}

pub fn sub(category: Category, bytes: u64) {
    if let Ok(previous) =
        COUNTERS[category as usize].fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
            Some(n.saturating_sub(bytes))
        })
    {
        if previous < bytes {
            eprintln!(
                "[MEM] counter-underflow category={} previous={} subtract={}",
                NAMES[category as usize], previous, bytes
            );
        }
    }
}

pub struct Allocation {
    category: Category,
    bytes: u64,
}

impl Allocation {
    pub fn new(category: Category, bytes: u64) -> Self {
        add(category, bytes);
        Self { category, bytes }
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        sub(self.category, self.bytes);
    }
}

/// GPU buffer wrapper whose allocation counter follows the wgpu buffer lifetime.
pub struct TrackedGpuBuffer {
    buffer: wgpu::Buffer,
    _allocation: Allocation,
}

impl TrackedGpuBuffer {
    pub fn new(buffer: wgpu::Buffer, category: Category) -> Self {
        let bytes = buffer.size();
        Self {
            buffer,
            _allocation: Allocation::new(category, bytes),
        }
    }
}

impl std::ops::Deref for TrackedGpuBuffer {
    type Target = wgpu::Buffer;

    fn deref(&self) -> &Self::Target {
        &self.buffer
    }
}

/// GPU texture wrapper whose allocation counter follows the wgpu texture lifetime.
pub struct TrackedGpuTexture {
    texture: wgpu::Texture,
    _allocation: Allocation,
}

impl TrackedGpuTexture {
    pub fn new(texture: wgpu::Texture, category: Category, bytes: u64) -> Self {
        Self {
            texture,
            _allocation: Allocation::new(category, bytes),
        }
    }

    pub fn estimated(texture: wgpu::Texture, category: Category) -> Self {
        let extent = texture.size();
        let bytes = texture_allocation_bytes(
            texture.format(),
            extent.width,
            extent.height,
            extent.depth_or_array_layers,
            texture.mip_level_count(),
            texture.sample_count(),
        );
        Self::new(texture, category, bytes)
    }
}

impl std::ops::Deref for TrackedGpuTexture {
    type Target = wgpu::Texture;

    fn deref(&self) -> &Self::Target {
        &self.texture
    }
}

/// Estimates the committed storage for a 2D/array texture, including all mip levels.
pub fn texture_allocation_bytes(
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    layers: u32,
    mip_levels: u32,
    samples: u32,
) -> u64 {
    let (block_width, block_height, block_bytes) = match format {
        wgpu::TextureFormat::Bc1RgbaUnorm
        | wgpu::TextureFormat::Bc1RgbaUnormSrgb
        | wgpu::TextureFormat::Bc4RUnorm
        | wgpu::TextureFormat::Bc4RSnorm => (4u32, 4u32, 8u64),
        wgpu::TextureFormat::Bc2RgbaUnorm
        | wgpu::TextureFormat::Bc2RgbaUnormSrgb
        | wgpu::TextureFormat::Bc3RgbaUnorm
        | wgpu::TextureFormat::Bc3RgbaUnormSrgb
        | wgpu::TextureFormat::Bc5RgUnorm
        | wgpu::TextureFormat::Bc5RgSnorm
        | wgpu::TextureFormat::Bc6hRgbUfloat
        | wgpu::TextureFormat::Bc6hRgbFloat
        | wgpu::TextureFormat::Bc7RgbaUnorm
        | wgpu::TextureFormat::Bc7RgbaUnormSrgb => (4, 4, 16),
        _ => {
            let bytes_per_pixel = match format {
                wgpu::TextureFormat::R8Unorm
                | wgpu::TextureFormat::R8Snorm
                | wgpu::TextureFormat::R8Uint
                | wgpu::TextureFormat::R8Sint => 1u64,
                wgpu::TextureFormat::R16Uint
                | wgpu::TextureFormat::R16Sint
                | wgpu::TextureFormat::R16Float
                | wgpu::TextureFormat::Rg8Unorm
                | wgpu::TextureFormat::Rg8Snorm
                | wgpu::TextureFormat::Rg8Uint
                | wgpu::TextureFormat::Rg8Sint => 2,
                wgpu::TextureFormat::Rg16Uint
                | wgpu::TextureFormat::Rg16Sint
                | wgpu::TextureFormat::Rg16Float
                | wgpu::TextureFormat::R32Uint
                | wgpu::TextureFormat::R32Sint
                | wgpu::TextureFormat::R32Float
                | wgpu::TextureFormat::Depth32Float
                | wgpu::TextureFormat::Depth24Plus
                | wgpu::TextureFormat::Depth24PlusStencil8
                | wgpu::TextureFormat::Rgba8Unorm
                | wgpu::TextureFormat::Rgba8UnormSrgb
                | wgpu::TextureFormat::Rgba8Snorm
                | wgpu::TextureFormat::Rgba8Uint
                | wgpu::TextureFormat::Rgba8Sint
                | wgpu::TextureFormat::Bgra8Unorm
                | wgpu::TextureFormat::Bgra8UnormSrgb
                | wgpu::TextureFormat::Rgb10a2Unorm
                | wgpu::TextureFormat::Rg11b10Float => 4,
                wgpu::TextureFormat::Rg32Uint
                | wgpu::TextureFormat::Rg32Sint
                | wgpu::TextureFormat::Rg32Float
                | wgpu::TextureFormat::Rgba16Uint
                | wgpu::TextureFormat::Rgba16Sint
                | wgpu::TextureFormat::Rgba16Float
                | wgpu::TextureFormat::Rgba16Unorm
                | wgpu::TextureFormat::Rgba16Snorm => 8,
                wgpu::TextureFormat::Rgba32Uint
                | wgpu::TextureFormat::Rgba32Sint
                | wgpu::TextureFormat::Rgba32Float => 16,
                wgpu::TextureFormat::Depth32FloatStencil8 => 8,
                _ => 4,
            };
            (1, 1, bytes_per_pixel)
        }
    };

    let mut total = 0u64;
    let mut mip_width = width.max(1);
    let mut mip_height = height.max(1);
    for _ in 0..mip_levels.max(1) {
        let blocks_x = mip_width.div_ceil(block_width);
        let blocks_y = mip_height.div_ceil(block_height);
        total = total.saturating_add(
            u64::from(blocks_x)
                .saturating_mul(u64::from(blocks_y))
                .saturating_mul(block_bytes)
                .saturating_mul(u64::from(layers.max(1)))
                .saturating_mul(u64::from(samples.max(1))),
        );
        mip_width = (mip_width / 2).max(1);
        mip_height = (mip_height / 2).max(1);
    }
    total
}

/// Process CPU use over the last sample interval. Core equivalents are
/// process CPU-seconds per wall-second; system_percent is normalised across
/// the logical processors available to this process.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProcessCpuSample {
    pub core_equivalents: f64,
    pub system_percent: f64,
}

/// Pure CPU counter conversion, in Windows FILETIME 100 ns units.
pub fn process_cpu_sample(
    cpu_delta_100ns: u64,
    elapsed: std::time::Duration,
    logical_processors: usize,
) -> Option<ProcessCpuSample> {
    let wall_seconds = elapsed.as_secs_f64();
    if wall_seconds <= 0.0 || logical_processors == 0 {
        return None;
    }
    let core_equivalents = (cpu_delta_100ns as f64 / 10_000_000.0) / wall_seconds;
    if !core_equivalents.is_finite() {
        return None;
    }
    Some(ProcessCpuSample {
        core_equivalents,
        system_percent: core_equivalents / logical_processors as f64 * 100.0,
    })
}

/// Low-frequency, process-wide CPU sampler. The caller decides when to sample;
/// the Timing channel uses it once per second so no per-frame clocks or FFI run
/// when diagnostics are disabled.
#[cfg(windows)]
pub struct ProcessCpuSampler {
    last_cpu_100ns: Option<u64>,
    last_sample: Option<std::time::Instant>,
    logical_processors: usize,
}

#[cfg(windows)]
impl ProcessCpuSampler {
    pub fn new() -> Self {
        Self {
            last_cpu_100ns: None,
            last_sample: None,
            logical_processors: std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1),
        }
    }

    pub fn reset(&mut self) {
        self.last_cpu_100ns = None;
        self.last_sample = None;
    }

    pub fn sample(&mut self) -> Option<ProcessCpuSample> {
        use winapi::um::processthreadsapi::{GetCurrentProcess, GetProcessTimes};

        // Let the API infer FILETIME from its pointer parameters, avoiding a
        // second Windows type surface in this otherwise platform-neutral file.
        let mut creation = unsafe { std::mem::zeroed() };
        let mut exit = unsafe { std::mem::zeroed() };
        let mut kernel = unsafe { std::mem::zeroed() };
        let mut user = unsafe { std::mem::zeroed() };
        let ok = unsafe {
            GetProcessTimes(
                GetCurrentProcess(),
                &mut creation,
                &mut exit,
                &mut kernel,
                &mut user,
            )
        };
        if ok == 0 {
            return None;
        }

        let ticks = |time: &winapi::shared::minwindef::FILETIME| {
            (u64::from(time.dwHighDateTime) << 32) | u64::from(time.dwLowDateTime)
        };
        let total = ticks(&kernel).saturating_add(ticks(&user));
        let now = std::time::Instant::now();
        let previous_total = self.last_cpu_100ns.replace(total);
        let previous_at = self.last_sample.replace(now);
        let (Some(previous_total), Some(previous_at)) = (previous_total, previous_at) else {
            return None;
        };
        process_cpu_sample(
            total.saturating_sub(previous_total),
            now.duration_since(previous_at),
            self.logical_processors,
        )
    }
}

#[cfg(not(windows))]
pub struct ProcessCpuSampler;

#[cfg(not(windows))]
impl ProcessCpuSampler {
    pub fn new() -> Self {
        Self
    }

    pub fn reset(&mut self) {}

    pub fn sample(&mut self) -> Option<ProcessCpuSample> {
        None
    }
}

pub fn report(label: &str) {
    let mut total = 0u64;
    let mut fields = String::with_capacity(192);
    for (i, c) in COUNTERS.iter().enumerate() {
        let bytes = c.load(Ordering::Relaxed);
        total = total.saturating_add(bytes);
        fields.push_str(&format!(
            " {}={:.1}",
            NAMES[i],
            bytes as f64 / (1024.0 * 1024.0)
        ));
    }
    eprintln!(
        "[MEM] {label}{} total={:.1} MiB",
        fields,
        total as f64 / (1024.0 * 1024.0)
    );
}

pub fn dynamic_reallocated(kind: DynamicBufferKind) {
    DYNAMIC_REALLOCS[kind as usize].fetch_add(1, Ordering::Relaxed);
}

pub fn report_dynamic_reallocations() {
    eprintln!(
        "[MEM] dynamic_realloc vertex={} blas={} tlas={}",
        DYNAMIC_REALLOCS[0].load(Ordering::Relaxed),
        DYNAMIC_REALLOCS[1].load(Ordering::Relaxed),
        DYNAMIC_REALLOCS[2].load(Ordering::Relaxed)
    );
}

#[cfg(windows)]
pub struct DxgiMemoryMonitor {
    adapter: *mut winapi::shared::dxgi1_4::IDXGIAdapter3,
    last: Option<(Option<u64>, Option<u64>, u64, u64)>,
}

#[cfg(windows)]
impl DxgiMemoryMonitor {
    pub fn new(adapter_luid: Option<(u32, i32)>) -> Self {
        use std::ptr::null_mut;
        use winapi::shared::dxgi::{
            CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory1, IID_IDXGIFactory1, DXGI_ADAPTER_DESC1,
        };
        use winapi::shared::dxgi1_4::{IDXGIAdapter3, IID_IDXGIAdapter3};
        use winapi::shared::winerror::DXGI_ERROR_NOT_FOUND;

        let Some((wanted_low, wanted_high)) = adapter_luid else {
            eprintln!(
                "[MEM] DXGI adapter LUID unavailable; process memory reporting remains active"
            );
            return Self {
                adapter: null_mut(),
                last: None,
            };
        };

        unsafe {
            let mut factory: *mut IDXGIFactory1 = null_mut();
            let hr = CreateDXGIFactory1(&IID_IDXGIFactory1, &mut factory as *mut _ as *mut *mut _);
            if hr < 0 || factory.is_null() {
                return Self {
                    adapter: null_mut(),
                    last: None,
                };
            }

            let mut found: *mut IDXGIAdapter3 = null_mut();
            for index in 0..32u32 {
                let mut adapter1: *mut IDXGIAdapter1 = null_mut();
                let hr = (*factory).EnumAdapters1(index, &mut adapter1);
                if hr == DXGI_ERROR_NOT_FOUND || adapter1.is_null() {
                    break;
                }
                if hr < 0 {
                    continue;
                }

                let mut desc: DXGI_ADAPTER_DESC1 = std::mem::zeroed();
                let matches = (*adapter1).GetDesc1(&mut desc) >= 0
                    && desc.AdapterLuid.LowPart == wanted_low
                    && desc.AdapterLuid.HighPart == wanted_high;
                if matches {
                    let hr = (*adapter1)
                        .QueryInterface(&IID_IDXGIAdapter3, &mut found as *mut _ as *mut *mut _);
                    if hr < 0 {
                        found = null_mut();
                    }
                }
                (*adapter1).Release();
                if !found.is_null() {
                    break;
                }
            }
            (*factory).Release();

            if found.is_null() {
                eprintln!("[MEM] DXGI adapter matching active D3D12 LUID was not found");
            }
            Self {
                adapter: found,
                last: None,
            }
        }
    }

    /// Refreshes the local DXGI segment and process counters; call once per second.
    pub fn sample(&mut self) {
        use winapi::shared::dxgi1_4::{
            DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO,
        };

        let (usage, budget) = unsafe {
            if self.adapter.is_null() {
                (None, None)
            } else {
                let mut info: DXGI_QUERY_VIDEO_MEMORY_INFO = std::mem::zeroed();
                if (*self.adapter).QueryVideoMemoryInfo(
                    0,
                    DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
                    &mut info,
                ) >= 0
                {
                    (Some(info.CurrentUsage), Some(info.Budget))
                } else {
                    (None, None)
                }
            }
        };
        let (working_set, private_bytes) = unsafe { process_memory() };
        self.last = Some((usage, budget, working_set, private_bytes));
    }

    pub fn log(&self, label: &str) {
        let Some((usage, budget, working_set, private_bytes)) = self.last else {
            eprintln!("[MEM] {label} DXGI/process memory not sampled");
            return;
        };
        let mib = 1024.0 * 1024.0;
        match (usage, budget) {
            (Some(usage), Some(budget)) => eprintln!(
                "[MEM] {label} dxgi_local_usage={:.1} MiB dxgi_local_budget={:.1} MiB working_set={:.1} MiB private_bytes={:.1} MiB",
                usage as f64 / mib, budget as f64 / mib,
                working_set as f64 / mib, private_bytes as f64 / mib,
            ),
            _ => eprintln!(
                "[MEM] {label} dxgi_local_usage=unavailable dxgi_local_budget=unavailable working_set={:.1} MiB private_bytes={:.1} MiB",
                working_set as f64 / mib, private_bytes as f64 / mib,
            ),
        }
    }
}

#[cfg(windows)]
unsafe fn process_memory() -> (u64, u64) {
    use winapi::um::{
        processthreadsapi::GetCurrentProcess,
        psapi::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX},
    };

    let mut counters: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
    counters.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    if GetProcessMemoryInfo(
        GetCurrentProcess(),
        &mut counters as *mut _ as *mut PROCESS_MEMORY_COUNTERS,
        counters.cb,
    ) != 0
    {
        (counters.WorkingSetSize as u64, counters.PrivateUsage as u64)
    } else {
        (0, 0)
    }
}

#[cfg(windows)]
impl Drop for DxgiMemoryMonitor {
    fn drop(&mut self) {
        unsafe {
            if !self.adapter.is_null() {
                (*self.adapter).Release();
                self.adapter = std::ptr::null_mut();
            }
        }
    }
}

#[cfg(not(windows))]
pub struct DxgiMemoryMonitor;

#[cfg(not(windows))]
impl DxgiMemoryMonitor {
    pub fn new(_adapter_luid: Option<(u32, i32)>) -> Self {
        Self
    }

    pub fn sample(&mut self) {}

    pub fn log(&self, _label: &str) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn process_cpu_is_reported_as_core_equivalents_and_machine_percent() {
        let sample = process_cpu_sample(
            5_000_000,
            std::time::Duration::from_secs(2),
            8,
        )
        .unwrap();
        assert!((sample.core_equivalents - 0.25).abs() < 1e-9);
        assert!((sample.system_percent - 3.125).abs() < 1e-9);
        assert!(process_cpu_sample(1, std::time::Duration::ZERO, 8).is_none());
        assert!(process_cpu_sample(1, std::time::Duration::from_secs(1), 0).is_none());
    }


    #[test]
    fn allocation_add_sub_balances() {
        let before = COUNTERS[Category::Other as usize].load(Ordering::Relaxed);
        {
            let allocation = Allocation::new(Category::Other, 123_456);
            assert_eq!(allocation.bytes(), 123_456);
        }
        assert_eq!(
            COUNTERS[Category::Other as usize].load(Ordering::Relaxed),
            before
        );
    }

    #[test]
    fn texture_size_estimate_counts_mips_and_bc_blocks() {
        assert_eq!(
            texture_allocation_bytes(wgpu::TextureFormat::Rgba8Unorm, 4, 4, 1, 3, 1),
            84
        );
        assert_eq!(
            texture_allocation_bytes(wgpu::TextureFormat::Bc1RgbaUnorm, 4, 4, 1, 1, 1),
            8
        );
        assert_eq!(
            texture_allocation_bytes(wgpu::TextureFormat::Bc3RgbaUnorm, 4, 4, 1, 1, 1),
            16
        );
    }
}
