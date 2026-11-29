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

const NAMES: [&str; 7] = ["scenery_atlas", "model_texture", "blas", "tlas", "render_target", "dynamic", "other"];
static COUNTERS: [AtomicU64; 7] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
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

pub fn report(label: &str) {
    use std::fmt::Write as _;
    let mut total = 0u64;
    let mut fields = String::with_capacity(192);
    for (i, c) in COUNTERS.iter().enumerate() {
        let bytes = c.load(Ordering::Relaxed);
        total = total.saturating_add(bytes);
        let _ = write!(fields, " {}={:.1}", NAMES[i], bytes as f64 / (1024.0 * 1024.0));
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
            eprintln!("[MEM] DXGI adapter LUID unavailable; process memory reporting remains active");
            return Self { adapter: null_mut(), last: None };
        };

        unsafe {
            let mut factory: *mut IDXGIFactory1 = null_mut();
            let hr = CreateDXGIFactory1(&IID_IDXGIFactory1, &mut factory as *mut _ as *mut *mut _);
            if hr < 0 || factory.is_null() {
                return Self { adapter: null_mut(), last: None };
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
            Self { adapter: found, last: None }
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
                    0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info,
                ) >= 0 {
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
    fn allocation_add_sub_balances() {
        let before = COUNTERS[Category::Other as usize].load(Ordering::Relaxed);
        {
            let allocation = Allocation::new(Category::Other, 123_456);
            assert_eq!(allocation.bytes(), 123_456);
        }
        assert_eq!(COUNTERS[Category::Other as usize].load(Ordering::Relaxed), before);
    }
}
