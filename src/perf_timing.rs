//! Low-cost per-frame render-work counters, emitted with the TimingFrame ledger.
//! Counters aggregate only while TimingFrame diagnostics are enabled.

use std::sync::atomic::{AtomicU64, Ordering};

static FRAMES: AtomicU64 = AtomicU64::new(0);
static TERRAIN_DRAWS: AtomicU64 = AtomicU64::new(0);
static EFFECT_QUADS: AtomicU64 = AtomicU64::new(0);
static OWNER_WORK_ITEMS: AtomicU64 = AtomicU64::new(0);
static OWNER_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static SCENERY_BUNDLE_RECORDS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn enabled() -> bool {
    crate::diagnostics::enabled(crate::diagnostics::Channel::TimingFrame)
}

#[inline]
pub(crate) fn frame() {
    if enabled() {
        FRAMES.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn terrain_draw_calls(count: u64) {
    if enabled() && count != 0 {
        TERRAIN_DRAWS.fetch_add(count, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn effect_quads(count: u64) {
    if enabled() {
        EFFECT_QUADS.fetch_add(count, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn owner_dispatch(work_items: u64) {
    if enabled() {
        OWNER_DISPATCHES.fetch_add(1, Ordering::Relaxed);
        OWNER_WORK_ITEMS.fetch_add(work_items, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn scenery_bundle_record() {
    if enabled() {
        SCENERY_BUNDLE_RECORDS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Emit interval averages and reset. Called by the existing one-second TimingFrame ledger.
pub(crate) fn report_interval() {
    if !enabled() {
        return;
    }
    let frames = FRAMES.swap(0, Ordering::Relaxed);
    if frames == 0 {
        return;
    }
    let terrain = TERRAIN_DRAWS.swap(0, Ordering::Relaxed);
    let quads = EFFECT_QUADS.swap(0, Ordering::Relaxed);
    let owner_items = OWNER_WORK_ITEMS.swap(0, Ordering::Relaxed);
    let owner_dispatches = OWNER_DISPATCHES.swap(0, Ordering::Relaxed);
    let bundles = SCENERY_BUNDLE_RECORDS.swap(0, Ordering::Relaxed);
    let n = frames as f64;
    crate::diag!(
        TimingFrame,
        "Render work per frame: terrain draw calls {:.2}; effect quads {:.1}; worker-dispatched owners {:.1} across {:.2} dispatches; scenery bundles recorded {:.2}",
        terrain as f64 / n,
        quads as f64 / n,
        owner_items as f64 / n,
        owner_dispatches as f64 / n,
        bundles as f64 / n,
    );
}
