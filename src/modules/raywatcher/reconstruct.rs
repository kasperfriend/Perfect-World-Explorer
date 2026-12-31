//! Ray reconstruction: the vendor networks that replace the in-house denoiser's
//! output just before the upscaler.
//!
//! Two providers, one interface. Both take the same inputs — noisy ray signals,
//! the G-buffer, motion vectors, and the ray-specific guides (hit distances,
//! ray directions, normals packed with roughness) — and produce a cleaner image
//! at the render extent. Which one runs is a module setting:
//!
//! * **DLSS Ray Reconstruction** (`nvngx_dlssd.dll`, NGX feature
//!   `NVSDK_NGX_Feature_RayReconstruction`) on RTX hardware, through the same
//!   NGX loader the DLSS upscaler already uses,
//! * **FSR Ray Regeneration** (`amd_fidelityfx_denoiser_dx12.dll`, the FFX
//!   denoiser API) on DX12, RDNA hardware for the machine-learning path and any
//!   other DX12 GPU for the SDK's own spatial fallback.
//!
//! Both are *optional*: a missing DLL, a non-Windows build or an unsupported
//! adapter leaves the provider unavailable, the tab says so, and the in-house
//! denoiser keeps running. Nothing here is on the critical path of a frame that
//! does not select it.

use std::path::{Path, PathBuf};
#[cfg(windows)]
use std::sync::atomic::AtomicBool;
use std::sync::{Mutex, OnceLock};

#[cfg(windows)]
static DUMPED_RR_NGX_LOGS: AtomicBool = AtomicBool::new(false);

#[derive(Default)]
struct OfflineProbeCache {
    ready: ahash::AHashMap<PathBuf, (bool, bool)>,
    pending: ahash::AHashSet<PathBuf>,
}

static OFFLINE_PROBES: OnceLock<Mutex<OfflineProbeCache>> = OnceLock::new();

/// Which provider a frame will use. Mirrors
/// [`super::plan::RayReconstruction`] but keeps the module's own vocabulary out
/// of the FFI.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Provider {
    DlssRr,
    FsrRr,
}

/// What a provider reports about itself. `available` is the gate the plan
/// consults; `note` is what the tab shows either way.
#[derive(Clone, Debug, PartialEq)]
pub struct Probe {
    pub available: bool,
    pub note: String,
}

impl Probe {
    fn unavailable(note: impl Into<String>) -> Self {
        Self {
            available: false,
            note: note.into(),
        }
    }

    fn available(note: impl Into<String>) -> Self {
        Self {
            available: true,
            note: note.into(),
        }
    }
}

/// The DLL names the two providers load. Kept public so the packaging scripts,
/// the verifier and the tab all read one list.
pub const DLSS_RR_DLL: &str = "nvngx_dlssd.dll";
pub const FSR_RR_DLL: &str = "amd_fidelityfx_denoiser_dx12.dll";

/// Whether `dll` is present in `sdk_dir` (or beside the executable, where the
/// vendored loader looks first).
pub fn dll_present(sdk_dir: &Path, dll: &str) -> bool {
    if sdk_dir.join(dll).is_file() {
        return true;
    }
    // The FFX loader resolves the denoiser beside *itself*, so the loader's own
    // folder counts too.
    sdk_dir.join("amd_fidelityfx_loader_dx12.dll").is_file() && sdk_dir.join(dll).is_file()
}

/// Probe both providers without creating a device.
///
/// This is the decision the availability gate needs, and it is deliberately
/// separate from context creation: a DLL can be present and the adapter still
/// refuse the feature, which is the case the plan's `reconstruction_available`
/// predicate re-checks once a device exists.
fn probes_from_presence(sdk_dir: &Path, (dlss, fsr): (bool, bool)) -> (Probe, Probe) {
    let dlss = if dlss {
        Probe::available(format!("{DLSS_RR_DLL} found"))
    } else {
        Probe::unavailable(format!("{DLSS_RR_DLL} not found in {}", sdk_dir.display()))
    };
    let fsr = if fsr {
        Probe::available(format!("{FSR_RR_DLL} found"))
    } else {
        Probe::unavailable(format!("{FSR_RR_DLL} not found in {}", sdk_dir.display()))
    };
    (dlss, fsr)
}

/// Synchronous implementation used by the background worker and deterministic tests.
pub(super) fn probe_offline_now(sdk_dir: &Path, platform_supported: bool) -> (Probe, Probe) {
    if !platform_supported {
        let note = "Windows + DX12 only".to_string();
        return (Probe::unavailable(note.clone()), Probe::unavailable(note));
    }
    probes_from_presence(
        sdk_dir,
        (
            dll_present(sdk_dir, DLSS_RR_DLL),
            dll_present(sdk_dir, FSR_RR_DLL),
        ),
    )
}

/// Non-blocking SDK availability probe. The render thread never touches the
/// filesystem: the first request schedules the two DLL checks on a worker and
/// subsequent frames only poll a small in-memory cache. While the check is
/// pending both probes carry the same sentinel note; the caller must defer
/// Raywatcher planning until the worker publishes its result.
pub fn probe_offline(sdk_dir: &Path, platform_supported: bool) -> (Probe, Probe) {
    if !platform_supported {
        return probe_offline_now(sdk_dir, false);
    }

    let cache = OFFLINE_PROBES.get_or_init(|| Mutex::new(OfflineProbeCache::default()));
    let mut state = cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(&presence) = state.ready.get(sdk_dir) {
        return probes_from_presence(sdk_dir, presence);
    }

    if state.pending.insert(sdk_dir.to_path_buf()) {
        let path = sdk_dir.to_path_buf();
        let cache = OFFLINE_PROBES.get().expect("cache initialized");
        let spawn = std::thread::Builder::new()
            .name("pwe-raywatcher-sdk-probe".to_string())
            .spawn(move || {
                let probes = probe_offline_now(&path, true);
                let presence = (probes.0.available, probes.1.available);
                let mut state = cache
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                state.ready.insert(path.clone(), presence);
                state.pending.remove(&path);
            });
        if spawn.is_err() {
            state.pending.remove(sdk_dir);
            let note = "Could not start SDK availability probe".to_string();
            return (Probe::unavailable(note.clone()), Probe::unavailable(note));
        }
    }

    let note = "Checking SDK files in background...".to_string();
    (Probe::unavailable(note.clone()), Probe::unavailable(note))
}

/// Per-frame inputs for [`DlssRayReconstructor::evaluate`].
/// Check whether NVIDIA's NGX Core (`nvngx.dll`) is present in System32 or the
/// Windows DriverStore FileRepository. Used to diagnose DLSS Ray Reconstruction
/// runtime init failures in the UI.
pub fn driver_store_has_nvngx() -> bool {
    #[cfg(windows)]
    {
        if Path::new(r"C:\Windows\System32\nvngx.dll").is_file() {
            return true;
        }
        let repo = Path::new(r"C:\Windows\System32\DriverStore\FileRepository");
        if let Ok(entries) = std::fs::read_dir(repo) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() && p.join("nvngx.dll").is_file() {
                    return true;
                }
            }
        }
        false
    }
    #[cfg(not(windows))]
    {
        false
    }
}

pub struct DlssRrInputs<'a> {
    pub grid_colour: &'a wgpu::TextureView,
    /// Grid-resolution raster G-buffer position; `.w` is camera distance.
    pub grid_position: &'a wgpu::TextureView,
    pub grid_reflection: &'a wgpu::TextureView,
    pub grid_normals: &'a wgpu::TextureView,
    pub grid_albedo: &'a wgpu::TextureView,
    pub depth: &'a wgpu::TextureView,
    /// Untouched full raster world render (`None` only in opt-in replace mode).
    pub raster: Option<&'a wgpu::TextureView>,
    pub layered: bool,
    pub reflections_enabled: bool,
    /// Per-frame scene-illumination gain used only to compose the raster base with GI.
    pub scene_albedo_gain: f32,
    /// Camera far distance in world units; reflection hit distances are stored normalised by it.
    pub far: f32,
    pub motion: &'a wgpu::TextureView,
    pub motion_coverage: &'a wgpu::TextureView,
    /// f64-precomputed `prev_unjittered_vp * current_unjittered_vp.inverse()`
    /// for exact full-screen camera motion vectors in DLSS RR. A still camera
    /// gives the exact identity matrix (zero motion).
    pub prev_vp_inv_vp: [[f32; 4]; 4],
    pub prev_unjittered_vp: [[f32; 4]; 4],
    pub inv_unjittered_vp: [[f32; 4]; 4],
    pub history_valid: bool,
    pub jitter: (f32, f32),
    pub reset: bool,
    pub world_to_view: [[f32; 4]; 4],
    pub view_to_clip: [[f32; 4]; 4],
}

#[allow(dead_code)]
const PREP_SHADER: &str = r#"
@group(0) @binding(0) var src_colour: texture_2d<f32>;
@group(0) @binding(1) var src_reflection: texture_2d<f32>;
@group(0) @binding(2) var src_normals: texture_2d<f32>;
@group(0) @binding(3) var src_albedo: texture_2d<f32>;
@group(0) @binding(4) var src_depth: texture_depth_2d;
@group(0) @binding(5) var lin_samp: sampler;
@group(0) @binding(6) var src_raster: texture_2d<f32>;
struct PrepUniform {
    // x: layered mode, y: scene gain, z: history-valid, w: camera far in world units.
    flags: vec4<f32>,
    // x: water reflections are traced, yz: current raster jitter in render pixels.
    guide_flags: vec4<f32>,
    prev_vp_inv_vp: mat4x4<f32>,
    // Sky reprojection uses a rotation-only world-space direction (w = 0),
    // not a finite far-plane point that inherits camera translation.
    prev_unjittered_vp: mat4x4<f32>,
    inv_unjittered_vp: mat4x4<f32>,
    // Inverse projection converts reversed hardware depth to positive
    // view-space distance, the linear-depth convention used by the RR sample.
    inv_view_to_clip: mat4x4<f32>,
};
@group(0) @binding(7) var<uniform> prep_u: PrepUniform;
@group(0) @binding(8) var src_object_mv: texture_2d<f32>;
@group(0) @binding(9) var src_object_coverage: texture_2d<f32>;
@group(0) @binding(10) var src_grid_position: texture_2d<f32>;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) idx: u32) -> VOut {
    // Keep the fullscreen triangle's vertex positions branch-selected rather
    // than dynamically indexing a function-local array. Naga 0.19's SPIR-V
    // round trip cannot safely re-import that access chain on the wgpu path.
    let xy = vec2<f32>(
        select(-1.0, 3.0, idx == 1u),
        select(1.0, -3.0, idx == 0u)
    );
    var out: VOut;
    out.pos = vec4<f32>(xy, 0.0, 1.0);
    out.uv = vec2<f32>(xy.x * 0.5 + 0.5, 0.5 - xy.y * 0.5);
    return out;
}

struct FOutPrimary {
    @location(0) color: vec4<f32>,
    @location(1) depth: f32,
    @location(2) normals: vec4<f32>,
    @location(3) diffuse_albedo: vec4<f32>,
};

struct FOutSecondary {
    @location(0) specular_albedo: vec4<f32>,
    @location(1) hit_distance: f32,
    @location(2) motion: vec4<f32>,
};

// Compute exact full-screen camera + object motion vectors for BOTH sky/clouds
// (`d <= 1e-6`) and world geometry so DLSS RR never ghosts rotating clouds or
// smears buildings during camera motion / upscaler jitter.
fn pixel_motion(uv_c: vec2<f32>, d: f32, dcoord: vec2<i32>, input_dim: vec2<f32>) -> vec2<f32> {
    let mv_scale = vec2<f32>(1.0, 1.0);
    var mv_px = vec2<f32>(0.0);
    let obj_mv = textureLoad(src_object_mv, dcoord, 0);
    let obj_coverage = saturate(textureLoad(src_object_coverage, dcoord, 0).x);
    if (obj_coverage > 0.5) {
        mv_px = obj_mv.xy * mv_scale;
    } else if (prep_u.flags.z > 0.5) {
        // Depth belongs to the jittered raster sample. Remove the projection
        // jitter before using the unjittered camera matrices and emitting the
        // unjittered motion vectors required when NGX MVJittered is not set.
        let jitter_uv = prep_u.guide_flags.yz / input_dim;
        let uv_unjittered = uv_c - jitter_uv;
        let ndc = vec2<f32>(
            uv_unjittered.x * 2.0 - 1.0,
            1.0 - uv_unjittered.y * 2.0
        );
        if (d <= 1e-6) {
            // Sky/cloud pixels are infinitely distant: unproject two points on
            // the current view ray, divide by w, subtract to remove camera
            // translation, then project that direction through the previous VP.
            let p_far = prep_u.inv_unjittered_vp * vec4<f32>(ndc, 0.0, 1.0);
            let p_near = prep_u.inv_unjittered_vp * vec4<f32>(ndc, 1.0, 1.0);
            let far_w = max(abs(p_far.w), 1e-8) * select(-1.0, 1.0, p_far.w >= 0.0);
            let near_w = max(abs(p_near.w), 1e-8) * select(-1.0, 1.0, p_near.w >= 0.0);
            let direction = p_far.xyz / far_w - p_near.xyz / near_w;
            let prev_clip = prep_u.prev_unjittered_vp * vec4<f32>(direction, 0.0);
            if (prev_clip.w > 1e-4) {
                let prev_ndc = prev_clip.xy / max(prev_clip.w, 1e-4);
                let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
                mv_px = (prev_uv - uv_unjittered) * input_dim;
            }
        } else {
            // Finite geometry uses the f64-precomputed unjittered clip delta.
            let prev_clip = prep_u.prev_vp_inv_vp * vec4<f32>(ndc, d, 1.0);
            if (prev_clip.w > 1e-4) {
                let prev_ndc = prev_clip.xyz / max(prev_clip.w, 1e-4);
                let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
                mv_px = (prev_uv - uv_unjittered) * input_dim;
            }
        }
    }
    return mv_px;
}


// Choose a ray-grid sample whose raster G-buffer depth agrees with the
// full-resolution raster pixel. A fixed UV-to-grid lookup can pair a leaf
// pixel with the terrain/sky behind it (or a terrain edge with its neighbour),
// which gives DLSS RR contradictory colour, normal and albedo guides.
// Search the immediate 3x3 footprint and reject the ray sample when none has
// a sufficiently close camera-space distance. The caller then keeps the
// untouched raster colour and supplies neutral material guides for that pixel.
struct RrGridGuides {
    colour: vec4<f32>,
    reflection: vec4<f32>,
    normal: vec4<f32>,
    albedo: vec4<f32>,
    valid: u32,
};

// Reconstruct the lower-resolution ray grid at the RR input pixel using the
// same depth/normal-aware approach as the native compositor. Compare target
// and grid positions against the candidate surface plane, not radial camera
// distance: points on a sloped surface can have different radial distances.
fn depth_aware_grid_guides(
    uv: vec2<f32>,
    target_position: vec3<f32>,
    target_distance: f32,
) -> RrGridGuides {
    var result: RrGridGuides;
    result.colour = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    result.reflection = vec4<f32>(0.0);
    result.normal = vec4<f32>(0.0, 0.0, 1.0, 0.9);
    result.albedo = vec4<f32>(0.5, 0.5, 0.5, 0.04);
    result.valid = 0u;

    let grid_dim_u = textureDimensions(src_grid_position);
    let render_dim_u = textureDimensions(src_depth);
    let grid_dim = vec2<i32>(grid_dim_u);
    let grid_max = max(grid_dim - vec2<i32>(1), vec2<i32>(0));

    // At native ray-grid resolution there is no upsample to perform. Keep
    // exact texel correspondence instead of filtering neighbouring pixels.
    if (grid_dim_u.x == render_dim_u.x && grid_dim_u.y == render_dim_u.y) {
        let coord = clamp(vec2<i32>(uv * vec2<f32>(grid_dim_u)), vec2<i32>(0), grid_max);
        if (textureLoad(src_grid_position, coord, 0).w > 0.0) {
            result.colour = textureLoad(src_colour, coord, 0);
            result.reflection = textureLoad(src_reflection, coord, 0);
            result.normal = textureLoad(src_normals, coord, 0);
            result.albedo = textureLoad(src_albedo, coord, 0);
            result.valid = 1u;
        }
        return result;
    }

    // Match the compositor's pixel-centre convention before choosing the
    // four ray-grid texels surrounding this full-resolution input pixel.
    let grid_f = uv * vec2<f32>(grid_dim_u) - vec2<f32>(0.5);
    let base_coord = clamp(vec2<i32>(floor(grid_f)), vec2<i32>(0), grid_max);
    let tolerance = max(0.04, target_distance * 0.0015);

    // Select the reference sample whose surface plane best contains the
    // full-resolution raster position. Radial depth can differ along one plane.
    var reference_coord = base_coord;
    var best_plane_delta = 1e30;
    for (var oy = 0; oy <= 1; oy = oy + 1) {
        for (var ox = 0; ox <= 1; ox = ox + 1) {
            let tap = clamp(base_coord + vec2<i32>(ox, oy), vec2<i32>(0), grid_max);
            let candidate = textureLoad(src_grid_position, tap, 0);
            let candidate_normal_raw = textureLoad(src_normals, tap, 0).xyz;
            let cn2 = dot(candidate_normal_raw, candidate_normal_raw);
            if (candidate.w > 0.0 && cn2 > 1e-8 && cn2 < 1e8) {
                let candidate_normal = candidate_normal_raw * inverseSqrt(max(cn2, 1e-8));
                let plane_delta = abs(dot(target_position - candidate.xyz, candidate_normal));
                if (plane_delta < best_plane_delta) {
                    best_plane_delta = plane_delta;
                    reference_coord = tap;
                }
            }
        }
    }
    if (best_plane_delta > tolerance) {
        return result;
    }

    let reference_raw_normal = textureLoad(src_normals, reference_coord, 0).xyz;
    let ref_n2 = dot(reference_raw_normal, reference_raw_normal);
    let reference_normal = select(
        vec3<f32>(0.0, 1.0, 0.0),
        reference_raw_normal * inverseSqrt(max(ref_n2, 1e-8)),
        ref_n2 > 1e-8,
    );
    let inv_surface_scale = 1.0 / max(tolerance * 0.5, 0.02);
    var colour_sum = vec4<f32>(0.0);
    var reflection_sum = vec4<f32>(0.0);
    var normal_sum = vec4<f32>(0.0);
    var albedo_sum = vec4<f32>(0.0);
    var weight_sum = 0.0;

    for (var oy = 0; oy <= 1; oy = oy + 1) {
        for (var ox = 0; ox <= 1; ox = ox + 1) {
            let tap = clamp(base_coord + vec2<i32>(ox, oy), vec2<i32>(0), grid_max);
            let candidate = textureLoad(src_grid_position, tap, 0);
            if (candidate.w <= 0.0) {
                continue;
            }
            let tap_normal_raw = textureLoad(src_normals, tap, 0);
            let tn2 = dot(tap_normal_raw.xyz, tap_normal_raw.xyz);
            if (tn2 <= 1e-8 || tn2 > 1e8) {
                continue;
            }
            let tap_normal = tap_normal_raw.xyz * inverseSqrt(max(tn2, 1e-8));
            let surface_delta = abs(dot(target_position - candidate.xyz, tap_normal));
            if (surface_delta > tolerance) {
                continue;
            }
            let ndot = dot(reference_normal, tap_normal);
            if (ndot <= 0.0) {
                continue;
            }
            let n2 = ndot * ndot;
            let n4 = n2 * n2;
            let n8 = n4 * n4;
            let w_normal = n8 * n8;
            let spatial_delta = vec2<f32>(tap) - grid_f;
            let weight = exp2(clamp((-0.5 * dot(spatial_delta, spatial_delta) - surface_delta * inv_surface_scale) * 1.442695, -57.707802, 0.0)) * w_normal;
            if (weight <= 1e-6) {
                continue;
            }
            colour_sum = colour_sum + textureLoad(src_colour, tap, 0) * weight;
            reflection_sum = reflection_sum + textureLoad(src_reflection, tap, 0) * weight;
            normal_sum = normal_sum + tap_normal_raw * weight;
            albedo_sum = albedo_sum + textureLoad(src_albedo, tap, 0) * weight;
            weight_sum = weight_sum + weight;
        }
    }

    if (weight_sum > 1e-5) {
        let inv_ws = 1.0 / max(weight_sum, 1e-5);
        result.colour = max(colour_sum * inv_ws, vec4<f32>(0.0));
        result.reflection = max(reflection_sum / weight_sum, vec4<f32>(0.0));
        let averaged_normal = normal_sum.xyz / max(weight_sum, 1e-5);
        let avg_n2 = dot(averaged_normal, averaged_normal);
        result.normal = vec4<f32>(
            select(reference_normal, averaged_normal * inverseSqrt(max(avg_n2, 1e-8)), avg_n2 > 1e-8),
            normal_sum.w / weight_sum,
        );
        result.albedo = clamp(albedo_sum / max(weight_sum, 1e-5), vec4<f32>(0.0), vec4<f32>(1.0));
        result.valid = 1u;
    } else {
        // If all neighbours were rejected by the bilateral weights, retain the
        // closest depth-compatible guide rather than inventing a cross-surface blend.
        result.colour = textureLoad(src_colour, reference_coord, 0);
        result.reflection = textureLoad(src_reflection, reference_coord, 0);
        result.normal = textureLoad(src_normals, reference_coord, 0);
        result.albedo = textureLoad(src_albedo, reference_coord, 0);
        result.valid = 1u;
    }
    return result;
}

// Primary MRT pass: color, linear depth, normal/roughness and diffuse albedo.
// Each pass evaluates only the inputs and outputs it actually writes instead of
// computing the whole shared evaluation twice per pixel.
@fragment
fn fs_primary(i: VOut) -> FOutPrimary {
    // DLSS RR runs at the render extent (input == output), not at the lower
    // ray-grid extent: the color input carries the full-resolution raster plus
    // a depth-matched ray-grid sample, and depth is in render pixels.
    let depth_dim = max(vec2<f32>(textureDimensions(src_depth)), vec2<f32>(1.0));
    let dcoord = vec2<i32>(clamp(i.uv * depth_dim, vec2<f32>(0.0), max(depth_dim - vec2<f32>(1.0), vec2<f32>(0.0))));
    let d = textureLoad(src_depth, dcoord, 0);

    let rdim = max(vec2<f32>(textureDimensions(src_raster)), vec2<f32>(1.0));
    let rcoord = vec2<i32>(clamp(i.uv * rdim, vec2<f32>(0.0), max(rdim - vec2<f32>(1.0), vec2<f32>(0.0))));
    let raster_rgb = textureLoad(src_raster, rcoord, 0).rgb;

    // Sky pixels pass through 100% untouched so clouds never ghost and rooftop
    // GI never bleeds onto sky in DLSS RR.
    var out: FOutPrimary;
    if (d <= 1e-6) {
        out.color = vec4<f32>(raster_rgb, 1.0);
        // Match NVIDIA's RR sample: sky is represented by FP16 max linear
        // depth and has no geometric normal/roughness guide.
        out.depth = 65504.0;
        out.normals = vec4<f32>(0.0);
        // Keep sky chroma as a bounded diffuse demodulation guide without
        // clipping HDR highlights.
        let sky_peak = max(max(raster_rgb.r, raster_rgb.g), max(raster_rgb.b, 1e-7));
        let sky_diffuse = raster_rgb / (sky_peak + 1.0);
        out.diffuse_albedo = vec4<f32>(clamp(sky_diffuse, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
        return out;
    }

    // Reconstruct the exact world-space raster surface position. The depth
    // texture was rasterised with projection jitter, so remove it before
    // unprojecting through the unjittered inverse view-projection.
    let depth_uv = (vec2<f32>(dcoord) + vec2<f32>(0.5) - prep_u.guide_flags.yz) / max(depth_dim, vec2<f32>(1.0));
    let depth_ndc = vec2<f32>(depth_uv.x * 2.0 - 1.0, 1.0 - depth_uv.y * 2.0);
    let view_position = prep_u.inv_view_to_clip * vec4<f32>(depth_ndc, d, 1.0);
    let view_abs_w = max(abs(view_position.w), 1e-6);
    let linear_depth = clamp(
        abs(view_position.z) / view_abs_w,
        1e-3,
        max(prep_u.flags.w, 1e-3),
    );
    let ray_distance = length(view_position.xyz) / max(view_abs_w, 1e-6);
    let world_position = prep_u.inv_unjittered_vp * vec4<f32>(depth_ndc, d, 1.0);
    let world_w = select(
        max(abs(world_position.w), 1e-8),
        -max(abs(world_position.w), 1e-8),
        world_position.w < 0.0,
    );
    let target_position = world_position.xyz / world_w;
    let guides = depth_aware_grid_guides(i.uv, target_position, ray_distance);
    let ray_guide_valid = guides.valid != 0u;
    let raw_c = guides.colour;
    let raw_r = guides.reflection;
    let raw_n = guides.normal;
    let raw_material = guides.albedo;
    // In layered mode, a depth-mismatched ray sample is omitted entirely:
    // preserve the original raster pixel instead of smearing GI across a leaf
    // or terrain edge. A neutral normal/albedo keeps the RR guides coherent.
    let c = select(raw_c, vec4<f32>(0.0, 0.0, 0.0, 1.0), !ray_guide_valid && prep_u.flags.x > 0.5);
    let r = select(raw_r, vec4<f32>(0.0), !ray_guide_valid);
    let n = select(raw_n, vec4<f32>(0.0, 0.0, 1.0, 0.9), !ray_guide_valid);
    let material = select(raw_material, vec4<f32>(0.5, 0.5, 0.5, 0.04), !ray_guide_valid);

    let layered = prep_u.flags.x > 0.5;
    let scene_gain = clamp(prep_u.flags.y, 1.0, 9.0);
    // Match the regular compositor: already-lit pixels receive less albedo
    // recovery, preventing RR's HDR color input from clipping bright surfaces.
    let raster_luma = dot(raster_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let effective_scene_gain = mix(scene_gain, 1.0, smoothstep(0.10, 0.36, raster_luma));
    let full_albedo = clamp(raster_rgb * effective_scene_gain, vec3<f32>(0.002), vec3<f32>(0.92));
    let is_water = n.w <= 0.12;
    let modulated_gi = select(full_albedo * c.rgb, c.rgb, is_water);
    let base_rgb = select(c.rgb, max(raster_rgb * saturate(c.a) + modulated_gi, vec3<f32>(0.0)), layered);
    out.color = vec4<f32>(max(base_rgb + r.rgb, vec3<f32>(0.0)), 1.0);
    let rough = clamp(n.w, 0.02, 1.0);
    // DLSS RR consumes view-space linear depth.
    out.depth = linear_depth;
    out.normals = vec4<f32>(n.xyz, rough);
    // The raster RGB contains lighting and texture modulation; it is not a
    // material reflectance guide. Feeding it as albedo makes RR demodulate
    // dark terrain as if the material itself had almost zero reflectance.
    // Raywatcher stores primary-hit linear material reflectance in grid_albedo.
    // Lit raster RGB is not a diffuse albedo guide. Water is specular-only.
    let material_albedo = clamp(material.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    // Preserve full-resolution raster texture detail in DiffuseAlbedo so
    // DLSS RR demodulates grass, dirt, bark, and leaf textures instead of
    // smoothing them as lighting noise. Keep a floor above zero so dark
    // shadowed terrain does not amplify irradiance noise, and gently anchor
    // luminance toward the primary material reflectance.
    let raster_guide = clamp(raster_rgb * effective_scene_gain, vec3<f32>(0.005), vec3<f32>(0.95));
    let material_luma = max(dot(material_albedo, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
    let raster_luma_clamped = max(dot(raster_guide, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
    let detail_albedo = clamp(
        raster_guide * mix(1.0, material_luma / raster_luma_clamped, 0.35),
        vec3<f32>(0.005),
        vec3<f32>(0.95),
    );
    let diffuse_guide = select(detail_albedo, vec3<f32>(0.0), is_water);
    out.diffuse_albedo = vec4<f32>(diffuse_guide, 1.0);
    return out;
}

// Secondary MRT pass: specular albedo, hit distance and motion vectors.
// It skips the raster color load and the layered lighting math, which only
// feed the primary color output.
@fragment
fn fs_secondary(i: VOut) -> FOutSecondary {
    let depth_dim = max(vec2<f32>(textureDimensions(src_depth)), vec2<f32>(1.0));
    let input_dim = depth_dim;
    let dcoord = vec2<i32>(clamp(i.uv * depth_dim, vec2<f32>(0.0), max(depth_dim - vec2<f32>(1.0), vec2<f32>(0.0))));
    let d = textureLoad(src_depth, dcoord, 0);
    let uv_c = (vec2<f32>(dcoord) + vec2<f32>(0.5)) / max(depth_dim, vec2<f32>(1.0));
    let mv_px = pixel_motion(uv_c, d, dcoord, input_dim);
    var out: FOutSecondary;
    out.motion = vec4<f32>(mv_px, 0.0, 0.0);
    if (d <= 1e-6) {
        out.specular_albedo = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        out.hit_distance = 0.0;
        return out;
    }
    // Match the primary pass: unproject the same unjittered raster pixel.
    let depth_uv = (vec2<f32>(dcoord) + vec2<f32>(0.5) - prep_u.guide_flags.yz) / max(depth_dim, vec2<f32>(1.0));
    let depth_ndc = vec2<f32>(depth_uv.x * 2.0 - 1.0, 1.0 - depth_uv.y * 2.0);
    let view_position = prep_u.inv_view_to_clip * vec4<f32>(depth_ndc, d, 1.0);
    let view_abs_w = max(abs(view_position.w), 1e-6);
    let ray_distance = length(view_position.xyz) / max(view_abs_w, 1e-6);
    let world_position = prep_u.inv_unjittered_vp * vec4<f32>(depth_ndc, d, 1.0);
    let world_w = select(
        max(abs(world_position.w), 1e-8),
        -max(abs(world_position.w), 1e-8),
        world_position.w < 0.0,
    );
    let target_position = world_position.xyz / world_w;
    let guides = depth_aware_grid_guides(i.uv, target_position, ray_distance);
    if (guides.valid == 0u) {
        out.specular_albedo = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        out.hit_distance = 0.0;
        return out;
    }
    let raw_r = guides.reflection;
    let raw_n = guides.normal;
    let raw_material = guides.albedo;
    let is_water = raw_n.w <= 0.12;
    let spec_f0 = clamp(raw_material.a, 0.0, 1.0);
    out.specular_albedo = vec4<f32>(spec_f0, spec_f0, spec_f0, 1.0);
    out.hit_distance = select(
        0.0,
        raw_r.a * max(prep_u.flags.w, 1e-3),
        is_water && prep_u.guide_flags.x > 0.5,
    );
    return out;
}
"#;

#[cfg(windows)]
pub(crate) struct DlssRrPrepPipelines {
    layout: wgpu::BindGroupLayout,
    pipeline_primary: wgpu::RenderPipeline,
    pipeline_secondary: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
}

#[cfg(windows)]
impl DlssRrPrepPipelines {
    /// Construct once inside Raywatcher's background pipeline-prewarm worker.
    /// DLSS RR sessions reuse these device-specific pipelines and layout.
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let module = super::shader_cache::create_wgsl_shader_module(
            device,
            "raywatcher dlss-rr prep",
            PREP_SHADER,
        );
        let tex = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("raywatcher dlss-rr prep"),
            entries: &[
                tex(0),
                tex(1),
                tex(2),
                tex(3),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                tex(6),
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                tex(8),
                tex(9),
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("raywatcher dlss-rr prep"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let target = |format: wgpu::TextureFormat| {
            Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })
        };
        let pipeline_cache = super::shader_cache::pipeline_cache(device);
        let make_pipeline =
            |label: &str, entry_point: &str, targets: &[Option<wgpu::ColorTargetState>]| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some(entry_point),
                        targets,
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: pipeline_cache.as_ref(),
                })
            };
        let pipeline_primary = make_pipeline(
            "raywatcher dlss-rr prep primary",
            "fs_primary",
            &[
                target(wgpu::TextureFormat::Rgba16Float),
                target(wgpu::TextureFormat::R32Float),
                target(wgpu::TextureFormat::Rgba16Float),
                target(wgpu::TextureFormat::Rgba16Float),
            ],
        );
        let pipeline_secondary = make_pipeline(
            "raywatcher dlss-rr prep secondary",
            "fs_secondary",
            &[
                target(wgpu::TextureFormat::Rgba16Float),
                target(wgpu::TextureFormat::R32Float),
                target(wgpu::TextureFormat::Rg16Float),
            ],
        );
        super::shader_cache::save_pipeline_cache(pipeline_cache.as_ref());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("raywatcher dlss-rr linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            layout,
            pipeline_primary,
            pipeline_secondary,
            sampler,
        }
    }
}

#[cfg(windows)]
mod dlss_rr {
    //! NVIDIA DLSS Ray Reconstruction (`nvngx_dlssd.dll`, NGX feature
    //! `NVSDK_NGX_Feature_RayReconstruction = 13`) on DX12.

    use std::ffi::c_void;
    use std::mem::zeroed;
    use std::path::Path;
    use std::time::Instant;

    use winapi::shared::dxgiformat::{
        DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R16G16_FLOAT, DXGI_FORMAT_R32_FLOAT,
    };
    use winapi::um::d3d12 as d12;

    use super::{DlssRrInputs, DLSS_RR_DLL};
    use crate::dlss::loader::{NgxApi, NGX_FEATURE_RAY_RECONSTRUCTION};
    use crate::dlss::params::{NgxParams, NGX_FAIL};
    use crate::fsr::{raw_dx12, NativeCommandRing, NativeTexture2D};

    // NGX DLSS-D parameter names from `sdk/include/nvidia/nvsdk_ngx_defs.h` and
    // `sdk/include/nvidia/nvsdk_ngx_defs_dlssd.h`.
    const P_CREATION_NODE_MASK: &str = "CreationNodeMask";
    const P_VISIBILITY_NODE_MASK: &str = "VisibilityNodeMask";
    const P_WIDTH: &str = "Width";
    const P_HEIGHT: &str = "Height";
    const P_OUT_WIDTH: &str = "OutWidth";
    const P_OUT_HEIGHT: &str = "OutHeight";
    const P_RESOURCE_WIDTH: &str = "ResourceWidth";
    const P_RESOURCE_HEIGHT: &str = "ResourceHeight";
    const P_RESOURCE_OUT_WIDTH: &str = "ResourceOutWidth";
    const P_RESOURCE_OUT_HEIGHT: &str = "ResourceOutHeight";
    const P_PERF_QUALITY: &str = "PerfQualityValue";
    const P_CREATE_FLAGS: &str = "DLSS.Feature.Create.Flags";
    const P_OUTPUT_SUBRECTS: &str = "DLSS.Enable.Output.Subrects";
    const P_DENOISE_MODE: &str = "DLSS.Denoise.Mode";
    const P_ROUGHNESS_MODE: &str = "DLSS.Roughness.Mode";
    const P_USE_HW_DEPTH: &str = "DLSS.Use.HW.Depth";

    const P_COLOR: &str = "Color";
    const P_OUTPUT: &str = "Output";
    const P_DEPTH: &str = "Depth";
    const P_MOTION_VECTORS: &str = "MotionVectors";
    const P_DIFFUSE_ALBEDO: &str = "DLSS.Input.DiffuseAlbedo";
    const P_SPECULAR_ALBEDO: &str = "DLSS.Input.SpecularAlbedo";
    const P_GBUFFER_NORMALS: &str = "GBuffer.Normals";
    const P_GBUFFER_ROUGHNESS: &str = "GBuffer.Roughness";
    const P_SPECULAR_HIT_DISTANCE: &str = "DLSSD.SpecularHitDistance";
    const P_WORLD_TO_VIEW: &str = "WorldToViewMatrix";
    const P_VIEW_TO_CLIP: &str = "ViewToClipMatrix";

    const P_JITTER_X: &str = "Jitter.Offset.X";
    const P_JITTER_Y: &str = "Jitter.Offset.Y";
    const P_RESET: &str = "Reset";
    const P_MV_SCALE_X: &str = "MV.Scale.X";
    const P_MV_SCALE_Y: &str = "MV.Scale.Y";
    const P_FRAME_TIME_MS: &str = "FrameTimeDeltaInMsec";
    const P_PRE_EXPOSURE: &str = "DLSS.Pre.Exposure";
    const P_EXPOSURE_SCALE: &str = "DLSS.Exposure.Scale";
    const P_TONEMAPPER_TYPE: &str = "TonemapperType";
    const P_INDICATOR_INVERT_X: &str = "DLSS.Indicator.Invert.X.Axis";
    const P_INDICATOR_INVERT_Y: &str = "DLSS.Indicator.Invert.Y.Axis";
    const P_RENDER_WIDTH: &str = "DLSS.Render.Subrect.Dimensions.Width";
    const P_RENDER_HEIGHT: &str = "DLSS.Render.Subrect.Dimensions.Height";
    const P_FEATURE_AVAILABLE: &str = "SuperSamplingDenoising.Available";
    const P_FEATURE_INIT_RESULT: &str = "SuperSamplingDenoising.FeatureInitResult";

    const P_ZERO_SUBRECTS: &[&str] = &[
        "DLSS.Input.Color.Subrect.Base.X",
        "DLSS.Input.Color.Subrect.Base.Y",
        "DLSS.Input.Depth.Subrect.Base.X",
        "DLSS.Input.Depth.Subrect.Base.Y",
        "DLSS.Input.MV.Subrect.Base.X",
        "DLSS.Input.MV.Subrect.Base.Y",
        "DLSS.Output.Subrect.Base.X",
        "DLSS.Output.Subrect.Base.Y",
        "DLSS.Input.DiffuseAlbedo.Subrect.Base.X",
        "DLSS.Input.DiffuseAlbedo.Subrect.Base.Y",
        "DLSS.Input.SpecularAlbedo.Subrect.Base.X",
        "DLSS.Input.SpecularAlbedo.Subrect.Base.Y",
        "DLSSD.SpecularHitDistance.Subrect.Base.X",
        "DLSSD.SpecularHitDistance.Subrect.Base.Y",
        "DLSS.Input.Normals.Subrect.Base.X",
        "DLSS.Input.Normals.Subrect.Base.Y",
        "DLSS.Input.Roughness.Subrect.Base.X",
        "DLSS.Input.Roughness.Subrect.Base.Y",
    ];

    // Optional DLSS-D resources bound as nullptr on frame 0 / retry maps so
    // fresh NGX parameter maps always carry the keys the helper expects.
    const P_NULL_RESOURCES: &[&str] = &[
        "TransparencyMask",
        "ExposureTexture",
        "DLSS.Input.Bias.Current.Color.Mask",
        "GBuffer.Albedo",
        "GBuffer.Metallic",
        "GBuffer.Specular",
        "GBuffer.Subsurface",
        "GBuffer.ShadingModelId",
        "GBuffer.MaterialId",
        "GBuffer.Emissive",
        "MotionVectors3D",
        "IsParticleMask",
        "AnimatedTextureMask",
        "DepthHighRes",
        "Position.ViewSpace",
        "RayTracingHitDistance",
        "GBuffer.SpecularMvec",
        "DLSSD.DiffuseHitDistance",
        "DLSSD.DiffuseRayDirection",
        "DLSSD.SpecularRayDirection",
        "DLSSD.DiffuseRayDirectionHitDistance",
        "DLSSD.SpecularRayDirectionHitDistance",
        "DLSSD.Alpha",
        "DLSSD.OutputAlpha",
        "DLSSD.ReflectedAlbedo",
        "DLSS.TransparencyLayer",
        "DLSS.TransparencyLayerOpacity",
        "DLSS.TransparencyLayerMvecs",
        "DLSS.DisocclusionMask",
        "DLSSD.ResponsivityMask",
    ];

    // Values from sdk/include/nvidia/nvsdk_ngx_defs.h.
    const NGX_PERF_QUALITY_MAX_PERF: i32 = 0;
    const NGX_PERF_QUALITY_BALANCED: i32 = 1;
    const NGX_PERF_QUALITY_MAX_QUALITY: i32 = 2;
    const NGX_PERF_QUALITY_ULTRA_PERFORMANCE: i32 = 3;
    const NGX_PERF_QUALITY_DLAA: i32 = 5;

    fn ngx_perf_quality_for_extents(input: (u32, u32), output: (u32, u32)) -> i32 {
        if input.0 == 0 || input.1 == 0 || output.0 <= input.0 || output.1 <= input.1 {
            return NGX_PERF_QUALITY_DLAA;
        }
        let ratio = (output.0 as f32 / input.0 as f32).max(output.1 as f32 / input.1 as f32);
        if ratio < 1.2 {
            NGX_PERF_QUALITY_DLAA
        } else if ratio < 1.6 {
            NGX_PERF_QUALITY_MAX_QUALITY
        } else if ratio < 1.85 {
            NGX_PERF_QUALITY_BALANCED
        } else if ratio < 2.5 {
            NGX_PERF_QUALITY_MAX_PERF
        } else {
            NGX_PERF_QUALITY_ULTRA_PERFORMANCE
        }
    }
    // `IsHDR (1 << 0) | MVLowRes (1 << 1)`. Depth is explicitly linear,
    // so the DepthInverted bit is not set.
    const NGX_DLSSD_CREATE_FLAGS: i32 = (1 << 0) | (1 << 1);
    // `NVSDK_NGX_DLSS_Denoise_Mode_DLUnified = 1`
    const NGX_DENOISE_MODE_DL_UNIFIED: i32 = 1;
    // `NVSDK_NGX_DLSS_Roughness_Mode_Packed = 1` (roughness in `GBuffer.Normals.w`)
    const NGX_ROUGHNESS_MODE_PACKED: u32 = 1;
    // `NVSDK_NGX_DLSS_Depth_Type_Linear = 0`
    const NGX_DEPTH_TYPE_LINEAR: u32 = 0;

    // Validation pixels are cleared before the first NGX call, then sampled
    // after it. This turns a black readback into proof of a failed write rather
    // than a guess about the undefined initial contents of a new D3D12 texture.
    const RR_VALIDATION_SAMPLE_POSITIONS: [(u32, u32); 9] = [
        (1, 1),
        (2, 1),
        (3, 1),
        (1, 2),
        (2, 2),
        (3, 2),
        (1, 3),
        (2, 3),
        (3, 3),
    ];

    // Distinct, finite FP16 RGB markers written before the first NGX dispatch.
    // Comparing against these markers detects an actual UAV write even when
    // the correct reconstructed radiance is black or below FP16's normal range.
    const RR_VALIDATION_SENTINELS: [[u16; 3]; 9] = [
        [0x3555, 0x3a66, 0x2d55],
        [0x3a66, 0x2d55, 0x3555],
        [0x2d55, 0x3555, 0x3a66],
        [0x3980, 0x3400, 0x3b00],
        [0x3400, 0x3b00, 0x3980],
        [0x3b00, 0x3980, 0x3400],
        [0x3000, 0x3800, 0x3a00],
        [0x3800, 0x3a00, 0x3000],
        [0x3a00, 0x3000, 0x3800],
    ];

    /// Per-session data for the shared DLSS RR prep pipelines. Only the
    /// uniform buffer and input bind group vary between reconstruction sessions.
    struct PrepPipeline {
        pipelines: std::sync::Arc<super::DlssRrPrepPipelines>,
        flags_buf: crate::mem_stats::TrackedGpuBuffer,
    }

    impl PrepPipeline {
        fn new(
            device: &wgpu::Device,
            pipelines: std::sync::Arc<super::DlssRrPrepPipelines>,
        ) -> Self {
            let flags_buf = crate::mem_stats::TrackedGpuBuffer::new(
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("raywatcher dlss-rr prep uniform"),
                    size: 288,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                crate::mem_stats::Category::Other,
            );
            Self {
                pipelines,
                flags_buf,
            }
        }
    }

    struct RrNatives {
        color: NativeTexture2D,
        depth: NativeTexture2D,
        mv: NativeTexture2D,
        normals: NativeTexture2D,
        diffuse_albedo: NativeTexture2D,
        specular_albedo: NativeTexture2D,
        specular_hit_distance: NativeTexture2D,
        output: NativeTexture2D,
        color_view: wgpu::TextureView,
        depth_view: wgpu::TextureView,
        normals_view: wgpu::TextureView,
        diffuse_view: wgpu::TextureView,
        specular_view: wgpu::TextureView,
        specular_hit_distance_view: wgpu::TextureView,
        mv_view: wgpu::TextureView,
    }

    impl RrNatives {
        fn new(
            device: &wgpu::Device,
            raw_device: &d3d12::Device,
            input_extent: (u32, u32),
            output_extent: (u32, u32),
        ) -> Result<Self, String> {
            let input_extent = (input_extent.0.max(1), input_extent.1.max(1));
            let output_extent = (output_extent.0.max(1), output_extent.1.max(1));
            let rt_flags = d12::D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
            let rt_usage = wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC;
            let mk_rt = |label: &str, fmt: wgpu::TextureFormat, dxgi: u32| unsafe {
                NativeTexture2D::create(
                    device,
                    raw_device,
                    label,
                    fmt,
                    dxgi,
                    input_extent,
                    rt_flags,
                    rt_usage,
                    d12::D3D12_RESOURCE_STATE_COMMON,
                    false,
                )
            };
            let color = mk_rt(
                "dlss-rr color",
                wgpu::TextureFormat::Rgba16Float,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
            )?;
            let depth = mk_rt(
                "dlss-rr depth",
                wgpu::TextureFormat::R32Float,
                DXGI_FORMAT_R32_FLOAT,
            )?;
            // NGX expects motion vectors as a two-channel RG16F/RG32F plane.
            let mv = mk_rt(
                "dlss-rr mv",
                wgpu::TextureFormat::Rg16Float,
                DXGI_FORMAT_R16G16_FLOAT,
            )?;
            let normals = mk_rt(
                "dlss-rr normals",
                wgpu::TextureFormat::Rgba16Float,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
            )?;
            let diffuse_albedo = mk_rt(
                "dlss-rr diffuse albedo",
                wgpu::TextureFormat::Rgba16Float,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
            )?;
            let specular_albedo = mk_rt(
                "dlss-rr specular albedo",
                wgpu::TextureFormat::Rgba16Float,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
            )?;
            let specular_hit_distance = mk_rt(
                "dlss-rr specular hit distance",
                wgpu::TextureFormat::R32Float,
                DXGI_FORMAT_R32_FLOAT,
            )?;
            let output = unsafe {
                NativeTexture2D::create_with_initial_use(
                    device,
                    raw_device,
                    "dlss-rr output",
                    wgpu::TextureFormat::Rgba16Float,
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                    output_extent,
                    d12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    wgpu::TextureUsages::COPY_SRC
                        | wgpu::TextureUsages::COPY_DST
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::STORAGE_BINDING,
                    // First-frame validation pixels are initialized through wgpu.
                    // Native D3D12 and the wgpu tracker both start in COPY_DEST;
                    // later frames start in COPY_SOURCE after the validation readback.
                    d12::D3D12_RESOURCE_STATE_COPY_DEST,
                    wgpu::TextureUses::COPY_DST,
                    false,
                )?
            };
            let color_view = color.texture.create_view(&Default::default());
            let depth_view = depth.texture.create_view(&Default::default());
            let normals_view = normals.texture.create_view(&Default::default());
            let diffuse_view = diffuse_albedo.texture.create_view(&Default::default());
            let specular_view = specular_albedo.texture.create_view(&Default::default());
            let specular_hit_distance_view = specular_hit_distance
                .texture
                .create_view(&Default::default());
            let mv_view = mv.texture.create_view(&Default::default());
            Ok(Self {
                color,
                depth,
                mv,
                normals,
                diffuse_albedo,
                specular_albedo,
                specular_hit_distance,
                output,
                color_view,
                depth_view,
                normals_view,
                diffuse_view,
                specular_view,
                specular_hit_distance_view,
                mv_view,
            })
        }
    }

    /// Live NVIDIA DLSS Ray Reconstruction (`nvngx_dlssd.dll`) session.
    pub struct DlssRayReconstructor {
        api: NgxApi,
        params: Box<NgxParams>,
        handle: *mut c_void,
        queue: d3d12::CommandQueue,
        ring: NativeCommandRing,
        input_extent: (u32, u32),
        output_extent: (u32, u32),
        natives: RrNatives,
        prep: PrepPipeline,
        prep_bg: Option<wgpu::BindGroup>,
        frame_index: u64,
        param_slot: usize,
        last_instant: Instant,
    }

    impl Drop for DlssRayReconstructor {
        fn drop(&mut self) {
            self.ring.wait_idle();
            if !self.handle.is_null() {
                let result = unsafe { (self.api.release_feature)(self.handle) };
                if !crate::dlss::succeeded(result) {
                    crate::dlss::diag(&format!(
                        "[Raywatcher] releasing DLSS Ray Reconstruction feature failed ({})",
                        crate::dlss::result_name(result)
                    ));
                }
            }
        }
    }

    impl DlssRayReconstructor {
        pub fn new(
            device: &wgpu::Device,
            sdk_dir: &Path,
            input_extent: (u32, u32),
            output_extent: (u32, u32),
            prep_pipelines: std::sync::Arc<super::DlssRrPrepPipelines>,
        ) -> Result<Self, String> {
            let input_extent = (input_extent.0.max(1), input_extent.1.max(1));
            let output_extent = (output_extent.0.max(1), output_extent.1.max(1));
            let (raw_device, raw_queue) = raw_dx12(device)?;
            let sdk_str = sdk_dir.to_string_lossy();
            let api = NgxApi::load(
                &sdk_str,
                DLSS_RR_DLL,
                raw_device.as_mut_ptr() as *mut c_void,
            )?;
            // RR must use an NGX-Core-allocated parameter object. The viewer's
            // Owned fallback maps all pointer overloads to the same Rust slot,
            // so its apparent three-way retry ladder is not three experiments.
            let mut capabilities = api.new_parameters(true);
            let mut params = api.new_parameters(false);
            if params.is_owned() {
                return Err(
                    "DLSS Ray Reconstruction requires an NGX-Core parameter map; the viewer-owned fallback is not ABI-compatible for RR resource probing".to_string(),
                );
            }
            match capabilities.get_u32(P_FEATURE_AVAILABLE) {
                Some(0) => return Err(
                    "DLSS Ray Reconstruction unavailable: NGX explicitly reports SuperSamplingDenoising.Available = 0".to_string(),
                ),
                Some(available) => crate::dlss::diag(&format!(
                    "[DLSS-RR] NGX capability map reports SuperSamplingDenoising.Available = {available}"
                )),
                None => crate::dlss::diag(
                    "[DLSS-RR] warning: NGX capability map omitted SuperSamplingDenoising.Available; continuing to CreateFeature and frame validation",
                ),
            }
            params.set_u32(P_CREATION_NODE_MASK, 1);
            params.set_u32(P_VISIBILITY_NODE_MASK, 1);
            params.set_u32(P_WIDTH, input_extent.0);
            params.set_u32(P_HEIGHT, input_extent.1);
            params.set_u32(P_OUT_WIDTH, output_extent.0);
            params.set_u32(P_OUT_HEIGHT, output_extent.1);
            params.set_i32(
                P_PERF_QUALITY,
                ngx_perf_quality_for_extents(input_extent, output_extent),
            );
            params.set_i32(P_CREATE_FLAGS, NGX_DLSSD_CREATE_FLAGS);
            params.set_i32(P_OUTPUT_SUBRECTS, 0);
            params.set_i32(P_DENOISE_MODE, NGX_DENOISE_MODE_DL_UNIFIED);
            params.set_u32(P_ROUGHNESS_MODE, NGX_ROUGHNESS_MODE_PACKED);
            params.set_u32(P_USE_HW_DEPTH, NGX_DEPTH_TYPE_LINEAR);

            let mut ring = NativeCommandRing::new(&raw_device, "DLSS-RR")?;
            let slot_idx = ring.acquire("DLSS-RR-Create")?;
            let mut handle: *mut c_void = std::ptr::null_mut();
            let result = unsafe {
                let list = ring.slot_mut(slot_idx).list.as_mut_ptr() as *mut c_void;
                (api.create_feature)(
                    list,
                    NGX_FEATURE_RAY_RECONSTRUCTION,
                    params.as_ptr(),
                    &mut handle,
                )
            };
            ring.retire(slot_idx, &raw_queue, "DLSS-RR-Create")?;
            ring.wait_idle();
            if !crate::dlss::succeeded(result) || handle.is_null() {
                return Err(format!(
                    "DLSS Ray Reconstruction CreateFeature failed ({})",
                    crate::dlss::result_name(result)
                ));
            }

            // NGX writes its feature-init verdict to the capability map, not
            // the per-feature evaluate map. A successful HRESULT alone is not
            // proof that the RR model initialized.
            match capabilities.get_u32(P_FEATURE_INIT_RESULT) {
                Some(init_result) => {
                    crate::dlss::diag(&format!(
                        "[DLSS-RR] capability map feature init result: {} (0x{init_result:08x})",
                        crate::dlss::result_name(init_result)
                    ));
                    if !crate::dlss::succeeded(init_result) {
                        unsafe { (api.release_feature)(handle); }
                        return Err(format!(
                            "DLSS Ray Reconstruction initialization failed: NGX FeatureInitResult was {} (0x{init_result:08x})",
                            crate::dlss::result_name(init_result)
                        ));
                    }
                }
                None => crate::dlss::diag(
                    "[DLSS-RR] warning: NGX capability map omitted SuperSamplingDenoising.FeatureInitResult; continuing to frame validation",
                ),
            }

            let mut natives = RrNatives::new(device, &raw_device, input_extent, output_extent)?;
            for (name, address, heap, desc) in [
                (
                    "color",
                    natives.color.resource.as_mut_ptr() as usize,
                    natives.color.heap_kind(),
                    natives.color.desc_summary(),
                ),
                (
                    "depth",
                    natives.depth.resource.as_mut_ptr() as usize,
                    natives.depth.heap_kind(),
                    natives.depth.desc_summary(),
                ),
                (
                    "motion",
                    natives.mv.resource.as_mut_ptr() as usize,
                    natives.mv.heap_kind(),
                    natives.mv.desc_summary(),
                ),
                (
                    "normals/roughness",
                    natives.normals.resource.as_mut_ptr() as usize,
                    natives.normals.heap_kind(),
                    natives.normals.desc_summary(),
                ),
                (
                    "diffuse albedo",
                    natives.diffuse_albedo.resource.as_mut_ptr() as usize,
                    natives.diffuse_albedo.heap_kind(),
                    natives.diffuse_albedo.desc_summary(),
                ),
                (
                    "specular albedo",
                    natives.specular_albedo.resource.as_mut_ptr() as usize,
                    natives.specular_albedo.heap_kind(),
                    natives.specular_albedo.desc_summary(),
                ),
                (
                    "specular hit distance",
                    natives.specular_hit_distance.resource.as_mut_ptr() as usize,
                    natives.specular_hit_distance.heap_kind(),
                    natives.specular_hit_distance.desc_summary(),
                ),
                (
                    "output",
                    natives.output.resource.as_mut_ptr() as usize,
                    natives.output.heap_kind(),
                    natives.output.desc_summary(),
                ),
            ] {
                crate::dlss::diag(&format!(
                    "[DLSS-RR] native {name}: ID3D12Resource=0x{address:x}, heap={heap}, DXGI={desc}"
                ));
            }
            let prep = PrepPipeline::new(device, prep_pipelines);
            let param_slot = params.resource_set_slot();
            crate::dlss::diag(&format!(
                "[DLSS-RR] initialized nvngx_dlssd.dll ({}x{} input -> {}x{} output, DLUnified + packed roughness)",
                input_extent.0, input_extent.1, output_extent.0, output_extent.1
            ));
            Ok(Self {
                api,
                params,
                handle,
                queue: raw_queue,
                ring,
                input_extent,
                output_extent,
                natives,
                prep,
                prep_bg: None,
                frame_index: 0,
                param_slot,
                last_instant: Instant::now(),
            })
        }

        pub fn extents(&self) -> ((u32, u32), (u32, u32)) {
            (self.input_extent, self.output_extent)
        }

        /// Drop the cached prep bind group so it is rebuilt on the next frame
        /// (e.g. after `grid_extent` changes while `render_extent` stays fixed).
        pub fn invalidate_prep(&mut self) {
            self.prep_bg = None;
        }

        /// Set the exact output pixels used by the startup validator to distinct
        /// finite FP16 sentinels. A zero marker cannot distinguish a missing NGX
        /// write from a valid black result, so the validator checks whether these
        /// bit patterns changed instead of requiring non-zero output radiance.
        ///
        /// The D3D12 resource begins in COPY_DEST and this method runs only before
        /// its first native use.
        fn initialize_first_frame_validation_pixels(&self, queue: &wgpu::Queue) {
            let (width, height) = self.output_extent;
            if width == 0 || height == 0 {
                return;
            }
            for (index, (grid_x, grid_y)) in RR_VALIDATION_SAMPLE_POSITIONS.into_iter().enumerate()
            {
                let x = (width.saturating_mul(grid_x) / 4).min(width.saturating_sub(1));
                let y = (height.saturating_mul(grid_y) / 4).min(height.saturating_sub(1));
                let mut sentinel = [0u8; 8];
                for channel in 0..3 {
                    sentinel[channel * 2..channel * 2 + 2]
                        .copy_from_slice(&RR_VALIDATION_SENTINELS[index][channel].to_ne_bytes());
                }
                sentinel[6..8].copy_from_slice(&0x3c00u16.to_ne_bytes()); // alpha = 1.0
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.natives.output.texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x, y, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    &sentinel,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(8),
                        rows_per_image: Some(1),
                    },
                    wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                );
            }
        }

        /// Verify that a successful NGX call actually wrote visible pixels.
        ///
        /// EvaluateFeature can report success even when a parameter map accepted
        /// the wrong resource overload and the output remains zeroed. Sample a
        /// small grid from both the prepared colour input and the native RR output
        /// before allowing the first reconstructed frame to replace the viewer.
        /// This readback is intentionally only performed on session startup.
        fn verify_first_frame_output(
            &self,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
        ) -> Result<bool, String> {
            const ROW_PITCH: u64 = 256;
            const SAMPLE_COUNT: usize = RR_VALIDATION_SAMPLE_POSITIONS.len();

            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("dlss-rr first-frame output validation"),
                size: ROW_PITCH * (SAMPLE_COUNT * 7) as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("dlss-rr first-frame output validation"),
            });

            let (in_width, in_height) = self.input_extent;
            let (out_width, out_height) = self.output_extent;
            for (index, (grid_x, grid_y)) in RR_VALIDATION_SAMPLE_POSITIONS.into_iter().enumerate()
            {
                let input_x = (in_width.saturating_mul(grid_x) / 4).min(in_width - 1);
                let input_y = (in_height.saturating_mul(grid_y) / 4).min(in_height - 1);
                let output_x = (out_width.saturating_mul(grid_x) / 4).min(out_width - 1);
                let output_y = (out_height.saturating_mul(grid_y) / 4).min(out_height - 1);

                for (texture, origin, slot) in [
                    (
                        &self.natives.color.texture,
                        wgpu::Origin3d {
                            x: input_x,
                            y: input_y,
                            z: 0,
                        },
                        0u64,
                    ),
                    (
                        &self.natives.output.texture,
                        wgpu::Origin3d {
                            x: output_x,
                            y: output_y,
                            z: 0,
                        },
                        1u64,
                    ),
                    (
                        &self.natives.normals.texture,
                        wgpu::Origin3d {
                            x: input_x,
                            y: input_y,
                            z: 0,
                        },
                        2u64,
                    ),
                    (
                        &self.natives.diffuse_albedo.texture,
                        wgpu::Origin3d {
                            x: input_x,
                            y: input_y,
                            z: 0,
                        },
                        3u64,
                    ),
                    (
                        &self.natives.specular_albedo.texture,
                        wgpu::Origin3d {
                            x: input_x,
                            y: input_y,
                            z: 0,
                        },
                        4u64,
                    ),
                    (
                        &self.natives.depth.texture,
                        wgpu::Origin3d {
                            x: input_x,
                            y: input_y,
                            z: 0,
                        },
                        5u64,
                    ),
                    (
                        &self.natives.mv.texture,
                        wgpu::Origin3d {
                            x: input_x,
                            y: input_y,
                            z: 0,
                        },
                        6u64,
                    ),
                ] {
                    encoder.copy_texture_to_buffer(
                        wgpu::TexelCopyTextureInfo {
                            texture,
                            mip_level: 0,
                            origin,
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::TexelCopyBufferInfo {
                            buffer: &readback,
                            layout: wgpu::TexelCopyBufferLayout {
                                offset: (slot * SAMPLE_COUNT as u64 + index as u64) * ROW_PITCH,
                                bytes_per_row: Some(ROW_PITCH as u32),
                                rows_per_image: Some(1),
                            },
                        },
                        wgpu::Extent3d {
                            width: 1,
                            height: 1,
                            depth_or_array_layers: 1,
                        },
                    );
                }
            }

            queue.submit(Some(encoder.finish()));
            let slice = readback.slice(..);
            let (sender, receiver) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                if sender.send(result).is_err() {
                    eprintln!(
                        "[DLSS RR] output validation receiver was dropped before the map completed"
                    );
                }
            });
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|error| format!("DLSS RR output validation GPU poll failed: {error:?}"))?;
            receiver
                .recv()
                .map_err(|error| format!("DLSS RR output validation channel failed: {error}"))?
                .map_err(|error| format!("DLSS RR output validation readback failed: {error}"))?;

            let bytes = slice.get_mapped_range().map_err(|error| {
                format!("DLSS RR output validation buffer mapping failed: {error:?}")
            })?;
            let sample_has_signal = |sample: usize| {
                // The input textures are RGBA16F. This is diagnostic context,
                // not a success condition: a valid dark scene may contain no
                // normal-range radiance at these particular sample positions.
                (0..3).any(|channel| {
                    let at = sample * ROW_PITCH as usize + channel * 2;
                    let bits = u16::from_ne_bytes([bytes[at], bytes[at + 1]]) & 0x7fff;
                    bits >= 0x0400
                })
            };
            let input_active = (0..SAMPLE_COUNT)
                .filter(|&sample| sample_has_signal(sample))
                .count();
            let input_samples: Vec<[u16; 3]> = (0..SAMPLE_COUNT)
                .map(|sample| {
                    std::array::from_fn(|channel| {
                        let at = sample * ROW_PITCH as usize + channel * 2;
                        u16::from_ne_bytes([bytes[at], bytes[at + 1]])
                    })
                })
                .collect();

            // Distinguish untouched allocation contents from a real image.
            // Individual samples may be black, but the whole validation grid
            // must not remain black after a successful reconstruction.
            let output_samples: Vec<[u16; 3]> = (0..SAMPLE_COUNT)
                .map(|sample| {
                    let base = (SAMPLE_COUNT + sample) * ROW_PITCH as usize;
                    std::array::from_fn(|channel| {
                        let at = base + channel * 2;
                        u16::from_ne_bytes([bytes[at], bytes[at + 1]])
                    })
                })
                .collect();
            let read_half = |slot: usize, sample: usize, channel: usize| {
                let at = (slot * SAMPLE_COUNT + sample) * ROW_PITCH as usize + channel * 2;
                u16::from_ne_bytes([bytes[at], bytes[at + 1]])
            };
            let guide_summary: Vec<String> = (0..SAMPLE_COUNT).map(|sample| {
                let normals = std::array::from_fn::<_, 4, _>(|c| read_half(2, sample, c));
                let diffuse = std::array::from_fn::<_, 4, _>(|c| read_half(3, sample, c));
                let specular = std::array::from_fn::<_, 4, _>(|c| read_half(4, sample, c));
                let depth_at = (5 * SAMPLE_COUNT + sample) * ROW_PITCH as usize;
                let depth = bytes.get(depth_at..depth_at + 4).and_then(|s| s.try_into().ok()).map(f32::from_ne_bytes).unwrap_or(0.0);
                let motion = [read_half(6, sample, 0), read_half(6, sample, 1)];
                format!("n={normals:04x?} da={diffuse:04x?} sa={specular:04x?} d={depth:.4} mv={motion:04x?}")
            }).collect();
            let guide_valid = (0..SAMPLE_COUNT)
                .filter(|&sample| {
                    let depth_at = (5 * SAMPLE_COUNT + sample) * ROW_PITCH as usize;
                    let depth = bytes
                        .get(depth_at..depth_at + 4)
                        .and_then(|s| s.try_into().ok())
                        .map(f32::from_ne_bytes)
                        .unwrap_or(0.0);
                    let normals_alpha = read_half(2, sample, 3);
                    let diffuse_alpha = read_half(3, sample, 3);
                    let specular_alpha = read_half(4, sample, 3);
                    let guide_alpha_valid = diffuse_alpha != 0
                        && specular_alpha != 0
                        && (depth >= 65504.0 || normals_alpha != 0);
                    depth.is_finite() && depth > 0.0 && depth <= 65504.0 && guide_alpha_valid
                })
                .count();
            let output_written = output_samples
                .iter()
                .enumerate()
                .filter(|(sample, actual)| {
                    !(0..3)
                        .all(|channel| actual[channel] == RR_VALIDATION_SENTINELS[*sample][channel])
                })
                .count();
            // A changed sentinel only proves that the UAV was touched. NGX
            // can still return a successful HRESULT and write black everywhere,
            // which used to make the viewer accept an unusable image and replace
            // the whole world with a black frame. Require at least one sampled
            // pixel to contain normal-range FP16 radiance as well.
            let output_active = output_samples
                .iter()
                .filter(|sample| sample.iter().any(|value| (*value & 0x7fff) >= 0x0400))
                .count();
            let output_zero = output_samples
                .iter()
                .filter(|sample| sample.iter().all(|value| (*value & 0x7fff) == 0))
                .count();
            let output_untouched = SAMPLE_COUNT - output_written;
            drop(bytes);
            readback.unmap();

            crate::dlss::diag(&format!(
                "[DLSS-RR] first-frame output validation: {output_written}/{SAMPLE_COUNT} sentinel pixels overwritten; input radiance {input_active}/{SAMPLE_COUNT}; output radiance {output_active}/{SAMPLE_COUNT}"
            ));
            crate::dlss::diag(&format!(
                "[DLSS-RR] first-frame RGB16F sample bits: input={input_samples:?}, output={output_samples:?}"
            ));
            crate::dlss::diag(&format!(
                "[DLSS-RR] guide readback: {guide_valid}/{SAMPLE_COUNT} samples have finite positive depth and non-zero guide alpha; samples={guide_summary:?}"
            ));
            if input_active == 0 {
                crate::dlss::diag(
                    "[DLSS-RR] validator diagnosis: prepared Color input is already black at all nine samples; investigate the prep pass/source guides",
                );
            }
            if output_untouched == SAMPLE_COUNT {
                crate::dlss::diag(
                    "[DLSS-RR] validator diagnosis: output still equals all sentinels; NGX did not write the output UAV",
                );
            } else if output_zero == SAMPLE_COUNT {
                crate::dlss::diag(
                    "[DLSS-RR] validator diagnosis: NGX overwrote the output but all nine samples are zero; inspect RR guides and input radiance",
                );
            } else if output_active == 0 {
                crate::dlss::diag(&format!(
                    "[DLSS-RR] validator diagnosis: output changed at {} samples but contains no normal-range FP16 radiance (zero samples: {output_zero}/{SAMPLE_COUNT})",
                    output_written
                ));
            }
            let first_frame = self.frame_index == 0;
            let unusable = if first_frame {
                output_written != SAMPLE_COUNT || output_active == 0
            } else {
                // Later frames no longer contain startup sentinels. Any all-black
                // sampled output during the first five frames is a temporal RR
                // failure, even if the prepared colour was also black; the caller
                // must use its in-house denoiser for this exact frame.
                output_active == 0
            };
            if unusable {
                crate::dlss::diag(&format!(
                    "[DLSS-RR] frame {} output validation failed (input radiance {input_active}/{SAMPLE_COUNT}, output radiance {output_active}/{SAMPLE_COUNT}, sentinel changes {output_written}/{SAMPLE_COUNT}); disabling RR and requesting same-frame in-house denoising",
                    self.frame_index
                ));
                return Ok(false);
            }
            Ok(true)
        }

        pub fn evaluate(
            &mut self,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            post_encoder: &mut wgpu::CommandEncoder,
            inputs: &DlssRrInputs<'_>,
            dst_output: &wgpu::Texture,
        ) -> Result<(), String> {
            let (w, h) = self.input_extent;
            let (out_w, out_h) = self.output_extent;
            if self.frame_index == 0 {
                self.initialize_first_frame_validation_pixels(queue);
            }
            // 1. Prepare noisy color, material guides, depth and motion at the
            //    render/input extent; RR reconstructs directly to output extent.
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("raywatcher dlss-rr prep"),
            });
            #[repr(C)]
            #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
            struct PrepUniformData {
                // x: layered mode, y: scene gain, z: history-valid, w: camera far in world units.
                flags: [f32; 4],
                // x: water reflections are actually traced this frame.
                guide_flags: [f32; 4],
                prev_vp_inv_vp: [[f32; 4]; 4],
                prev_unjittered_vp: [[f32; 4]; 4],
                inv_unjittered_vp: [[f32; 4]; 4],
                inv_view_to_clip: [[f32; 4]; 4],
            }
            let uniform_data = PrepUniformData {
                flags: [
                    if inputs.layered { 1.0f32 } else { 0.0 },
                    inputs.scene_albedo_gain.clamp(1.0, 9.0),
                    if inputs.history_valid && !inputs.reset {
                        1.0f32
                    } else {
                        0.0
                    },
                    inputs.far.max(1e-3),
                ],
                guide_flags: [
                    if inputs.reflections_enabled { 1.0 } else { 0.0 },
                    inputs.jitter.0,
                    inputs.jitter.1,
                    0.0,
                ],
                prev_vp_inv_vp: inputs.prev_vp_inv_vp,
                prev_unjittered_vp: inputs.prev_unjittered_vp,
                inv_unjittered_vp: inputs.inv_unjittered_vp,
                inv_view_to_clip: glam::Mat4::from_cols_array_2d(&inputs.view_to_clip)
                    .inverse()
                    .to_cols_array_2d(),
            };
            queue.write_buffer(&self.prep.flags_buf, 0, bytemuck::bytes_of(&uniform_data));
            let raster_view = inputs.raster.unwrap_or(inputs.grid_colour);
            let bg = self.prep_bg.get_or_insert_with(|| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("raywatcher dlss-rr prep"),
                    layout: &self.prep.pipelines.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(inputs.grid_colour),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(inputs.grid_reflection),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(inputs.grid_normals),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(inputs.grid_albedo),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(inputs.depth),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::Sampler(&self.prep.pipelines.sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::TextureView(raster_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: self.prep.flags_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: wgpu::BindingResource::TextureView(inputs.motion),
                        },
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: wgpu::BindingResource::TextureView(inputs.motion_coverage),
                        },
                        wgpu::BindGroupEntry {
                            binding: 10,
                            resource: wgpu::BindingResource::TextureView(inputs.grid_position),
                        },
                    ],
                })
            });
            fn attach(view: &wgpu::TextureView) -> Option<wgpu::RenderPassColorAttachment<'_>> {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })
            }
            {
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("raywatcher dlss-rr prep primary"),
                    color_attachments: &[
                        attach(&self.natives.color_view),
                        attach(&self.natives.depth_view),
                        attach(&self.natives.normals_view),
                        attach(&self.natives.diffuse_view),
                    ],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                rp.set_pipeline(&self.prep.pipelines.pipeline_primary);
                rp.set_bind_group(0, Some(&*bg), &[]);
                rp.draw(0..3, 0..1);
            }
            {
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("raywatcher dlss-rr prep secondary"),
                    color_attachments: &[
                        attach(&self.natives.specular_view),
                        attach(&self.natives.specular_hit_distance_view),
                        attach(&self.natives.mv_view),
                    ],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                rp.set_pipeline(&self.prep.pipelines.pipeline_secondary);
                rp.set_bind_group(0, Some(&*bg), &[]);
                rp.draw(0..3, 0..1);
            }

            queue.submit(Some(encoder.finish()));

            // 2. Run NVSDK_NGX_D3D12_EvaluateFeature(RayReconstruction) on DX12.
            let now = Instant::now();
            let frame_time_ms = now
                .duration_since(self.last_instant)
                .as_secs_f32()
                .mul_add(1000.0, 0.0)
                .clamp(0.1, 1000.0);
            self.last_instant = now;

            let rt_inputs = [
                self.natives.color.resource.as_mut_ptr(),
                self.natives.depth.resource.as_mut_ptr(),
                self.natives.normals.resource.as_mut_ptr(),
                self.natives.diffuse_albedo.resource.as_mut_ptr(),
                self.natives.specular_albedo.resource.as_mut_ptr(),
                self.natives.specular_hit_distance.resource.as_mut_ptr(),
            ];
            let mv_res = self.natives.mv.resource.as_mut_ptr();
            let out_res = self.natives.output.resource.as_mut_ptr();

            // Match the working DLSS Super Resolution path: measure a real
            // resource pointer against the map's D3D12 Get overload before the
            // first RR evaluation. Use a private key, not "Color", so probing
            // all Set overloads cannot leave a wrongly tagged feature input.
            if self.frame_index == 0 {
                const RESOURCE_PROBE_KEY: &str = "NGX.Viewer.DLSSRR.ResourceProbe";
                let (measured, lines) = self
                    .params
                    .resource_slot_matrix(RESOURCE_PROBE_KEY, rt_inputs[0] as *mut c_void);
                for line in lines {
                    crate::dlss::diag(&format!("[DLSS-RR]   {line}"));
                }
                let Some(slot) = measured else {
                    return Err(
                        "DLSS Ray Reconstruction disabled: NGX parameter map could not round-trip an ID3D12Resource through its D3D12 getter".to_string(),
                    );
                };
                self.param_slot = slot;
                self.params.set_resource_set_slot(slot);
                crate::dlss::diag(&format!(
                    "[DLSS-RR] verified resource parameter slot {slot} before first evaluate"
                ));
            }

            let ladder: Vec<usize> = if self.frame_index == 0 {
                self.params.resource_slot_ladder(self.param_slot)
            } else {
                vec![self.param_slot]
            };
            if ladder.is_empty() {
                return Err(
                    "DLSS Ray Reconstruction disabled: NGX map exposes no verified resource setter"
                        .to_string(),
                );
            }

            let attempt_count = ladder.len();
            let mut result = NGX_FAIL;
            let mut winning_slot = self.param_slot;
            let mut replacement: Option<Box<NgxParams>> = None;
            let mut feature_completed = false;
            let mut successful_but_unusable = 0usize;
            // The validator copies color, depth, normals, diffuse/specular albedo
            // and motion vectors to a readback buffer (leaving only
            // specular_hit_distance, rt_inputs[5], in RENDER_TARGET). Track that
            // so retry barriers match wgpu's actual COPY_SOURCE state.
            let mut readback_copy_source = false;
            // glam stores matrices column-major; NGX's void-pointer matrix
            // parameters consume row-major arrays. Transpose at the ABI edge.
            let mut w2v = glam::Mat4::from_cols_array_2d(&inputs.world_to_view)
                .transpose()
                .to_cols_array_2d();
            let mut projection = glam::Mat4::from_cols_array_2d(&inputs.view_to_clip);
            // Diagnostic A/B switch: convert a reversed-Z [0, 1] projection
            // into the conventional near=0/far=1 clip-depth convention for NGX.
            // The prep shader still uses the renderer's original reversed-Z
            // matrix to linearize the hardware depth texture.
            if std::env::var_os("PWE_DLSS_RR_STANDARD_PROJECTION").is_some() {
                let mut columns = projection.to_cols_array_2d();
                for column in &mut columns {
                    column[2] = column[3] - column[2];
                }
                projection = glam::Mat4::from_cols_array_2d(&columns);
                if self.frame_index == 0 {
                    crate::dlss::diag(
                        "[DLSS-RR] experimental standard-Z projection enabled via PWE_DLSS_RR_STANDARD_PROJECTION",
                    );
                }
            }
            let mut v2c = projection.transpose().to_cols_array_2d();

            for (attempt, slot) in ladder.into_iter().enumerate() {
                if attempt > 0 {
                    // A successful HRESULT is not sufficient evidence for RR:
                    // on some cores the feature can return success without
                    // consuming the parameter's resource overload. Retry each
                    // candidate on a fresh map and use an actual output write
                    // as the first-frame acceptance test.
                    replacement = Some(self.api.new_parameters(false));
                    if self.frame_index == 0 {
                        self.initialize_first_frame_validation_pixels(queue);
                        let flush =
                            device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("dlss-rr retry validation sentinel upload"),
                            });
                        queue.submit(Some(flush.finish()));
                    }
                }
                let params = match attempt {
                    0 => &mut self.params,
                    _ => replacement.as_mut().expect("replacement map"),
                };
                // Populate static dimensions, subrects, constants, and native
                // resource pointers once on frame 0 (or on a retry map).
                if self.frame_index == 0 || attempt > 0 {
                    params.set_resource_set_slot(slot);
                    // A replacement map is a fresh Create/Evaluate parameter
                    // block, not merely a per-frame resource container. Repeat
                    // every key used to initialize the RR feature.
                    params.set_u32(P_CREATION_NODE_MASK, 1);
                    params.set_u32(P_VISIBILITY_NODE_MASK, 1);
                    params.set_i32(
                        P_PERF_QUALITY,
                        ngx_perf_quality_for_extents(self.input_extent, self.output_extent),
                    );
                    params.set_i32(P_CREATE_FLAGS, NGX_DLSSD_CREATE_FLAGS);
                    params.set_i32(P_DENOISE_MODE, NGX_DENOISE_MODE_DL_UNIFIED);
                    params.set_u32(P_ROUGHNESS_MODE, NGX_ROUGHNESS_MODE_PACKED);
                    params.set_u32(P_USE_HW_DEPTH, NGX_DEPTH_TYPE_LINEAR);
                    params.set_i32(P_OUTPUT_SUBRECTS, 0);
                    params.set_f32(P_MV_SCALE_X, 1.0);
                    params.set_f32(P_MV_SCALE_Y, 1.0);
                    params.set_f32(P_PRE_EXPOSURE, 1.0);
                    params.set_f32(P_EXPOSURE_SCALE, 1.0);
                    params.set_u32(P_TONEMAPPER_TYPE, 0);
                    params.set_i32(P_INDICATOR_INVERT_X, 0);
                    params.set_i32(P_INDICATOR_INVERT_Y, 0);
                    for name in P_ZERO_SUBRECTS {
                        params.set_u32(name, 0);
                    }
                    params.set_u32(P_RENDER_WIDTH, w);
                    params.set_u32(P_RENDER_HEIGHT, h);
                    for (name, val) in [
                        (P_WIDTH, w),
                        (P_HEIGHT, h),
                        (P_OUT_WIDTH, out_w),
                        (P_OUT_HEIGHT, out_h),
                        (P_RESOURCE_WIDTH, w),
                        (P_RESOURCE_HEIGHT, h),
                        (P_RESOURCE_OUT_WIDTH, out_w),
                        (P_RESOURCE_OUT_HEIGHT, out_h),
                    ] {
                        params.set_u32(name, val);
                    }
                    for name in P_NULL_RESOURCES {
                        params.set_d3d12_resource(name, std::ptr::null_mut());
                    }
                    params.set_d3d12_resource(P_COLOR, rt_inputs[0] as *mut c_void);
                    params.set_d3d12_resource(P_DEPTH, rt_inputs[1] as *mut c_void);
                    params.set_d3d12_resource(P_MOTION_VECTORS, mv_res as *mut c_void);
                    params.set_d3d12_resource(P_OUTPUT, out_res as *mut c_void);
                    params.set_d3d12_resource(P_GBUFFER_NORMALS, rt_inputs[2] as *mut c_void);
                    // The NVIDIA helper binds the packed normal/roughness plane
                    // to both guide slots, even when Packed roughness mode is set.
                    params.set_d3d12_resource(P_GBUFFER_ROUGHNESS, rt_inputs[2] as *mut c_void);
                    params.set_d3d12_resource(P_DIFFUSE_ALBEDO, rt_inputs[3] as *mut c_void);
                    params.set_d3d12_resource(P_SPECULAR_ALBEDO, rt_inputs[4] as *mut c_void);
                    params.set_d3d12_resource(P_SPECULAR_HIT_DISTANCE, rt_inputs[5] as *mut c_void);
                }
                // Same convention as the DLSS SR path (`docs/dlss-fidelity.md`):
                // report the projection jitter the world was rendered with.
                params.set_f32(P_JITTER_X, inputs.jitter.0);
                params.set_f32(P_JITTER_Y, inputs.jitter.1);
                params.set_i32(P_RESET, i32::from(inputs.reset || self.frame_index == 0));
                params.set_f32(P_FRAME_TIME_MS, frame_time_ms);
                params.set_void_pointer(P_WORLD_TO_VIEW, w2v.as_mut_ptr() as *mut c_void);
                params.set_void_pointer(P_VIEW_TO_CLIP, v2c.as_mut_ptr() as *mut c_void);

                if self.frame_index == 0 {
                    for (name, key) in [
                        ("Color", P_COLOR),
                        ("Depth", P_DEPTH),
                        ("MotionVectors", P_MOTION_VECTORS),
                        ("Output", P_OUTPUT),
                        ("GBuffer.Normals", P_GBUFFER_NORMALS),
                        ("GBuffer.Roughness", P_GBUFFER_ROUGHNESS),
                        ("DiffuseAlbedo", P_DIFFUSE_ALBEDO),
                        ("SpecularAlbedo", P_SPECULAR_ALBEDO),
                        ("SpecularHitDistance", P_SPECULAR_HIT_DISTANCE),
                    ] {
                        crate::dlss::diag(&format!(
                            "[DLSS-RR] parameter {name}: {}",
                            params.describe_pointer_gets(key)
                        ));
                    }
                }

                let slot_idx = self.ring.acquire("DLSS-RR-Eval")?;
                let list = self.ring.slot_mut(slot_idx).list.as_mut_ptr();

                unsafe {
                    let mut before: [d12::D3D12_RESOURCE_BARRIER; 8] = zeroed();
                    for (i, res) in rt_inputs.iter().enumerate() {
                        before[i].Type = d12::D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                        *before[i].u.Transition_mut() = d12::D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: *res,
                            Subresource: d12::D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: if readback_copy_source && i != 5 {
                                d12::D3D12_RESOURCE_STATE_COPY_SOURCE
                            } else {
                                d12::D3D12_RESOURCE_STATE_RENDER_TARGET
                            },
                            StateAfter: d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        };
                    }
                    before[6].Type = d12::D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                    *before[6].u.Transition_mut() = d12::D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: mv_res,
                        Subresource: d12::D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: if readback_copy_source {
                            d12::D3D12_RESOURCE_STATE_COPY_SOURCE
                        } else {
                            d12::D3D12_RESOURCE_STATE_RENDER_TARGET
                        },
                        StateAfter: d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    };
                    // Frame zero starts in COPY_DEST and each retry reinitializes
                    // the sentinels there. Later frames park output in COPY_SOURCE.
                    let out_wgpu_state = if self.frame_index == 0 {
                        d12::D3D12_RESOURCE_STATE_COPY_DEST
                    } else {
                        d12::D3D12_RESOURCE_STATE_COPY_SOURCE
                    };
                    before[7].Type = d12::D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                    *before[7].u.Transition_mut() = d12::D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: out_res,
                        Subresource: d12::D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: out_wgpu_state,
                        StateAfter: d12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    };
                    (*list).ResourceBarrier(before.len() as u32, before.as_ptr());
                }

                result = unsafe {
                    (self.api.evaluate_feature)(
                        list as *mut c_void,
                        self.handle,
                        params.as_ptr(),
                        std::ptr::null(),
                    )
                };
                // Log only during startup validation or on failure to avoid spamming session.log every frame.
                if self.frame_index < 5 || !crate::dlss::succeeded(result) {
                    crate::dlss::diag(&format!(
                        "[DLSS-RR] EvaluateFeature attempt {} via resource Set slot {slot}: {} (0x{result:08x})",
                        attempt + 1,
                        crate::dlss::result_name(result)
                    ));
                }

                unsafe {
                    let mut after: [d12::D3D12_RESOURCE_BARRIER; 8] = zeroed();
                    for (i, res) in rt_inputs.iter().enumerate() {
                        after[i].Type = d12::D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                        *after[i].u.Transition_mut() = d12::D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: *res,
                            Subresource: d12::D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            // Keep every read-back input in the COPY_SOURCE state
                            // wgpu last observed; specular_hit_distance (i == 5)
                            // was not read back and returns to RENDER_TARGET.
                            StateAfter: if readback_copy_source && i != 5 {
                                d12::D3D12_RESOURCE_STATE_COPY_SOURCE
                            } else {
                                d12::D3D12_RESOURCE_STATE_RENDER_TARGET
                            },
                        };
                    }
                    after[6].Type = d12::D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                    *after[6].u.Transition_mut() = d12::D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: mv_res,
                        Subresource: d12::D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: d12::D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        StateAfter: if readback_copy_source {
                            d12::D3D12_RESOURCE_STATE_COPY_SOURCE
                        } else {
                            d12::D3D12_RESOURCE_STATE_RENDER_TARGET
                        },
                    };
                    let out_wgpu_state = if self.frame_index == 0 {
                        d12::D3D12_RESOURCE_STATE_COPY_DEST
                    } else {
                        d12::D3D12_RESOURCE_STATE_COPY_SOURCE
                    };
                    after[7].Type = d12::D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                    *after[7].u.Transition_mut() = d12::D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: out_res,
                        Subresource: d12::D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: d12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        StateAfter: out_wgpu_state,
                    };
                    (*list).ResourceBarrier(after.len() as u32, after.as_ptr());
                }

                self.ring.retire(slot_idx, &self.queue, "DLSS-RR-Eval")?;

                if !crate::dlss::succeeded(result) {
                    continue;
                }
                // Only startup frames are validated. Reset frames (camera cuts) would
                // otherwise stall the pipeline on a blocking GPU readback even though
                // the feature is already proven.
                if self.frame_index < 5 {
                    let output_written = self.verify_first_frame_output(device, queue)?;
                    readback_copy_source = true;
                    if !output_written {
                        successful_but_unusable += 1;
                        crate::dlss::diag(&format!(
                            "[DLSS-RR] EvaluateFeature succeeded with Set slot {slot}, but frame {} validation failed; rejecting RR so the caller uses the in-house denoiser on this same frame",
                            self.frame_index
                        ));
                        continue;
                    }
                }

                winning_slot = slot;
                feature_completed = true;
                break;
            }

            if !feature_completed {
                if !super::DUMPED_RR_NGX_LOGS.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    crate::dlss::loader::dump_ngx_log_files();
                }
                if successful_but_unusable > 0 {
                    return Err(format!(
                        "DLSS Ray Reconstruction returned success but produced no usable first-frame image with any of the {attempt_count} resource setter variants ({successful_but_unusable} success/unusable attempts; last result {}); RR disabled and the in-house denoiser will be used",
                        crate::dlss::result_name(result)
                    ));
                }
                return Err(format!(
                    "DLSS Ray Reconstruction EvaluateFeature failed for all {attempt_count} resource setter variants ({})",
                    crate::dlss::result_name(result)
                ));
            }
            if let Some(map) = replacement {
                self.params = map;
            }
            self.param_slot = winning_slot;
            self.frame_index = self.frame_index.saturating_add(1);

            // 3. Record the output copy into the caller's post-RR encoder so it
            // batches with the final blit in a single queue submission.
            post_encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.natives.output.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: dst_output,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: out_w.min(dst_output.width()),
                    height: out_h.min(dst_output.height()),
                    depth_or_array_layers: 1,
                },
            );
            Ok(())
        }
    }
    #[cfg(test)]
    mod prep_gpu_tests {
        use super::PrepPipeline;

        #[test]
        fn ngx_perf_quality_maps_upscale_ratios() {
            use super::ngx_perf_quality_for_extents;
            assert_eq!(
                ngx_perf_quality_for_extents((1920, 1080), (1920, 1080)),
                super::NGX_PERF_QUALITY_DLAA
            );
            assert_eq!(
                ngx_perf_quality_for_extents((1280, 720), (1920, 1080)),
                super::NGX_PERF_QUALITY_MAX_QUALITY
            );
            assert_eq!(
                ngx_perf_quality_for_extents((1512, 850), (2560, 1440)),
                super::NGX_PERF_QUALITY_BALANCED
            );
            assert_eq!(
                ngx_perf_quality_for_extents((1280, 720), (2560, 1440)),
                super::NGX_PERF_QUALITY_MAX_PERF
            );
            assert_eq!(
                ngx_perf_quality_for_extents((1280, 720), (3840, 2160)),
                super::NGX_PERF_QUALITY_ULTRA_PERFORMANCE
            );
        }

        const EXTENT: u32 = 4;
        const PITCH: u32 = 256;

        fn texture(
            device: &wgpu::Device,
            label: &str,
            format: wgpu::TextureFormat,
            usage: wgpu::TextureUsages,
        ) -> wgpu::Texture {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: EXTENT,
                    height: EXTENT,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        }

        fn rows(pixel: &[u8]) -> Vec<u8> {
            let row = pixel.len() as u32 * EXTENT;
            let mut data = Vec::with_capacity((row * EXTENT) as usize);
            for _ in 0..EXTENT {
                data.extend_from_slice(pixel);
            }
            data
        }

        fn upload(queue: &wgpu::Queue, texture: &wgpu::Texture, data: &[u8], bytes_per_row: u32) {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(EXTENT),
                },
                wgpu::Extent3d {
                    width: EXTENT,
                    height: EXTENT,
                    depth_or_array_layers: 1,
                },
            );
        }

        fn rgba16(values: [[u16; 4]; EXTENT as usize]) -> Vec<u8> {
            let mut out = Vec::with_capacity(EXTENT as usize * 8);
            for pixel in values {
                for value in pixel {
                    out.extend_from_slice(&value.to_le_bytes());
                }
            }
            rows(&out)
        }

        fn half_to_f32(bits: u16) -> f32 {
            let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0 };
            let exponent = (bits >> 10) & 0x1f;
            let mantissa = (bits & 0x03ff) as f32 / 1024.0;
            if exponent == 0 {
                sign * mantissa * 2f32.powi(-14)
            } else if exponent == 0x1f {
                if mantissa == 0.0 {
                    sign * f32::INFINITY
                } else {
                    f32::NAN
                }
            } else {
                sign * (1.0 + mantissa) * 2f32.powi(exponent as i32 - 15)
            }
        }

        fn rgba16_at(data: &[u8], channel: usize) -> f32 {
            half_to_f32(u16::from_le_bytes([
                data[channel * 2],
                data[channel * 2 + 1],
            ]))
        }

        fn read(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Vec<u8> {
            let slice = buffer.slice(..);
            let (sender, receiver) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            receiver.recv().unwrap().unwrap();
            let data = slice.get_mapped_range().unwrap().to_vec();
            buffer.unmap();
            data
        }

        #[test]
        fn the_split_prep_pass_writes_non_black_dlss_rr_guides() {
            let instance = wgpu::Instance::default();
            let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default()))
            else {
                eprintln!("dlss-rr prep GPU test skipped: no WGPU adapter");
                return;
            };
            let adapter_limits = adapter.limits();
            let mut required_limits =
                wgpu::Limits::downlevel_defaults().using_resolution(adapter_limits.clone());
            required_limits.max_color_attachments = adapter_limits
                .max_color_attachments
                .max(required_limits.max_color_attachments);
            required_limits.max_color_attachment_bytes_per_sample = adapter_limits
                .max_color_attachment_bytes_per_sample
                .max(required_limits.max_color_attachment_bytes_per_sample);
            let (device, queue) =
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                    label: None,
                    required_features: wgpu::Features::empty(),
                    required_limits,
                    experimental_features: wgpu::ExperimentalFeatures::disabled(),
                    memory_hints: wgpu::MemoryHints::Performance,
                    trace: wgpu::Trace::Off,
                }))
                .expect("dlss-rr prep test device");

            let prep = PrepPipeline::new(
                &device,
                std::sync::Arc::new(super::super::DlssRrPrepPipelines::new(&device)),
            );
            let sampled = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
            let grid_colour = texture(
                &device,
                "prep grid colour",
                wgpu::TextureFormat::Rgba16Float,
                sampled,
            );
            let grid_reflection = texture(
                &device,
                "prep grid reflection",
                wgpu::TextureFormat::Rgba16Float,
                sampled,
            );
            let grid_normals = texture(
                &device,
                "prep grid normals",
                wgpu::TextureFormat::Rgba16Float,
                sampled,
            );
            let grid_albedo = texture(
                &device,
                "prep grid albedo",
                wgpu::TextureFormat::Rgba16Float,
                sampled,
            );
            let grid_position = texture(
                &device,
                "prep grid position",
                wgpu::TextureFormat::Rgba32Float,
                sampled,
            );
            let depth = texture(
                &device,
                "prep depth",
                wgpu::TextureFormat::Depth32Float,
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            );
            let input_depth_view = depth.create_view(&Default::default());
            let raster = texture(
                &device,
                "prep raster",
                wgpu::TextureFormat::Rgba16Float,
                sampled,
            );
            let object_mv = texture(
                &device,
                "prep object mv",
                wgpu::TextureFormat::Rg16Float,
                sampled,
            );
            let object_coverage = texture(
                &device,
                "prep object coverage",
                wgpu::TextureFormat::R8Unorm,
                sampled,
            );

            // Exact binary values: 0.25=0x3400, 0.5=0x3800, 0.75=0x3a00, 1=0x3c00.
            let colour_pixel = [0x3400u16, 0x3800, 0x3a00, 0x3c00];
            let normal_pixel = [0u16, 0, 0x3c00, 0x3800];
            let albedo_pixel = [0x3a00u16, 0x3800, 0x3400, 0x3400];
            let raster_pixel = [0x3800u16, 0x3400, 0x3a00, 0x3c00];
            upload(
                &queue,
                &grid_colour,
                &rgba16([colour_pixel; EXTENT as usize]),
                32,
            );
            upload(
                &queue,
                &grid_reflection,
                &rgba16([[0; 4]; EXTENT as usize]),
                32,
            );
            upload(
                &queue,
                &grid_normals,
                &rgba16([normal_pixel; EXTENT as usize]),
                32,
            );
            upload(
                &queue,
                &grid_albedo,
                &rgba16([albedo_pixel; EXTENT as usize]),
                32,
            );
            let grid_positions: Vec<[f32; 4]> = (0..EXTENT)
                .flat_map(|y| {
                    (0..EXTENT).map(move |x| {
                        let ndc_x = ((x as f32 + 0.5) / EXTENT as f32) * 2.0 - 1.0;
                        let ndc_y = 1.0 - ((y as f32 + 0.5) / EXTENT as f32) * 2.0;
                        let distance = (ndc_x * ndc_x + ndc_y * ndc_y + 0.25).max(0.0).sqrt();
                        [0.0, 0.0, 0.0, distance]
                    })
                })
                .collect();
            upload(
                &queue,
                &grid_position,
                bytemuck::cast_slice(&grid_positions),
                EXTENT * 16,
            );
            upload(
                &queue,
                &raster,
                &rgba16([raster_pixel; EXTENT as usize]),
                32,
            );
            upload(
                &queue,
                &object_mv,
                &vec![0u8; (EXTENT * EXTENT * 4) as usize],
                16,
            );
            upload(
                &queue,
                &object_coverage,
                &vec![0u8; (EXTENT * EXTENT) as usize],
                4,
            );

            // layered=0, gain=1, history invalid, far=100, reflections enabled;
            // identity inverse view-projection keeps linear depth at 0.5.
            let mut uniform = [0f32; 40];
            uniform[0..4].copy_from_slice(&[0.0, 1.0, 0.0, 100.0]);
            uniform[4] = 1.0;
            for matrix in [8usize, 24usize] {
                for diagonal in 0..4 {
                    uniform[matrix + diagonal * 5] = 1.0;
                }
            }
            queue.write_buffer(&prep.flags_buf, 0, bytemuck::cast_slice(&uniform));

            let target_usage =
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
            let out_colour = texture(
                &device,
                "prep out colour",
                wgpu::TextureFormat::Rgba16Float,
                target_usage,
            );
            let out_depth = texture(
                &device,
                "prep out depth",
                wgpu::TextureFormat::R32Float,
                target_usage,
            );
            let out_normals = texture(
                &device,
                "prep out normals",
                wgpu::TextureFormat::Rgba16Float,
                target_usage,
            );
            let out_diffuse = texture(
                &device,
                "prep out diffuse",
                wgpu::TextureFormat::Rgba16Float,
                target_usage,
            );
            let out_specular = texture(
                &device,
                "prep out specular",
                wgpu::TextureFormat::Rgba16Float,
                target_usage,
            );
            let out_hit = texture(
                &device,
                "prep out hit distance",
                wgpu::TextureFormat::R32Float,
                target_usage,
            );
            let out_mv = texture(
                &device,
                "prep out motion",
                wgpu::TextureFormat::Rg16Float,
                target_usage,
            );

            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("dlss-rr prep test"),
                layout: &prep.pipelines.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(
                            &grid_colour.create_view(&Default::default()),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(
                            &grid_reflection.create_view(&Default::default()),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(
                            &grid_normals.create_view(&Default::default()),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(
                            &grid_albedo.create_view(&Default::default()),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&input_depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Sampler(&prep.pipelines.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(
                            &raster.create_view(&Default::default()),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: prep.flags_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(
                            &object_mv.create_view(&Default::default()),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: wgpu::BindingResource::TextureView(
                            &object_coverage.create_view(&Default::default()),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: wgpu::BindingResource::TextureView(
                            &grid_position.create_view(&Default::default()),
                        ),
                    },
                ],
            });
            fn attach(view: &wgpu::TextureView) -> Option<wgpu::RenderPassColorAttachment<'_>> {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })
            }
            let colour_view = out_colour.create_view(&Default::default());
            let depth_view = out_depth.create_view(&Default::default());
            let normals_view = out_normals.create_view(&Default::default());
            let diffuse_view = out_diffuse.create_view(&Default::default());
            let specular_view = out_specular.create_view(&Default::default());
            let hit_view = out_hit.create_view(&Default::default());
            let mv_view = out_mv.create_view(&Default::default());
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let _depth_clear = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("dlss-rr prep test depth fill"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &input_depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.5),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
            }
            {
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("dlss-rr prep test primary"),
                    color_attachments: &[
                        attach(&colour_view),
                        attach(&depth_view),
                        attach(&normals_view),
                        attach(&diffuse_view),
                    ],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                rp.set_pipeline(&prep.pipelines.pipeline_primary);
                rp.set_bind_group(0, &bind, &[]);
                rp.draw(0..3, 0..1);
            }
            {
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("dlss-rr prep test secondary"),
                    color_attachments: &[
                        attach(&specular_view),
                        attach(&hit_view),
                        attach(&mv_view),
                    ],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                rp.set_pipeline(&prep.pipelines.pipeline_secondary);
                rp.set_bind_group(0, &bind, &[]);
                rp.draw(0..3, 0..1);
            }
            let readback = |device: &wgpu::Device| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("dlss-rr prep test readback"),
                    size: PITCH as u64 * EXTENT as u64,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                })
            };
            let buffers: Vec<wgpu::Buffer> = (0..7).map(|_| readback(&device)).collect();
            for (texture, buffer) in [
                &out_colour,
                &out_depth,
                &out_normals,
                &out_diffuse,
                &out_specular,
                &out_hit,
                &out_mv,
            ]
            .into_iter()
            .zip(&buffers)
            {
                encoder.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(PITCH),
                            rows_per_image: Some(EXTENT),
                        },
                    },
                    wgpu::Extent3d {
                        width: EXTENT,
                        height: EXTENT,
                        depth_or_array_layers: 1,
                    },
                );
            }
            queue.submit(Some(encoder.finish()));

            let colour = read(&device, &buffers[0]);
            let depth_out = read(&device, &buffers[1]);
            let normals = read(&device, &buffers[2]);
            let diffuse = read(&device, &buffers[3]);
            let specular = read(&device, &buffers[4]);
            let hit = read(&device, &buffers[5]);
            let motion = read(&device, &buffers[6]);

            for (channel, expected) in [0.25f32, 0.5, 0.75, 1.0].into_iter().enumerate() {
                let actual = rgba16_at(&colour, channel);
                assert!(
                    (actual - expected).abs() < 0.01,
                    "prepared colour guide is wrong/black at channel {channel}: {actual} (expected {expected})"
                );
            }
            for (channel, expected) in [0.0f32, 0.0, 1.0, 0.5].into_iter().enumerate() {
                let actual = rgba16_at(&normals, channel);
                assert!(
                    (actual - expected).abs() < 0.01,
                    "prepared normal/roughness guide is wrong at channel {channel}: {actual} (expected {expected})"
                );
            }
            for (channel, expected) in [0.75f32, 0.5, 0.25, 1.0].into_iter().enumerate() {
                let actual = rgba16_at(&diffuse, channel);
                assert!(
                    (actual - expected).abs() < 0.01,
                    "prepared diffuse guide is wrong at channel {channel}: {actual} (expected {expected})"
                );
            }
            for (channel, expected) in [0.25f32, 0.25, 0.25, 1.0].into_iter().enumerate() {
                let actual = rgba16_at(&specular, channel);
                assert!(
                    (actual - expected).abs() < 0.01,
                    "prepared specular guide is wrong at channel {channel}: {actual} (expected {expected})"
                );
            }
            let linear_depth = f32::from_le_bytes(depth_out[0..4].try_into().unwrap());
            assert!(
                linear_depth.is_finite() && (linear_depth - 0.5).abs() < 0.01,
                "prepared linear depth is wrong: {linear_depth}"
            );
            let hit_distance = f32::from_le_bytes(hit[0..4].try_into().unwrap());
            assert!(
                hit_distance == 0.0,
                "non-water hit distance must be zero: {hit_distance}"
            );
            let motion_x = u16::from_le_bytes([motion[0], motion[1]]) & 0x7fff;
            let motion_y = u16::from_le_bytes([motion[2], motion[3]]) & 0x7fff;
            assert!(
                motion_x == 0 && motion_y == 0,
                "still camera motion must be zero: {:?}",
                &motion[0..4]
            );
        }
    }
}

#[cfg(windows)]
pub use dlss_rr::DlssRayReconstructor;

#[cfg(not(windows))]
pub struct DlssRayReconstructor;

#[cfg(not(windows))]
impl DlssRayReconstructor {
    pub fn new(
        _device: &wgpu::Device,
        _sdk_dir: &Path,
        _input_extent: (u32, u32),
        _output_extent: (u32, u32),
    ) -> Result<Self, String> {
        Err("DLSS Ray Reconstruction is Windows + DX12 only".into())
    }

    pub fn extents(&self) -> ((u32, u32), (u32, u32)) {
        ((0, 0), (0, 0))
    }

    pub fn invalidate_prep(&mut self) {}

    pub fn evaluate(
        &mut self,
        _device: &wgpu::Device,
        _queue: &wgpu::Queue,
        _post_encoder: &mut wgpu::CommandEncoder,
        _inputs: &DlssRrInputs<'_>,
        _dst_output: &wgpu::Texture,
    ) -> Result<(), String> {
        Err("DLSS Ray Reconstruction is Windows + DX12 only".into())
    }
}

#[cfg(windows)]
mod ffi {
    //! The FFX denoiser API, transcribed from `sdk/include/denoisers/ffx_denoiser.h`.
    //!
    //! The FFX API is versioned by descriptor type, not by symbol: every entry
    //! point is one of the five `ffx*` functions, and which effect runs is
    //! decided by the header `type` of the descriptor passed in. The denoiser is
    //! effect id `0x00050000`, so a descriptor type is
    //! `(effect & 0x00ff0000) | (sub & !0x00ff0000)` — the same
    //! `FFX_API_MAKE_EFFECT_SUB_ID` macro the header expands.
    #![allow(dead_code)]

    use super::Probe;
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    pub const FFX_DENOISER_VERSION: u32 = (1 << 22) | (2 << 12) | 1;
    pub const FFX_API_EFFECT_ID_DENOISER: u64 = 0x0005_0000;
    pub const FFX_API_EFFECT_MASK: u64 = 0x00ff_0000;
    /// `FFX_API_MAKE_EFFECT_SUB_ID(effect, sub)` as defined in
    /// `sdk/include/api/ffx_api.h`.
    pub const fn sub_id(effect: u64, sub: u64) -> u64 {
        (effect & FFX_API_EFFECT_MASK) | (sub & !FFX_API_EFFECT_MASK)
    }
    pub const CREATE_DESC_TYPE_DENOISER: u64 = sub_id(FFX_API_EFFECT_ID_DENOISER, 0x01);
    pub const CONFIGURE_DESC_TYPE_DENOISER_KEYVALUE: u64 = sub_id(FFX_API_EFFECT_ID_DENOISER, 0x21);
    pub const DISPATCH_DESC_TYPE_DENOISER: u64 = sub_id(FFX_API_EFFECT_ID_DENOISER, 0x41);
    pub const DISPATCH_DESC_TYPE_DENOISER_AMBIENT_OCCLUSION: u64 =
        sub_id(FFX_API_EFFECT_ID_DENOISER, 0x43);
    pub const DISPATCH_DESC_TYPE_DENOISER_DIRECT_DIFFUSE: u64 =
        sub_id(FFX_API_EFFECT_ID_DENOISER, 0x44);
    pub const DISPATCH_DESC_TYPE_DENOISER_DIRECT_SPECULAR: u64 =
        sub_id(FFX_API_EFFECT_ID_DENOISER, 0x45);
    pub const DISPATCH_DESC_TYPE_DENOISER_DOMINANT_LIGHT: u64 =
        sub_id(FFX_API_EFFECT_ID_DENOISER, 0x46);
    pub const DISPATCH_DESC_TYPE_DENOISER_INDIRECT_DIFFUSE: u64 =
        sub_id(FFX_API_EFFECT_ID_DENOISER, 0x47);
    pub const DISPATCH_DESC_TYPE_DENOISER_INDIRECT_SPECULAR: u64 =
        sub_id(FFX_API_EFFECT_ID_DENOISER, 0x48);
    pub const DISPATCH_DESC_TYPE_DENOISER_SPECULAR_OCCLUSION: u64 =
        sub_id(FFX_API_EFFECT_ID_DENOISER, 0x49);

    pub const SIGNAL_AMBIENT_OCCLUSION: u32 = 1;
    pub const SIGNAL_DIRECT_DIFFUSE: u32 = 2;
    pub const SIGNAL_DIRECT_SPECULAR: u32 = 4;
    pub const SIGNAL_DOMINANT_LIGHT: u32 = 8;
    pub const SIGNAL_INDIRECT_DIFFUSE: u32 = 16;
    pub const SIGNAL_INDIRECT_SPECULAR: u32 = 32;
    pub const SIGNAL_SPECULAR_OCCLUSION: u32 = 64;

    pub const DISPATCH_FLAG_RESET: u32 = 1;
    pub const DISPATCH_FLAG_NON_ENCODED_ALBEDO: u32 = 2;

    pub const CREATE_FLAG_VALIDATION: u32 = 2;
    pub const RETURN_OK: u32 = 0;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Header {
        pub r#type: u64,
        pub p_next: *mut Header,
    }

    impl Header {
        pub fn new(r#type: u64) -> Self {
            Self {
                r#type,
                p_next: std::ptr::null_mut(),
            }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Dimensions2D {
        pub width: u32,
        pub height: u32,
    }

    /// `FfxApiFloatCoords3D`.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct Coords3D {
        pub x: f32,
        pub y: f32,
        pub z: f32,
    }

    /// `FfxApiResource`.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Resource {
        pub resource: *mut c_void,
        pub kind: u32,
        pub format: u32,
        pub width: u32,
        pub height: u32,
        pub depth: u32,
        pub mip_count: u32,
        pub flags: u32,
        pub usage: u32,
        pub state: u32,
    }

    impl Resource {
        pub const EMPTY: Resource = Resource {
            resource: std::ptr::null_mut(),
            kind: 0,
            format: 0,
            width: 0,
            height: 0,
            depth: 0,
            mip_count: 0,
            flags: 0,
            usage: 0,
            state: 0,
        };
    }

    pub const RESOURCE_TYPE_TEXTURE2D: u32 = 2;
    pub const RESOURCE_USAGE_UAV: u32 = 1 << 1;
    pub const RESOURCE_STATE_UNORDERED_ACCESS: u32 = 1 << 1;
    pub const RESOURCE_STATE_PIXEL_COMPUTE_READ: u32 = (1 << 2) | (1 << 3);
    pub const SURFACE_FORMAT_R16G16B16A16_FLOAT: u32 = 20;
    pub const SURFACE_FORMAT_R32_FLOAT: u32 = 28;
    pub const SURFACE_FORMAT_R8G8B8A8_UNORM: u32 = 10;
    pub const SURFACE_FORMAT_R16G16_FLOAT: u32 = 18;
    pub const SURFACE_FORMAT_R16_UINT: u32 = 41;

    #[repr(C)]
    pub struct CreateContextDescDenoiser {
        pub header: Header,
        pub version: u32,
        pub max_render_size: Dimensions2D,
        pub signal_flags: u32,
        pub checkerboard_signal_flags: u32,
        pub flags: u32,
    }

    #[repr(C)]
    pub struct DispatchDescDenoiser {
        pub header: Header,
        pub command_list: *mut c_void,
        pub linear_depth: Resource,
        pub motion_vectors: Resource,
        pub normals: Resource,
        pub specular_albedo: Resource,
        pub diffuse_albedo: Resource,
        pub motion_vector_scale: Coords3D,
        pub jitter_offsets: [f32; 2],
        pub camera_position_delta: Coords3D,
        pub view: [[f32; 4]; 4],
        pub projection: [[f32; 4]; 4],
        pub linear_depth_bounds: [f32; 2],
        pub render_size: Dimensions2D,
        pub frame_index: u32,
        pub flags: u32,
    }

    #[repr(C)]
    pub struct Signal {
        pub input: Resource,
        pub output: Resource,
        pub checkerboard_origin: u32,
    }

    #[repr(C)]
    pub struct DispatchDescSignal {
        pub header: Header,
        pub signal: Signal,
    }

    #[repr(C)]
    pub struct DispatchDescDominantLight {
        pub header: Header,
        pub signal: Signal,
        pub direction: Coords3D,
        pub emission: Coords3D,
        pub angular_radius: f32,
    }

    pub type PfnCreateContext =
        unsafe extern "C" fn(*mut *mut c_void, *mut Header, *const c_void) -> u32;
    pub type PfnDestroyContext = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> u32;
    pub type PfnQuery = unsafe extern "C" fn(*mut *mut c_void, *mut Header) -> u32;
    pub type PfnDispatch = unsafe extern "C" fn(*mut *mut c_void, *const Header) -> u32;
    pub type PfnConfigure = unsafe extern "C" fn(*mut *mut c_void, *const Header) -> u32;

    /// The five FFX entry points, loaded from the denoiser DLL.
    pub struct FfxDenoiser {
        handle: winapi::shared::minwindef::HMODULE,
        pub create_context: PfnCreateContext,
        pub destroy_context: PfnDestroyContext,
        pub query: PfnQuery,
        pub dispatch: PfnDispatch,
        pub configure: PfnConfigure,
    }

    impl Drop for FfxDenoiser {
        fn drop(&mut self) {
            unsafe { winapi::um::libloaderapi::FreeLibrary(self.handle) };
        }
    }

    impl FfxDenoiser {
        pub fn load(dir: &Path) -> Result<Self, String> {
            let candidate = dir.join(super::FSR_RR_DLL);
            if !candidate.is_file() {
                return Err(format!("{} not found", candidate.display()));
            }
            let wide: Vec<u16> = candidate
                .as_os_str()
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            let handle = unsafe { winapi::um::libloaderapi::LoadLibraryW(wide.as_ptr()) };
            if handle.is_null() {
                return Err(format!("LoadLibraryW({}) failed", candidate.display()));
            }
            let get = |name: &[u8]| -> Result<*const c_void, String> {
                let proc = unsafe {
                    winapi::um::libloaderapi::GetProcAddress(handle, name.as_ptr() as *const i8)
                };
                if proc.is_null() {
                    Err(format!(
                        "GetProcAddress({}) failed",
                        String::from_utf8_lossy(&name[..name.len().saturating_sub(1)])
                    ))
                } else {
                    Ok(proc as *const c_void)
                }
            };
            let loaded: Result<Self, String> = (|| {
                Ok(Self {
                    handle,
                    create_context: unsafe { std::mem::transmute(get(b"ffxCreateContext\0")?) },
                    destroy_context: unsafe { std::mem::transmute(get(b"ffxDestroyContext\0")?) },
                    query: unsafe { std::mem::transmute(get(b"ffxQuery\0")?) },
                    dispatch: unsafe { std::mem::transmute(get(b"ffxDispatch\0")?) },
                    configure: unsafe { std::mem::transmute(get(b"ffxConfigure\0")?) },
                })
            })();
            if loaded.is_err() {
                unsafe { winapi::um::libloaderapi::FreeLibrary(handle) };
            }
            loaded
        }
    }

    pub fn signal_flags(effects: super::super::plan::Effects) -> u32 {
        let mut flags = 0;
        if effects.ambient_occlusion {
            flags |= SIGNAL_AMBIENT_OCCLUSION;
        }
        if effects.lighting {
            flags |= SIGNAL_DIRECT_DIFFUSE;
        }
        if effects.reflections {
            flags |= SIGNAL_DIRECT_SPECULAR;
        }
        if effects.global_illumination {
            flags |= SIGNAL_INDIRECT_DIFFUSE;
        }
        if effects.shadows {
            flags |= SIGNAL_DOMINANT_LIGHT;
        }
        flags
    }

    pub fn probe(dir: &Path) -> Probe {
        match FfxDenoiser::load(dir) {
            Ok(_) => Probe::available(format!("{} loaded", super::FSR_RR_DLL)),
            Err(error) => Probe::unavailable(error),
        }
    }
}

#[cfg(windows)]
pub use ffi::FfxDenoiser;

#[cfg(not(windows))]
mod ffi_stub {
    use super::Probe;
    use std::path::Path;

    #[derive(Debug)]
    pub struct FfxDenoiser {
        pub _private: (),
    }

    impl FfxDenoiser {
        pub fn load(_dir: &Path) -> Result<Self, String> {
            Err("the FFX denoiser is Windows + DX12 only".to_string())
        }
    }

    pub fn probe(_dir: &Path) -> Probe {
        Probe::unavailable("the FFX denoiser is Windows + DX12 only".to_string())
    }
}

#[cfg(not(windows))]
use ffi_stub as ffi;
#[cfg(not(windows))]
pub use ffi_stub::FfxDenoiser;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_two_provider_dlls_are_named_exactly_as_the_sdks_ship_them() {
        assert_eq!(DLSS_RR_DLL, "nvngx_dlssd.dll");
        assert_eq!(FSR_RR_DLL, "amd_fidelityfx_denoiser_dx12.dll");
    }

    #[test]
    fn probing_on_an_unsupported_platform_explains_both_providers() {
        let (dlss, fsr) = probe_offline_now(Path::new("/nonexistent"), false);
        assert!(!dlss.available);
        assert!(!fsr.available);
        assert!(dlss.note.contains("Windows"));
        assert!(fsr.note.contains("Windows"));
    }

    #[test]
    fn a_missing_dll_is_reported_with_the_folder_that_was_searched() {
        let dir = std::env::temp_dir().join("raywatcher-reconstruct-probe-empty");
        let (_, fsr) = probe_offline_now(&dir, true);
        assert!(!fsr.available);
        assert!(fsr.note.contains("amd_fidelityfx_denoiser_dx12.dll"));
        assert!(fsr.note.contains(&dir.display().to_string()));
    }

    #[test]
    fn a_present_dll_is_reported_as_available() {
        let dir = std::env::temp_dir().join("raywatcher-reconstruct-probe-present");
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join(FSR_RR_DLL);
        std::fs::write(&path, b"placeholder").expect("write");
        let (_, fsr) = probe_offline_now(&dir, true);
        assert!(fsr.available, "{}", fsr.note);
        assert!(fsr.note.contains("found"));
        let _ = std::fs::remove_file(&path);
    }
}

#[cfg(all(test, windows))]
mod ffi_tests {
    use super::ffi::*;

    #[test]
    fn the_descriptor_types_match_the_sdk_header() {
        assert_eq!(CREATE_DESC_TYPE_DENOISER, 0x0005_0001);
        assert_eq!(CONFIGURE_DESC_TYPE_DENOISER_KEYVALUE, 0x0005_0021);
        assert_eq!(DISPATCH_DESC_TYPE_DENOISER, 0x0005_0041);
        assert_eq!(DISPATCH_DESC_TYPE_DENOISER_AMBIENT_OCCLUSION, 0x0005_0043);
        assert_eq!(DISPATCH_DESC_TYPE_DENOISER_DIRECT_DIFFUSE, 0x0005_0044);
        assert_eq!(DISPATCH_DESC_TYPE_DENOISER_DIRECT_SPECULAR, 0x0005_0045);
        assert_eq!(DISPATCH_DESC_TYPE_DENOISER_DOMINANT_LIGHT, 0x0005_0046);
        assert_eq!(DISPATCH_DESC_TYPE_DENOISER_INDIRECT_DIFFUSE, 0x0005_0047);
        assert_eq!(DISPATCH_DESC_TYPE_DENOISER_INDIRECT_SPECULAR, 0x0005_0048);
        assert_eq!(DISPATCH_DESC_TYPE_DENOISER_SPECULAR_OCCLUSION, 0x0005_0049);
        assert_eq!(FFX_DENOISER_VERSION, (1 << 22) | (2 << 12) | 1);
    }

    #[test]
    fn the_signal_flags_are_the_ones_the_header_defines() {
        assert_eq!(
            [
                SIGNAL_AMBIENT_OCCLUSION,
                SIGNAL_DIRECT_DIFFUSE,
                SIGNAL_DIRECT_SPECULAR,
                SIGNAL_DOMINANT_LIGHT,
                SIGNAL_INDIRECT_DIFFUSE,
                SIGNAL_INDIRECT_SPECULAR,
                SIGNAL_SPECULAR_OCCLUSION,
            ],
            [1, 2, 4, 8, 16, 32, 64]
        );
    }
}

#[cfg(test)]
mod persistent_shader_cache_tests {
    #[test]
    fn dlss_ray_reconstruction_prep_uses_validated_spirv_or_wgsl_fallback() {
        match super::super::shader_cache::compile_validated_wgsl_to_spirv(super::PREP_SHADER) {
            Ok(words) => {
                // Naga 30 may validate the round trip that older Naga releases
                // rejected. The cache only returns SPIR-V after that validation.
                assert_eq!(
                    words.first().copied(),
                    Some(0x0723_0203),
                    "validated SPIR-V must carry the SPIR-V magic"
                );
            }
            Err(error) => {
                assert!(!error.is_empty(), "SPIR-V rejection must be diagnosable");

                // The cache deliberately falls back to the original WGSL source
                // when SPIR-V parsing or validation rejects a shader.
                let module = naga::front::wgsl::parse_str(super::PREP_SHADER)
                    .expect("DLSS RR prep WGSL fallback must parse");
                naga::valid::Validator::new(
                    naga::valid::ValidationFlags::all(),
                    naga::valid::Capabilities::all(),
                )
                .validate(&module)
                .expect("DLSS RR prep WGSL fallback must validate");
            }
        }
    }
}

#[cfg(test)]
mod dlss_rr_guide_tests {
    use super::PREP_SHADER;

    #[test]
    fn diffuse_and_specular_guides_come_from_primary_material() {
        assert!(PREP_SHADER.contains("let raw_material = guides.albedo;"));
        assert!(PREP_SHADER.contains("clamp(material.rgb, vec3<f32>(0.0), vec3<f32>(1.0))"));
        assert!(PREP_SHADER.contains("let spec_f0 = clamp(raw_material.a, 0.0, 1.0);"));
        assert!(!PREP_SHADER.contains("out.diffuse_albedo = vec4<f32>(full_albedo, 1.0);"));
    }

    #[test]
    fn rr_grid_guides_use_depth_and_normal_aware_bilateral_upsampling() {
        assert!(
            PREP_SHADER.contains("depth_aware_grid_guides(i.uv, target_position, ray_distance)")
        );
        assert!(PREP_SHADER.contains("target_position - candidate.xyz, candidate_normal"));
        assert!(PREP_SHADER.contains("target_position - candidate.xyz, tap_normal"));
        assert!(
            PREP_SHADER.contains("dot(spatial_delta, spatial_delta)")
                && PREP_SHADER.contains("surface_delta * inv_surface_scale")
        );
        assert!(!PREP_SHADER.contains("abs(candidate_distance - target_distance)"));
        assert!(PREP_SHADER.contains("let w_normal = n8 * n8;"));
        assert!(PREP_SHADER.contains("let raw_c = guides.colour;"));
        assert!(PREP_SHADER.contains("let raw_r = guides.reflection;"));
        assert!(PREP_SHADER.contains("let raw_n = guides.normal;"));
        assert!(!PREP_SHADER.contains("textureSampleLevel(src_colour, lin_samp"));
        assert!(!PREP_SHADER.contains("textureSampleLevel(src_reflection, lin_samp"));
        assert!(!PREP_SHADER.contains("textureSampleLevel(src_normals, lin_samp"));
    }

    #[test]
    fn specular_hit_distance_is_converted_back_to_world_units() {
        assert!(PREP_SHADER.contains("r.a * max(prep_u.flags.w, 1e-3)"));
        assert!(include_str!("reconstruct.rs").contains("inputs.far.max(1e-3)"));
    }
}

#[cfg(test)]
mod dlss_rr_surface_plane_tests {
    use glam::Vec3;

    fn plane_distance(target: Vec3, point: Vec3, normal: Vec3) -> f32 {
        let normal = normal.normalize_or_zero();
        if normal.length_squared() < 0.5 {
            return f32::INFINITY;
        }
        (target - point).dot(normal).abs()
    }

    #[test]
    fn points_on_the_same_sloped_terrain_plane_match_even_with_radial_depth_delta() {
        let normal = Vec3::new(0.35, 0.91, -0.22).normalize();
        let tangent = normal.cross(Vec3::Y).normalize_or_zero();
        // Choose a point whose radial direction has a tangent component:
        // two points on this same slope then differ radially despite sharing
        // exactly the same tangent plane.
        let origin = Vec3::new(120.0, 8.0, 75.0);
        let grid_sample = origin + tangent * 3.0;
        let raster_pixel = origin - tangent * 2.0;

        let radial_delta = (grid_sample.length() - raster_pixel.length()).abs();
        assert!(
            radial_delta > 0.04,
            "the old radial test would reject this sample"
        );
        assert!(
            plane_distance(raster_pixel, grid_sample, normal) < 1e-4,
            "same-plane samples must remain compatible"
        );
    }

    #[test]
    fn a_separate_parallel_surface_is_rejected_by_plane_distance() {
        let normal = Vec3::new(0.35, 0.91, -0.22).normalize();
        let origin = Vec3::new(120.0, 8.0, -75.0);
        let grid_sample = origin;
        let raster_pixel = origin + normal * 0.5;
        assert!(
            plane_distance(raster_pixel, grid_sample, normal) > 0.04,
            "a distinct depth layer must not borrow the other surface's ray guide"
        );
    }

    #[test]
    fn rr_shader_uses_plane_distance_for_both_reference_and_filter_taps() {
        assert!(super::PREP_SHADER
            .contains("abs(dot(target_position - candidate.xyz, candidate_normal))"));
        assert!(
            super::PREP_SHADER.contains("abs(dot(target_position - candidate.xyz, tap_normal))")
        );
        assert!(!super::PREP_SHADER.contains("abs(candidate_distance - target_distance)"));
    }
}

#[cfg(test)]
mod dlss_rr_guide_contract_tests {
    use super::PREP_SHADER;

    #[test]
    fn rr_uses_real_material_guides_and_the_dedicated_specular_hit_distance() {
        assert!(PREP_SHADER.contains("let raw_material = guides.albedo;"));
        assert!(PREP_SHADER.contains("clamp(material.rgb, vec3<f32>(0.0), vec3<f32>(1.0))"));
        assert!(PREP_SHADER.contains("is_water && prep_u.guide_flags.x > 0.5"));
        assert!(include_str!("reconstruct.rs").contains("const P_SPECULAR_HIT_DISTANCE"));
    }

    #[test]
    fn rr_motion_vectors_are_scaled_into_input_resolution_pixels() {
        assert!(PREP_SHADER.contains("let input_dim = depth_dim;"));
        assert!(PREP_SHADER.contains("mv_px = obj_mv.xy * mv_scale;"));
        assert!(PREP_SHADER.contains("mv_px = (prev_uv - uv_unjittered) * input_dim;"));
        assert!(PREP_SHADER.contains("let jitter_uv = prep_u.guide_flags.yz / input_dim;"));
        assert!(PREP_SHADER.contains("let uv_unjittered = uv_c - jitter_uv;"));
    }

    #[test]
    fn rr_tracks_input_and_output_extents_separately() {
        assert!(include_str!("reconstruct.rs").contains("input_extent: (u32, u32)"));
        assert!(include_str!("reconstruct.rs").contains("output_extent: (u32, u32)"));
    }

    #[test]
    fn rr_output_import_state_matches_the_native_first_frame_state() {
        let source = include_str!("reconstruct.rs");
        assert!(source.contains("d12::D3D12_RESOURCE_STATE_COPY_DEST,\n                    wgpu::TextureUses::COPY_DST,"));
        assert!(source.contains("self.initialize_first_frame_validation_pixels(queue);"));
        let output_state_assignment =
            ["let out_wgpu_state = ", "if self.frame_index == 0"].concat();
        assert_eq!(source.matches(&output_state_assignment).count(), 2);
        assert!(source.contains("if output_active == 0"));
    }
    #[test]
    fn rr_uses_linear_view_depth_and_two_channel_motion() {
        let source = include_str!("reconstruct.rs");
        assert!(PREP_SHADER.contains("prep_u.inv_view_to_clip * vec4<f32>(depth_ndc, d, 1.0)"));
        assert!(PREP_SHADER.contains("out.depth = 65504.0;"));
        assert!(PREP_SHADER.contains("out.normals = vec4<f32>(0.0);"));
        assert!(PREP_SHADER.contains("let sky_diffuse = raster_rgb / (sky_peak + 1.0);"));
        assert!(source.contains("const NGX_DEPTH_TYPE_LINEAR: u32 = 0;"));
        assert!(source.contains("params.set_u32(P_USE_HW_DEPTH, NGX_DEPTH_TYPE_LINEAR);"));
        assert!(source.contains("const P_GBUFFER_ROUGHNESS: &str = \"GBuffer.Roughness\";"));
        assert!(source.contains(
            "params.set_d3d12_resource(P_GBUFFER_ROUGHNESS, rt_inputs[2] as *mut c_void);"
        ));
        assert!(source.contains("params.set_f32(P_JITTER_X, inputs.jitter.0);"));
        assert!(source.contains("params.set_f32(P_JITTER_Y, inputs.jitter.1);"));
        assert!(source.contains("TextureFormat::Rg16Float"));
        assert!(source.contains("DXGI_FORMAT_R16G16_FLOAT"));
        assert!(source.contains("size: 288,"));
        assert!(source.contains("const NGX_DLSSD_CREATE_FLAGS: i32 = (1 << 0) | (1 << 1);"));
    }

    #[test]
    fn rr_prep_shader_validates() {
        let module = wgpu::naga::front::wgsl::parse_str(PREP_SHADER)
            .unwrap_or_else(|err| panic!("DLSS RR prep WGSL parse failed: {err}"));
        let mut validator = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .unwrap_or_else(|err| panic!("DLSS RR prep WGSL validation failed: {err}"));
    }
}

#[cfg(test)]
mod dlss_rr_motion_and_exposure_regression_tests {
    use super::PREP_SHADER;

    #[test]
    fn rr_depth_guide_lookup_unprojects_the_unjittered_raster_pixel() {
        assert!(PREP_SHADER.contains("vec2<f32>(dcoord) + vec2<f32>(0.5) - prep_u.guide_flags.yz"));
        assert!(PREP_SHADER.contains("let uv_unjittered = uv_c - jitter_uv;"));
        assert!(PREP_SHADER
            .contains("vec2<f32>(dcoord) + vec2<f32>(0.5) - prep_u.guide_flags.yz) / max(depth_dim, vec2<f32>(1.0))"));
        assert!(
            PREP_SHADER.contains("depth_aware_grid_guides(i.uv, target_position, ray_distance)"),
            "grid sample selection must stay in the rasterized pixel's screen footprint"
        );
    }

    #[test]
    fn rr_camera_motion_vectors_remove_the_current_raster_jitter() {
        let source = include_str!("reconstruct.rs");
        assert!(PREP_SHADER.contains("let uv_unjittered = uv_c - jitter_uv;"));
        assert!(PREP_SHADER.contains("(prev_uv - uv_unjittered) * input_dim;"));
        assert!(source.contains("inputs.jitter.0,\n                    inputs.jitter.1,"));
        // A static world point is sampled at its jittered raster coordinate.
        // Removing that exact pixel offset restores the unjittered coordinate.
        let extent = glam::Vec2::new(3440.0, 1440.0);
        let current_unjittered = glam::Vec2::new(0.413, 0.627);
        for jitter in [
            glam::Vec2::new(0.375, -0.25),
            glam::Vec2::new(-0.3125, 0.4375),
            glam::Vec2::ZERO,
        ] {
            let raster_sample = current_unjittered + jitter / extent.max(glam::Vec2::splat(1.0));
            let recovered = raster_sample - jitter / extent;
            assert!((recovered - current_unjittered).length() < 1e-7);
            let motion = (current_unjittered - recovered) * extent;
            assert!(
                motion.length() < 1e-4,
                "static geometry must not drift: {motion:?}"
            );
        }
    }

    #[test]
    fn sky_motion_vectors_remove_camera_translation() {
        assert!(PREP_SHADER.contains("prep_u.inv_unjittered_vp * vec4<f32>(ndc, 0.0, 1.0)"));
        assert!(PREP_SHADER.contains("prep_u.inv_unjittered_vp * vec4<f32>(ndc, 1.0, 1.0)"));
        assert!(PREP_SHADER.contains("vec4<f32>(direction, 0.0)"));
        assert!(PREP_SHADER.contains("prep_u.prev_unjittered_vp * vec4<f32>(direction, 0.0)"));
        assert!(PREP_SHADER.contains("prep_u.prev_vp_inv_vp * vec4<f32>(ndc, d, 1.0)"));
    }

    #[test]
    fn rr_color_input_uses_the_same_luminance_aware_albedo_gain_as_composite() {
        assert!(PREP_SHADER.contains("smoothstep(0.10, 0.36, raster_luma)"));
        assert!(PREP_SHADER.contains("mix(scene_gain, 1.0, smoothstep(0.10, 0.36, raster_luma))"));
        assert!(!PREP_SHADER.contains("clamp(raster_rgb * scene_gain, vec3<f32>(0.002)"));
    }
}
