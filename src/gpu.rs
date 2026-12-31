//! Experimental GPU world renderer: actual client terrain, static BMDs and water masks.
//! Baked terrain material atlas, fixed lighting and flat water are not client parity.
use crate::scenery_visibility::{
    allows_class_with_context, lod_scale, Class, ModelClass, Pass, RenderContext, Visibility,
    NATIVE_DEFAULT_WATER_EFFECT,
};
use crate::Terrain;
use ahash::AHashMap as HashMap;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
#[cfg(windows)]
use raw_window_handle::{RawWindowHandle, Win32WindowHandle};
use std::{collections::HashSet, sync::Arc, time::Instant};
use wgpu::util::DeviceExt;
use winit::window::CursorGrabMode;
#[cfg(not(windows))]
use winit::window::Fullscreen;
use winit::{
    event::{DeviceEvent, ElementState, Event, MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::EventLoop,
    keyboard::{KeyCode, PhysicalKey},
    window::Window,
};
const TILE: usize = 32;
use crate::view_settings::{
    BackgroundActivity, DetailSettings, MapStyle, MinimapShape, ViewSettings,
};

const TEX: usize = 128;
const ATLAS: usize = 4096;
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct Vertex {
    pub(crate) pos: [f32; 3],
    pub(crate) normal: [f32; 3],
    pub(crate) uv: [f32; 2],
    pub(crate) color: [f32; 4],
    pub(crate) kind: f32,
    pub(crate) diffuse: u32,
    pub(crate) night_diffuse: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct Uniform {
    matrix: [[f32; 4]; 4],
    direction: [f32; 4],
    clip: [f32; 4],
    bounds: [f32; 4],
    tree_bounds: [f32; 4],
    sun: [f32; 4],
    light: [f32; 4],
    region_ambient: [f32; 4],
    region_diffuse: [f32; 4],
    region_direction: [f32; 4],
    grass_eye: [f32; 4],
    grass_wind: [f32; 4],
    grass_history: [[f32; 4]; 80],
    /// `start`, `end`, `enabled`, and the terrain day/night blend factor - the
    /// last lane carries `camera.terrain_day_night` so the terrain shader can run
    /// the native blend instead of inverting the lightmap-availability flag.
    fog_range: [f32; 4],
    fog_color: [f32; 4], // encoded client ARGB
    /// `x`: LOD bias in mip levels for the mipmapped world atlases, `y`:
    /// `exp2(x)`, the factor that folds the bias into a texture gradient (see
    /// `crate::render_scale::mip_bias`). `z`/`w` unused.
    lod: [f32; 4],
    /// Nearest active dynamic point light for Auto PBR relief (xyz=pos, w=radius).
    pbr_pt_pos: [f32; 4],
    /// Nearest active dynamic point light color (rgb=color, w=intensity).
    pbr_pt_col: [f32; 4],
}

/// One lighting/playback snapshot per rendered frame. `render()` samples wall
/// time, ticks wind/glow/celestial/model playback and publishes scene lights
/// exactly once; reflection, refraction, minimap and full-map views reuse this
/// snapshot instead of advancing time or consuming a second publication.
#[derive(Clone, Copy)]
struct CachedEffectLight {
    pos: glam::Vec3,
    colour: glam::Vec3,
    radius: f32,
    intensity: f32,
    miss_frames: u32,
}

type EffectLightCluster = (
    glam::Vec3,
    glam::Vec3,
    glam::Vec3,
    glam::Vec3,
    f32,
    f32,
    f32,
    u32,
);

/// Add one quad/decal/mesh sample to the clustered effect-light grid.
#[allow(clippy::too_many_arguments)]
fn add_effect_light_sample(
    camera_pos: glam::Vec3,
    max_eff_d_sq: f32,
    grid: &mut ahash::AHashMap<(i32, i32, i32), EffectLightCluster>,
    center: glam::Vec3,
    extent: f32,
    vert_rgba: [f32; 4],
    tex_rgb: glam::Vec3,
    mat_emissive: glam::Vec3,
    is_mesh: bool,
    is_additive: bool,
) {
    if !center.is_finite() {
        return;
    }
    if center.distance_squared(camera_pos) > max_eff_d_sq {
        return;
    }
    let a = if is_mesh {
        vert_rgba[3].clamp(0.45, 1.0)
    } else {
        vert_rgba[3].clamp(0.0, 1.0)
    };
    if !is_mesh && a < (if is_additive { 0.02 } else { 0.03 }) {
        return;
    }
    let v_rgb = glam::Vec3::new(
        vert_rgba[0].max(0.0),
        vert_rgba[1].max(0.0),
        vert_rgba[2].max(0.0),
    );
    let mut col = v_rgb * tex_rgb * a.max(0.35) + mat_emissive * tex_rgb;
    if is_mesh && col.x.max(col.y).max(col.z) < 0.05 {
        col += tex_rgb * 0.55;
    }
    let peak = col.x.max(col.y).max(col.z);
    let min_peak = if is_additive || is_mesh { 0.015 } else { 0.025 };
    if peak < min_peak {
        return;
    }
    if !is_additive {
        col *= 0.85;
    }
    let lum = peak;
    let radius = (extent * 4.2).clamp(18.0, 60.0);
    let cell = (
        (center.x / 8.0).floor() as i32,
        (center.y / 8.0).floor() as i32,
        (center.z / 8.0).floor() as i32,
    );
    let entry = grid.entry(cell).or_insert((
        glam::Vec3::ZERO,
        glam::Vec3::splat(f32::INFINITY),
        glam::Vec3::splat(f32::NEG_INFINITY),
        glam::Vec3::ZERO,
        0.0,
        0.0,
        0.0,
        0,
    ));
    let w_col = lum * extent.sqrt();
    entry.0 += center;
    entry.1 = entry.1.min(center);
    entry.2 = entry.2.max(center);
    entry.3 += col * w_col;
    entry.4 += w_col;
    entry.5 = entry.5.max(radius);
    entry.6 = entry.6.max(lum);
    entry.7 += 1;
}

/// Rasterises moving actors' world-space triangles into the shared object-motion
/// attachments so temporal upscalers and Raywatcher stop ghosting them.
const ACTOR_MOTION_SHADER: &str = r#"
struct ActorMotionParams {
    cur_vp: mat4x4<f32>,
    prev_vp: mat4x4<f32>,
    mv_size: vec4<f32>,
};
@group(0) @binding(0) var<uniform> p: ActorMotionParams;
struct In {
    @location(0) cur: vec3<f32>,
    @location(1) prev: vec3<f32>,
};
struct Out {
    @builtin(position) pos: vec4<f32>,
    @location(0) motion: vec2<f32>,
    @location(1) coverage: f32,
};
@vertex fn vs(v: In) -> Out {
    let cur = p.cur_vp * vec4<f32>(v.cur, 1.0);
    let prev = p.prev_vp * vec4<f32>(v.prev, 1.0);
    let cur_ndc = cur.xy / max(cur.w, 1e-5);
    let prev_ndc = prev.xy / max(prev.w, 1e-5);
    var o: Out;
    o.pos = cur;
    o.motion = (prev_ndc - cur_ndc) * vec2<f32>(0.5 * p.mv_size.x, -0.5 * p.mv_size.y);
    o.coverage = 1.0;
    return o;
}
struct FOut {
    @location(0) motion: vec2<f32>,
    @location(1) coverage: f32,
};
@fragment fn fs(i: Out) -> FOut {
    var o: FOut;
    o.motion = i.motion;
    o.coverage = i.coverage;
    return o;
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ActorMotionParams {
    cur_vp: [[f32; 4]; 4],
    prev_vp: [[f32; 4]; 4],
    mv_size: [f32; 4],
}

struct ActorMotionGpu {
    pipeline: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
    uniform: wgpu::Buffer,
    vertex: Option<wgpu::Buffer>,
    vertex_capacity: usize,
    prev_vp: Option<[[f32; 4]; 4]>,
}

#[derive(Clone, Copy)]
struct FrameSnapshot {
    elapsed: f32,
    elapsed64: f64,
    logic_delta_ms: u32,
    direction: Vec3,
    daylight: f32,
    twilight: f32,
    sun: [f32; 4],
    light: [f32; 4],
    bounds: [f32; 4],
    tree_bounds: [f32; 4],
    region_ambient: [f32; 4],
    region_diffuse: [f32; 4],
    region_direction: [f32; 4],
    grass_eye: [f32; 4],
    grass_wind: [f32; 4],
    grass_history: [[f32; 4]; 80],
    fog_range: [f32; 4],
    fog_color: [f32; 4],
    active_fog_range: [f32; 4],
    active_fog_color: [f32; 4],
    clip: [f32; 4],
    glow_parameters: [f32; 6],
    celestial_alpha: f32,
    authored: [f32; 3],
    celestial: [f32; 3],
    time_advances: u32,
    light_publications: u32,
    /// Raywatcher's raster overrides for this frame. Carried on the snapshot
    /// rather than read from the renderer so the uniform builder stays a pure
    /// function of its inputs and the tests can build one without a device.
    overrides: crate::modules::raywatcher::frame::RasterOverrides,
    pbr_pt_pos: [f32; 4],
    pbr_pt_col: [f32; 4],
}
impl Default for FrameSnapshot {
    fn default() -> Self {
        Self {
            elapsed: 0.,
            elapsed64: 0.,
            logic_delta_ms: 0,
            direction: Vec3::ZERO,
            daylight: 0.,
            twilight: 0.,
            sun: [0.; 4],
            light: [0.; 4],
            bounds: [0.; 4],
            tree_bounds: [0.; 4],
            region_ambient: [0.; 4],
            region_diffuse: [0.; 4],
            region_direction: [0.; 4],
            grass_eye: [0.; 4],
            grass_wind: [0.; 4],
            grass_history: [[0.; 4]; 80],
            fog_range: [0.; 4],
            fog_color: [0.; 4],
            active_fog_range: [0.; 4],
            active_fog_color: [0.; 4],
            clip: [0.; 4],
            glow_parameters: [0.; 6],
            celestial_alpha: 0.,
            authored: [0.; 3],
            celestial: [0.; 3],
            time_advances: 0,
            light_publications: 0,
            overrides: crate::modules::raywatcher::frame::RasterOverrides::NONE,
            pbr_pt_pos: [0.; 4],
            pbr_pt_col: [0.; 4],
        }
    }
}
impl FrameSnapshot {
    fn uniform(
        &self,
        matrix: Mat4,
        direction: [f32; 4],
        clip: [f32; 4],
        fog_range: [f32; 4],
        fog_color: [f32; 4],
        lod: [f32; 4],
    ) -> Uniform {
        // Raywatcher's overrides are applied here, at the single place every
        // view's uniform is built, because that is the only point that covers the
        // main view, the water's mirrored view and the above-water pass at once.
        //
        // The mesh shader computes `light.x + light.y * max(dot(n, sun.xyz), 0)`
        // and multiplies the result by `light.zww`. Zeroing `x` and `y` is
        // therefore exactly "the raster sun and sky terms are off": what is left
        // is the texture, lit only by the ray image's own contribution, which
        // the Raywatcher compose pass wrote into the same target.
        let light = if self.overrides.ambient && self.overrides.directional_light {
            // In opt-in `replace_raster` mode, output unlit 1:1 textured albedo
            // (`light = 1.0`) so Raywatcher's RT trace relights terrain and
            // meshes cleanly instead of multiplying against black (0.0).
            [1., 0., 1., 1.]
        } else if self.overrides.ambient || self.overrides.directional_light {
            let mut light = self.light;
            if self.overrides.ambient {
                light[0] = 0.;
            }
            if self.overrides.directional_light {
                light[1] = 0.;
            }
            light
        } else {
            self.light
        };
        Uniform {
            matrix: matrix.to_cols_array_2d(),
            direction,
            clip,
            bounds: self.bounds,
            tree_bounds: self.tree_bounds,
            sun: self.sun,
            light,
            region_ambient: self.region_ambient,
            region_diffuse: self.region_diffuse,
            region_direction: self.region_direction,
            grass_eye: self.grass_eye,
            grass_wind: self.grass_wind,
            grass_history: self.grass_history,
            fog_range,
            fog_color,
            lod,
            pbr_pt_pos: self.pbr_pt_pos,
            pbr_pt_col: self.pbr_pt_col,
        }
    }
    fn secondary(&self, pass: Pass) -> crate::scenery_visibility::SecondaryView {
        crate::scenery_visibility::secondary_view(pass, self.elapsed)
    }
}
/// Cache egui's CPU tessellation when an immediate-mode frame produces
/// exactly the same clipped shapes. The UI still runs every frame (so input,
/// animation and game-state changes are observed), but static menus and HUD
/// geometry do not need to be tessellated repeatedly.
const EGUI_MISS_BYPASS_AFTER: u8 = 4;
const EGUI_MISS_BYPASS_FRAMES: u8 = 30;

#[derive(Default)]
struct EguiTessellationCache {
    shapes: Option<Vec<egui::epaint::ClippedShape>>,
    jobs: Vec<egui::epaint::ClippedPrimitive>,
    pixels_per_point_bits: u32,
    size_in_pixels: [u32; 2],
    consecutive_misses: u8,
    bypass_frames_left: u8,
    bypass_window_frames: u8,
    hits: u64,
    misses: u64,
    bypass_frames: u64,
    report_since: Option<Instant>,
}

impl EguiTessellationCache {
    fn get_or_tessellate<'a>(
        &'a mut self,
        context: &egui::Context,
        shapes: Vec<egui::epaint::ClippedShape>,
        pixels_per_point: f32,
        size_in_pixels: [u32; 2],
        force_refresh: bool,
    ) -> &'a [egui::epaint::ClippedPrimitive] {
        let pixels_per_point_bits = pixels_per_point.to_bits();
        let bypass_compare = self.bypass_frames_left > 0;
        if bypass_compare {
            self.bypass_frames_left -= 1;
            self.bypass_frames += 1;
        }
        let unchanged = !force_refresh
            && !bypass_compare
            && self.pixels_per_point_bits == pixels_per_point_bits
            && self.size_in_pixels == size_in_pixels
            && self
                .shapes
                .as_deref()
                .is_some_and(|cached| cached == shapes.as_slice());
        if unchanged {
            self.hits = self.hits.saturating_add(1);
            self.consecutive_misses = 0;
            self.bypass_window_frames = EGUI_MISS_BYPASS_FRAMES;
            self.report_if_due();
            return &self.jobs;
        }

        self.misses = self.misses.saturating_add(1);
        if !force_refresh && !bypass_compare {
            self.consecutive_misses = self.consecutive_misses.saturating_add(1);
            if self.consecutive_misses >= EGUI_MISS_BYPASS_AFTER {
                let window = self.bypass_window_frames.max(EGUI_MISS_BYPASS_FRAMES);
                self.bypass_frames_left = window;
                self.bypass_window_frames = window.saturating_mul(2).min(60);
                self.consecutive_misses = 0;
            }
        } else if !bypass_compare {
            self.consecutive_misses = 0;
            self.bypass_window_frames = EGUI_MISS_BYPASS_FRAMES;
        }

        if bypass_compare || force_refresh {
            // Dynamic HUDs commonly change a few glyphs every frame. During
            // bypass or forced texture refreshes, skip the O(shape-tree) equality
            // walk and retained deep clone.
            self.jobs = context.tessellate(shapes, pixels_per_point);
            self.shapes = None;
        } else {
            // Clone only when retaining a comparison key for the next frame.
            self.jobs = context.tessellate(shapes.clone(), pixels_per_point);
            self.shapes = Some(shapes);
        }
        self.pixels_per_point_bits = pixels_per_point_bits;
        self.size_in_pixels = size_in_pixels;
        self.report_if_due();
        &self.jobs
    }

    fn report_if_due(&mut self) {
        if !crate::diagnostics::enabled(crate::diagnostics::Channel::TimingFrame) {
            return;
        }
        let now = Instant::now();
        let since = *self.report_since.get_or_insert(now);
        if now.duration_since(since).as_secs_f64() < 1.0 {
            return;
        }
        let total = self.hits.saturating_add(self.misses);
        let hit_rate = if total == 0 {
            0.0
        } else {
            self.hits as f64 * 100.0 / total as f64
        };
        crate::diag!(
            TimingFrame,
            "egui tessellation cache: {} hits, {} misses ({:.1}% hit rate), {} compare/clone bypass frames; {} bypass frames remain",
            self.hits,
            self.misses,
            hit_rate,
            self.bypass_frames,
            self.bypass_frames_left
        );
        self.hits = 0;
        self.misses = 0;
        self.bypass_frames = 0;
        self.report_since = Some(now);
    }
}

fn minimap_matrix(x: f32, z: f32, range: f32) -> Mat4 {
    let eye = Vec3::new(x, 10000., z);
    // Game world +Z is north. Flip horizontal clip space because the
    // right-handed top-down view otherwise puts west on the right.
    ::glam::camera::rh::proj::directx::orthographic(range, -range, -range, range, 20000., 1.)
        * ::glam::camera::rh::view::look_to_mat4(eye, Vec3::NEG_Y, Vec3::Z)
}
/// Screen-space rectangle a water plane's reflection or refraction render has to
/// cover: the plane's own screen rectangle, grown by the largest distance the
/// water surface samples away from itself.
///
/// Those two passes exist for exactly one reader — the water surface — and it
/// reads them by screen-space UV displaced by `n.xz * edge * edge * strength`.
/// `n.xz` is a unit-range bump normal and `edge` is in `0..1`, so the reflection
/// is read at `screen ± 0.25 * |n.xz|` (`± 0.15 * |n.xz|` in the above-water
/// refraction). Growing the plane's rectangle by `0.25 * |n.xz|max` therefore
/// contains every texel the surface can possibly read; every other texel of a
/// 3440x1369 view is shaded today and read by nobody. A pond a few hundred units
/// across used to cost two full-resolution scene renders per frame.
///
/// `None` means "rasterise the whole target, exactly as before", and is answered
/// whenever the rectangle cannot be trusted or would not pay: a corner of the
/// plane at or behind the eye (a plane that runs past the camera has no finite
/// screen rectangle), a rectangle that covers most of the target anyway, or a
/// target too small to bother with.
/// Narrow a water view's CPU/GPU culling frustum to the exact scissor
/// rectangle that the surface can sample. The scissor still clips rasterization;
/// this additionally avoids submitting and vertex-processing objects outside it.
fn water_scissor_ndc_rect(extent: (u32, u32), scissor: Option<[u32; 4]>) -> Option<[f32; 4]> {
    let [x, y, width, height] = scissor?;
    let (w, h) = (extent.0.max(1) as f32, extent.1.max(1) as f32);
    Some([
        2. * x as f32 / w - 1.,
        2. * (x + width) as f32 / w - 1.,
        1. - 2. * (y + height) as f32 / h,
        1. - 2. * y as f32 / h,
    ])
}

/// Clip-space transform that maps a water scissor's NDC sub-rectangle to the
/// full [-1, 1] viewport. Use the same crop for CPU planes and terrain compute.
fn scissor_crop_matrix(ndc_rect: [f32; 4]) -> Mat4 {
    let [x0, x1, y0, y1] = ndc_rect;
    let cx = (x0 + x1) * 0.5;
    let cy = (y0 + y1) * 0.5;
    let hx = ((x1 - x0) * 0.5).max(1.0e-6);
    let hy = ((y1 - y0) * 0.5).max(1.0e-6);
    Mat4::from_cols(
        Vec4::new(1.0 / hx, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 1.0 / hy, 0.0, 0.0),
        Vec4::Z,
        Vec4::new(-cx / hx, -cy / hy, 0.0, 1.0),
    )
}

/// Crop a view frustum to the NDC rectangle that the water surface can sample.
/// The crop is applied in clip space before plane extraction, matching the
/// raster scissor while preserving its existing margin.
fn scissor_frustum(matrix: Mat4, ndc_rect: [f32; 4]) -> [[f32; 4]; 6] {
    crate::world_objects::frustum_planes_from_matrix(
        (scissor_crop_matrix(ndc_rect) * matrix).to_cols_array(),
    )
}

fn scale_water_scissor(
    scissor: Option<[u32; 4]>,
    source: (u32, u32),
    target: (u32, u32),
) -> Option<[u32; 4]> {
    let [x, y, width, height] = scissor?;
    let (source_width, source_height) = (source.0.max(1) as u64, source.1.max(1) as u64);
    let (target_width, target_height) = (target.0.max(1) as u64, target.1.max(1) as u64);
    let x0 = u64::from(x) * target_width / source_width;
    let y0 = u64::from(y) * target_height / source_height;
    let x1 = (u64::from(x.saturating_add(width)) * target_width).div_ceil(source_width);
    let y1 = (u64::from(y.saturating_add(height)) * target_height).div_ceil(source_height);
    let x0 = x0.min(target_width);
    let y0 = y0.min(target_height);
    let x1 = x1.min(target_width);
    let y1 = y1.min(target_height);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some([x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32])
}

fn water_view_scissor(
    matrix: Mat4,
    w: u32,
    h: u32,
    bounds: [f32; 4],
    height: f32,
    margin: f32,
) -> Option<[u32; 4]> {
    // Above this share of the target the scissor saves almost nothing.
    const COVER_LIMIT: f32 = 0.75;
    let margin = margin.clamp(0., 0.5);
    if w < 32 || h < 32 {
        return None;
    }
    let [x0, x1, z0, z1] = bounds;
    let mut min = [f32::INFINITY; 2];
    let mut max = [f32::NEG_INFINITY; 2];
    for (x, z) in [(x0, z0), (x0, z1), (x1, z0), (x1, z1)] {
        let p = matrix * Vec4::new(x, height, z, 1.);
        // At or behind the eye plane the projected point is not where that
        // corner of the quad is drawn, so no finite rectangle contains the quad.
        if !(p.w > 1e-4) || !p.x.is_finite() || !p.y.is_finite() {
            return None;
        }
        for (axis, v) in [p.x / p.w, p.y / p.w].into_iter().enumerate() {
            min[axis] = min[axis].min(v);
            max[axis] = max[axis].max(v);
        }
    }
    let (wf, hf) = (w as f32, h as f32);
    // Clip space to pixels. Clip y points up, pixels point down.
    let px0 = ((min[0] * 0.5 + 0.5 - margin) * wf).floor().clamp(0., wf);
    let px1 = ((max[0] * 0.5 + 0.5 + margin) * wf).ceil().clamp(0., wf);
    let py0 = ((0.5 - max[1] * 0.5 - margin) * hf).floor().clamp(0., hf);
    let py1 = ((0.5 - min[1] * 0.5 + margin) * hf).ceil().clamp(0., hf);
    if px1 <= px0 || py1 <= py0 {
        // Off screen: `WaterBatch::visible` should have rejected the plane, and
        // this function is not the place to decide that drawing nothing is right.
        return None;
    }
    let (rw, rh) = ((px1 - px0) as u32, (py1 - py0) as u32);
    if rw as f32 * rh as f32 >= wf * hf * COVER_LIMIT {
        return None;
    }
    Some([px0 as u32, py0 as u32, rw.max(1), rh.max(1)])
}

/// One scissor for every water view pass of the frame: the union of the
/// rectangles of all visible non-simple water planes. The reflection and
/// refraction targets are shared by every plane; a per-plane scissor left the
/// rest of the target holding the last pass's clear colour for the other
/// plane's surface to sample (the blue-edge overlap that disabled scissoring).
/// Unioning keeps every pass covering every texel any surface can read, exactly
/// as the full-target clears did, and is still a large fill-rate saving when
/// the visible water covers only part of the view.
fn water_view_scissor_union(
    matrix: Mat4,
    w: u32,
    h: u32,
    batches: &[WaterBatch],
    margin: f32,
) -> Option<[u32; 4]> {
    const COVER_LIMIT: f32 = 0.75;
    let mut union: Option<[u32; 4]> = None;
    for batch in batches.iter().filter(|batch| !batch.simple) {
        // Any plane that cannot be scissored (runs past the eye, fills most of
        // the view, is tiny or off screen) keeps the whole-target behaviour.
        let rect = water_view_scissor(matrix, w, h, batch.bounds, batch.height, margin)?;
        union = Some(match union {
            None => rect,
            Some(u) => {
                let x0 = u[0].min(rect[0]);
                let y0 = u[1].min(rect[1]);
                let x1 = (u[0] + u[2]).max(rect[0] + rect[2]);
                let y1 = (u[1] + u[3]).max(rect[1] + rect[3]);
                [x0, y0, x1 - x0, y1 - y0]
            }
        });
    }
    let rect = union?;
    let (wf, hf) = (w.max(1) as f32, h.max(1) as f32);
    if rect[2] as f32 * rect[3] as f32 >= wf * hf * COVER_LIMIT {
        return None;
    }
    Some(rect)
}

/// A compact prediction of fragment fog factors across the resident terrain window.
#[derive(Clone, Copy, Debug, PartialEq)]
struct FogDepthProbe {
    camera_xz_depth: f32,
    window_center_depth: f32,
    min_depth: f32,
    min_at: [f32; 2],
    min_factor: f32,
    max_depth: f32,
    max_at: [f32; 2],
    max_factor: f32,
}

/// Keep the logged CPU prediction identical to the linear shader fog equation.
fn fog_factor_at_depth(view_depth: f32, range: [f32; 4]) -> f32 {
    if range[2] < 0.5 {
        return 0.;
    }
    let span = range[1] - range[0];
    if span.abs() < 0.001 {
        if view_depth >= range[1] {
            1.
        } else {
            0.
        }
    } else {
        ((view_depth - range[0]) / span).clamp(0., 1.)
    }
}

/// Probe the 3x3 terrain-window footprint, plus the camera's XZ location, with
/// exactly the same clip-space W transform used by the terrain fragment shader.
fn fog_depth_probe(
    matrix: Mat4,
    bounds: [f32; 4],
    eye: [f32; 3],
    plane_y: f32,
    range: [f32; 4],
) -> FogDepthProbe {
    let [x0, x1, z0, z1] = bounds;
    let xm = (x0 + x1) * 0.5;
    let zm = (z0 + z1) * 0.5;
    let points = [
        [x0, z0],
        [xm, z0],
        [x1, z0],
        [x0, zm],
        [xm, zm],
        [x1, zm],
        [x0, z1],
        [xm, z1],
        [x1, z1],
        [eye[0], eye[2]],
    ];
    let depth_at = |xz: [f32; 2]| (matrix * Vec4::new(xz[0], plane_y, xz[1], 1.)).w.max(0.);
    let camera_xz_depth = depth_at([eye[0], eye[2]]);
    let window_center_depth = depth_at([xm, zm]);
    let mut min_depth = f32::INFINITY;
    let mut max_depth = f32::NEG_INFINITY;
    let mut min_at = [0.; 2];
    let mut max_at = [0.; 2];
    for point in points {
        let depth = depth_at(point);
        if depth < min_depth {
            min_depth = depth;
            min_at = point;
        }
        if depth > max_depth {
            max_depth = depth;
            max_at = point;
        }
    }
    FogDepthProbe {
        camera_xz_depth,
        window_center_depth,
        min_depth,
        min_at,
        min_factor: fog_factor_at_depth(min_depth, range),
        max_depth,
        max_at,
        max_factor: fog_factor_at_depth(max_depth, range),
    }
}

/// Everything the top-down minimap's pixels can depend on.
///
/// `minimap_matrix` builds the orthographic window from the camera's ground
/// position and the range alone, so the camera's *height* is deliberately not
/// part of this key: climbing used to re-render the whole top-down scene once per
/// frame for an image that could not have changed. The range is part of it
/// because it is in the matrix — without it, dragging the minimap-range slider
/// left the map showing the previous window until the camera moved a whole unit.
/// The preload state and the page count are in it because the pages are what the
/// map draws: a page that arrives is a page the map has not shown yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MinimapKey {
    /// Ground position the orthographic window is centred on, in whole units.
    block: [i32; 2],
    /// Half-width of that window, as bits: the matrix reads it.
    range: u32,
    world_done: bool,
    pages: usize,
}

impl MinimapKey {
    fn new(x: f32, z: f32, range: f32, world_done: bool, pages: usize) -> Self {
        Self {
            block: [x.round() as i32, z.round() as i32],
            range: range.to_bits(),
            world_done,
            pages,
        }
    }
}

/// Keep the world-map point under the cursor fixed when its image is scaled.
fn anchored_zoom_offset(offset: egui::Vec2, cursor_in_image: egui::Vec2, ratio: f32) -> egui::Vec2 {
    (offset + cursor_in_image * (ratio - 1.)).max(egui::Vec2::ZERO)
}
/// One environment switch, resolved once.
///
/// `std::env::var_os` takes the process environment lock, and several of these
/// checks sit on hot paths: the mouse-motion handler runs one per device event,
/// the opaque draw submits two per pass, and the water and UI paths run theirs
/// every frame. The environment cannot change while the viewer runs, so each
/// switch is resolved on first use and remembered.
fn env_switch(slot: &'static std::sync::OnceLock<bool>, name: &'static str) -> bool {
    *slot.get_or_init(|| std::env::var_os(name).is_some())
}
/// `PW_INPUT_DEBUG`: echo input events. Checked on every mouse-motion event.
fn input_debug() -> bool {
    static SLOT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    env_switch(&SLOT, "PW_INPUT_DEBUG")
}
/// `PW_UI_TEST`: software-GPU diagnostic mode, checked every frame and pass.
fn ui_test() -> bool {
    static SLOT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    env_switch(&SLOT, "PW_UI_TEST")
}
/// `PW_SKIP_TREES_TEST`: drop the tree instances, checked every pass.
fn skip_trees_test() -> bool {
    static SLOT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    env_switch(&SLOT, "PW_SKIP_TREES_TEST")
}
/// `PW_WATER_DEBUG`: log the water batches once, checked every frame.
fn water_debug() -> bool {
    static SLOT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    env_switch(&SLOT, "PW_WATER_DEBUG")
}
/// `PW_GRASS_DEBUG`: log the grass bindings once, checked while preparing.
fn grass_debug() -> bool {
    static SLOT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    env_switch(&SLOT, "PW_GRASS_DEBUG")
}

/// Where a slider's "default" tick sits on its track, `0..1`.
///
/// egui distributes a logarithmic slider's track by `ln(value)`, so the tick has
/// to use the same mapping. A linear fraction put the `1.0` default of a
/// `0.1..=600` logarithmic track at 0.0015 — the far left, which reads as "the
/// default is 0.1". A degenerate or non-finite range falls back to the left edge
/// instead of producing a NaN position.
fn slider_mark_fraction(default: f32, min: f32, max: f32, logarithmic: bool) -> f32 {
    if !(default.is_finite() && min.is_finite() && max.is_finite()) || max <= min {
        return 0.;
    }
    let t = if logarithmic && min > 0. && default > 0. {
        (default / min).ln() / (max / min).ln()
    } else {
        (default - min) / (max - min)
    };
    if t.is_finite() {
        t.clamp(0., 1.)
    } else {
        0.
    }
}
/// Show the saved/default value as both a gold rail tick and a numeric label.
fn marked_slider(
    ui: &mut egui::Ui,
    slider: egui::Slider<'_>,
    label: &str,
    default: f32,
    min: f32,
    max: f32,
    logarithmic: bool,
    enabled: bool,
) -> egui::Response {
    let label = format!("{label}  (default: {default})");
    let r = ui.add_enabled(enabled, slider.text(label));
    let t = slider_mark_fraction(default, min, max, logarithmic);
    let thickness = ui
        .text_style_height(&egui::TextStyle::Body)
        .max(ui.spacing().interact_size.y);
    let radius = thickness / 2.5;
    let width = ui.spacing().slider_width;
    let x = r.rect.left() + radius + (width - 2. * radius) * t;
    let y = r.rect.center().y + thickness * 0.5 - 1.;
    ui.painter().line_segment(
        [egui::pos2(x, y - 4.), egui::pos2(x, y + 2.)],
        egui::Stroke::new(2.0f32, egui::Color32::from_rgb(255, 204, 96)),
    );
    r
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MenuPage {
    Closed,
    Main,
    Modules,
    Settings,
    Teleports,
    WorldMap,
}
impl MenuPage {
    fn escape(self) -> Self {
        match self {
            Self::Closed => Self::Main,
            Self::Main => Self::Closed,
            Self::Modules | Self::Settings | Self::Teleports => Self::Main,
            Self::WorldMap => Self::Closed,
        }
    }
    fn is_open(self) -> bool {
        self != Self::Closed
    }

    fn right_click(self, cursor_captured: bool) -> Self {
        if cursor_captured {
            Self::Main
        } else if self.is_open() {
            self.escape()
        } else {
            Self::Closed
        }
    }
}

fn raywatcher_gpu_retry_suppressed(
    failed: bool,
    failed_hardware: bool,
    hardware_mode: bool,
) -> bool {
    failed && failed_hardware == hardware_mode
}
/// The terrain the recovered rules select: the camera block window (`0x77ecf0`)
/// and the level of every block inside it (`0x77e360`). Comparing it with the
/// mesh being drawn is what decides whether that mesh is stale.
#[derive(Clone, PartialEq)]
struct LodState {
    window: crate::terrain_lod::Window,
    levels: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq)]
struct LodCheckKey {
    camera_xz: [f32; 2],
    detail: DetailSettings,
}

fn lod_check_needed(
    previous: Option<&LodCheckKey>,
    camera_xz: [f32; 2],
    detail: &DetailSettings,
) -> bool {
    previous.is_none_or(|previous| previous.camera_xz != camera_xz || previous.detail != *detail)
}

#[cfg(test)]
mod lod_check_tests {
    use super::*;

    #[test]
    fn static_camera_reuses_lod_result_until_position_or_detail_changes() {
        let detail = DetailSettings::default();
        let key = LodCheckKey {
            camera_xz: [128.0, -64.0],
            detail: detail.clone(),
        };
        assert!(!lod_check_needed(Some(&key), [128.0, -64.0], &detail));
        assert!(lod_check_needed(Some(&key), [129.0, -64.0], &detail));
        let changed = DetailSettings {
            radius: detail.radius + 1,
            ..detail.clone()
        };
        assert!(lod_check_needed(Some(&key), [128.0, -64.0], &changed));
        assert!(lod_check_needed(None, [128.0, -64.0], &detail));
    }
}
/// Stages a [`FrameBudget`] sample is split into, in the order the line prints
/// them.
/// A scoped-thread spawn is useful only when both visibility walks have
/// substantial work. On small instance maps the OS thread creation/join cost
/// can exceed the culling itself, and this runs once for every rendered view.
const PARALLEL_TERRAIN_CULL_MIN_SPANS: usize = 1024;

fn parallelize_terrain_culling(near_spans: usize, far_spans: usize) -> bool {
    near_spans >= PARALLEL_TERRAIN_CULL_MIN_SPANS && far_spans >= PARALLEL_TERRAIN_CULL_MIN_SPANS
}

const STAGE_COUNT: usize = 10;
const STAGE_VISIBILITY: usize = 0;
const STAGE_SETUP: usize = 1;
const STAGE_OPAQUE: usize = 2;
const STAGE_MODELS: usize = 3;
const STAGE_ADDONS: usize = 4;
const STAGE_ATMOSPHERE: usize = 5;
const STAGE_EXTRA_VIEWS: usize = 6;
const STAGE_POST: usize = 7;
const STAGE_MINIMAP: usize = 8;
const STAGE_REST: usize = 9;
const STAGE_NAMES: [&str; STAGE_COUNT] = [
    "visibility",
    "frame setup",
    "opaque scene",
    "models",
    "add-ons",
    "clouds/weather/water",
    "extra views",
    "post",
    "minimap",
    "rest",
];

/// Fold elapsed time into one stage and move the cursor. `None` means the
/// optional timing channel was off when this frame began, so no clock reads
/// are taken at any of the stage boundaries.
fn lap(stage: usize, stage_ms: &mut [f64; STAGE_COUNT], at: &mut Option<Instant>) {
    let Some(at) = at.as_mut() else {
        return;
    };
    let now = Instant::now();
    stage_ms[stage] += now.duration_since(*at).as_secs_f64() * 1000.;
    *at = now;
}

/// One second of frame CPU samples, split by the stage that spent them.
///
/// A world that is fully resident should read a cheap frame. The breakdown
/// separates visibility, opaque world draws, models, add-ons, atmosphere/water,
/// extra water views, post, minimap and remaining renderer work. These are
/// CPU-side timings around recording/submission calls, not GPU timestamp queries:
/// a long stage can be command-recording cost or driver/queue back-pressure.
#[derive(Default)]
struct FrameBudget {
    stage_ms: [f64; STAGE_COUNT],
    frames: u32,
    since: Option<Instant>,
    worst_ms: f64,
    /// World renders submitted since the last report: the main view, the water's
    /// mirror and refraction per visible plane, and the top-down map. A frame
    /// that renders the world five times is bound on the GPU in a way no CPU
    /// timing shows, so the line carries this count next to the milliseconds.
    passes: u64,
    /// Water views whose attachment was scissored down to the region the surface
    /// can read, and the mean fraction of the screen those rectangles cover.
    /// Without this the saving is invisible: the passes still appear in the
    /// worlds-rendered count, only their fill is gone.
    scissored: u64,
    scissor_cover: f64,
    scissor_frames: u64,
}

/// Parse the optional whole-world upload slice. The default is deliberately
/// small because page uploads run on the redraw thread; users can raise it when
/// faster preload matters more than frame pacing.
fn parse_world_upload_budget_ms(value: Option<&str>) -> u64 {
    value
        .and_then(|value| value.parse::<u64>().ok())
        .map(|value| value.clamp(1, 250))
        .unwrap_or(4)
}

/// End-to-end CPU-side frame ledger. Unlike `FrameBudget`, this spans the
/// complete redraw transaction, including vendor upscalers, FG preparation,
/// queue waits and the final present call. It deliberately does not claim to
/// measure GPU execution; those timings require timestamp-query support.
struct FramePacingBudget {
    since: Option<Instant>,
    last_redraw: Option<Instant>,
    frames: u32,
    valid_intervals: u32,
    /// Interval, all pacing waits, automatic frame-cap wait, world uploads,
    /// scene, raywatcher, upscaler, FG prepare, surface acquire, present, total.
    totals_ms: [f64; 11],
    worst_total_ms: f64,
    max_interval_ms: f64,
    max_wait_ms: f64,
    /// Maximum single-frame duration for each CPU-side phase (excluding interval and total).
    phase_max_ms: [f64; 9],
    interval_samples: Vec<f64>,
    total_samples: Vec<f64>,
}

impl Default for FramePacingBudget {
    fn default() -> Self {
        Self {
            since: None,
            last_redraw: None,
            frames: 0,
            valid_intervals: 0,
            totals_ms: [0.0; 11],
            worst_total_ms: 0.0,
            max_interval_ms: 0.0,
            max_wait_ms: 0.0,
            phase_max_ms: [0.0; 9],
            interval_samples: Vec::with_capacity(256),
            total_samples: Vec::with_capacity(256),
        }
    }
}

fn frame_percentile(sorted: &[f64], percentile: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = ((sorted.len() as f64) * percentile.clamp(0.0, 1.0)).ceil() as usize;
    sorted[rank.saturating_sub(1).min(sorted.len() - 1)]
}

/// CPU phase timings are opt-in. Avoid constructing an Instant when the
/// TimingFrame channel is disabled; the rendered-frame clock used by temporal
/// vendors is independent and is still sampled every frame.
fn elapsed_ms(started: Option<Instant>) -> f64 {
    started.map_or(0.0, |at| at.elapsed().as_secs_f64() * 1000.0)
}

/// Keep early FSR crash reports useful without emitting a line every frame.
fn fsr_framegen_stage_diag(framegen: Option<&crate::fsr::FrameGeneration>, stage: &str) {
    if let Some(fg) = framegen {
        let frame_id = fg.frames_presented();
        if frame_id < 3 {
            crate::fsr::diag(&format!(
                "[FSR FG] frame {frame_id} main-loop stage: {stage}"
            ));
        }
    }
}

/// Emit detailed diagnostics only for the first three generated-frame intervals.
fn fsr_framegen_detail_diag(framegen: Option<&crate::fsr::FrameGeneration>, detail: &str) {
    if let Some(fg) = framegen {
        let frame_id = fg.frames_presented();
        if frame_id < 3 {
            crate::fsr::diag(&format!(
                "[FSR FG] frame {frame_id} whole-world upload: {detail}"
            ));
        }
    }
}

/// Preserve the actual elapsed time for temporal vendor inputs. Camera
/// motion intentionally uses a shorter capped delta after a hitch so a window
/// drag or debugger pause cannot teleport the viewer, but temporal upscalers
/// and frame generators need to know the real interval between rendered frames.
fn vendor_frame_time_delta_ms(elapsed_seconds: f32) -> f32 {
    if !elapsed_seconds.is_finite() {
        return 0.1;
    }
    (elapsed_seconds.max(0.0) * 1000.0).clamp(0.1, 1000.0)
}

fn framegen_base_rate_warning(
    method: crate::FrameGenMethod,
    base_fps: f64,
) -> Option<&'static str> {
    match method {
        crate::FrameGenMethod::Xess if base_fps < 40.0 => {
            Some("XeSS-FG input is below Intel's 40 FPS minimum (60 FPS recommended)")
        }
        crate::FrameGenMethod::Xess if base_fps < 60.0 => {
            Some("XeSS-FG input is below Intel's 60 FPS recommended target")
        }
        crate::FrameGenMethod::Fsr if base_fps < 30.0 => Some(
            "FSR-FG input is below 30 FPS; AMD says sub-30 FPS should be absolutely avoided (60 FPS recommended)",
        ),
        crate::FrameGenMethod::Fsr if base_fps < 60.0 => {
            Some("FSR-FG input is below AMD's 60 FPS recommended minimum")
        }
        crate::FrameGenMethod::Dlss if base_fps < 30.0 => Some(
            "DLSS-FG input is below 30 FPS; interpolation cannot restore a stable base cadence",
        ),
        _ => None,
    }
}

impl FramePacingBudget {
    /// Record the start of a frame that has a valid render/present target.
    /// Call only after surface acquisition succeeds (or an FG presenter owns
    /// the window), so failed redraws do not advance the frame clock.
    fn begin_frame(&mut self, now: Instant) -> f64 {
        self.last_redraw
            .replace(now)
            .map(|last| now.duration_since(last).as_secs_f64() * 1000.0)
            .unwrap_or(0.0)
    }

    fn add(
        &mut self,
        interval_ms: f64,
        wait_ms: f64,
        frame_cap_wait_ms: f64,
        world_upload_ms: f64,
        scene_ms: f64,
        raywatcher_ms: f64,
        upscale_ms: f64,
        fg_prepare_ms: f64,
        surface_acquire_ms: f64,
        present_ms: f64,
        total_ms: f64,
        collect_diagnostics: bool,
    ) {
        // The frame clock is also used for vendor temporal deltas, but all
        // aggregation and sample-vector writes are diagnostic-only.
        if !collect_diagnostics {
            return;
        }
        crate::perf_timing::frame();
        let valid_interval = interval_ms.is_finite() && interval_ms > 0.0;
        let values = [
            if valid_interval { interval_ms } else { 0.0 },
            wait_ms,
            frame_cap_wait_ms,
            world_upload_ms,
            scene_ms,
            raywatcher_ms,
            upscale_ms,
            fg_prepare_ms,
            surface_acquire_ms,
            present_ms,
            total_ms,
        ];
        for (total, value) in self.totals_ms.iter_mut().zip(values) {
            *total += value;
        }
        for (maximum, value) in self
            .phase_max_ms
            .iter_mut()
            .zip(values[1..10].iter().copied())
        {
            *maximum = maximum.max(value);
        }
        self.frames += 1;
        self.worst_total_ms = self.worst_total_ms.max(total_ms);
        if valid_interval {
            self.valid_intervals += 1;
            self.max_interval_ms = self.max_interval_ms.max(interval_ms);
            self.interval_samples.push(interval_ms);
        }
        self.max_wait_ms = self.max_wait_ms.max(wait_ms);
        self.total_samples.push(total_ms);
    }

    fn report(&mut self, frame_generation: crate::FrameGenMethod) {
        let since = *self.since.get_or_insert_with(Instant::now);
        let elapsed = since.elapsed().as_secs_f64();
        if elapsed < 1.0 {
            return;
        }
        if self.frames > 0 && crate::diagnostics::enabled(crate::diagnostics::Channel::TimingFrame)
        {
            let n = self.frames as f64;
            let base_fps = n / elapsed;
            if let Some(warning) = framegen_base_rate_warning(frame_generation, base_fps) {
                crate::diag!(
                    TimingFrame,
                    "Frame-generation input rate {:.1} FPS: {warning}",
                    base_fps
                );
            }
            self.interval_samples.sort_by(f64::total_cmp);
            self.total_samples.sort_by(f64::total_cmp);
            let interval_p95 = frame_percentile(&self.interval_samples, 0.95);
            let interval_p99 = frame_percentile(&self.interval_samples, 0.99);
            let total_p95 = frame_percentile(&self.total_samples, 0.95);
            let total_p99 = frame_percentile(&self.total_samples, 0.99);
            let other_cpu_ms = (self.totals_ms[10]
                - self.totals_ms[1]
                - self.totals_ms[3]
                - self.totals_ms[4]
                - self.totals_ms[5]
                - self.totals_ms[6]
                - self.totals_ms[7]
                - self.totals_ms[8]
                - self.totals_ms[9])
                .max(0.0)
                / n;
            crate::diag!(
                TimingFrame,
                "End-to-end pacing: {:.1} application-rendered FPS; interval {:.2} ms avg / {:.2} p95 / {:.2} p99 / {:.2} max; all pacing waits {:.2} ms avg / {:.2} max; automatic base-cap wait {:.2} ms avg / {:.2} max; world upload CPU {:.2} ms avg / {:.2} max; scene CPU {:.2} ms avg / {:.2} max; raywatcher CPU {:.2} ms avg / {:.2} max; upscaler CPU {:.2} ms avg / {:.2} max; FG prepare CPU {:.2} ms avg / {:.2} max; surface acquire CPU {:.2} ms avg / {:.2} max; FG finish/present CPU {:.2} ms avg / {:.2} max; other CPU {:.2} ms; redraw CPU {:.2} ms avg / {:.2} p95 / {:.2} p99 / {:.2} worst",
                base_fps,
                self.totals_ms[0] / self.valid_intervals.max(1) as f64,
                interval_p95,
                interval_p99,
                self.max_interval_ms,
                self.totals_ms[1] / n,
                self.max_wait_ms,
                self.totals_ms[2] / n,
                self.phase_max_ms[1],
                self.totals_ms[3] / n,
                self.phase_max_ms[2],
                self.totals_ms[4] / n,
                self.phase_max_ms[3],
                self.totals_ms[5] / n,
                self.phase_max_ms[4],
                self.totals_ms[6] / n,
                self.phase_max_ms[5],
                self.totals_ms[7] / n,
                self.phase_max_ms[6],
                self.totals_ms[8] / n,
                self.phase_max_ms[7],
                self.totals_ms[9] / n,
                self.phase_max_ms[8],
                other_cpu_ms,
                self.totals_ms[10] / n,
                total_p95,
                total_p99,
                self.worst_total_ms
            );
        }
        self.totals_ms = [0.0; 11];
        self.frames = 0;
        self.valid_intervals = 0;
        self.worst_total_ms = 0.0;
        self.max_interval_ms = 0.0;
        self.max_wait_ms = 0.0;
        self.phase_max_ms = [0.0; 9];
        self.interval_samples.clear();
        self.total_samples.clear();
        crate::perf_timing::report_interval();
        self.since = Some(Instant::now());
    }
}

fn gpu_timestamp_delta_ms(start: u64, end: u64, period_ns: f64) -> Option<f64> {
    if !period_ns.is_finite() || period_ns <= 0.0 {
        return None;
    }
    let milliseconds = end.wrapping_sub(start) as f64 * period_ns / 1_000_000.0;
    (milliseconds.is_finite() && milliseconds <= 10_000.0).then_some(milliseconds)
}

/// Sparse asynchronous GPU timestamps. The markers separate the main scene,
/// Raywatcher, temporal upscaler, frame-generation preparation, UI/minimap,
/// and the finishing/present path. Samples are deliberately sparse and never
/// wait for the GPU on the render thread.
const GPU_FRAME_QUERY_COUNT: u32 = 27;
const GPU_FRAME_READBACK_SIZE: u64 = GPU_FRAME_QUERY_COUNT as u64 * 8;
const GPU_QUERY_QUEUE_START: u32 = 0;
const GPU_QUERY_SCENE_START: u32 = 1;
const GPU_QUERY_SCENE_END: u32 = 2;
const GPU_QUERY_RAYWATCHER_START: u32 = 3;
const GPU_QUERY_RAYWATCHER_END: u32 = 4;
const GPU_QUERY_UPSCALER_START: u32 = 5;
const GPU_QUERY_UPSCALER_END: u32 = 6;
const GPU_QUERY_FG_PREPARE_START: u32 = 7;
const GPU_QUERY_FG_PREPARE_END: u32 = 8;
const GPU_QUERY_UI_END: u32 = 9;
const GPU_QUERY_FRAME_END: u32 = 10;
pub(crate) const GPU_QUERY_CANOPY_SHAFT_START: u32 = 11;
pub(crate) const GPU_QUERY_CANOPY_SHAFT_END: u32 = 12;
pub(crate) const GPU_QUERY_CANOPY_FOG_START: u32 = 13;
pub(crate) const GPU_QUERY_CANOPY_FOG_END: u32 = 14;
pub(crate) const GPU_QUERY_GODRAYS_START: u32 = 15;
pub(crate) const GPU_QUERY_GODRAYS_END: u32 = 16;
pub(crate) const GPU_QUERY_RAY_GBUF_START: u32 = 17;
pub(crate) const GPU_QUERY_RAY_GBUF_END: u32 = 18;
pub(crate) const GPU_QUERY_RAY_TRACE_START: u32 = 19;
pub(crate) const GPU_QUERY_RAY_TRACE_END: u32 = 20;
pub(crate) const GPU_QUERY_RAY_DENOISE_START: u32 = 21;
pub(crate) const GPU_QUERY_RAY_DENOISE_END: u32 = 22;
pub(crate) const GPU_QUERY_RAY_TEMPORAL_START: u32 = 23;
pub(crate) const GPU_QUERY_RAY_TEMPORAL_END: u32 = 24;
pub(crate) const GPU_QUERY_RAY_ATROUS_START: u32 = 25;
pub(crate) const GPU_QUERY_RAY_ATROUS_END: u32 = 26;

#[derive(Clone, Copy, Debug)]
struct GpuFrameDurations {
    queue_span_ms: f64,
    scene_ms: f64,
    raywatcher_ms: f64,
    upscaler_ms: f64,
    fg_prepare_ms: f64,
    ui_minimap_ms: f64,
    fg_finish_ms: f64,
    canopy_shaft_ms: Option<f64>,
    canopy_fog_ms: Option<f64>,
    godrays_ms: Option<f64>,
    ray_gbuf_ms: Option<f64>,
    ray_trace_ms: Option<f64>,
    ray_denoise_ms: Option<f64>,
    ray_temporal_ms: Option<f64>,
    ray_atrous_ms: Option<f64>,
}

fn gpu_frame_durations(
    timestamps: &[u64; GPU_FRAME_QUERY_COUNT as usize],
    period_ns: f64,
) -> Option<GpuFrameDurations> {
    Some(GpuFrameDurations {
        queue_span_ms: gpu_timestamp_delta_ms(timestamps[0], timestamps[10], period_ns)?,
        scene_ms: gpu_timestamp_delta_ms(timestamps[1], timestamps[2], period_ns)?,
        raywatcher_ms: gpu_timestamp_delta_ms(timestamps[3], timestamps[4], period_ns)?,
        upscaler_ms: gpu_timestamp_delta_ms(timestamps[5], timestamps[6], period_ns)?,
        fg_prepare_ms: gpu_timestamp_delta_ms(timestamps[7], timestamps[8], period_ns)?,
        ui_minimap_ms: gpu_timestamp_delta_ms(timestamps[8], timestamps[9], period_ns)?,
        fg_finish_ms: gpu_timestamp_delta_ms(timestamps[9], timestamps[10], period_ns)?,
        canopy_shaft_ms: if timestamps[11] > timestamps[0] && timestamps[12] > timestamps[0] {
            gpu_timestamp_delta_ms(timestamps[11], timestamps[12], period_ns)
        } else {
            None
        },
        canopy_fog_ms: if timestamps[13] > timestamps[0] && timestamps[14] > timestamps[0] {
            gpu_timestamp_delta_ms(timestamps[13], timestamps[14], period_ns)
        } else {
            None
        },
        godrays_ms: if timestamps[15] > timestamps[0] && timestamps[16] > timestamps[0] {
            gpu_timestamp_delta_ms(timestamps[15], timestamps[16], period_ns)
        } else {
            None
        },
        ray_gbuf_ms: if timestamps[17] > timestamps[0] && timestamps[18] > timestamps[0] {
            gpu_timestamp_delta_ms(timestamps[17], timestamps[18], period_ns)
        } else {
            None
        },
        ray_trace_ms: if timestamps[19] > timestamps[0] && timestamps[20] > timestamps[0] {
            gpu_timestamp_delta_ms(timestamps[19], timestamps[20], period_ns)
        } else {
            None
        },
        ray_denoise_ms: if timestamps[21] > timestamps[0] && timestamps[22] > timestamps[0] {
            gpu_timestamp_delta_ms(timestamps[21], timestamps[22], period_ns)
        } else {
            None
        },
        ray_temporal_ms: if timestamps[23] > timestamps[0] && timestamps[24] > timestamps[0] {
            gpu_timestamp_delta_ms(timestamps[23], timestamps[24], period_ns)
        } else {
            None
        },
        ray_atrous_ms: if timestamps[25] > timestamps[0] && timestamps[26] > timestamps[0] {
            gpu_timestamp_delta_ms(timestamps[25], timestamps[26], period_ns)
        } else {
            None
        },
    })
}

struct GpuFrameTimestampSlot {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    busy: bool,
}

struct GpuFrameProfiler {
    slots: Vec<GpuFrameTimestampSlot>,
    next_slot: usize,
    sample_counter: u64,
    timestamp_period_ns: f64,
    completed_rx: std::sync::mpsc::Receiver<(usize, bool)>,
    completed_tx: std::sync::mpsc::Sender<(usize, bool)>,
    queue_span_samples_ms: Vec<f64>,
    scene_samples_ms: Vec<f64>,
    raywatcher_samples_ms: Vec<f64>,
    upscaler_samples_ms: Vec<f64>,
    fg_prepare_samples_ms: Vec<f64>,
    ui_minimap_samples_ms: Vec<f64>,
    fg_finish_samples_ms: Vec<f64>,
    canopy_shaft_samples_ms: Vec<f64>,
    canopy_fog_samples_ms: Vec<f64>,
    godrays_samples_ms: Vec<f64>,
    skipped_samples: u32,
    failed_samples: u32,
    since: Instant,
}

struct UncapturedErrorEntry {
    suppressed: u64,
    last_reported: Instant,
    preview: String,
}

#[derive(Default)]
struct UncapturedErrorDeduper {
    entries: std::collections::HashMap<u64, UncapturedErrorEntry>,
}

impl UncapturedErrorDeduper {
    const MAX_KEYS: usize = 64;
    const REPEAT_INTERVAL: std::time::Duration = std::time::Duration::from_secs(10);
    const REPEAT_COUNT: u64 = 100;

    fn record(&mut self, error_text: &str, now: Instant) -> Option<String> {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        error_text.hash(&mut hasher);
        let key = hasher.finish();
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.suppressed = entry.suppressed.saturating_add(1);
            if entry.suppressed >= Self::REPEAT_COUNT
                || now.duration_since(entry.last_reported) >= Self::REPEAT_INTERVAL
            {
                let count = entry.suppressed;
                entry.suppressed = 0;
                entry.last_reported = now;
                return Some(format!(
                    "[WGPU] UNCAPTURED ERROR (suppressed {count} repeated occurrence(s)): {}",
                    entry.preview
                ));
            }
            return None;
        }
        if self.entries.len() >= Self::MAX_KEYS {
            if let Some(oldest_key) = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_reported)
                .map(|(&k, _)| k)
            {
                self.entries.remove(&oldest_key);
            }
        }
        let preview = error_text.chars().take(160).collect::<String>();
        self.entries.insert(
            key,
            UncapturedErrorEntry {
                suppressed: 0,
                last_reported: now,
                preview,
            },
        );
        Some(format!("[WGPU] UNCAPTURED ERROR {error_text}"))
    }
}

fn supports_encoder_timestamps(features: wgpu::Features) -> bool {
    features
        .contains(wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS)
}

impl GpuFrameProfiler {
    const SLOT_COUNT: usize = 4;
    const SAMPLE_EVERY: u64 = 4;

    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if !supports_encoder_timestamps(device.features()) {
            return None;
        }
        let (completed_tx, completed_rx) = std::sync::mpsc::channel();
        let timestamp_period_ns = f64::from(queue.get_timestamp_period());
        if !timestamp_period_ns.is_finite() || timestamp_period_ns <= 0.0 {
            return None;
        }
        let slots = (0..Self::SLOT_COUNT)
            .map(|_| {
                let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("frame pacing GPU timestamps"),
                    ty: wgpu::QueryType::Timestamp,
                    count: GPU_FRAME_QUERY_COUNT,
                });
                let resolve = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("frame pacing timestamp resolve"),
                    size: 256,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let readback = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("frame pacing timestamp readback"),
                    size: GPU_FRAME_READBACK_SIZE,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                GpuFrameTimestampSlot {
                    queries,
                    resolve,
                    readback,
                    busy: false,
                }
            })
            .collect();
        Some(Self {
            slots,
            next_slot: 0,
            sample_counter: 0,
            timestamp_period_ns,
            completed_rx,
            completed_tx,
            queue_span_samples_ms: Vec::with_capacity(64),
            scene_samples_ms: Vec::with_capacity(64),
            raywatcher_samples_ms: Vec::with_capacity(64),
            upscaler_samples_ms: Vec::with_capacity(64),
            fg_prepare_samples_ms: Vec::with_capacity(64),
            ui_minimap_samples_ms: Vec::with_capacity(64),
            fg_finish_samples_ms: Vec::with_capacity(64),
            canopy_shaft_samples_ms: Vec::with_capacity(64),
            canopy_fog_samples_ms: Vec::with_capacity(64),
            godrays_samples_ms: Vec::with_capacity(64),
            skipped_samples: 0,
            failed_samples: 0,
            since: Instant::now(),
        })
    }

    /// Process completed asynchronous mappings without waiting for the GPU.
    fn poll(&mut self, device: &wgpu::Device) {
        device.poll(wgpu::PollType::Poll);
        while let Ok((index, success)) = self.completed_rx.try_recv() {
            let Some(slot) = self.slots.get_mut(index) else {
                continue;
            };
            if success {
                let mapped = slot
                    .readback
                    .slice(..)
                    .get_mapped_range()
                    .expect("mapped buffer range");
                let timestamps = std::array::from_fn(|query| {
                    let start = query * 8;
                    u64::from_ne_bytes(mapped[start..start + 8].try_into().unwrap())
                });
                drop(mapped);
                if let Some(sample) = gpu_frame_durations(&timestamps, self.timestamp_period_ns) {
                    self.queue_span_samples_ms.push(sample.queue_span_ms);
                    self.scene_samples_ms.push(sample.scene_ms);
                    self.raywatcher_samples_ms.push(sample.raywatcher_ms);
                    self.upscaler_samples_ms.push(sample.upscaler_ms);
                    self.fg_prepare_samples_ms.push(sample.fg_prepare_ms);
                    self.ui_minimap_samples_ms.push(sample.ui_minimap_ms);
                    self.fg_finish_samples_ms.push(sample.fg_finish_ms);
                    if let Some(ms) = sample.canopy_shaft_ms {
                        self.canopy_shaft_samples_ms.push(ms);
                    }
                    if let Some(ms) = sample.canopy_fog_ms {
                        self.canopy_fog_samples_ms.push(ms);
                    }
                    if let Some(ms) = sample.godrays_ms {
                        self.godrays_samples_ms.push(ms);
                    }
                    if sample.ray_gbuf_ms.is_some()
                        || sample.ray_trace_ms.is_some()
                        || sample.ray_denoise_ms.is_some()
                    {
                        let line = format!(
                            "[Timing][Raywatcher GPU] G-buffer prep={:.3} ms; core trace={:.3} ms; denoise={:.3} ms (temporal={:.3} ms, a-trous={:.3} ms; one-in-four-frame sample)",
                            sample.ray_gbuf_ms.unwrap_or(0.0),
                            sample.ray_trace_ms.unwrap_or(0.0),
                            sample.ray_denoise_ms.unwrap_or(0.0),
                            sample.ray_temporal_ms.unwrap_or(0.0),
                            sample.ray_atrous_ms.unwrap_or(0.0)
                        );
                        eprintln!("{line}");
                        crate::diagnostics::emit(crate::diagnostics::Channel::TimingFrame, &line);
                    }
                } else {
                    self.failed_samples = self.failed_samples.saturating_add(1);
                }
            } else {
                self.failed_samples = self.failed_samples.saturating_add(1);
            }
            // A failed map_async callback can leave wgpu's local map range set.
            // Reset it on both success and failure before making the slot reusable;
            // otherwise the next sample can panic with "buffer is already mapped".
            slot.readback.unmap();
            slot.busy = false;
        }
    }

    /// Submit the queue-start timestamp. The returned slot belongs to this
    /// sample until finish_frame resolves it or the device reports failure.
    fn begin_frame(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<usize> {
        // Do not even poll the device when diagnostics are off: the profiler is
        // optional instrumentation and must not add per-frame driver work to
        // ordinary viewing sessions.
        if !crate::diagnostics::enabled(crate::diagnostics::Channel::TimingFrame) {
            return None;
        }
        self.poll(device);
        self.sample_counter = self.sample_counter.wrapping_add(1);
        if self.sample_counter % Self::SAMPLE_EVERY != 0 {
            return None;
        }
        let index = (0..self.slots.len())
            .map(|offset| (self.next_slot + offset) % self.slots.len())
            .find(|&index| !self.slots[index].busy);
        let Some(index) = index else {
            self.skipped_samples = self.skipped_samples.saturating_add(1);
            return None;
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("frame pacing GPU timestamp start"),
        });
        encoder.write_timestamp(&self.slots[index].queries, GPU_QUERY_QUEUE_START);
        queue.submit(Some(encoder.finish()));
        self.slots[index].busy = true;
        self.next_slot = (index + 1) % self.slots.len();
        Some(index)
    }

    /// Return the sample's query set so the primary scene encoder can bracket
    /// its own work without another command-buffer submission.
    fn query_set(&self, slot_index: Option<usize>) -> Option<&wgpu::QuerySet> {
        slot_index.and_then(|index| self.slots.get(index).map(|slot| &slot.queries))
    }

    /// Submit one marker on the same queue used by the vendor D3D12 interop.
    /// These extra command buffers are only emitted for one in four frames
    /// while TimingFrame diagnostics are enabled.
    fn mark(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot_index: Option<usize>,
        query_index: u32,
        label: &'static str,
    ) {
        self.mark_many(device, queue, slot_index, &[query_index], label);
    }

    /// Emit adjacent markers in one submission when no GPU work separates them.
    /// This keeps optional instrumentation from adding avoidable queue packets.
    fn mark_many(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot_index: Option<usize>,
        query_indices: &[u32],
        label: &'static str,
    ) {
        let Some(index) = slot_index else {
            return;
        };
        let Some(slot) = self.slots.get(index) else {
            return;
        };
        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        for &query_index in query_indices {
            encoder.write_timestamp(&slot.queries, query_index);
        }
        queue.submit(Some(encoder.finish()));
    }

    /// Queue the final marker after the present path, resolve the query set and
    /// request an asynchronous readback. No render-thread GPU wait is performed.
    fn finish_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot_index: Option<usize>,
    ) {
        let Some(index) = slot_index else {
            return;
        };
        let slot = &self.slots[index];
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("frame pacing GPU timestamp resolve"),
        });
        encoder.write_timestamp(&slot.queries, GPU_QUERY_FRAME_END);
        encoder.resolve_query_set(&slot.queries, 0..GPU_FRAME_QUERY_COUNT, &slot.resolve, 0);
        encoder.copy_buffer_to_buffer(&slot.resolve, 0, &slot.readback, 0, GPU_FRAME_READBACK_SIZE);
        queue.submit(Some(encoder.finish()));
        let completed = self.completed_tx.clone();
        slot.readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                if completed.send((index, result.is_ok())).is_err() {
                    eprintln!(
                        "[Timing] GPU timestamp receiver disconnected before readback completion"
                    );
                }
            });
    }

    fn report(&mut self) {
        let elapsed = self.since.elapsed().as_secs_f64();
        if elapsed < 1.0 {
            return;
        }
        let timing_enabled = crate::diagnostics::enabled(crate::diagnostics::Channel::TimingFrame);
        if !self.queue_span_samples_ms.is_empty() && timing_enabled {
            self.queue_span_samples_ms.sort_by(f64::total_cmp);
            self.scene_samples_ms.sort_by(f64::total_cmp);
            self.raywatcher_samples_ms.sort_by(f64::total_cmp);
            self.upscaler_samples_ms.sort_by(f64::total_cmp);
            self.fg_prepare_samples_ms.sort_by(f64::total_cmp);
            self.ui_minimap_samples_ms.sort_by(f64::total_cmp);
            self.fg_finish_samples_ms.sort_by(f64::total_cmp);
            self.canopy_shaft_samples_ms.sort_by(f64::total_cmp);
            self.canopy_fog_samples_ms.sort_by(f64::total_cmp);
            self.godrays_samples_ms.sort_by(f64::total_cmp);
            let average =
                |samples: &[f64]| samples.iter().sum::<f64>() / samples.len().max(1) as f64;
            let mut canopy_timing = String::new();
            if !self.canopy_shaft_samples_ms.is_empty() {
                use std::fmt::Write;
                write!(
                    canopy_timing,
                    "; celestial visibility maps {:.2} avg / {:.2} p95 / {:.2} max",
                    average(&self.canopy_shaft_samples_ms),
                    frame_percentile(&self.canopy_shaft_samples_ms, 0.95),
                    self.canopy_shaft_samples_ms
                        .last()
                        .expect("non-empty after branch check"),
                )
                .expect("writing canopy timing diagnostic is infallible");
            }
            if !self.canopy_fog_samples_ms.is_empty() {
                use std::fmt::Write;
                write!(
                    canopy_timing,
                    "; canopy fog {:.2} avg / {:.2} p95 / {:.2} max",
                    average(&self.canopy_fog_samples_ms),
                    frame_percentile(&self.canopy_fog_samples_ms, 0.95),
                    self.canopy_fog_samples_ms
                        .last()
                        .expect("non-empty after branch check"),
                )
                .expect("writing canopy timing diagnostic is infallible");
            }
            if !self.godrays_samples_ms.is_empty() {
                use std::fmt::Write;
                write!(
                    canopy_timing,
                    "; god rays march+temporal {:.2} avg / {:.2} p95 / {:.2} max",
                    average(&self.godrays_samples_ms),
                    frame_percentile(&self.godrays_samples_ms, 0.95),
                    self.godrays_samples_ms
                        .last()
                        .expect("non-empty after branch check"),
                )
                .expect("writing god-ray timing diagnostic is infallible");
            }
            crate::diag!(
                TimingFrame,
                "GPU timestamps: queue {} samples {:.2} ms avg / {:.2} p95 / {:.2} p99 / {:.2} max (queue idle included); scene {:.2} avg / {:.2} p95 / {:.2} max; Raywatcher {:.2} avg / {:.2} p95 / {:.2} max; upscaler {:.2} avg / {:.2} p95 / {:.2} max; FG prepare {:.2} avg / {:.2} p95 / {:.2} max; UI/minimap {:.2} avg / {:.2} p95 / {:.2} max; FG finish/present {:.2} avg / {:.2} p95 / {:.2} max{canopy_timing}; skipped {}, failed {}",
                self.queue_span_samples_ms.len(),
                average(&self.queue_span_samples_ms),
                frame_percentile(&self.queue_span_samples_ms, 0.95),
                frame_percentile(&self.queue_span_samples_ms, 0.99),
                self.queue_span_samples_ms.last().copied().expect("sample vectors are populated together"),
                average(&self.scene_samples_ms),
                frame_percentile(&self.scene_samples_ms, 0.95),
                self.scene_samples_ms.last().copied().expect("sample vectors are populated together"),
                average(&self.raywatcher_samples_ms),
                frame_percentile(&self.raywatcher_samples_ms, 0.95),
                self.raywatcher_samples_ms.last().copied().expect("sample vectors are populated together"),
                average(&self.upscaler_samples_ms),
                frame_percentile(&self.upscaler_samples_ms, 0.95),
                self.upscaler_samples_ms.last().copied().expect("sample vectors are populated together"),
                average(&self.fg_prepare_samples_ms),
                frame_percentile(&self.fg_prepare_samples_ms, 0.95),
                self.fg_prepare_samples_ms.last().copied().expect("sample vectors are populated together"),
                average(&self.ui_minimap_samples_ms),
                frame_percentile(&self.ui_minimap_samples_ms, 0.95),
                self.ui_minimap_samples_ms.last().copied().expect("sample vectors are populated together"),
                average(&self.fg_finish_samples_ms),
                frame_percentile(&self.fg_finish_samples_ms, 0.95),
                self.fg_finish_samples_ms.last().copied().expect("sample vectors are populated together"),
                self.skipped_samples,
                self.failed_samples
            );
        } else if timing_enabled && (self.skipped_samples > 0 || self.failed_samples > 0) {
            crate::diag!(
                TimingFrame,
                "GPU timestamps: no completed samples this interval; skipped {}, failed {}",
                self.skipped_samples,
                self.failed_samples
            );
        }
        self.queue_span_samples_ms.clear();
        self.scene_samples_ms.clear();
        self.raywatcher_samples_ms.clear();
        self.upscaler_samples_ms.clear();
        self.fg_prepare_samples_ms.clear();
        self.ui_minimap_samples_ms.clear();
        self.fg_finish_samples_ms.clear();
        self.canopy_shaft_samples_ms.clear();
        self.canopy_fog_samples_ms.clear();
        self.godrays_samples_ms.clear();
        self.skipped_samples = 0;
        self.failed_samples = 0;
        self.since = Instant::now();
    }
}

impl FrameBudget {
    fn add(&mut self, stage_ms: [f64; STAGE_COUNT], passes: u32, scissored: u32, cover: f32) {
        for (total, ms) in self.stage_ms.iter_mut().zip(stage_ms) {
            *total += ms;
        }
        self.frames += 1;
        self.passes += u64::from(passes);
        if scissored > 0 {
            self.scissored += u64::from(scissored);
            self.scissor_cover += f64::from(cover);
            self.scissor_frames += 1;
        }
        self.worst_ms = self.worst_ms.max(stage_ms.iter().sum::<f64>());
    }

    /// Clear a disabled capture so re-enabling the channel starts with a
    /// fresh interval rather than dividing new frames by time spent disabled.
    fn reset(&mut self) {
        *self = Self::default();
    }

    /// Fold in a stage measured outside `render` (the minimap's own pass).
    fn note(&mut self, stage: usize, started: Instant) {
        self.stage_ms[stage] += started.elapsed().as_secs_f64() * 1000.;
    }

    /// Emit and reset once a second.
    fn report(&mut self, pages: usize) {
        let since = *self.since.get_or_insert_with(Instant::now);
        let elapsed = since.elapsed().as_secs_f64();
        if elapsed < 1. {
            return;
        }
        if self.frames > 0 && crate::diagnostics::enabled(crate::diagnostics::Channel::TimingFrame)
        {
            use std::fmt::Write;
            let mut stages = String::new();
            for (name, ms) in STAGE_NAMES.iter().zip(self.stage_ms) {
                write!(stages, "; {name} {:.2} ms", ms / self.frames as f64)
                    .expect("writing diagnostic text to String is infallible");
            }
            // Only mentioned when it happened, so the line stays the same shape
            // for a view with no water in it.
            let mut scissors = String::new();
            if self.scissor_frames > 0 {
                write!(
                    scissors,
                    ", water views scissored to {:.0}% of the screen",
                    self.scissor_cover / self.scissor_frames as f64 * 100.
                )
                .expect("writing diagnostic text into String is infallible");
            }
            crate::diag!(
                TimingFrame,
                "CPU frame {:.2} ms average, {:.2} ms worst, {:.1} frames/s, {:.1} world renders/frame{scissors}, {pages} world pages{}",
                self.stage_ms.iter().sum::<f64>() / self.frames as f64,
                self.worst_ms,
                self.frames as f64 / elapsed,
                self.passes as f64 / self.frames as f64,
                stages
            );
        }
        self.stage_ms = [0.; STAGE_COUNT];
        self.frames = 0;
        self.worst_ms = 0.;
        self.passes = 0;
        self.scissored = 0;
        self.scissor_cover = 0.;
        self.scissor_frames = 0;
        self.since = Some(Instant::now());
    }
}

struct MeshData {
    terrain_upload: Option<crate::terrain_gpu::TerrainUpload>,
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    /// Grass atlas pixels. Empty when [`Self::grass_atlas_changed`] is false:
    /// the renderer still holds the identical 4096² atlas and its mip tiles.
    atlas: Vec<u8>,
    grass_mips: Vec<crate::grass_mips::Tile>,
    /// Layout signature of the grass atlas this message describes.
    grass_atlas_key: u64,
    /// False when the streamer was told the atlas the renderer holds is already
    /// this layout, so neither the pixels above nor the tiles are new.
    grass_atlas_changed: bool,
    /// Layout signature of each streamed scenery page, in page order. An
    /// unchanged page is a page whose atlas and geometry the renderer can keep.
    local_page_keys: Vec<u64>,
    /// Pre-pack signatures paired with local_page_keys. The next window update
    /// uses these to avoid rebuilding atlas pixels and meshes for unchanged pages.
    local_page_source_keys: Vec<u64>,
    /// Stable pre-pack key for the current visible local scenery content.
    local_scenery_key: u64,
    /// True when the key matches the resident GPU pages and packing was skipped.
    local_scenery_unchanged: bool,
    grass: crate::grass_instances::Data,
    center: (isize, isize),
    tree_center: (f32, f32),
    detail: DetailSettings,
    lod: LodState,
    /// Immutable terrain block snapshots shared with the renderer.
    terrain_blocks: Vec<crate::terrain_residency::BlockSnapshot>,
    terrain_end: u32,
    object_start: u32,
    water_start: u32,
    water_batches: Vec<WaterBatch>,
    local_pages: Vec<crate::world_objects::Page>,
    /// True when this build left the locally streamed scenery out because the
    /// whole-world preload owns it. The renderer compares it against the state
    /// it is drawing with, the same way `lod` is compared, so a crossing into
    /// or out of the whole-world mode rebuilds instead of drawing the wrong
    /// half of the world.
    local_scenery_skipped: bool,
}
/// Which view's indirect terrain records the next submit draws. The records
/// live in one buffer, so every pass re-queues the view it draws through: the
/// main matrix (also used by both refraction passes), the water reflection's
/// mirrored matrix, the minimap's orthographic window, or the whole world for
/// the full-range map, which is meant to show everything.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ViewRuns {
    Full,
    Main,
    Water,
    Reflected,
    Map,
}
#[derive(Clone, Debug)]
struct WaterBatch {
    // Do not merge different authored area classes.
    simple: bool,
    start: u32,
    end: u32,
    height: f32,
    bounds: [f32; 4], // min x, max x, min z, max z
}
/// Keep the planes used by Raywatcher's 16-entry water classifier representative
/// of what the camera can actually see. A large lake can contain the camera even
/// when its rectangle centre is hundreds of units away; centre-distance sorting
/// used to discard that plane and let its pixels fall through as ordinary GI receivers.
fn prioritize_raywatcher_water_surfaces(
    surfaces: &mut Vec<crate::modules::raywatcher::harvest::WaterSurface>,
    camera_pos: Vec3,
) {
    const MAX_SURFACES: usize = 16;
    if surfaces.len() <= MAX_SURFACES {
        return;
    }
    let contains_camera = |surface: &crate::modules::raywatcher::harvest::WaterSurface| {
        camera_pos.x >= surface.bounds[0]
            && camera_pos.x <= surface.bounds[1]
            && camera_pos.z >= surface.bounds[2]
            && camera_pos.z <= surface.bounds[3]
    };
    let distance_squared = |surface: &crate::modules::raywatcher::harvest::WaterSurface| {
        let x = camera_pos.x.clamp(surface.bounds[0], surface.bounds[1]);
        let z = camera_pos.z.clamp(surface.bounds[2], surface.bounds[3]);
        (camera_pos - Vec3::new(x, surface.height, z)).length_squared()
    };
    surfaces.select_nth_unstable_by(MAX_SURFACES, |a, b| {
        let a_contains_camera = contains_camera(a);
        let b_contains_camera = contains_camera(b);
        if a_contains_camera != b_contains_camera {
            return if a_contains_camera {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            };
        }
        distance_squared(a).total_cmp(&distance_squared(b))
    });
    surfaces.truncate(MAX_SURFACES);
}

#[derive(Default)]
struct WaterRunCache {
    key: Option<([f32; 16], Option<[f32; 4]>)>,
    near: Vec<(u32, u32)>,
    far: Vec<(u32, u32)>,
}
impl WaterBatch {
    // Conservative homogeneous clip-space rejection for the rectangular bounds.
    fn visible(&self, matrix: Mat4) -> bool {
        let [x0, x1, z0, z1] = self.bounds;
        let corners = [
            Vec3::new(x0, self.height, z0),
            Vec3::new(x0, self.height, z1),
            Vec3::new(x1, self.height, z0),
            Vec3::new(x1, self.height, z1),
        ]
        .map(|p| matrix * p.extend(1.));
        !(corners.iter().all(|p| p.x < -p.w)
            || corners.iter().all(|p| p.x > p.w)
            || corners.iter().all(|p| p.y < -p.w)
            || corners.iter().all(|p| p.y > p.w)
            || corners.iter().all(|p| p.z < 0.)
            || corners.iter().all(|p| p.z > p.w))
    }
    fn distance_squared(&self, p: Vec3) -> f32 {
        let [x0, x1, z0, z1] = self.bounds;
        let x = p.x.clamp(x0, x1);
        let z = p.z.clamp(z0, z1);
        (p - Vec3::new(x, self.height, z)).length_squared()
    }
}
fn basis(v: [f32; 3]) -> Vec3 {
    let v = Vec3::from_array(v);
    if v.length_squared() < 1e-8 {
        Vec3::Y
    } else {
        v.normalize()
    }
}
fn push_quad(v: &mut Vec<Vertex>, i: &mut Vec<u32>, points: [[f32; 3]; 4], color: [f32; 4]) {
    let n = v.len() as u32;
    for p in points {
        v.push(Vertex {
            pos: p,
            normal: [0., 1., 0.],
            uv: [0., 0.],
            color,
            kind: 1.,
            diffuse: 0xffff_ffff,
            night_diffuse: 0xffff_ffff,
        })
    }
    i.extend_from_slice(&[n, n + 1, n + 2, n + 1, n + 3, n + 2]);
}
/// Recovered block window and per-block levels (`src/terrain_lod.rs`). The client
/// re-evaluates `0x77e360` for every resident block on every frame, so the viewer
/// re-runs the same rule per frame and rebuilds geometry only when the answer
/// changes; the window origin moves with the camera's block (`0x77ecf0`).
/// The window rule and its level table inputs, shared by both entry points.
fn lod_setup(
    width: usize,
    height: usize,
    spacing: f32,
    cam: [f32; 2],
    radius: isize,
) -> (
    crate::terrain_lod::Window,
    crate::terrain_lod::LodConfig,
    usize,
    usize,
) {
    let cols = width / TILE;
    let rows = height / TILE;
    let block_world = TILE as f32 * spacing;
    let gx = cam[0] / spacing + width as f32 * 0.5;
    let gy = height as f32 * 0.5 - cam[1] / spacing;
    let lod = crate::terrain_lod::LodConfig {
        block_size: block_world,
        ..Default::default()
    };
    // `world+0x1bc`: draw range in world units, one slider step = one block.
    let range = radius.max(1) as f32 * block_world;
    let win = crate::terrain_lod::window(
        [gx / TILE as f32, gy / TILE as f32],
        [cols, rows],
        range,
        block_world,
    );
    (win, lod, cols, rows)
}
/// Viewer world axis: x = (cell - width/2) * spacing, z = (height/2 - cell) * spacing.
fn lod_centre(width: usize, height: usize, spacing: f32) -> impl Fn(usize, usize) -> [f32; 2] {
    move |x, y| {
        let cx = (x * TILE) as f32 + TILE as f32 * 0.5;
        let cy = (y * TILE) as f32 + TILE as f32 * 0.5;
        [
            (cx - width as f32 * 0.5) * spacing,
            (height as f32 * 0.5 - cy) * spacing,
        ]
    }
}
fn lod_window(
    width: usize,
    height: usize,
    spacing: f32,
    cam: [f32; 2],
    radius: isize,
) -> (crate::terrain_lod::Window, crate::terrain_lod::WindowLod) {
    let (win, lod, cols, rows) = lod_setup(width, height, spacing, cam, radius);
    let levels = crate::terrain_lod::window_lod(
        win,
        &lod,
        cam,
        lod_centre(width, height, spacing),
        |x, y| x < cols && y < rows,
    );
    (win, levels)
}
/// The level grid only.
///
/// The per-frame "would the drawn mesh differ?" test needs the levels and
/// nothing else, so it skips the neighbour walk that stitches the edge cases.
fn lod_levels(
    width: usize,
    height: usize,
    spacing: f32,
    cam: [f32; 2],
    radius: isize,
) -> (crate::terrain_lod::Window, Vec<u8>) {
    let (win, lod, cols, rows) = lod_setup(width, height, spacing, cam, radius);
    let levels = crate::terrain_lod::window_levels(
        win,
        &lod,
        cam,
        lod_centre(width, height, spacing),
        |x, y| x < cols && y < rows,
    );
    (win, levels)
}
/// Bytes to allocate for a world geometry buffer holding `count` elements.
///
/// Rounded up to a power of two (and never below four bytes) so the buffers
/// survive growth between block-window updates without being recreated when the
/// window grows by a block.
fn world_buffer_capacity(count: usize, element: usize) -> u64 {
    (count.saturating_mul(element).next_power_of_two() as u64).max(4)
}

/// Grow a streamed scenery page's atlas to `rows` rows rather than allocating
/// the full 4096² up front.
///
/// The streamer rebuilds every local page for each block-window update, and a
/// page usually needs a few hundred of the 4096 rows. Allocating (and zeroing)
/// 64 MiB per page per rebuild was the largest CPU-side cost of a crossing; the
/// buffer now doubles as the packer descends and `Page::finish` makes its final
/// extent exact.
fn reserve_page_atlas_rows(page: &mut crate::world_objects::Page, rows: usize) {
    // `Page` owns the atlas extent, so its own side and unit decide the bytes.
    let side = crate::world_objects::SIDE;
    let rows = rows.min(side);
    let needed = side * rows * 4;
    if page.atlas.len() >= needed {
        return;
    }
    let floor = side * crate::texture_atlas::UNIT * 4;
    let grown = (page.atlas.len().max(floor) * 2)
        .max(needed)
        .min(side * side * 4);
    page.atlas.resize(grown, 0);
}

/// Signature of a finished local scenery page.
///
/// Everything a page draws is derived from its textures (which rectangle of the
/// atlas each one owns) and from the frozen ornament placements. Both are in the
/// key, so an equal key means the page the renderer already holds is the page
/// this rebuild produced.
fn local_page_key(page: &crate::world_objects::Page, textures: &[(String, u64)]) -> u64 {
    let mut key = crate::texture_atlas::LayoutKey::new();
    key.usize(textures.len());
    for (texture, layout) in textures {
        key.bytes(texture.as_bytes());
        key.bytes(&layout.to_le_bytes());
    }
    key.usize(page.used_height);
    key.usize(page.vertices.len());
    key.usize(page.indices.len());
    for placement in &page.placements {
        key.usize(placement.start as usize);
        key.usize(placement.end as usize);
        key.usize(placement.export_id as usize);
        key.usize(placement.order as usize);
        key.byte(u8::from(placement.visibility.reflect));
        key.byte(u8::from(placement.visibility.refract));
    }
    key.byte(u8::from(page.page_has_sdr));
    for axis in 0..3 {
        key.bytes(&page.page_min[axis].to_bits().to_le_bytes());
        key.bytes(&page.page_max[axis].to_bits().to_le_bytes());
    }
    key.value()
}

/// Content signature for locally streamed scenery before atlas packing.
/// Models and decoded textures are immutable for this loaded map, so a
/// process-local key needs placement transforms, model/mesh identifiers and
/// source texture identities. Avoid walking every mesh vertex and index during
/// each terrain-window update merely to confirm that the GPU page is unchanged.
fn local_page_source_key(
    t: &Terrain,
    ornament_ids: &[usize],
    texture_slots: &HashMap<String, (usize, crate::texture_atlas::Slot)>,
    page_index: usize,
) -> u64 {
    let mut key = crate::texture_atlas::LayoutKey::new();
    let mut page_textures: Vec<_> = texture_slots
        .iter()
        .filter(|(_, (index, _))| *index == page_index)
        .map(|(name, (_, slot))| (name.as_str(), *slot))
        .collect();
    page_textures.sort_by(|a, b| a.0.cmp(b.0));
    key.usize(page_textures.len());
    for (name, slot) in page_textures {
        key.slot(name, slot);
        if let Some(content) = t.objects.texture_key(name) {
            key.byte(1);
            key.bytes(&content.to_le_bytes());
        } else {
            key.byte(0);
        }
        if let Some(image) = t.objects.texture(name) {
            key.usize(image.width);
            key.usize(image.height);
        }
    }

    for &id in ornament_ids {
        let Some(ornament) = t.objects.ornaments.get(id) else {
            continue;
        };
        let Some(model) = t.objects.get(id) else {
            continue;
        };
        let page_meshes: Vec<_> = model
            .meshes
            .iter()
            .filter_map(|mesh| {
                let texture = mesh.texture.to_lowercase();
                texture_slots
                    .get(&texture)
                    .is_some_and(|(index, _)| *index == page_index)
                    .then_some((mesh, texture))
            })
            .collect();
        if page_meshes.is_empty() {
            continue;
        }
        key.usize(id);
        key.usize(ornament.export_id as usize);
        key.usize(ornament.offset as usize);
        key.usize(ornament.extra as usize);
        key.bytes(ornament.path.as_bytes());
        key.byte(0xfe);
        key.bytes(ornament.map_id.as_bytes());
        for value in ornament
            .position
            .into_iter()
            .chain(ornament.direction)
            .chain(ornament.up)
            .chain(model.position)
            .chain(model.direction)
            .chain(model.up)
            .chain(model.scale)
        {
            key.bytes(&value.to_bits().to_le_bytes());
        }
        key.usize(page_meshes.len());
        for (mesh, texture) in page_meshes {
            key.bytes(mesh.name.as_bytes());
            key.byte(0xfd);
            key.usize(mesh.version as usize);
            key.bytes(texture.as_bytes());
            key.byte(0xfc);
            key.byte(u8::from(
                mesh.material
                    .as_ref()
                    .is_some_and(|material| material.two_sided),
            ));
            key.usize(mesh.vertices.len());
            key.usize(mesh.indices.len());
        }
    }
    key.value().max(1)
}

fn local_scenery_source_key(t: &Terrain, ornament_ids: &[usize]) -> u64 {
    let mut key = crate::texture_atlas::LayoutKey::new();
    key.usize(ornament_ids.len());
    let mut hashed_models = HashSet::new();

    for &id in ornament_ids {
        key.usize(id);
        let Some(ornament) = t.objects.ornaments.get(id) else {
            key.byte(0);
            continue;
        };
        key.byte(1);
        key.usize(ornament.export_id as usize);
        key.usize(ornament.offset as usize);
        key.usize(ornament.extra as usize);
        key.bytes(ornament.path.as_bytes());
        key.byte(0xfe);
        key.bytes(ornament.map_id.as_bytes());
        for value in ornament
            .position
            .into_iter()
            .chain(ornament.direction)
            .chain(ornament.up)
        {
            key.bytes(&value.to_bits().to_le_bytes());
        }

        let model_path = ornament.path.to_ascii_lowercase();
        if !hashed_models.insert(model_path) {
            key.byte(2);
            continue;
        }
        let Some(model) = t.objects.get(id) else {
            key.byte(0);
            continue;
        };
        key.byte(3);
        for value in model
            .position
            .into_iter()
            .chain(model.direction)
            .chain(model.up)
            .chain(model.scale)
        {
            key.bytes(&value.to_bits().to_le_bytes());
        }
        key.usize(model.meshes.len());
        for mesh in &model.meshes {
            key.bytes(mesh.name.as_bytes());
            key.byte(0xfd);
            key.usize(mesh.version as usize);
            let texture = mesh.texture.to_lowercase();
            key.bytes(texture.as_bytes());
            key.byte(0xfc);
            let two_sided = mesh
                .material
                .as_ref()
                .is_some_and(|material| material.two_sided);
            key.byte(u8::from(two_sided));
            match t.objects.texture_key(&texture) {
                Some(content) => {
                    key.byte(1);
                    key.bytes(&content.to_le_bytes());
                    if let Some(image) = t.objects.texture(&texture) {
                        key.usize(image.width);
                        key.usize(image.height);
                    }
                }
                None => key.byte(0),
            }
            // The decoded model payload is immutable during this map session.
            // Counts distinguish mesh layouts without rehashing the entire mesh.
            key.usize(mesh.vertices.len());
            key.usize(mesh.indices.len());
        }
    }
    // Zero is reserved for "no valid local-scene cache".
    key.value().max(1)
}

/// Rebuild the drawn world around `(cx, cz)`.
///
/// `grass_atlas_hint` is the layout signature the renderer currently holds for
/// its grass atlas. When this rebuild produces the same layout, the atlas pixels
/// and their independent mip tiles are not rebuilt at all: a block-window update
/// moves the camera by one block and almost always leaves the nearby grass
/// materials identical, yet the atlas is 4096² RGBA with eight levels — the
/// largest single upload in the streaming path.
fn match_local_page_cache(
    page_source_keys: &[u64],
    cached_pages: &[(u64, u64)],
) -> Vec<Option<u64>> {
    let mut cached: HashMap<u64, Vec<u64>> = HashMap::new();
    for &(source_key, gpu_key) in cached_pages {
        cached.entry(source_key).or_default().push(gpu_key);
    }
    page_source_keys
        .iter()
        .map(|source_key| cached.get_mut(source_key).and_then(|keys| keys.pop()))
        .collect()
}

fn build(
    t: &mut Terrain,
    cx: f32,
    cz: f32,
    detail: DetailSettings,
    residency: &mut crate::terrain_residency::Residency,
    vegetation_authored_mips: bool,
    grass_atlas_hint: u64,
    // The whole-world preload has finished and owns the scenery: the renderer
    // draws its pages and ends the local index range at `object_start`, so the
    // ornaments this function would otherwise select, pack into 4096² atlases
    // and upload are pixels nothing samples. Skipping them is the difference
    // between a crossing that rebuilds a terrain mesh and one that also uploads
    // tens of megabytes of unused atlas.
    skip_local_scenery: bool,
    local_scenery_hint: u64,
    local_page_cache_hint: &[(u64, u64)],
) -> Result<MeshData, String> {
    if vegetation_authored_mips {
        static WARN: std::sync::Once = std::sync::Once::new();
        WARN.call_once(|| {
            let request = crate::vegetation_material::Request {
                mips: crate::vegetation_material::RequestedMips::Authored,
                anisotropy: crate::vegetation_material::LEGACY_ANISOTROPY,
                cutout_reference: Some(crate::vegetation_material::LEGACY_GRASS_ALPHA_REF),
            };
            if let Err(rejection) = crate::vegetation_material::validate(
                crate::vegetation_material::Material::Grass,
                request,
            ) {
                eprintln!(
                    "P4.07 grass authored-mip experiment: unsupported native pair kept explicit: {rejection:?}; the shared world sampler still uses the approved 16x anisotropy"
                );
            }
        });
    }
    let rad = detail.radius;
    let gx = cx / t.grid_spacing + t.width as f32 * 0.5;
    let gy = t.height as f32 * 0.5 - cz / t.grid_spacing;
    // Camera block, used as the rebuild anchor compared against `self.center`.
    let bx = (gx / TILE as f32).floor() as isize;
    let by = (gy / TILE as f32).floor() as isize;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    // Recovered block residency, resolution levels and block-edge rule
    // (src/terrain_lod.rs). The client keeps a square window of blocks around
    // the camera's block (`0x77ecf0`), gives each one of three meshes by camera
    // distance (`0x77e360`) and closes block boundaries with the coarser
    // neighbour's edge stride (`0x7c40e6`). This is the near mesh; the persistent
    // whole-world mesh below the window keeps the rest of the world visible.
    if t.grid != TILE || TILE != crate::terrain_lod::CELLS {
        return Err(format!(
            "T2BK blocks are {} cells but the recovered block/LOD rule assumes {} \
             (elementclient 0x7e5f70); refusing to draw substitute geometry",
            t.grid,
            crate::terrain_lod::CELLS
        ));
    }
    if t.width % TILE != 0 || t.height % TILE != 0 {
        return Err(format!(
            "T2 terrain grid {}x{} is not a whole number of {TILE}-cell blocks",
            t.width, t.height
        ));
    }
    let (win, mut levels) = lod_window(t.width, t.height, t.grid_spacing, [cx, cz], rad);
    if !detail.terrain_cutoff {
        levels.stitch_far_boundary();
    }
    let resident_bounds = detail.terrain_cutoff.then(|| {
        crate::terrain_cutoff::world_bounds(
            [win.x0, win.y0, win.x1, win.y1],
            TILE,
            t.width,
            t.height,
            t.grid_spacing,
        )
    });
    let lod_state = LodState {
        window: win,
        levels: levels.levels.clone(),
    };
    // The loader stores `grid` cells per block and drops each block's last row
    // and column (the neighbour re-supplies them), so a block's offset-`TILE`
    // vertex clamps to the last stored cell at the world border. The heights
    // handle is cheap to clone (Arc-backed); each pooled worker owns its reader
    // so disk-page cursor state is never shared between threads.
    let levels = std::sync::Arc::new(levels);
    let terrain_heights = t.heights.clone();
    let terrain_width = t.width;
    let terrain_height = t.height;
    let terrain_spacing = t.grid_spacing;

    // `0x77e250`: the resident set follows the window. Blocks that enter are
    // meshed at the level `0x77e360` picked, blocks whose level changed are
    // re-meshed, and blocks the window leaves release their geometry. The
    // persistent stitching pool keeps its worker threads between crossings.
    let census = residency.update_stitched_parallel(
        &win,
        {
            let levels = std::sync::Arc::clone(&levels);
            move |x, y| {
                (
                    levels.level(x, y),
                    levels.cases[(y - win.y0) * (win.x1 - win.x0) + x - win.x0],
                )
            }
        },
        move |x, y, level, cases| {
            let surface = crate::terrain_lod::block_surface_cached(level, cases);
            let mut terrain_reader = terrain_heights.reader();
            let mut block_vertices = Vec::with_capacity(surface.grid.len());
            let mut low = [f32::INFINITY; 3];
            let mut high = [f32::NEG_INFINITY; 3];
            for g in &surface.grid {
                let cell_x = (x * TILE + g[0] as usize).min(terrain_width - 1);
                let cell_y = (y * TILE + g[1] as usize).min(terrain_height - 1);
                let at = cell_y * terrain_width + cell_x;
                let (height, n) = terrain_reader.cell(at)?;
                let pos = [
                    (cell_x as f32 - terrain_width as f32 * 0.5) * terrain_spacing,
                    height,
                    (terrain_height as f32 * 0.5 - cell_y as f32) * terrain_spacing,
                ];
                for axis in 0..3 {
                    low[axis] = low[axis].min(pos[axis]);
                    high[axis] = high[axis].max(pos[axis]);
                }
                block_vertices.push(Vertex {
                    pos,
                    normal: [n[0] as f32 / 127., n[1] as f32 / 127., n[2] as f32 / 127.],
                    uv: [0.; 2],
                    color: [1.; 4],
                    kind: 0.,
                    diffuse: 0xffff_ffff,
                    night_diffuse: 0xffff_ffff,
                });
            }
            Ok((
                block_vertices,
                std::sync::Arc::clone(&surface.indices),
                [low[0], low[1], low[2], high[0], high[1], high[2]],
            ))
        },
    )?;
    // Share resident geometry with the renderer. Avoid concatenating every
    // block into temporary CPU buffers just to upload a few changed slots.
    let terrain_blocks = residency.snapshot(&win);
    // A channel line, not `eprintln!`: this runs on every block-window crossing,
    // and a synchronous console write per crossing costs more than the append it
    // reports. `TimingLoad` writes it to the log file when the Logging tab has
    // that channel on.
    crate::diag!(
        TimingLoad,
        "Terrain residency: {} blocks resident ({} entered, {} evicted, {} re-meshed), \
         {} triangles; {} blocks submitted",
        census.resident,
        census.loaded,
        census.evicted,
        census.remeshed,
        census.triangles,
        terrain_blocks.len()
    );
    let terrain_end = indices.len() as u32;
    // Trees are now entirely GPU-instanced at three runtime-generated LODs.
    let mut atlas_allocator = crate::texture_atlas::Atlas::new();
    // Client MOXB mesh and bitmask-backed placements. Transforms and streaming
    // radius are provisional until the game's randomization and fade are ported.
    let mut grass_builder = crate::grass_instances::Builder::default();
    let mut grass_sample = None;
    let mut grass_slots: HashMap<(String, u8), crate::texture_atlas::Slot> = HashMap::new();
    // Materials whose atlas rectangle keeps a native-size authored chain. Only
    // membership matters here; the chain itself travels with the mip tiles, so
    // storing it twice would copy every authored level on every rebuild.
    let mut grass_authored: HashSet<(String, u8)> = HashSet::new();
    let mut grass_mips = Vec::new();
    // Atlas rectangles in packing order, copied into the pixel buffer only once
    // the layout signature says the renderer's copy is stale. A rebuild is
    // dominated by the 4096² atlas, and almost every block-window update leaves
    // it identical.
    let mut grass_copies: Vec<(crate::texture_atlas::Slot, String, bool)> = Vec::new();
    let mut grass_layout = crate::texture_atlas::LayoutKey::new();
    // `0x653a30`: the resident grass grid is rebuilt at
    // `step = 5 - ftol(cam[+0x678]*4 + 0.5)` cells and the native early-out
    // drops every block when the budget yields 5. `cam[+0x678]` is the *first
    // lane of a colour triple*: `0x41ed99`–`0x41ee16` registers three adjacent
    // times the same authored scalar (`[env+0xa0]`, `[env+0x94]`, `[env+0x98]`)
    // into `+0x66c/+0x678/+0x684` from one lerped `[0,1]` factor, and
    // `0x41f5f1`–`0x41f661` advances each with `scalar = target` when the factor
    // is zero or `scalar -= delta*factor` otherwise. `0x7c7fc4` allocates it as
    // an 8-byte-stride array and `0x4211b9` blends it with neighbour colours, so
    // it is a light/diffuse field, not a distance. The viewer has no scene
    // colour field yet, so density keeps native full resolution (step 1) rather
    // than inventing a depth; `density_step` stays the single place that will
    // consume the recovered value.
    let grass_step = crate::grass_wind::density_step(None);
    // Collect active grass materials strictly from the placement radius in
    // canonical sorted order so camera motion and area ordering do not churn
    // slot assignments or force full 4096^2 grass atlas re-uploads.
    let mut grass_keys = std::collections::BTreeSet::new();
    if grass_step.is_some() {
        for area in &t.grass.areas {
            let half_x = area.width as f32 * area.grid * 0.5;
            let half_z = area.height as f32 * area.grid * 0.5;
            if (area.center[0] - cx).abs() > half_x + t.scene.block_size
                || (area.center[2] - cz).abs() > half_z + t.scene.block_size
            {
                continue;
            }
            if let Some(Some(model)) = t.grass.models.get(area.type_id) {
                // CELGrassType initialization overrides the serialized value.
                let alpha = 84u8;
                for mesh in &model.meshes {
                    if t.grass.textures.contains_key(&mesh.texture) {
                        grass_keys.insert((mesh.texture.clone(), alpha));
                    }
                }
            }
        }
    }
    // Allocate atlas slots once in deterministic sorted order, reserving at
    // least one 128px slot for every remaining distinct active material.
    let grass_key_count = grass_keys.len();
    for (idx, material_key) in grass_keys.into_iter().enumerate() {
        let (texture, alpha_ref) = &material_key;
        let Some(img) = t.grass.textures.get(texture) else {
            continue;
        };
        let mut authored = if vegetation_authored_mips {
            t.grass.texture_mips.get(texture).and_then(|mips| {
                if mips.len() > 7 {
                    eprintln!(
                        "P4.07 grass {}: {} authored tail mip(s) beyond atlas LOD 7 retained in cache but not separately uploadable",
                        texture,
                        mips.len() - 7
                    );
                }
                crate::grass_mips::authored_chain(mips, img.width(), img.height(), 7).ok()
            })
        } else {
            None
        };
        let reserve = grass_key_count
            .saturating_sub(idx + 1)
            .min((ATLAS / TEX).pow(2) - 1);
        // Exact authored chains reserve a padded power-of-two rectangle
        // but keep the source pixels at native size in its upper-left
        // corner. This supports rectangular and non-power-of-two DDS
        // chains without resampling either level 0 or the lower mips.
        let authored_slot = authored.as_ref().and_then(|_| {
            let w = img.width() as usize;
            let h = img.height() as usize;
            (w <= ATLAS && h <= ATLAS)
                .then(|| atlas_allocator.allocate(w, h, reserve, false))
                .flatten()
        });
        if authored.is_some() && authored_slot.is_none() {
            eprintln!(
                "P4.07 grass {}: native-size authored rectangle does not fit; using the approved generated-mip fallback",
                texture
            );
            authored = None;
        }
        let slot = if let Some(slot) = authored_slot {
            slot
        } else {
            let n = (img.width().max(img.height()) as usize)
                .next_power_of_two()
                .clamp(TEX, ATLAS);
            let Some(slot) = atlas_allocator.allocate(n, n, reserve, true) else {
                eprintln!("Grass atlas full: {}", texture);
                continue;
            };
            slot
        };
        grass_copies.push((slot, texture.clone(), authored.is_some()));
        grass_layout.slot(texture, slot);
        grass_layout.usize(authored.as_ref().map_or(0, |chain| chain.len()));
        if let Some(chain) = authored {
            if !chain.is_empty() {
                grass_authored.insert(material_key.clone());
            }
            grass_mips.push((slot, *alpha_ref, Some(chain)));
        } else {
            grass_mips.push((slot, *alpha_ref, None));
        }
        grass_slots.insert(material_key, slot);
    }
    // Grass placement heights use the same paged/resident terrain reader as the
    // terrain mesh builder. The pooled stitching refactor moved that reader into
    // its worker closure; keep a separate reader for this sequential grass pass.
    let mut terrain_reader = t.heights.reader();
    for area in &t.grass.areas {
        let half_x = area.width as f32 * area.grid * 0.5;
        let half_z = area.height as f32 * area.grid * 0.5;
        // A recovered step of 5 is the native "no grass" early-out.
        let Some(step) = grass_step else {
            break;
        };
        // `0x653a30` only keeps cells whose mask bit is set; distances use the
        // client's own block extent rather than an invented 200-unit margin.
        if (area.center[0] - cx).abs() > half_x + t.scene.block_size
            || (area.center[2] - cz).abs() > half_z + t.scene.block_size
        {
            continue;
        }
        let Some(Some(model)) = t.grass.models.get(area.type_id) else {
            continue;
        };
        let typ = &t.grass.types[area.type_id];
        for (mesh_index, mesh) in model.meshes.iter().enumerate() {
            let Some(img) = t.grass.textures.get(&mesh.texture) else {
                continue;
            };
            let alpha_ref = 84u8;
            let material_key = (mesh.texture.clone(), alpha_ref);
            let Some(&slot) = grass_slots.get(&material_key) else {
                continue;
            };
            let ox = slot.x as f32 / ATLAS as f32;
            let oy = slot.y as f32 / ATLAS as f32;
            let (scale_x, scale_y) = if grass_authored.contains(&material_key) {
                (
                    img.width() as f32 / ATLAS as f32,
                    img.height() as f32 / ATLAS as f32,
                )
            } else {
                (slot.w as f32 / ATLAS as f32, slot.h as f32 / ATLAS as f32)
            };
            let alpha = 84. / 255.;
            let key = (area.type_id, mesh_index);
            if !grass_builder.contains(key) {
                let (ymin, ymax) = model
                    .meshes
                    .iter()
                    .flat_map(|m| m.vertices.iter())
                    .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| {
                        (lo.min(v.pos[1]), hi.max(v.pos[1]))
                    });
                let height = (ymax - ymin).max(0.00001);
                let mesh_vertices = mesh
                    .vertices
                    .iter()
                    .map(|v| Vertex {
                        pos: v.pos,
                        normal: v.normal,
                        uv: [ox + v.uv[0] * scale_x, oy + v.uv[1] * scale_y],
                        color: [ox, oy, scale_x, alpha],
                        kind: 3.75,
                        diffuse: if typ.sight_range.is_finite() && typ.sight_range > 0. {
                            typ.sight_range.to_bits()
                        } else {
                            0
                        },
                        night_diffuse: ((v.pos[1] / height).powi(2) * typ.softness.max(0.))
                            .to_bits(),
                    })
                    .collect();
                grass_builder.mesh_with_scale_y(key, mesh_vertices, mesh.indices.clone(), scale_y);
            }
            for placement in area.placements(typ)? {
                let x = area.center[0] - half_x
                    + (placement.col as f32 + placement.jitter_x) * area.grid;
                let z = area.center[2] + half_z - placement.row as f32 * area.grid
                    + placement.jitter_z * area.grid;
                // `0x653bd0`/`0x653c10`: the block walk visits every
                // `step`-th cell on both axes, so anything off-stride is not a
                // resident placement in the client.
                if i64::from(placement.col) % i64::from(step) != 0
                    || i64::from(placement.row) % i64::from(step) != 0
                {
                    continue;
                }
                let reach = half_x.max(half_z) + t.scene.block_size;
                if (x - cx) * (x - cx) + (z - cz) * (z - cz) > reach * reach {
                    continue;
                }
                if !crate::terrain_cutoff::contains(resident_bounds, [x, 0., z]) {
                    continue;
                }
                let gx = x / t.grid_spacing + t.width as f32 * 0.5;
                let gy = t.height as f32 * 0.5 - z / t.grid_spacing;
                if gx < 0. || gy < 0. || gx >= (t.width - 1) as f32 || gy >= (t.height - 1) as f32 {
                    continue;
                }
                let ix = gx as usize;
                let iy = gy as usize;
                let fx = gx - ix as f32;
                let fy = gy - iy as f32;
                let a = terrain_reader.height(iy * t.width + ix);
                let b = terrain_reader.height(iy * t.width + ix + 1);
                let c = terrain_reader.height((iy + 1) * t.width + ix);
                let d = terrain_reader.height((iy + 1) * t.width + ix + 1);
                let ground = if fx + fy <= 1. {
                    a + (b - a) * fx + (c - a) * fy
                } else {
                    d + (c - d) * (1. - fx) + (b - d) * (1. - fy)
                };
                if grass_sample.is_none() {
                    grass_sample = Some([x, ground, z]);
                }
                // `0x653e93`-`0x653ec1`: the emitter stores
                // `ftol(2*|y - 10000| + rand(0,10)) % 80` as the placement's
                // wind-history slot, from that placement's own height and its
                // RANMAR selector. The retail `grass_wave` vertex shader then
                // reads `c[10 + v1.x]`, so the slot is per placement and only
                // the scale `v1.y` varies per vertex.
                // The height the scope has is `ground`, the same value the
                // instance is placed at (`ground - 0.02`), so the CPU-computed
                // slot matches the `y` the client hashed at `0x653e93`.
                let wind_index =
                    crate::grass_wind::history_index(ground, placement.wind_selector) as f32;
                grass_builder.instance_for_area(
                    key,
                    [x, ground - 0.02, z],
                    placement.scale,
                    placement.yaw,
                    wind_index,
                    area.center,
                );
            }
        }
    }
    // Materialise the grass atlas only when the renderer's copy is stale.
    //
    // The atlas is 4096² RGBA with eight levels and its tiles are independently
    // filtered copies of the same rectangles. Both are a pure function of the
    // layout that was just packed, so an unchanged layout means the pixels the
    // GPU holds are still the ones this build would produce: skip the
    // zero-fill, the pixel copies, the mip generation and — on the render
    // thread — the upload.
    let grass_atlas_key = grass_layout.value();
    let grass_atlas_changed = grass_atlas_key != grass_atlas_hint;
    let (atlas, grass_mips) = if grass_atlas_changed {
        let used_rows = grass_copies
            .iter()
            .map(|(slot, _, _)| slot.y + slot.h)
            .max()
            .unwrap_or(1)
            .clamp(1, ATLAS);
        let mut atlas = vec![0u8; ATLAS * used_rows * 4];
        for (slot, texture, authored) in &grass_copies {
            let Some(img) = t.grass.textures.get(texture) else {
                continue;
            };
            let ox = slot.x;
            let oy = slot.y;
            if *authored {
                let source = img.as_raw();
                for y in 0..img.height() as usize {
                    let dst = ((oy + y) * ATLAS + ox) * 4;
                    let src = y * img.width() as usize * 4;
                    atlas[dst..dst + img.width() as usize * 4]
                        .copy_from_slice(&source[src..src + img.width() as usize * 4]);
                }
            } else {
                for py in 0..slot.h {
                    for px in 0..slot.w {
                        let x = (px as u32 * img.width() / slot.w as u32).min(img.width() - 1);
                        let y = (py as u32 * img.height() / slot.h as u32).min(img.height() - 1);
                        let o = ((oy + py) * ATLAS + ox + px) * 4;
                        atlas[o..o + 4].copy_from_slice(&img.get_pixel(x, y).0);
                    }
                }
            }
        }
        let mips = crate::grass_mips::prepare_with_authored(&atlas, &grass_mips, ATLAS);
        (atlas, mips)
    } else {
        (Vec::new(), Vec::new())
    };
    let grass = grass_builder.finish();
    if grass_debug() {
        let (v, i, b) = grass.counts();
        eprintln!("Grass instancing: {v} mesh vertices, {i} placements, {b} batches; first position {grass_sample:?}");
    }
    // Recovered regional residency (0x424020): one placement per native
    // CECSceneBlock class, per-class load distances and half-block hysteresis.
    // Only the ornament class maps to Objects::load_ids indices; the other
    // nine classes use disjoint synthetic indices for the resident-bit set.
    let object_start = indices.len() as u32;
    let scenery_margin = 0.5 * t.scene.block_size.max(0.);
    // While the whole-world preload owns the scenery, no ornament is selected:
    // every list below is built from `nearby`, so an empty one turns the whole
    // block (residency bits, texture packing, page atlases, ornament geometry)
    // into no work at all and the mesh stays terrain-only. The residency bits
    // are what the local draw reads; nothing else consumes them, and the
    // whole-world pages were selected from the map's own records.
    let nearby = if skip_local_scenery {
        Vec::new()
    } else {
        // Built once for the map and kept: the list covers the whole scene, and
        // the camera cannot change any entry in it. Cloning the `Arc` out of the
        // field keeps the field free for the store below, which a borrow of it
        // would not.
        let scenery_placements = match t.scenery_placements.clone() {
            Some(list) => list,
            None => {
                let list = std::sync::Arc::new(ten_class_placements(t));
                t.scenery_placements = Some(list.clone());
                crate::diag!(
                    TimingLoad,
                    "scenery placements built once: {} entries over {} blocks",
                    list.len(),
                    t.scene.blocks.len()
                );
                list
            }
        };
        t.scenery_residency.select(
            &scenery_placements,
            [cx, cz],
            detail.scenery_quality,
            scenery_margin,
        )
    };
    let ornament_count = t.objects.ornaments.len();
    let ornament_ids: Vec<usize> = nearby
        .iter()
        .copied()
        .filter(|&i| {
            i < ornament_count
                && crate::terrain_cutoff::contains(resident_bounds, t.objects.ornaments[i].position)
        })
        .collect();
    // One unreadable prop must not blank the map. `load_ids` already resolves
    // each model independently and negative-caches the ones it cannot, so an
    // error here is about the set, not about one model; report it and draw what
    // did load.
    if let Err(error) = t.objects.load_ids(&ornament_ids) {
        crate::diag!(
            TimingLoad,
            "Local scenery object load stopped early: {error}"
        );
        eprintln!("Local scenery object load stopped early: {error}");
    }
    let tree_lod_scale = lod_scale(detail.scenery_quality, Class::Trees);
    if skip_local_scenery {
        crate::diag!(
            TimingLoad,
            "Scenery residency: whole-world preload owns the scenery; no local ornaments selected"
        );
    } else {
        crate::diag!(
            TimingLoad,
            "Scenery residency: quality {} ({} native classes, tree LOD {:.3}, ornament distance {:.1}), {} resident, {} ornaments retained, {} loads, {} evictions, {} distance culls",
            detail.scenery_quality,
            Class::ALL.len(),
            tree_lod_scale,
            crate::scenery_visibility::ornament_distance(detail.scenery_quality),
            nearby.len(),
            ornament_ids.len(),
            t.scenery_residency.loads,
            t.scenery_residency.evictions,
            t.scenery_residency.distance_culls
        );
    }
    let local_scenery_key = if skip_local_scenery {
        0
    } else {
        local_scenery_source_key(t, &ornament_ids)
    };
    let local_scenery_unchanged =
        !skip_local_scenery && local_scenery_hint != 0 && local_scenery_hint == local_scenery_key;
    let mut local_pages = Vec::new();
    let mut local_page_keys = Vec::new();
    let mut local_page_source_keys = Vec::new();
    if !skip_local_scenery && !local_scenery_unchanged {
        // Sort largest rectangles first, then use as many atlas pages as needed.
        // Unlike the legacy 128px atlas, local BMDs keep their source dimensions.
        let mut requested: HashMap<String, (usize, usize)> = HashMap::new();
        for &id in &ornament_ids {
            if let Some(model) = t.objects.get(id) {
                for mesh in &model.meshes {
                    let key = mesh.texture.to_lowercase();
                    // A reference the client resolves nowhere is an explicit
                    // registered row (texture_resolution), not a skipped mesh: give
                    // it a 1x1 white atlas slot and draw the actual geometry.
                    let dims = t
                        .objects
                        .texture(&key)
                        .map(|tex| (tex.width, tex.height))
                        .unwrap_or((1, 1));
                    requested.insert(key, dims);
                }
            }
        }
        let mut requested: Vec<_> = requested.into_iter().collect();
        // Break equal-area ties by texture name as well. A randomized HashMap
        // iteration order must never change atlas slot assignment: pre-pack reuse
        // relies on the same inputs producing the same slot layout.
        requested.sort_by(|(name_a, (wa, ha)), (name_b, (wb, hb))| {
            let area_a = wa.next_power_of_two().max(TEX) * ha.next_power_of_two().max(TEX);
            let area_b = wb.next_power_of_two().max(TEX) * hb.next_power_of_two().max(TEX);
            area_b.cmp(&area_a).then_with(|| name_a.cmp(name_b))
        });
        let mut texture_slots: HashMap<String, (usize, crate::texture_atlas::Slot)> =
            HashMap::new();
        let mut pages: Vec<(crate::texture_atlas::Atlas, crate::world_objects::Page)> = Vec::new();
        for (key, (w, h)) in &requested {
            let mut chosen = None;
            for (i, (packing, _)) in pages.iter_mut().enumerate() {
                if let Some(slot) = packing.allocate(*w, *h, 0, false) {
                    chosen = Some((i, slot));
                    break;
                }
            }
            let (i, slot) = if let Some(s) = chosen {
                s
            } else {
                let mut packing = crate::texture_atlas::Atlas::new();
                let slot = packing
                    .allocate(*w, *h, 0, false)
                    .ok_or("local scenery texture exceeds maximum atlas size")?;
                let i = pages.len();
                pages.push((
                    packing,
                    crate::world_objects::Page {
                        shared_atlas: None,
                        vertices: Vec::new(),
                        indices: Vec::new(),
                        // Grown as rectangles are packed: a page usually uses a
                        // fraction of the 4096 rows, and every block-window update
                        // rebuilt these from scratch, so zero-filling all 64 MiB
                        // per page per rebuild was pure memory traffic.
                        atlas: Vec::new(),
                        pbr_atlas: Vec::new(),
                        pbr_mips: Vec::new(),
                        compressed_atlas: None,
                        processed: 0,
                        used_height: 0,
                        mips: Vec::new(),
                        placements: Vec::new(),
                        bounds: Vec::new(),
                        page_min: [f32::INFINITY; 3],
                        page_max: [f32::NEG_INFINITY; 3],
                        page_has_sdr: false,
                        rt_triangles: None,
                        narrow_indices: None,
                    },
                ));
                (i, slot)
            };
            pages[i].1.used_height = pages[i].1.used_height.max(slot.y + slot.h);
            reserve_page_atlas_rows(&mut pages[i].1, slot.y + slot.h);
            texture_slots.insert(key.clone(), (i, slot));
        }

        // Compute a stable identity for each atlas page before copying its
        // texture pixels or expanding any model vertices. Matching pages can
        // therefore bypass both expensive packing stages, not just the final
        // GPU upload.
        let page_source_keys: Vec<u64> = (0..pages.len())
            .map(|page_index| local_page_source_key(t, &ornament_ids, &texture_slots, page_index))
            .collect();
        let page_reuse_keys = match_local_page_cache(&page_source_keys, local_page_cache_hint);

        // Only materialize pixels for pages whose source/layout signature
        // changed. The old GPU page for a reused key remains the authoritative
        // atlas and vertex/index payload.
        for (key, (page_index, slot)) in &texture_slots {
            if page_reuse_keys[*page_index].is_some() {
                continue;
            }
            let tex = t.objects.texture(key);
            for py in 0..slot.h {
                for px in 0..slot.w {
                    let sample = if let Some(tex) = tex {
                        tex.sample_rgba(
                            (px as f32 + 0.5) / slot.w as f32,
                            (py as f32 + 0.5) / slot.h as f32,
                        )
                    } else {
                        [255, 255, 255, 255]
                    };
                    let o = ((slot.y + py) * ATLAS + slot.x + px) * 4;
                    pages[*page_index].1.atlas[o..o + 4].copy_from_slice(&sample);
                }
            }
            let pslot_x = slot.x / 2;
            let pslot_y = slot.y / 2;
            let pw = (slot.w / 2).max(1);
            let ph = (slot.h / 2).max(1);
            let pbr_required = (pslot_y + ph) * crate::world_objects::PBR_SIDE * 4;
            let page = &mut pages[*page_index].1;
            if page.pbr_atlas.len() < pbr_required {
                let old = page.pbr_atlas.len();
                page.pbr_atlas.resize(pbr_required, 0);
                for px in page.pbr_atlas[old..].chunks_exact_mut(4) {
                    px.copy_from_slice(&[128, 128, 128, 230]);
                }
            }
            let pbr = if let Some(tex) = tex {
                let hash = crate::pbr_material::texture_content_hash(
                    tex.width,
                    tex.height,
                    &tex.rgba,
                );
                crate::pbr_material::derive_pbr_map_shared(
                    &tex.rgba, tex.width, tex.height, hash, pw, ph,
                )
                .as_ref()
                .clone()
            } else {
                vec![128u8, 128, 128, 230].repeat(pw * ph)
            };
            for py in 0..ph {
                let src = py * pw * 4;
                let dst = ((pslot_y + py) * crate::world_objects::PBR_SIDE + pslot_x) * 4;
                if dst + pw * 4 <= page.pbr_atlas.len() && src + pw * 4 <= pbr.len() {
                    page.pbr_atlas[dst..dst + pw * 4].copy_from_slice(&pbr[src..src + pw * 4]);
                }
            }
        }

        let (available, unavailable, first_problems) = t.objects.model_census();
        crate::diag!(
            TimingLoad,
            "Local scenery: {} source-resolution textures in {} GPU pages; {} ornament placement(s) in the map, {} selected here, {} drawable, {} names this client cannot resolve",
            requested.len(),
            pages.len(),
            t.objects.ornaments.len(),
            ornament_ids.len(),
            available,
            unavailable
        );
        // Name what is missing. A map whose buildings are absent because its archive
        // is not indexed, or because every name resolves nowhere, reads exactly like
        // a map that authors no buildings -- and this line is the difference.
        for example in first_problems {
            crate::diag!(TimingLoad, "Local scenery unresolved: {example}");
        }
        if !ornament_ids.is_empty() && available == 0 {
            let line = format!(
                "{} ornament placements are in view but none of their models resolved: {} distinct names unavailable",
                ornament_ids.len(),
                unavailable
            );
            crate::diag!(TimingLoad, "Local scenery: {line}");
            eprintln!("{line}");
        }
        for id in ornament_ids {
            let Some(model) = t.objects.get(id) else {
                continue;
            };
            // EC-BSD +36 flags, recovered at 0x489f0b/0x489f12. Keep them on the
            // page's index ranges; a hidden placement must not be submitted in a
            // secondary view just because the page itself is resident.
            let visibility = Visibility::from_extra(t.objects.ornaments[id].extra);
            let z = basis(model.direction);
            let y = basis(model.up);
            let x = y.cross(z).normalize_or_zero();
            for mesh in &model.meshes {
                let key = mesh.texture.to_lowercase();
                let Some((page_id, slot)) = texture_slots.get(&key).copied() else {
                    continue;
                };
                if page_reuse_keys[page_id].is_some() {
                    continue;
                }
                // v5 stores the client's no-cull flag in the material; the draw
                // state (stage, alpha test, culling, kind) comes from one place.
                let mut kind = match crate::bmd_baked::classify(
                    mesh.version,
                    !mesh.texture.trim().is_empty(),
                    mesh.material.as_ref().is_some_and(|m| m.two_sided),
                ) {
                    Ok(state) => state.kind,
                    Err(e) => {
                        eprintln!("Skipping unsupported baked mesh {}: {e}", mesh.name);
                        continue;
                    }
                };
                if crate::objects::SdrUvAnim::from_texture_path(&mesh.texture)
                    .is_some_and(|a| a.tc_scroll[1] < 0.0)
                {
                    kind += 0.02;
                }
                let page = &mut pages[page_id].1;
                let base = page.vertices.len() as u32;
                let range_start = page.indices.len() as u32;
                let ox = slot.x as f32 / ATLAS as f32;
                let oy = slot.y as f32 / ATLAS as f32;
                let sx = slot.w as f32 / ATLAS as f32;
                let sy = slot.h as f32 / ATLAS as f32;
                for vert in &mesh.vertices {
                    let p = Vec3::from_array(model.position)
                        + x * (vert.position[0] * model.scale[0])
                        + y * (vert.position[1] * model.scale[1])
                        + z * (vert.position[2] * model.scale[2]);
                    let n = (x * vert.normal[0] + y * vert.normal[1] + z * vert.normal[2])
                        .normalize_or_zero();
                    page.vertices.push(Vertex {
                        pos: p.to_array(),
                        normal: n.to_array(),
                        uv: [ox + vert.uv[0] * sx, oy + vert.uv[1] * sy],
                        color: [ox, oy, sx, sy],
                        kind,
                        diffuse: vert.day_diffuse,
                        night_diffuse: vert.night_diffuse,
                    });
                }
                page.indices
                    .extend(mesh.indices.iter().map(|n| base + *n as u32));
                let range_end = page.indices.len() as u32;
                if range_end > range_start {
                    page.placements.push(crate::world_objects::PlacementRange {
                        start: range_start,
                        end: range_end,
                        export_id: t.objects.ornaments[id].export_id,
                        order: 0,
                        visibility,
                    });
                }
            }
        }
        // One signature per page, in page order: the textures that feed its atlas
        // rectangles (sorted, because the slot map is unordered) plus the geometry
        // and submission metadata `Page::finish` froze. The renderer keeps a page
        // whose signature it already uploaded and re-uploads only the rest, so a
        // block-window update no longer re-sends every scenery atlas and buffer.
        let mut page_textures: Vec<Vec<(String, u64)>> = Vec::new();
        page_textures.resize_with(pages.len(), Vec::new);
        for (key, (page_index, slot)) in &texture_slots {
            let mut key_layout = crate::texture_atlas::LayoutKey::new();
            key_layout.slot(key, *slot);
            page_textures[*page_index].push((key.clone(), key_layout.value()));
        }
        for list in &mut page_textures {
            list.sort();
        }
        for (index, (_, page)) in pages.into_iter().enumerate() {
            if let Some(previous_gpu_key) = page_reuse_keys[index] {
                // Renderer::update matches this placeholder to the old GPU page
                // by its saved page key and discards the placeholder without
                // uploading it. Its empty CPU payload keeps the page ordering
                // stable while avoiding an atlas/mesh allocation.
                local_page_keys.push(previous_gpu_key);
                local_page_source_keys.push(page_source_keys[index]);
                local_pages.push(crate::world_objects::Page {
                    shared_atlas: None,
                    vertices: Vec::new(),
                    indices: Vec::new(),
                    atlas: Vec::new(),
                    pbr_atlas: Vec::new(),
                    pbr_mips: Vec::new(),
                    compressed_atlas: None,
                    processed: 0,
                    used_height: 0,
                    mips: Vec::new(),
                    placements: Vec::new(),
                    bounds: Vec::new(),
                    page_min: [f32::INFINITY; 3],
                    page_max: [f32::NEG_INFINITY; 3],
                    page_has_sdr: false,
                    rt_triangles: None,
                    narrow_indices: None,
                });
                continue;
            }
            let page = page.finish();
            if page.indices.is_empty() {
                continue;
            }
            local_page_keys.push(local_page_key(&page, &page_textures[index]));
            local_page_source_keys.push(page_source_keys[index]);
            local_pages.push(page);
        }
    } else if local_scenery_unchanged {
        crate::diag!(
            TimingLoad,
            "Local scenery: source key unchanged; skipped texture packing and mesh expansion"
        );
    }
    // Keep opaque indices separate so water can sample reflected/refracted scene passes.
    let water_start = indices.len() as u32;
    let mut water_batches: Vec<WaterBatch> = Vec::new();
    let mut areas: Vec<_> = t.water.iter().collect();
    areas.sort_by(|a, b| a.height.total_cmp(&b.height));
    // The water records had no channel of their own: `SceneWater` and
    // `RenderWater` were declared in the Logging tab and emitted nowhere, so a
    // report could not say whether the map carries a water surface where the
    // field saw one. `A3DWaterArea` is a horizontal grid at one `height`
    // (`src/water.rs`), so a fall cannot be one of these: an empty list around
    // the fall proves the surface is the static-mesh water of
    // A3DTerrainWater.cpp:67-84, which this loader does not read yet.
    // A map can reference thousands of water records and still hand the
    // renderer a handful of areas if the reader drops them (the 1.3.1 world
    // references 9,204 references over 72 patches). One line per rebuild says
    // what arrived, so "the water is missing" is answerable from the log rather
    // than from the picture.
    crate::diag!(
        SceneWater,
        "{} water areas, {} cells, {} of them wet",
        areas.len(),
        areas.iter().map(|a| a.mask.len()).sum::<usize>(),
        areas
            .iter()
            .map(|a| a.mask.iter().filter(|&&m| m != 0).count())
            .sum::<usize>()
    );
    for a in &areas {
        let cells = a.mask.iter().filter(|&&m| m != 0).count();
        // `wet` is the authored mask's non-zero count, which is a depth/shore
        // signal; the drawn surface covers every cell, because the client draws
        // the area's whole grid (`wet=265 of 336` is not 21% missing water).
        crate::diag!(
            RenderWater,
            "export={} colour=0x{:08x} simple={} height={:.3} grid={:.3} cells={}x{} \
             wet={} of {} (all drawn) centre=({:.2},{:.2},{:.2}) shore_waves={}",
            a.export_id,
            a.color,
            a.simple,
            a.height,
            a.grid_size,
            a.columns,
            a.rows,
            cells,
            a.mask.len(),
            a.center[0],
            a.center[1],
            a.center[2],
            a.shore_waves.len()
        );
    }
    for a in areas {
        let start = indices.len() as u32;
        let mut bounds = [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        let hx = a.columns as f32 * a.grid_size * 0.5;
        let hz = a.rows as f32 * a.grid_size * 0.5;
        let rgb = [
            ((a.color >> 16) & 255) as f32 / 255.,
            ((a.color >> 8) & 255) as f32 / 255.,
            (a.color & 255) as f32 / 255.,
            1.,
        ];
        let [col0, row0, col1, row1] = crate::terrain_cutoff::cell_window(
            resident_bounds,
            [a.center[0] - hx, a.center[2] + hz],
            a.grid_size,
            a.columns,
            a.rows,
        );
        for row in row0..row1 {
            for col in col0..col1 {
                // Every cell of the area's grid is water. The authored mask is a
                // depth/shore value, not a footprint: the client's
                // `A3DWaterArea::IsInWater` (`0x781c50`) threshold-tests an
                // interpolated height, so a zero byte is a shallow cell *inside*
                // the surface, not a hole in it. Skipping zero cells here is what
                // left ~21% of the 512 m x 672 m open-water area missing in both
                // the 1.3.6 and 1.5.2 runs (`wet=265 of 336`).
                let x = a.center[0] - hx + col as f32 * a.grid_size;
                let z = a.center[2] + hz - row as f32 * a.grid_size;
                let s = a.grid_size;
                let [left, right, bottom, top] =
                    resident_bounds.map_or([x, x + s, z - s, z], |b| {
                        [
                            x.max(b[0]),
                            (x + s).min(b[1]),
                            (z - s).max(b[2]),
                            z.min(b[3]),
                        ]
                    });
                if left >= right || bottom >= top {
                    continue;
                }
                bounds[0] = bounds[0].min(left);
                bounds[1] = bounds[1].max(right);
                bounds[2] = bounds[2].min(bottom);
                bounds[3] = bounds[3].max(top);
                let first = vertices.len();
                push_quad(
                    &mut vertices,
                    &mut indices,
                    [
                        [left, a.height, top],
                        [right, a.height, top],
                        [left, a.height, bottom],
                        [right, a.height, bottom],
                    ],
                    rgb,
                );
                // Retail mesh adds an integer per-cell base, then spans one
                // UV unit within each cell; integer bases wrap identically.
                let clipped = left != x || right != x + s || bottom != z - s || top != z;
                for (vertex, uv) in vertices[first..]
                    .iter_mut()
                    .zip(crate::water_gpu::cell_base_uv())
                {
                    vertex.uv = if clipped {
                        [(vertex.pos[0] - x) / s, (z - vertex.pos[2]) / s]
                    } else {
                        uv
                    };
                }
            }
        }
        let end = indices.len() as u32;
        if end > start {
            if let Some(last) = water_batches.last_mut().filter(|last| {
                last.height == a.height && last.simple == a.simple && last.end == start
            }) {
                last.end = end;
                last.bounds = [
                    last.bounds[0].min(bounds[0]),
                    last.bounds[1].max(bounds[1]),
                    last.bounds[2].min(bounds[2]),
                    last.bounds[3].max(bounds[3]),
                ];
            } else {
                water_batches.push(WaterBatch {
                    simple: a.simple,
                    start,
                    end,
                    height: a.height,
                    bounds,
                });
            }
        }
    }
    // Masks follow the same resident geometry, with one area of border safety.
    // Only rebuild atlas bindings when that footprint (or cutoff mode) changes.
    let mask_window = detail.terrain_cutoff.then(|| {
        crate::terrain_cutoff::area_window(
            [win.x0, win.y0, win.x1, win.y1],
            TILE,
            t.materials.mask_grid,
            t.width / t.materials.mask_grid,
            t.height / t.materials.mask_grid,
        )
    });
    let terrain_upload = if t.terrain_material_window != Some(mask_window) {
        let materials = if t.terrain_material_window.is_none() {
            t.materials.take_window(mask_window)
        } else {
            let dir = t.map_dir.clone();
            let trn = std::fs::read(crate::world_catalog::data_file(&dir, "trn2"))
                .map_err(|e| e.to_string())?;
            crate::material::Materials::load_window(
                &dir,
                &trn,
                &t.subterrain_names,
                t.width,
                t.height,
                t.grid_spacing,
                mask_window,
                false,
            )?
        };
        let far = if detail.terrain_cutoff {
            None
        } else {
            Some(crate::terrain_gpu::world_mesh(t, 4)?)
        };
        t.terrain_material_window = Some(mask_window);
        Some(crate::terrain_gpu::TerrainUpload { materials, far })
    } else {
        None
    };
    Ok(MeshData {
        terrain_upload,
        vertices,
        indices,
        grass_mips,
        grass,
        atlas,
        grass_atlas_key,
        grass_atlas_changed,
        local_page_keys,
        local_page_source_keys,
        local_scenery_key,
        local_scenery_unchanged,
        center: (bx, by),
        tree_center: (cx, cz),
        detail,
        lod: lod_state,
        terrain_blocks,
        terrain_end,
        object_start,
        water_start,
        water_batches,
        local_pages,
        local_scenery_skipped: skip_local_scenery,
    })
}
pub(crate) const SHADER: &str = r#"
struct Camera { matrix: mat4x4<f32>, direction: vec4<f32>, clip: vec4<f32>, bounds:vec4<f32>, tree_bounds:vec4<f32>, sun:vec4<f32>, light:vec4<f32>, region_ambient:vec4<f32>, region_diffuse:vec4<f32>, region_direction:vec4<f32>, grass_eye:vec4<f32>, grass_wind:vec4<f32>, grass_history:array<vec4<f32>,80>, fog_range:vec4<f32>, fog_color:vec4<f32>, lod:vec4<f32>, pbr_pt_pos:vec4<f32>, pbr_pt_col:vec4<f32> }; @group(0) @binding(0) var<uniform> camera:Camera;
@group(0) @binding(1) var atlas:texture_2d<f32>; @group(0) @binding(2) var atlas_sampler:sampler; @group(0) @binding(3) var pbr_atlas:texture_2d<f32>;
fn fog_view_depth(world:vec3<f32>)->f32 {
 // Re-evaluate clip-space W from the perspective-correct world position.
 // This is the camera-space forward depth, independent of fragment builtin W.
 return max((camera.matrix*vec4<f32>(world,1.)).w,0.);
}
fn fog_factor(view_z:f32)->f32 {
 if camera.fog_range.z<0.5 {return 0.;}
 let span=camera.fog_range.y-camera.fog_range.x;
 return select(clamp((view_z-camera.fog_range.x)/select(span,0.001,abs(span)<0.001),0.,1.),select(0.,1.,view_z>=camera.fog_range.y),abs(span)<0.001);
}
fn fogged(linear:vec3<f32>,world:vec3<f32>)->vec3<f32> {
 let f=fog_factor(fog_view_depth(world));
 let c=max(linear,vec3<f32>(0.));let encoded=select(c*12.92,1.055*pow(c,vec3<f32>(1./2.4))-0.055,c>vec3<f32>(0.0031308));
 let v=mix(encoded,camera.fog_color.rgb,f);
 return select(v/12.92,pow((max(v,vec3<f32>(0.))+0.055)/1.055,vec3<f32>(2.4)),v>vec3<f32>(0.04045));
}
// Retail lm_refract_vs, c0=(1,water_height,0.075,0), 0x7a91dd.
// Unlike grass, above-plane BMD vertices have zero submerged depth.
fn bmd_refraction_transmittance(world:vec3<f32>)->f32 {
 let depth=max(camera.clip.x-world.y,0.);let delta=camera.grass_eye.xyz-world;
 if abs(delta.y)<=0.000001 {return select(1.,0.,depth>0.);}
 return exp2(-0.075*depth*length(delta)/delta.y);
}
fn bmd_pass_fog(linear:vec3<f32>,world:vec3<f32>,transmittance:f32)->vec3<f32> {
 if camera.clip.y>=0. || camera.fog_range.z<0.5 {return fogged(linear,world);}
 let c=max(linear,vec3<f32>(0.));let encoded=select(c*12.92,1.055*pow(c,vec3<f32>(1./2.4))-0.055,c>vec3<f32>(0.0031308));
 let v=mix(camera.fog_color.rgb,encoded,clamp(transmittance,0.,1.));
 return select(v/12.92,pow((max(v,vec3<f32>(0.))+0.055)/1.055,vec3<f32>(2.4)),v>vec3<f32>(0.04045));
}

struct VIn { @location(0) pos:vec3<f32>, @location(1) normal:vec3<f32>, @location(2) uv:vec2<f32>, @location(3) color:vec4<f32>, @location(4) kind:f32, @location(5) diffuse:u32, @location(7) night_diffuse:u32 };
struct VOut { @builtin(position) pos:vec4<f32>, @location(9) bmd_refraction:f32, @location(0) normal:vec3<f32>, @location(1) uv:vec2<f32>, @location(2) color:vec4<f32>, @location(3) @interpolate(flat) kind:f32, @location(4) world:vec3<f32>, @location(5) diffuse:vec3<f32>, @location(6) opacity:f32 };
// 0x7b9bc0 quantizes the night weight, mixes bytes with integer products,
// divides by 256 (not 255), and forces alpha to 255. Keep that arithmetic
// integer until the final vertex-color conversion; UNORM round trips can
// otherwise fall just below an exact integer at a floor boundary.
fn bmd_baked_rgb(day:u32, night:u32, night_factor:f32)->vec3<u32> {
 let w=u32(clamp(night_factor,0.,1.)*255.);
 let a=vec3<u32>((day>>16u)&255u,(day>>8u)&255u,day&255u);
 let b=vec3<u32>((night>>16u)&255u,(night>>8u)&255u,night&255u);
 return (a*(255u-w)+b*w)>>vec3<u32>(8u);
}
@vertex fn vs(i:VIn)->VOut { var o:VOut; var pos=i.pos; var norm=i.normal;
 if i.kind>4.5 { let d=normalize(camera.direction.xyz); let az=atan2(d.z,d.x); let el=asin(clamp(d.y,-1.,1.)); let rho=i.color.w; let q=vec3<f32>(cos(el)*i.normal.x-sin(el)*i.normal.z,i.normal.y,sin(el)*i.normal.x+cos(el)*i.normal.z); let a=az+rho;var v=vec3<f32>(cos(a)*q.x-sin(a)*q.y,sin(a)*q.x+cos(a)*q.y,q.z);if rho>1000. { v=i.normal; }pos+=vec3<f32>(v.x,v.z,v.y);norm=vec3<f32>(0.,1.,0.); }
 if camera.lod.z>0.5 && i.kind>1.2 && i.kind<1.5 {let vp_d=length(camera.grass_eye.xyz-pos);let vp_f=apbr_relief_lod(vp_d).x;let vp_p=apbr_unpack(camera.lod.z);let vp_n=apbr_safe_norm(norm,vec3<f32>(0.,1.,0.));let vp_s=smoothstep(0.15,0.55,1.-abs(vp_n.y));let vp_w=pos.xz*0.85+pos.y*0.35;pos=pos+vp_n*((sin(vp_w.x*1.7+cos(vp_w.y*1.3))*0.035)*vp_p.y*vp_f*vp_s);}o.pos=camera.matrix*vec4<f32>(pos,1.);o.bmd_refraction=1.;if camera.clip.y<0. && i.kind>1.5 && i.kind<2.5 {o.bmd_refraction=bmd_refraction_transmittance(pos);}o.world=pos;o.normal=norm;o.uv=i.uv;o.color=i.color;o.kind=i.kind;let baked_rgb=vec3<f32>(bmd_baked_rgb(i.diffuse,i.night_diffuse,1.-camera.direction.w))/255.;let bmd_ndl=max(dot(normalize(norm),normalize(camera.sun.xyz)),0.);let bmd_rt=vec3<f32>((camera.light.x+camera.light.y*bmd_ndl)*0.5)*camera.light.zww;o.diffuse=select(baked_rgb,bmd_rt,camera.sun.w<0.);o.opacity=f32((i.diffuse>>24u)&255u)/255.;return o; }
fn sdr_blend_band(kind:f32)->bool { return (kind>2.01 && kind<2.03)||(kind>2.11 && kind<2.13); }
fn fs_body(i:VOut, front:bool)->vec4<f32> { let uv_dx=dpdx(i.uv);let uv_dy=dpdy(i.uv);let wp_dx=dpdx(i.world);let wp_dy=dpdy(i.world); if ((i.kind>1.05 && i.kind<1.15) || (i.kind>1.5 && i.kind<2.05)) && camera.clip.w == 0. && (front == (camera.clip.z != 0.)) {discard;} if camera.clip.y != 0.0 && (i.world.y-camera.clip.x)*camera.clip.y < 0.0 {discard;} if i.kind>0.5 && i.kind<1.05 {return vec4<f32>(fogged(i.color.rgb,i.world),1.);} if i.kind>1.05 && i.kind<1.25 {return vec4<f32>(bmd_pass_fog(clamp(i.diffuse*2.,vec3<f32>(0.),vec3<f32>(1.)),i.world,i.bmd_refraction),1.);} let dims=vec2<f32>(textureDimensions(atlas));let scale=vec2<f32>(i.color.z,select(i.color.z,i.color.w,i.kind<2.5));let mip=clamp(log2(max(max(length(uv_dx*dims),length(uv_dy*dims)),1.)),0.,7.);let border=0.5*exp2(mip);let half_pixel=min(vec2<f32>(border)/dims,scale*0.499);var uv=i.uv; var uv_min=vec2<f32>(0.);var uv_max=vec2<f32>(1.); if i.kind>1.5 {let sdr_v=select(0.,-0.5*camera.grass_wind.x,sdr_blend_band(i.kind));let local=fract((i.uv-i.color.xy)/scale+vec2<f32>(0.,sdr_v))*scale;uv_min=i.color.xy+half_pixel;uv_max=i.color.xy+scale-half_pixel;uv=clamp(i.color.xy+local,uv_min,uv_max);} let raw_tex=textureSampleGrad(atlas,atlas_sampler,uv,uv_dx*camera.lod.y,uv_dy*camera.lod.y);let encoded=raw_tex.rgb;let linear=select(encoded/12.92,pow((encoded+0.055)/1.055,vec3<f32>(2.4)),encoded>vec3<f32>(0.04045));let tex=vec4<f32>(linear,raw_tex.a);if !sdr_blend_band(i.kind) && ((i.kind>1.5 && i.kind<2.5) || i.kind>3.5) && raw_tex.a<select(0.5,i.color.w,i.kind>3.5 && i.kind<3.9) {discard;} let pbr_on=camera.lod.z>0.5;var ap_n=normalize(i.normal);var ap_var=0.;var ap_edge=0.;var ap_cav=0.;var ap_dsh=1.;var ap_p=vec4<f32>(0.);var p_enc=encoded;var p_lin=linear;var ap_rough=0.;if pbr_on {apbr_frag_x=i.pos.x;apbr_pt_pos=camera.pbr_pt_pos;apbr_pt_col=camera.pbr_pt_col;ap_p=apbr_unpack(camera.lod.z);let ap_dist=length(camera.grass_eye.xyz-i.world);var ap_uv=uv;let pbr_mip=clamp(mip-1.0,0.0,8.0);if i.kind<3.5 && !sdr_blend_band(i.kind) && ap_dist<64.0 {let pom_fade=apbr_relief_lod(ap_dist).y*apbr_pom_horizon_clamp(i.normal,camera.grass_eye.xyz-i.world);let tile_lim=select(vec2<f32>(0.035),scale*0.055,i.kind>1.5);let ap_ndv=abs(dot(normalize(i.normal),normalize(camera.grass_eye.xyz-i.world)));let pom_steps=min(apbr_pom_step_count(ap_ndv,ap_dist,10.0,ap_p.y),8u);let pom_margin=select(1.0,apbr_pom_margin_fade(uv,uv_min,uv_max,scale),i.kind>1.5);let pom_vec=apbr_pom_step_uv(i.normal,wp_dx,wp_dy,uv_dx,uv_dy,camera.grass_eye.xyz-i.world,0.045*ap_p.y*pom_fade*pom_margin,tile_lim);if dot(pom_vec,pom_vec)>1e-10 {let layer_h=1.0/f32(pom_steps);let p_step=pom_vec*layer_h;var cur_d=0.0;var prev_d=0.0;var cur_uv=uv;var prev_uv=uv;var cur_h=1.0-textureSampleLevel(pbr_atlas,atlas_sampler,uv,pbr_mip).b;var prev_h=cur_h;for (var ps=0u; ps<8u; ps=ps+1u) {if ps>=pom_steps || cur_d>=cur_h {break;}prev_uv=cur_uv;prev_h=cur_h;prev_d=cur_d;cur_uv=clamp(cur_uv+p_step,uv_min,uv_max);cur_d=cur_d+layer_h;cur_h=1.0-textureSampleLevel(pbr_atlas,atlas_sampler,cur_uv,pbr_mip).b;}let after_d=cur_h-cur_d;let before_d=prev_h-prev_d;let w_sec=clamp(after_d/(after_d-before_d+1e-5),0.0,1.0);ap_uv=clamp(mix(cur_uv,prev_uv,w_sec),uv_min,uv_max);p_enc=textureSampleGrad(atlas,atlas_sampler,ap_uv,uv_dx*camera.lod.y,uv_dy*camera.lod.y).rgb;p_lin=select(p_enc/12.92,pow((p_enc+0.055)/1.055,vec3<f32>(2.4)),p_enc>vec3<f32>(0.04045));let sun_pom=apbr_pom_step_uv(i.normal,wp_dx,wp_dy,uv_dx,uv_dy,camera.sun.xyz,0.040*ap_p.y*pom_fade,tile_lim*0.7);let base_h=textureSampleLevel(pbr_atlas,atlas_sampler,ap_uv,pbr_mip).b;var s_occ=0.0;for (var ss=1u; ss<=3u; ss=ss+1u) {let st=f32(ss)*(1.0/3.0);let suv=clamp(ap_uv-sun_pom*st,uv_min,uv_max);let sh=textureSampleLevel(pbr_atlas,atlas_sampler,suv,pbr_mip).b;let sdh=max(sh-base_h-st*0.18,0.0);s_occ=max(s_occ,clamp(sdh*3.0,0.0,1.0));}ap_dsh=1.0-s_occ*0.32*pom_fade;}}let pbr_map=textureSampleGrad(pbr_atlas,atlas_sampler,ap_uv,uv_dx*camera.lod.y,uv_dy*camera.lod.y);ap_rough=pbr_map.a;let map_strength=select(1.0,0.6,i.kind>3.5)*ap_p.y;ap_n=apbr_map_normal(i.normal,wp_dx,wp_dy,uv_dx,uv_dy,apbr_decode_map_normal(pbr_map),map_strength,ap_dist);let pdims=vec2<f32>(textureDimensions(pbr_atlas));let roff=(length(uv_dx*scale*pdims*0.5)+length(uv_dy*scale*pdims*0.5))*0.75;let pstep=max(roff,1.0)/pdims;let px=vec2<f32>(pstep.x,0.);let py=vec2<f32>(0.,pstep.y);let hp=textureSampleLevel(pbr_atlas,atlas_sampler,ap_uv,0.).b;let hxp=textureSampleLevel(pbr_atlas,atlas_sampler,ap_uv+px,0.).b;let hxm=textureSampleLevel(pbr_atlas,atlas_sampler,ap_uv-px,0.).b;let hyp=textureSampleLevel(pbr_atlas,atlas_sampler,ap_uv+py,0.).b;let hym=textureSampleLevel(pbr_atlas,atlas_sampler,ap_uv-py,0.).b;let h2xp=textureSampleLevel(pbr_atlas,atlas_sampler,ap_uv+px*2.0,0.).b;let h2xm=textureSampleLevel(pbr_atlas,atlas_sampler,ap_uv-px*2.0,0.).b;let h2yp=textureSampleLevel(pbr_atlas,atlas_sampler,ap_uv+py*2.0,0.).b;let h2ym=textureSampleLevel(pbr_atlas,atlas_sampler,ap_uv-py*2.0,0.).b;let gx=(hxp-hxm)*0.5;let gy=(hyp-hym)*0.5;ap_cav=clamp(hp-(h2xp+h2xm+h2yp+h2ym)*0.25,-0.4,0.4);ap_edge=length(vec2<f32>(gx,gy))*4.0;ap_var=(abs(hxp-hp)+abs(hxm-hp)+abs(hyp-hp)+abs(hym-hp))*0.25;ap_dsh=min(ap_dsh,apbr_dir_self_shadow(vec2<f32>(gx,gy)*4.0,wp_dx,wp_dy,uv_dx,uv_dy,normalize(camera.sun.xyz),ap_dist,ap_p.y));} let water_act=select(0.,1.,abs(camera.clip.y)>0.01); if i.kind>1.5 && i.kind<2.5 {let c=clamp(p_enc*i.diffuse*2.,vec3<f32>(0.),vec3<f32>(1.));var rgb=select(c/12.92,pow((c+0.055)/1.055,vec3<f32>(2.4)),c>vec3<f32>(0.04045));if pbr_on && !sdr_blend_band(i.kind) {rgb=apbr_shade_sculpt(rgb,p_lin,i.normal,ap_n,i.world,camera.grass_eye.xyz,camera.sun.xyz,camera.light.zww,camera.direction.w,camera.fog_color.rgb,camera.region_ambient.rgb,vec3<f32>(0.),0.,ap_var,ap_edge,ap_p,camera.clip.x,water_act,0.,0.22,0.,ap_cav,ap_dsh);}return vec4<f32>(bmd_pass_fog(rgb,i.world,i.bmd_refraction),select(1.,raw_tex.a*i.opacity,sdr_blend_band(i.kind)));} let light=camera.light.x+camera.light.y*max(dot(normalize(i.normal),normalize(camera.sun.xyz)),0.);var lit_prop=tex.rgb*light*camera.light.zww;if pbr_on {let is_leaf=select(0.,4.,i.kind>3.5);let sss_w=select(0.,0.22,i.kind>3.5);lit_prop=apbr_shade_sculpt(lit_prop,tex.rgb,i.normal,ap_n,i.world,camera.grass_eye.xyz,camera.sun.xyz,camera.light.zww,camera.direction.w,camera.fog_color.rgb,camera.region_ambient.rgb,vec3<f32>(0.),is_leaf,ap_var,ap_edge,ap_p,camera.clip.x,water_act,ap_rough,select(0.22,0.12,i.kind>3.5),sss_w,ap_cav,ap_dsh);}return vec4<f32>(fogged(lit_prop,i.world),1.); }
@fragment fn fs(i:VOut, @builtin(front_facing) front:bool)->@location(0) vec4<f32> { if sdr_blend_band(i.kind) { discard; } return fs_body(i,front); }
@fragment fn fs_sdr(i:VOut, @builtin(front_facing) front:bool)->@location(0) vec4<f32> { if !sdr_blend_band(i.kind) { discard; } return fs_body(i,front); }
"#;
/// Device-lifetime resources shared by map-specific renderer instances. Keeping
/// these behind an Arc lets an in-process world replacement rebuild its
/// scene buffers and targets without recompiling the core world pipelines.
struct RendererShared {
    format: wgpu::TextureFormat,
    sampler: std::sync::Arc<wgpu::Sampler>,
    layout: std::sync::Arc<wgpu::BindGroupLayout>,
    pipeline: std::sync::Arc<wgpu::RenderPipeline>,
    scenery_pipeline: std::sync::Arc<wgpu::RenderPipeline>,
    sdr_blend_pipeline: std::sync::Arc<wgpu::RenderPipeline>,
    /// Device-owned upload buffer reused by every map-specific TerrainGpu.
    terrain_stager: std::sync::Arc<std::sync::Mutex<crate::terrain_upload::TextureStager>>,
    /// Weak content-addressed model textures reused while the previous map
    /// renderer is still alive during a replacement build.
    model_texture_pool: std::sync::Arc<crate::world_models_gpu::TexturePool>,
    /// Open models.pck directory and handles retained for the client session.
    model_archive_pool: std::sync::Arc<crate::world_models_gpu::ModelArchivePool>,
    /// Bounded local scenery atlas free-list shared across map renderers.
    local_atlas_pool: std::sync::Arc<std::sync::Mutex<crate::world_objects::AtlasPagePool>>,
    /// Device-lifetime terrain material layouts and shader pipelines.
    terrain_pipelines: std::sync::Arc<crate::terrain_gpu::TerrainGpuShared>,
    /// Device-lifetime water layouts and pipelines; screen targets remain map-specific.
    water_pipelines: std::sync::Arc<crate::water_gpu::WaterGpuShared>,
    /// Raywatcher PSOs survive map-specific Renderer replacement on this device.
    raywatcher_pipelines:
        std::sync::Mutex<Option<std::sync::Arc<crate::modules::raywatcher::gpu::Pipelines>>>,
    /// Prevent overlapping prewarm workers when a world is swapped mid-compile.
    raywatcher_pipelines_initializing: std::sync::atomic::AtomicBool,
}

struct Renderer {
    /// Optional add-ons; default-disabled and absent from headless previews.
    modules: crate::modules::Modules,
    /// Raywatcher's GPU state, created lazily the first time the module asks
    /// for a traced frame and dropped when it stops asking. `None` on any frame
    /// the module is off, so a disabled module owns no GPU memory at all.
    raywatcher_gpu: Option<crate::modules::raywatcher::gpu::RaywatcherGpu>,
    /// Device pipelines are compiled in the background during ordinary viewer
    /// startup and retained independently of scene/target resources. Toggling
    /// Raywatcher therefore reuses the same native pipeline objects.
    raywatcher_pipelines: Option<std::sync::Arc<crate::modules::raywatcher::gpu::Pipelines>>,
    raywatcher_pipelines_init: Option<
        std::sync::mpsc::Receiver<
            Result<std::sync::Arc<crate::modules::raywatcher::gpu::Pipelines>, String>,
        >,
    >,
    raywatcher_pipelines_init_failed: bool,
    /// First-use GPU state is created on a worker; raster remains visible until ready.
    raywatcher_gpu_init: Option<
        std::sync::mpsc::Receiver<
            Result<
                (
                    crate::modules::raywatcher::gpu::RaywatcherGpu,
                    std::sync::Arc<crate::modules::raywatcher::gpu::Pipelines>,
                ),
                String,
            >,
        >,
    >,
    /// Scene snapshot used by the single first-use GPU/DXR initialization worker.
    /// Newer harvested scenes are applied to its result instead of abandoning it.
    raywatcher_gpu_init_scene:
        Option<std::sync::Arc<crate::modules::raywatcher::bvh::SceneGeometry>>,
    /// A failed first-use setup is not retried each frame (scene snapshots can
    /// change continuously while flying). Retry requires toggling Raywatcher or
    /// changing its backend, which also gives the user a stable diagnostic.
    raywatcher_gpu_init_failed: bool,
    raywatcher_gpu_init_failed_hardware: bool,
    /// The geometry the current `raywatcher_gpu` was built from, so a world
    /// change can drop the tree instead of tracing stale geometry.
    raywatcher_scene: Option<std::sync::Arc<crate::modules::raywatcher::bvh::SceneGeometry>>,
    /// Builds and caches the ray scene from the resident world.
    raywatcher_harvest: crate::modules::raywatcher::harvest::Harvester,
    /// Worst Raywatcher CPU frame time observed (ms), logged under `PWE_RT_DEBUG=1`.
    raywatcher_worst_frame_ms: f64,
    /// Last timestamp `raywatcher-diag.log` was written (reset when checkbox is turned off).
    raywatcher_diag_last_write: Option<std::time::Instant>,
    /// Temporally smoothed world-effect point lights keyed by 8u world cells to stop particle flicker.
    raywatcher_eff_light_cache: ahash::AHashMap<(i32, i32, i32), CachedEffectLight>,
    /// Reusable per-frame effect-light clusters and membership set.
    raywatcher_eff_light_clusters: ahash::AHashMap<(i32, i32, i32), EffectLightCluster>,
    raywatcher_eff_light_seen: ahash::AHashSet<(i32, i32, i32)>,
    /// Reusable Raywatcher visibility and point-light staging buffers.
    raywatcher_water_scratch: Vec<crate::modules::raywatcher::harvest::WaterSurface>,
    raywatcher_point_light_candidates: Vec<(f32, crate::modules::raywatcher::frame::PointLight)>,
    raywatcher_effect_light_candidates: Vec<(f32, crate::modules::raywatcher::frame::PointLight)>,
    raywatcher_active_point_lights: Vec<crate::modules::raywatcher::frame::PointLight>,
    /// Reusable dynamic RT vertex buffer (Walker + Populator) avoiding per-frame ~737 KB allocations.
    raywatcher_dyn_rt_verts: Vec<[f32; 3]>,
    /// Lazily created actor motion-vector pass (Walker + Populator).
    actor_motion: Option<ActorMotionGpu>,
    /// Per-vertex `[cur_xyz, prev_xyz]` staged for the actor motion pass.
    actor_motion_vertices: Vec<[f32; 6]>,
    /// True when the actor motion pass claimed pixels this frame.
    actor_motion_active: bool,
    /// Last frame's sky parameters and blend sets, reused by Raywatcher to
    /// render the real `SkyGpu` + `CloudGpu` reflection environment atlas.
    last_sky_frame: Option<(crate::sky_gpu::SkyFrame, (i32, i32, f32))>,
    /// True when an upscaler, TAA, frame generator, or Raywatcher reads the
    /// motion-vector/coverage attachments or cloud depth coverage this frame.
    motion_consumers_active: bool,
    /// This frame's ray plan, decided before the world pass and consumed after
    /// it. `Plan::OFF` on a frame the module is not tracing.
    raywatcher_frame_plan: crate::modules::raywatcher::plan::Plan,
    raywatcher_hw_probe: Option<(bool, Option<String>)>,
    /// The one-time DXR capability check runs off the renderer thread.
    raywatcher_hw_probe_init: Option<std::sync::mpsc::Receiver<(bool, Option<String>)>>,
    /// The raster effects this frame's ray pass replaces. Read by `render` so a
    /// replaced effect is not drawn, and by the tab so it can say which.
    raywatcher_overrides: crate::modules::raywatcher::frame::RasterOverrides,
    module_format: wgpu::TextureFormat,
    models: Option<crate::world_models_gpu::World>,
    /// GPU model/effect setup runs after the terrain renderer has produced its first frame.
    models_init: Option<std::sync::mpsc::Receiver<crate::world_models_gpu::World>>,
    model_lights: std::sync::Arc<crate::scene_lights::SceneLights>,
    model_scene: std::sync::Arc<crate::scene::Scene>,
    device: std::sync::Arc<wgpu::Device>,
    queue: std::sync::Arc<wgpu::Queue>,
    shared: std::sync::Arc<RendererShared>,
    terrain_gpu: crate::terrain_gpu::TerrainGpu,
    sky: crate::sky_gpu::SkyGpu,
    weather: crate::weather_gpu::WeatherGpu,
    cloud: Option<crate::cloud_gpu::CloudGpu>,
    far_trees: crate::far_trees_gpu::FarTrees,
    grass: crate::grass_instances::Gpu,
    tree_center: (f32, f32),
    detail: DetailSettings,
    /// Window/levels the current terrain mesh was built for.
    lod: LodState,
    /// Resident terrain blocks (`0x77e250`) and the runs submitted last frame.
    spans: Vec<crate::terrain_residency::Span>,
    terrain_runs: Vec<(u32, u32)>,
    /// Every resident near block, used by the full-world minimap view.
    full_terrain_runs: Vec<(u32, u32)>,
    far_terrain_runs: Vec<(u32, u32)>,
    /// Visible runs for the water reflection's mirrored view. The mirror plane
    /// changes per water height, so this is rebuilt for each reflected submit.
    reflected_terrain_runs: Vec<(u32, u32)>,
    reflected_far_runs: Vec<(u32, u32)>,
    /// Terrain runs restricted to each water surface's sampled rectangle.
    water_terrain_runs: Vec<(u32, u32)>,
    water_far_terrain_runs: Vec<(u32, u32)>,
    /// Reuse water-plane visibility while both the camera matrix and sampled
    /// screen rectangle stay unchanged. Each visible batch owns its own lists.
    water_run_cache: Vec<WaterRunCache>,
    /// Visible runs for the realistic minimap, which is an orthographic
    /// window of `minimap_range` around the eye rather than the whole world.
    map_terrain_runs: Vec<(u32, u32)>,
    map_far_runs: Vec<(u32, u32)>,
    terrain_end: u32,
    world_width: usize,
    world_height: usize,
    world_spacing: f32,
    uniform: crate::mem_stats::TrackedGpuBuffer,
    reflected_uniform: crate::mem_stats::TrackedGpuBuffer,
    reflected_staging: crate::mem_stats::TrackedGpuBuffer,
    refraction_uniform: crate::mem_stats::TrackedGpuBuffer,
    bind: wgpu::BindGroup,
    reflected_bind: wgpu::BindGroup,
    refraction_bind: wgpu::BindGroup,
    water: crate::water_gpu::WaterGpu,
    simple_water: crate::simple_water_gpu::SimpleWaterGpu,
    shore: Option<crate::shore_gpu::ShoreGpu>,
    post: crate::post_gpu::PostGpu,
    auto_pbr_budget: crate::auto_pbr::AutoPbrBudgetScaler,
    auto_pbr_bake_cache: Option<crate::auto_pbr::AutoPbrBakeCache>,
    object_start: u32,
    local_pages: Vec<crate::world_objects::GpuPage>,
    /// Bounded pool of detached local-scene atlas textures for later page uploads.
    local_atlas_pool: std::sync::Arc<std::sync::Mutex<crate::world_objects::AtlasPagePool>>,
    /// Layout signature of each element of `local_pages`, so an update can keep
    /// the pages whose content did not change instead of re-uploading them.
    local_page_keys: Vec<u64>,
    /// Per-page signatures calculated before packing the source textures/meshes.
    local_page_source_keys: Vec<u64>,
    /// Pre-pack key for the current local scenery GPU pages (zero when whole-world
    /// pages own the scenery or no local pages are resident).
    local_scenery_key: u64,
    world_pages: Vec<crate::world_objects::GpuPage>,
    /// Whole-world page commands, one list per view slot (`GpuPage::world_view_slot`).
    world_draw_cmds: [crate::world_objects::WorldDrawList; crate::world_objects::WORLD_VIEWS],
    world_done: bool,
    /// The scenery half of the drawn mesh was left out because the whole-world
    /// preload owns it. Unlike `world_done` this describes the *mesh*, so the
    /// streamer and the renderer can agree on what a rebuild should contain.
    local_scenery_skipped: bool,
    water_start: u32,
    water_batches: Vec<WaterBatch>,
    visible_water_batches: Vec<WaterBatch>,
    started: Instant,
    wind_last: Instant,
    /// Snapshot computed once by `render()`; secondary views reuse it.
    frame: FrameSnapshot,
    /// This second's frame CPU samples, reported on the `TimingFrame` channel.
    frame_budget: FrameBudget,
    /// World renders this frame will submit: the main view plus a mirror and a
    /// refraction pass for every visible water plane.
    scene_passes: u32,
    /// Water views this frame that were scissored, and their mean share of the
    /// target. Reported once a second so the saving is visible in the log.
    water_scissored: u32,
    water_scissor_cover: f32,
    /// Main-view key and cadence for a single cached water reflection.
    reflection_frame_index: u64,
    reflection_cached_view: Option<[[f32; 4]; 4]>,
    reflection_cached_plane: Option<f32>,
    world_glow: crate::post_gpu::WorldGlow,
    celestial_visibility: crate::client_sun::Visibility,
    /// Raw `+0x80` disc-flag word from the default area, before the viewer's
    /// unknown-word fallback, so the status line can say what the source said.
    celestial_flags: u32,
    /// Native `A3DSkySphere` swap machine (`+0x5b4`/`+0x5b8`/`+0x5b9`). Stepped
    /// exactly once per frame from `begin_frame`; reflection, refraction and map
    /// views only read the resulting snapshot (P5.07/P5.08).
    sky_transition: crate::sky_transition::Machine,
    /// Sub-tick remainder of the sky clock in milli-thirty-seconds: the native
    /// tick is a 1/30 s step and the viewer's frames are not a multiple of it.
    sky_tick_residual: u64,
    /// Stage-0 sky texture-matrix translation. `A3DSky::Tick` (`0x79a040`)
    /// advances the descriptor's x/z accumulators by `rate / 30` per 30 Hz tick
    /// and `A3DSky::Render` installs the resulting matrix on texture stage 0, so
    /// the ceiling art slides at `rate` per second in both axes.
    sky_drift: [f32; 2],
    // Native SetLightParam/SetAmbient state persists when a frame selects no
    // environment box (0x41ec65 keeps the in-flight environment). Keeping the
    // last published regional light avoids erasing ordinary model light on an
    // uncovered frame while baked surfaces stay independent of it.
    retained_regional_light: Option<crate::environment::RegionalLight>,
    glow_requested_fade: Option<f32>,
    grass_wind_state: crate::grass_wind::GrassWind,
    atlas: crate::mem_stats::TrackedGpuTexture,
    /// Layout signature of the grass atlas currently uploaded to `atlas`.
    grass_atlas_key: u64,
    vertex: crate::mem_stats::TrackedGpuBuffer,
    index: crate::mem_stats::TrackedGpuBuffer,
    /// Bytes allocated in `vertex`/`index`. Updates write into the existing
    /// buffers and only grow them, instead of destroying and recreating the
    /// whole world's near geometry on every block-window update.
    vertex_capacity: u64,
    index_capacity: u64,
    count: u32,
    depth: crate::mem_stats::TrackedGpuTexture,
    depth_view: wgpu::TextureView,
    /// Previous-frame conservative depth pyramid for static scenery occlusion.
    hiz: Option<crate::hiz::Pyramid>,
    hiz_view_projection: Option<[[f32; 4]; 4]>,
    /// Signed pixel-space object motion, stored without a coverage channel.
    #[allow(dead_code)]
    object_mv: crate::mem_stats::TrackedGpuTexture,
    object_mv_view: wgpu::TextureView,
    /// Independent binary ownership; R8Unorm is lossless for zero and one.
    #[allow(dead_code)]
    object_coverage: crate::mem_stats::TrackedGpuTexture,
    object_coverage_view: wgpu::TextureView,
    center: (isize, isize),
}

/// RG16F stores signed pixel offsets; R8Unorm stores the independent binary mask.
fn object_mv_target(
    device: &wgpu::Device,
    w: u32,
    h: u32,
) -> (
    crate::mem_stats::TrackedGpuTexture,
    wgpu::TextureView,
    crate::mem_stats::TrackedGpuTexture,
    wgpu::TextureView,
) {
    let size = wgpu::Extent3d {
        width: w.max(1),
        height: h.max(1),
        depth_or_array_layers: 1,
    };
    let make = |label: &'static str, format| {
        crate::mem_stats::TrackedGpuTexture::estimated(
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            }),
            crate::mem_stats::Category::RenderTarget,
        )
    };
    let motion = make(
        "object motion vectors (RG16F)",
        wgpu::TextureFormat::Rg16Float,
    );
    let coverage = make("object motion coverage (R8)", wgpu::TextureFormat::R8Unorm);
    let motion_view = motion.create_view(&Default::default());
    let coverage_view = coverage.create_view(&Default::default());
    (motion, motion_view, coverage, coverage_view)
}

pub(crate) fn depth(device: &wgpu::Device, w: u32, h: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("depth"),
        size: wgpu::Extent3d {
            width: w.max(1),
            height: h.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}
pub(crate) fn tracked_depth(
    device: &wgpu::Device,
    w: u32,
    h: u32,
) -> crate::mem_stats::TrackedGpuTexture {
    crate::mem_stats::TrackedGpuTexture::estimated(
        depth(device, w, h),
        crate::mem_stats::Category::RenderTarget,
    )
}

fn create_world_hiz(
    device: &wgpu::Device,
    depth: &crate::mem_stats::TrackedGpuTexture,
    width: u32,
    height: u32,
) -> Option<crate::hiz::Pyramid> {
    let mut pyramid =
        crate::hiz::Pyramid::new_half_resolution(device, width.max(1), height.max(1)).ok()?;
    let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
    pyramid.set_depth_view(device, &depth_view);
    Some(pyramid)
}

/// Build one placement per native `CECSceneBlock` class (0x424020). ECWLD's
/// block arrays are mapped to the native class order: trees, water, ornaments,
/// box areas, grass areas, effects, EC models, critters, bezier routes, sounds.
/// Ornament indices are the `Objects::load_ids` indices; other classes get
/// disjoint synthetic indices so the same resident-bit set can cover all ten.
pub fn ten_class_placements(t: &Terrain) -> Vec<crate::scenery_visibility::Placement> {
    use crate::scenery_visibility::{Placement, Visibility};
    let mut out = Vec::new();
    let by_export: HashMap<u32, usize> = t
        .objects
        .ornaments
        .iter()
        .enumerate()
        .map(|(i, o)| (o.export_id, i))
        .collect();
    let mut next = t.objects.ornaments.len();
    let hidden = Visibility {
        reflect: false,
        refract: false,
    };
    let center_of = |b: &crate::scene::Block| -> [f32; 2] {
        [
            (b.col as f32 + 0.5) * t.scene.block_size - t.scene.width * 0.5,
            t.scene.length * 0.5 - (b.row as f32 + 0.5) * t.scene.block_size,
        ]
    };
    let mut push = |out: &mut Vec<Placement>, center: [f32; 2], class: Class| {
        out.push(Placement {
            index: next,
            center,
            visibility: hidden,
            class,
        });
        next += 1;
    };
    for b in &t.scene.blocks {
        let center = center_of(b);
        for tree in &b.trees {
            push(&mut out, [tree.position[0], tree.position[2]], Class::Trees);
        }
        for _ in &b.water {
            push(&mut out, center, Class::Water);
        }
        for r in &b.ornaments {
            if let Some(&i) = by_export.get(&r.export_id) {
                let o = &t.objects.ornaments[i];
                out.push(Placement {
                    index: i,
                    center: [o.position[0], o.position[2]],
                    visibility: Visibility::from_extra(o.extra),
                    class: Class::Ornaments,
                });
            }
        }
        for _ in &b.boxes {
            push(&mut out, center, Class::BoxAreas);
        }
        for _ in &b.grass {
            push(&mut out, center, Class::GrassAreas);
        }
        for e in &b.effects {
            push(&mut out, [e.position[0], e.position[2]], Class::Effects);
        }
        for m in &b.models {
            push(&mut out, [m.position[0], m.position[2]], Class::EcModels);
        }
        for _ in &b.critters {
            push(&mut out, center, Class::Critters);
        }
        for _ in &b.beziers {
            push(&mut out, center, Class::Beziers);
        }
        for snd in &b.sounds {
            push(&mut out, [snd.position[0], snd.position[2]], Class::Sounds);
        }
    }
    out
}

/// Reallocate every size-dependent world render target at the *scaled* render
/// resolution. The scene depth, water/refraction targets and post chain must
/// all share one extent: they are combined as attachments in the same render
/// passes. The swapchain, display-gamma ramp and UNORM present-encode
/// intermediates stay at the full window size and are resized separately.
fn resize_world_targets(renderer: &mut Renderer, w: u32, h: u32) {
    renderer.depth = tracked_depth(&renderer.device, w, h);
    renderer.depth_view = renderer.depth.create_view(&Default::default());
    renderer.hiz = create_world_hiz(&renderer.device, &renderer.depth, w, h);
    renderer.hiz_view_projection = None;
    renderer.reflection_cached_view = None;
    renderer.reflection_cached_plane = None;
    let (object_mv, object_mv_view, object_coverage, object_coverage_view) =
        object_mv_target(&renderer.device, w, h);
    renderer.object_mv = object_mv;
    renderer.object_mv_view = object_mv_view;
    renderer.object_coverage = object_coverage;
    renderer.object_coverage_view = object_coverage_view;
    // Sky keeps its dummy depth — sampling the real depth in the same
    // pass that writes it is a feedback hazard.
    renderer.water.resize(&renderer.device, w, h);
    renderer.post.resize(&renderer.device, w, h);
}
impl Renderer {
    /// Rebuild map-specific GPU state while retaining the device, queue,
    /// core pipelines, bind-group layout and sampler. The caller supplies a
    /// fully prepared replacement terrain/mesh after its background load ends.
    #[allow(dead_code)]
    fn rebuild_for_world(
        &mut self,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        mesh: MeshData,
        terrain: &mut Terrain,
        vegetation_authored_mips: bool,
    ) -> Result<(), String> {
        let replacement = Self::new(
            std::sync::Arc::clone(&self.device),
            std::sync::Arc::clone(&self.queue),
            format,
            width,
            height,
            mesh,
            terrain,
            vegetation_authored_mips,
            Some(std::sync::Arc::clone(&self.shared)),
        )?;
        *self = replacement;
        Ok(())
    }

    fn resident_bounds(&self) -> Option<[f32; 4]> {
        let win = self.lod.window;
        self.detail.terrain_cutoff.then(|| {
            crate::terrain_cutoff::world_bounds(
                [win.x0, win.y0, win.x1, win.y1],
                TILE,
                self.world_width,
                self.world_height,
                self.world_spacing,
            )
        })
    }
    fn poll_world_models(&mut self) -> bool {
        let Some(receiver) = self.models_init.take() else {
            return false;
        };
        match receiver.try_recv() {
            Ok(world) => {
                self.models = Some(world);
                true
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                self.models_init = Some(receiver);
                false
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                eprintln!("World model GPU initialization worker disconnected before publishing its result");
                false
            }
        }
    }

    fn new(
        device: std::sync::Arc<wgpu::Device>,
        queue: std::sync::Arc<wgpu::Queue>,
        format: wgpu::TextureFormat,
        w: u32,
        h: u32,
        mut m: MeshData,
        t: &mut Terrain,
        vegetation_authored_mips: bool,
        shared: Option<std::sync::Arc<RendererShared>>,
    ) -> Result<Self, String> {
        if shared
            .as_ref()
            .is_some_and(|resources| resources.format != format)
        {
            return Err("cannot reuse renderer resources with a different surface format".into());
        }
        let uniform = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("camera"),
                contents: bytemuck::bytes_of(&Uniform {
                    matrix: Mat4::IDENTITY.to_cols_array_2d(),
                    direction: [0., 0., -1., 0.],
                    clip: [0.; 4],
                    bounds: [0.; 4],
                    tree_bounds: [0.; 4],
                    sun: [-0.32, 0.82, 0.46, 0.],
                    light: [0.55, 0.45, 1., 1.],
                    region_ambient: [0.; 4],
                    region_diffuse: [0.; 4],
                    region_direction: [0.; 4],
                    grass_eye: [0.; 4],
                    grass_wind: [0.; 4],
                    grass_history: [[0.; 4]; 80],
                    fog_range: [0.; 4],
                    fog_color: [0.; 4],
                    lod: [0., 1., 0., 0.],
                    pbr_pt_pos: [0.; 4],
                    pbr_pt_col: [0.; 4],
                }),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
            crate::mem_stats::Category::Other,
        );
        let reflected_uniform = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("reflected camera"),
                contents: bytemuck::bytes_of(&Uniform {
                    matrix: Mat4::IDENTITY.to_cols_array_2d(),
                    direction: [0., 0., -1., 0.],
                    clip: [0.; 4],
                    bounds: [0.; 4],
                    tree_bounds: [0.; 4],
                    sun: [-0.32, 0.82, 0.46, 0.],
                    light: [0.55, 0.45, 1., 1.],
                    region_ambient: [0.; 4],
                    region_diffuse: [0.; 4],
                    region_direction: [0.; 4],
                    grass_eye: [0.; 4],
                    grass_wind: [0.; 4],
                    grass_history: [[0.; 4]; 80],
                    fog_range: [0.; 4],
                    fog_color: [0.; 4],
                    lod: [0., 1., 0., 0.],
                    pbr_pt_pos: [0.; 4],
                    pbr_pt_col: [0.; 4],
                }),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
            crate::mem_stats::Category::Other,
        );
        let reflected_staging_stride =
            (std::mem::size_of::<Uniform>() as u64).next_multiple_of(256);
        let reflected_staging = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("reflected camera staging ring"),
                size: reflected_staging_stride * 16,
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            crate::mem_stats::Category::Other,
        );
        let refraction_uniform = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("refraction camera"),
                contents: bytemuck::bytes_of(&Uniform {
                    matrix: Mat4::IDENTITY.to_cols_array_2d(),
                    direction: [0., 0., -1., 0.],
                    clip: [0.; 4],
                    bounds: [0.; 4],
                    tree_bounds: [0.; 4],
                    sun: [-0.32, 0.82, 0.46, 0.],
                    light: [0.55, 0.45, 1., 1.],
                    region_ambient: [0.; 4],
                    region_diffuse: [0.; 4],
                    region_direction: [0.; 4],
                    grass_eye: [0.; 4],
                    grass_wind: [0.; 4],
                    grass_history: [[0.; 4]; 80],
                    fog_range: [0.; 4],
                    fog_color: [0.; 4],
                    lod: [0., 1., 0., 0.],
                    pbr_pt_pos: [0.; 4],
                    pbr_pt_col: [0.; 4],
                }),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
            crate::mem_stats::Category::Other,
        );
        let atlas = crate::mem_stats::TrackedGpuTexture::estimated(
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("world material atlas with grass mips"),
                size: wgpu::Extent3d {
                    width: ATLAS as u32,
                    height: ATLAS as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 8,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                // D3D8 samples/filter authored color bytes without automatic sRGB decode.
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            }),
            crate::mem_stats::Category::Other,
        );
        let view = atlas.create_view(&Default::default());
        let (sampler, layout) = if let Some(resources) = shared.as_ref() {
            (
                std::sync::Arc::clone(&resources.sampler),
                std::sync::Arc::clone(&resources.layout),
            )
        } else {
            let sampler = std::sync::Arc::new(device.create_sampler(&wgpu::SamplerDescriptor {
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Linear,
                anisotropy_clamp: 16,
                ..Default::default()
            }));
            let layout = std::sync::Arc::new(device.create_bind_group_layout(
                &wgpu::BindGroupLayoutDescriptor {
                    label: Some("world bindings"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 2,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 3,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        },
                    ],
                },
            ));
            (sampler, layout)
        };
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
            ],
        });
        let reflected_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("reflected world bindings"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: reflected_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
            ],
        });
        let refraction_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("refraction world bindings"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: refraction_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
            ],
        });
        let depth_tex = tracked_depth(&device, w, h);
        let sky = crate::sky_gpu::SkyGpu::new(&device, &queue, format, &t.element)?;
        let weather =
            crate::weather_gpu::WeatherGpu::new(&device, &queue, &t.element, format, &t.water);
        let cloud = t.cloud_surface.as_deref().and_then(|surface| {
            match crate::cloud_gpu::CloudGpu::new(&device, &queue, format, &t.element, surface) {
                Ok(cloud) => {
                    eprintln!("Initialized indexed world cloud billboards from world.cld");
                    Some(cloud)
                }
                Err(error) => {
                    eprintln!("World cloud renderer unavailable: {error}");
                    None
                }
            }
        });
        let water = crate::water_gpu::WaterGpu::new_for_map_with_shared(
            &device,
            &queue,
            format,
            w,
            h,
            &t.water_normals,
            true,
            shared
                .as_ref()
                .map(|resources| std::sync::Arc::clone(&resources.water_pipelines)),
        );
        let simple_water = crate::simple_water_gpu::SimpleWaterGpu::new(
            &device,
            &queue,
            format,
            &t.water_simple_frames,
        );
        let shore =
            match crate::shore_gpu::ShoreGpu::new(&device, &queue, format, &t.element, &t.water) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("Shoreline waves unavailable: {e}");
                    None
                }
            };
        let far_trees = crate::far_trees_gpu::FarTrees::new(
            &device,
            &queue,
            format,
            &t.trees,
            &uniform,
            &reflected_uniform,
            vegetation_authored_mips,
        );
        // The forest is built once, and a type it could not build takes every
        // one of its placements with it, so what it produced belongs in a log
        // channel rather than only on stderr: "the trees only appear when I am
        // close" is answerable from this line alone. The 1.4.4 report is the
        // case that motivated it.
        let (tree_instances, tree_bytes) = far_trees.residency_stats();
        crate::diag!(
            TimingLoad,
            "Tree LOD forest: {} placements across {} batches, {} types built of {} \
             authored ({} KiB instance buffer)",
            tree_instances,
            far_trees.batch_count(),
            far_trees.group_count(),
            t.scene.tree_types.len(),
            tree_bytes / 1024
        );
        // Immutable tree meshes/motion samples and water frames now live on
        // the GPU. The streaming worker never reads these sources again.
        t.trees.types.clear();
        t.trees.types.shrink_to_fit();
        t.trees.placements.clear();
        t.trees.placements.shrink_to_fit();
        t.water_normals.clear();
        t.water_simple_frames.clear();
        let terrain_upload = m
            .terrain_upload
            .take()
            .ok_or("initial terrain upload missing")?;
        let terrain_stager = shared
            .as_ref()
            .map(|resources| std::sync::Arc::clone(&resources.terrain_stager))
            .unwrap_or_else(|| {
                std::sync::Arc::new(std::sync::Mutex::new(
                    crate::terrain_upload::TextureStager::new(&device),
                ))
            });
        let mut terrain_gpu = crate::terrain_gpu::TerrainGpu::new(
            &device,
            &queue,
            format,
            t,
            &terrain_upload,
            &uniform,
            &reflected_uniform,
            std::sync::Arc::clone(&terrain_stager),
            shared
                .as_ref()
                .map(|resources| std::sync::Arc::clone(&resources.terrain_pipelines)),
        )?;
        let (terrain_blocks_kept, terrain_blocks_uploaded, spans) =
            terrain_gpu.update_block_arena(&device, &queue, &m.terrain_blocks)?;
        terrain_gpu.update_cull_spans(&device, &queue, &spans);
        crate::diag!(
            TimingLoad,
            "terrain GPU block arena: {} unchanged slots kept, {} block uploads",
            terrain_blocks_kept,
            terrain_blocks_uploaded
        );
        // Material masks and DDS buffers are no longer needed once uploaded.
        // Flush staging before adding native-size scenery pages to cap peak memory.
        drop(terrain_upload);
        t.materials.release_gpu_source();
        t.heights.trim();
        queue.submit(std::iter::empty());
        // A failed poll means device loss; crashing here would stack a panic on
        // top of the frame that already failed. Log and continue — later stages
        // will surface the loss cleanly.
        if let Err(error) = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        }) {
            eprintln!("[GPU] staging flush poll failed: {error}");
        }
        let (pipeline, scenery_pipeline, sdr_blend_pipeline) = if let Some(resources) =
            shared.as_ref()
        {
            (
                std::sync::Arc::clone(&resources.pipeline),
                std::sync::Arc::clone(&resources.scenery_pipeline),
                std::sync::Arc::clone(&resources.sdr_blend_pipeline),
            )
        } else {
            let shader_src = crate::auto_pbr::compose(SHADER);
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("world WGSL"),
                source: wgpu::ShaderSource::Wgsl(shader_src.into()),
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let pipeline_cache = crate::modules::raywatcher::pipeline_cache(&device);
            const ATTR: [wgpu::VertexAttribute; 7] = wgpu::vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x2,3=>Float32x4,4=>Float32,5=>Uint32,7=>Uint32];
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("world GPU pipeline"),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs"),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<Vertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &ATTR,
                    })],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: pipeline_cache.as_ref(),
            });
            // Static scenery shares the client's single depth buffer with the
            // terrain, which is submitted first (`terrain_end..local_end`). Under
            // the reversed projection the client's fixed-point `LESSEQUAL` test
            // becomes `Greater`/`GreaterEqual`, and the tie rule matters: a
            // duplicate baked triangle submitted after an identical one must win,
            // exactly as a second draw at equal depth passes `LESSEQUAL`. Nothing
            // in the baked path changes `ZFUNC` or `ZBIAS` (the only `ZBIAS` writes
            // are the effect path's 2/0 pair at 0x417453 and 0x417471). Only the
            // comparand differs from `pipeline`; the shader and layout are the same.
            let scenery_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("scenery GPU pipeline"),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs"),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<Vertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &ATTR,
                    })],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        // Baked scenery is an alpha-test cutout, not a blend. The
                        // 1.4.2 client enables `ALPHABLENDENABLE(1)` in all four
                        // scenery passes (`0x42b5a5`, `0x42bc17`, `0x42c32e`,
                        // `0x42c650`) and leaves `ZWRITEENABLE` on, so in the
                        // client an alpha-0 texel still occupies the depth buffer.
                        // Reproducing that here broke the viewer: the water pass is
                        // depth-tested against this buffer, so a transparent lily
                        // pad card occluded water as a solid square, and a canopy
                        // card hid the canopy behind it through its transparent
                        // gaps. The shared shader discards texels below the cutout
                        // threshold (`tex.a < …`) so they write neither colour nor
                        // depth; survivors are opaque and write depth as before.
                        // Keeping a blend here would write depth for the surviving
                        // partial-alpha texels against the pre-water colour, so the
                        // pass stays unblended (as it was before the blend change).
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: pipeline_cache.as_ref(),
            });
            // The client's baked-water law, for the one band the cutout above
            // renders wrong. The `.sdr.` water/lava curtains (the downward-scroll
            // scripts `瀑布`, `瀑布细长`, `青云山小瀑布`, `岩浆`, kind 2.02/2.12)
            // are `ALPHABLENDENABLE(1)` with `SRCALPHA`/`INVSRCALPHA` and surface
            // alpha `texture.a * diffuse.a` in the client (bmd_baked.rs header,
            // `0x7a9785` `ALPHAOP(4)` = `MODULATE`), so their translucent texels
            // show the scene through the sheet. The shared cutout draws them
            // opaque instead — the reported "waterfalls are a white plain texture
            // with no transparency". This pipeline draws JUST that band (the
            // `fs_sdr` entry discards every other kind) with the client's blend,
            // after the whole scenery range has finished. Depth write is off
            // here: the client leaves `ZWRITEENABLE` on and gets away with it by
            // mesh order, but this pass runs last, and a depth-writing translucent
            // card is exactly the lily-pad/canopy failure the cutout exists to
            // avoid (see the `scenery_pipeline` note). Depth *test* is unchanged,
            // so nearer geometry still occludes the sheet.
            let sdr_blend_pipeline =
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("sdr blend GPU pipeline"),
                    layout: Some(&pl),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs"),
                        buffers: &[Some(wgpu::VertexBufferLayout {
                            array_stride: std::mem::size_of::<Vertex>() as u64,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &ATTR,
                        })],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fs_sdr"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format,
                            blend: Some(wgpu::BlendState {
                                color: wgpu::BlendComponent {
                                    src_factor: wgpu::BlendFactor::SrcAlpha,
                                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                    operation: wgpu::BlendOperation::Add,
                                },
                                alpha: wgpu::BlendComponent {
                                    src_factor: wgpu::BlendFactor::One,
                                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                    operation: wgpu::BlendOperation::Add,
                                },
                            }),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState {
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth32Float,
                        depth_write_enabled: Some(false),
                        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: Default::default(),
                    multiview_mask: None,
                    cache: pipeline_cache.as_ref(),
                });
            crate::modules::raywatcher::save_pipeline_cache(pipeline_cache.as_ref());
            (
                std::sync::Arc::new(pipeline),
                std::sync::Arc::new(scenery_pipeline),
                std::sync::Arc::new(sdr_blend_pipeline),
            )
        };
        let shared = shared.unwrap_or_else(|| {
            std::sync::Arc::new(RendererShared {
                format,
                sampler: std::sync::Arc::clone(&sampler),
                layout: std::sync::Arc::clone(&layout),
                pipeline: std::sync::Arc::clone(&pipeline),
                scenery_pipeline: std::sync::Arc::clone(&scenery_pipeline),
                sdr_blend_pipeline: std::sync::Arc::clone(&sdr_blend_pipeline),
                terrain_stager: std::sync::Arc::clone(&terrain_stager),
                model_texture_pool: std::sync::Arc::new(
                    crate::world_models_gpu::TexturePool::default(),
                ),
                model_archive_pool: std::sync::Arc::new(
                    crate::world_models_gpu::ModelArchivePool::default(),
                ),
                local_atlas_pool: std::sync::Arc::new(std::sync::Mutex::new(
                    crate::world_objects::AtlasPagePool::default(),
                )),
                terrain_pipelines: terrain_gpu.shared_pipelines(),
                water_pipelines: water.shared_pipelines(),
                raywatcher_pipelines: std::sync::Mutex::new(None),
                raywatcher_pipelines_initializing: std::sync::atomic::AtomicBool::new(false),
            })
        });
        // Only non-terrain geometry (such as streamed water) lives in these
        // buffers. Terrain blocks upload directly from snapshots into the arena.
        let vertex_capacity =
            world_buffer_capacity(m.vertices.len(), std::mem::size_of::<Vertex>());
        let vertex = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("near terrain vertices"),
                size: vertex_capacity,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            crate::mem_stats::Category::Other,
        );
        // Terrain vertices live in the persistent per-block arena. The shared
        // world buffer starts at the first non-terrain vertex and is only written
        // for scenery/water, leaving its unused terrain prefix untouched.
        if !m.vertices.is_empty() {
            queue.write_buffer(&vertex, 0, bytemuck::cast_slice(&m.vertices));
        }
        let index_capacity = world_buffer_capacity(m.indices.len(), std::mem::size_of::<u32>());
        let index = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("near terrain indices"),
                size: index_capacity,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            crate::mem_stats::Category::Other,
        );
        if (m.terrain_end as usize) < m.indices.len() {
            queue.write_buffer(
                &index,
                m.terrain_end as u64 * std::mem::size_of::<u32>() as u64,
                bytemuck::cast_slice(&m.indices[m.terrain_end as usize..]),
            );
        }
        let count = m.indices.len() as u32;
        if m.grass_atlas_changed {
            crate::grass_mips::upload(&queue, &atlas, &m.atlas, &m.grass_mips, ATLAS);
        }
        let grass_atlas_key = m.grass_atlas_key;
        let grass = crate::grass_instances::Gpu::new(
            &device,
            format,
            &layout,
            SHADER,
            m.grass,
            Some(&terrain_gpu.grass_light_layout),
        );
        let d = depth_tex;
        let hiz = create_world_hiz(&device, &d, w, h);
        let (object_mv, object_mv_view, object_coverage, object_coverage_view) =
            object_mv_target(&device, w, h);
        let post = crate::post_gpu::PostGpu::new(&device, format, w, h);
        let local_page_keys = m.local_page_keys;
        let local_page_source_keys = m.local_page_source_keys;
        let local_atlas_pool = std::sync::Arc::clone(&shared.local_atlas_pool);
        let mut atlas_pool = local_atlas_pool
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let local_pages = m
            .local_pages
            .into_iter()
            .map(|page| {
                let mut uploaded = crate::world_objects::GpuPage::upload_reusing(
                    &device,
                    &queue,
                    &layout,
                    &sampler,
                    &uniform,
                    &reflected_uniform,
                    page,
                    &mut atlas_pool,
                );
                uploaded.release_cpu_sources();
                uploaded
            })
            .collect();
        drop(atlas_pool);
        // The verified ordinary world queue is enabled by default. Unsupported
        // material/effect paths remain explicit instance failures, not stand-ins.
        // The world's effects must not depend on the map placing an EC model.
        // A block may author waterfalls, fire or glows and no animated model at
        // all, and the effect half of this object has nothing to do with the
        // model assets. Only the opt-out and a genuinely missing archive decide
        // whether the object is built; the model queue inside it is skipped
        // lazily when there are no instances.
        // Model geometry and the authored effect graph are optional for the
        // first visible terrain frame. Build them on a worker and publish them
        // into this renderer when ready; the terrain, water, sky and tree passes
        // can be drawn while potentially large models.pck dependencies upload.
        let models_init = if std::env::var_os("PW_DISABLE_WORLD_MODELS").is_none() {
            let (sender, receiver) = std::sync::mpsc::sync_channel(1);
            let model_device = std::sync::Arc::clone(&device);
            let model_format = format;
            let model_element = t.element.clone();
            let model_scene = std::sync::Arc::clone(&t.scene);
            let texture_pool = std::sync::Arc::clone(&shared.model_texture_pool);
            let archive_pool = std::sync::Arc::clone(&shared.model_archive_pool);
            std::thread::Builder::new()
                .name("world-model-gpu-init".into())
                .spawn(move || {
                    // Parse the EC model/skin/skeleton dependencies on this
                    // same worker as their GPU uploads. They are optional for
                    // the first terrain frame, so they must not hold up the
                    // main map-preparation thread either.
                    let placements: Vec<_> = model_scene
                        .blocks
                        .iter()
                        .flat_map(|block| block.models.iter().cloned())
                        .collect();
                    let model_assets = match crate::world_models::Assets::open(
                        &model_element,
                        placements.clone(),
                    ) {
                        Ok(assets) => assets,
                        Err(error) => {
                            eprintln!("World model asset preparation failed: {error}");
                            crate::world_models::Assets::load_with(
                                placements,
                                |_| Err(error.clone()),
                            )
                        }
                    };
                    eprintln!(
                        "Prepared {} EC model assets for {} placements; {} unloaded",
                        model_assets.assets.len(),
                        model_assets.instances.len(),
                        model_assets.unloaded.len()
                    );
                    for failure in &model_assets.failures {
                        eprintln!("EC model dependency: {failure}");
                    }
                    let mut world = match crate::world_models_gpu::World::new_with_resources(
                        &model_device,
                        model_format,
                        model_assets,
                        &model_element,
                        texture_pool,
                        archive_pool,
                    ) {
                        Ok(world) => world,
                        Err(error) => {
                            eprintln!("World models unavailable ({error}); world effects continue");
                            crate::world_models_gpu::World::without_models(
                                &model_device,
                                model_format,
                            )
                        }
                    };
                    if let Err(error) = world.attach_gfx_archive(&model_element) {
                        eprintln!("World FX light roots unavailable: {error}");
                    }
                    let effects = world.install_scene_effects(&model_scene);
                    let events = world.install_model_events();
                    eprintln!(
                        "Installed {effects} scene effects and {events} model events (light producers and animated roots)"
                    );
                    for failure in world.gfx_failures() {
                        eprintln!("FX light: {failure}");
                    }
                    let _ = sender.send(world);
                })
                .map_err(|error| format!("could not start world model GPU worker: {error}"))?;
            Some(receiver)
        } else {
            None
        };
        // Install the day/night pair the client's own `autoscene.cfg` names
        // (`sky_id_day = 0`, `sky_id_night = 1` for this build) after the
        // `sky.lst` rows have been loaded. The machine starts on the day set;
        // the first frame's phase drives the native swap.
        let mut sky_transition = crate::sky_transition::Machine::new(
            crate::sky_transition::Triple(sky.day_set().min(2) as u8),
        );
        let day = crate::sky_transition::Triple(sky.day_set().min(2) as u8);
        let night = crate::sky_transition::Triple(sky.night_set().min(2) as u8);
        if !sky_transition.author(day, night) && day != night {
            eprintln!("[Sky] could not install authored day/night pairing {day:?}/{night:?}; retaining the machine defaults");
        }
        let raywatcher_pipelines = {
            let cached = shared
                .raywatcher_pipelines
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            cached.clone()
        };
        Ok(Self {
            modules: crate::modules::Modules::default(),
            raywatcher_gpu: None,
            raywatcher_pipelines,
            raywatcher_pipelines_init: None,
            raywatcher_pipelines_init_failed: false,
            raywatcher_gpu_init: None,
            raywatcher_gpu_init_scene: None,
            raywatcher_gpu_init_failed: false,
            raywatcher_gpu_init_failed_hardware: false,
            raywatcher_scene: None,
            raywatcher_harvest: crate::modules::raywatcher::harvest::Harvester::new(),
            raywatcher_worst_frame_ms: 0.0,
            raywatcher_diag_last_write: None,
            raywatcher_eff_light_cache: ahash::AHashMap::new(),
            raywatcher_eff_light_clusters: ahash::AHashMap::with_capacity(64),
            raywatcher_eff_light_seen: ahash::AHashSet::with_capacity(64),
            raywatcher_water_scratch: Vec::with_capacity(16),
            raywatcher_point_light_candidates: Vec::with_capacity(64),
            raywatcher_effect_light_candidates: Vec::with_capacity(64),
            raywatcher_active_point_lights: Vec::with_capacity(129),
            raywatcher_dyn_rt_verts: Vec::new(),
            actor_motion: None,
            actor_motion_vertices: Vec::new(),
            actor_motion_active: false,
            last_sky_frame: None,
            motion_consumers_active: true,
            raywatcher_frame_plan: crate::modules::raywatcher::plan::Plan::OFF,
            raywatcher_hw_probe: None,
            raywatcher_hw_probe_init: None,
            raywatcher_overrides: crate::modules::raywatcher::frame::RasterOverrides::NONE,
            module_format: format.remove_srgb_suffix(),
            models: None,
            models_init,
            model_lights: t.scene_lights.clone(),
            model_scene: t.scene.clone(),
            terrain_gpu,
            sky,
            weather,
            cloud,
            far_trees,
            grass,
            tree_center: m.tree_center,
            detail: m.detail,
            terrain_end: m.terrain_end,
            world_width: t.width,
            world_height: t.height,
            world_spacing: t.grid_spacing,
            device,
            queue,
            shared,
            uniform,
            reflected_uniform,
            reflected_staging,
            refraction_uniform,
            bind,
            reflected_bind,
            refraction_bind,
            post,
            auto_pbr_budget: crate::auto_pbr::AutoPbrBudgetScaler::default(),
            auto_pbr_bake_cache: None,
            water,
            simple_water,
            shore,
            object_start: m.object_start,
            local_pages,
            local_atlas_pool,
            local_page_keys,
            local_page_source_keys,
            local_scenery_key: m.local_scenery_key,
            world_pages: Vec::new(),
            world_draw_cmds: std::array::from_fn(|_| {
                crate::world_objects::WorldDrawList::default()
            }),
            world_done: false,
            local_scenery_skipped: m.local_scenery_skipped,
            water_start: m.water_start,
            water_batches: m.water_batches,
            visible_water_batches: Vec::new(),
            started: Instant::now(),
            frame: FrameSnapshot::default(),
            frame_budget: FrameBudget::default(),
            scene_passes: 1,
            water_scissored: 0,
            water_scissor_cover: 0.,
            reflection_frame_index: 0,
            reflection_cached_view: None,
            reflection_cached_plane: None,
            world_glow: crate::post_gpu::WorldGlow::default(),
            celestial_visibility: crate::client_sun::Visibility::default(),
            celestial_flags: 0x18,
            sky_transition,
            sky_tick_residual: 0,
            sky_drift: [0.; 2],
            retained_regional_light: None,
            glow_requested_fade: None,
            grass_wind_state: crate::grass_wind::GrassWind::new(),
            // `begin_frame` turns wall time into wind steps, so the anchor
            // has to exist before the first frame.
            wind_last: Instant::now(),
            atlas,
            grass_atlas_key,
            vertex,
            vertex_capacity,
            index,
            index_capacity,
            count,
            hiz,
            hiz_view_projection: None,
            depth_view: d.create_view(&Default::default()),
            depth: d,
            object_mv,
            object_mv_view,
            object_coverage,
            object_coverage_view,
            center: m.center,
            lod: m.lod,
            spans,
            terrain_runs: Vec::new(),
            full_terrain_runs: Vec::new(),
            far_terrain_runs: Vec::new(),
            reflected_terrain_runs: Vec::new(),
            reflected_far_runs: Vec::new(),
            water_terrain_runs: Vec::new(),
            water_far_terrain_runs: Vec::new(),
            water_run_cache: Vec::new(),
            map_terrain_runs: Vec::new(),
            map_far_runs: Vec::new(),
        })
    }
    /// Sample time and publish the frame's lighting/playback state exactly
    /// once. Every secondary view reuses the returned snapshot with a zero
    /// logic delta; no secondary submission calls this method.
    /// Explicit celestial state report: which disc is drawable and, when it is
    /// not, which native condition failed. Shown next to the sky settings so an
    /// unsupported state is visible instead of silently missing.
    /// Returns a cached mipmapped Auto PBR derived texture (or dispatches the compute baker once).
    #[allow(dead_code)]
    pub fn bake_or_get_material(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        texture_hash: u64,
        src_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        normal_strength: f32,
        mode: f32,
    ) -> Option<&wgpu::Texture> {
        self.auto_pbr_bake_cache.as_mut().map(|cache| {
            cache.get_or_bake_mipmapped(
                &self.device,
                &self.queue,
                encoder,
                texture_hash,
                src_view,
                width,
                height,
                normal_strength,
                mode,
            )
        })
    }
    /// Returns a cached cone-step baked Auto PBR derived texture (alpha = relaxed cone ratio).
    #[allow(dead_code)]
    pub fn bake_or_get_cone_step_material(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        texture_hash: u64,
        src_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        normal_strength: f32,
    ) -> Option<&wgpu::Texture> {
        self.auto_pbr_bake_cache.as_mut().map(|cache| {
            cache.get_or_bake_cone_step(
                &self.device,
                &self.queue,
                encoder,
                texture_hash,
                src_view,
                width,
                height,
                normal_strength,
            )
        })
    }
    pub fn celestial_status(&self, camera: &Camera) -> String {
        let authored = camera
            .regional_light
            .or(self.retained_regional_light)
            .map(|l| l.material_direction().toward_sun())
            .unwrap_or([0.6, -0.4, 0.8]);
        let state = match crate::sky_time::evaluate(camera.time_of_day, authored) {
            Some(state) => state,
            None => return "sky clock: non-finite time or sun direction".to_string(),
        };
        let night = crate::sky_time::night_weight(camera.time_of_day).unwrap_or(0.);
        let mut out = format!(
            "Sky clock {:.2} h: sun {:.1} deg, moon {:.1} deg, night texture set {:.0}%, night flag {}, night strength {:.2}",
            camera.time_of_day,
            state.sun_elevation.to_degrees(),
            state.moon_elevation.to_degrees(),
            night * 100.,
            if state.night_flag { "on" } else { "off" },
            state.night_strength
        );
        let flag_word = self.celestial_flags;
        let latched = self.celestial_visibility.flags();
        let flag_note = if latched & 0x18 == 0 {
            " (latched word has neither disc bit)".to_string()
        } else if camera.ignore_celestial_flags && latched != flag_word {
            format!(" (source 0x{flag_word:02x}; area disc flags ignored, latched 0x{latched:02x})")
        } else if flag_word & 0x18 == 0 {
            // `+0x80` is unpinned: the viewer keeps both discs visible instead of
            // hiding them on a word whose producer is not identified, and says so.
            format!(" (source 0x{flag_word:02x} has no disc bit; viewer latches 0x{latched:02x})")
        } else if flag_word & 0x08 == 0 {
            // 0x420992 takes the sun from bit 3 and the moon from bit 4, so a zone
            // whose word clears bit 3 really has no sun disc in the client either.
            format!(" (source 0x{flag_word:02x} clears the sun bit; 0x420992 hides the sun disc)")
        } else if flag_word & 0x10 == 0 {
            format!(" (source 0x{flag_word:02x} clears the moon bit; 0x420992 hides the moon)")
        } else {
            String::new()
        };
        out.push_str(&format!("; disc flags 0x{flag_word:02x}{flag_note}"));
        for disc in crate::sky_celestial::discs(
            &state,
            self.celestial_visibility.fade(true),
            self.celestial_visibility.fade(false),
            true,
            true,
            state.night_strength,
        ) {
            match disc {
                Ok(disc) => {
                    out.push_str(&format!(
                        "; {} {:.2} deg disc, alpha {}",
                        disc.kind.name(),
                        disc.angular_radius.to_degrees() * 2.,
                        disc.alpha
                    ));
                    let sun = disc.kind == crate::sky_celestial::DiscKind::Sun;
                    if !self.sky.disc_texture_present(sun) {
                        out.push_str(" (client texture missing)");
                    }
                    // The quad sizes below are the client's own stream
                    // templates. The flare chain is the exception: its placement
                    // generator (`0x4b5b74`) and occlusion mask are not reduced,
                    // so only its textures and its 0.4 weight are the client's.
                    // The sun's shine strip is the recovered 120 x 40 quad, drawn
                    // inside the recovered night-strength window.
                    if sun {
                        let strength = crate::sky_celestial::shine_ramp(
                            state.night_strength,
                            state.night_flag,
                        );
                        if self.sky.shine_texture_present(true) {
                            out.push_str(&format!(
                                " + sunshine.bmp 120x40 units at {:.0}%",
                                strength * 100.
                            ));
                        } else {
                            out.push_str(" (sunshine.bmp missing)");
                        }
                        if self.sky.flare_texture_present() {
                            out.push_str(" + sunflare/flares ghosts at 0.4 cover");
                            out.push_str(" (sprite placement unrecovered)");
                        } else {
                            out.push_str(" (sunflare/flares missing)");
                        }
                    } else {
                        // The moon has no halo quad: retail draws its halo from the
                        // flare chain, which this build only does for the sun, and a
                        // concentric quad landed off the painted disc.
                        out.push_str(" (no halo quad; retail takes it from the flare chain)");
                    }
                }
                Err(error) => out.push_str(&format!("; {error}")),
            }
        }
        out
    }
    fn begin_frame(&mut self, camera: &Camera, w: u32, h: u32) -> FrameSnapshot {
        let now = Instant::now();
        let dt = now.duration_since(self.wind_last).as_secs_f32();
        self.grass_wind_state.update(dt);
        self.wind_last = now;
        self.post.set_sharpen(camera.sharpen);
        let pbr_budget_scale = if camera.auto_pbr {
            if self.auto_pbr_bake_cache.is_none() {
                self.auto_pbr_bake_cache = Some(crate::auto_pbr::AutoPbrBakeCache::new(&self.device));
            }
            self.auto_pbr_budget.update(dt * 1000.0)
        } else {
            self.auto_pbr_bake_cache = None;
            1.0
        };
        self.post.set_contact_ao(if camera.auto_pbr && camera.auto_pbr_contact_ao {
            (0.28 * camera.auto_pbr_relief * pbr_budget_scale).clamp(0.0, 0.45)
        } else {
            0.0
        });
        self.world_glow.select(
            camera.bloom,
            crate::environment::daylight(camera.time_of_day),
            camera.underwater_depth > 0.,
            camera.bloom_mode,
            camera.bloom_tint,
        );
        if camera.bloom && self.glow_requested_fade != Some(camera.bloom_brightness_fade) {
            self.world_glow.set_fade(
                self.world_glow.brightness_fade(),
                camera.bloom_brightness_fade,
                1000,
            );
            self.glow_requested_fade = Some(camera.bloom_brightness_fade);
        }
        // AdjustEnvironment passes the frozen +0x490 logic tick to glow
        // (0x4214dc); do not resample wall time here or in any secondary view.
        self.world_glow.tick(camera.logic_delta_ms as i32);
        let glow_parameters = self.world_glow.parameters();
        self.post.set_glow_color(
            camera.bloom_tint,
            self.world_glow.brightness_fade(),
            camera.bloom_opacity_fade,
        );
        let elapsed = self.started.elapsed().as_secs_f32();
        let elapsed64 = self.started.elapsed().as_secs_f64();
        let direction = camera.direction();
        let daylight = crate::environment::daylight(camera.time_of_day);
        let angle = (camera.time_of_day - 6.0) * std::f32::consts::PI / 12.0;
        let twilight = (1. - ((angle.sin().abs()) / 0.35).clamp(0., 1.)) * daylight;
        let region_light_pre = camera.regional_light.or(self.retained_regional_light);
        let authored_pre = region_light_pre
            .map(|l| l.material_direction().toward_sun())
            .unwrap_or([0.6, -0.4, 0.8]);
        let (tracked_dir, _, tracked_int, tracked_is_moon) =
            crate::modules::raywatcher::frame::tracked_celestial_light(
                camera.time_of_day,
                authored_pre,
                region_light_pre.as_ref(),
            );
        let sun = if self.raywatcher_overrides.suppress_baked_shadows {
            [tracked_dir.x, tracked_dir.y, tracked_dir.z, -1.]
        } else {
            [
                angle.cos() * 0.8,
                angle.sin().max(0.05),
                0.46,
                if camera.terrain_lightmaps {
                    daylight
                } else {
                    -1.
                },
            ]
        };
        let light = if self.raywatcher_overrides.suppress_baked_shadows {
            if tracked_is_moon {
                // Keep a quantization-safe 0.095 ambient carrier in the 8-bit raster target
                // so night building textures are never crushed to 0/255 under point lights;
                // Raywatcher's `night_dark_scale` darkens unlit areas back to pitch black.
                [0.095, 0.03 + 0.18 * tracked_int, 1., 1.]
            } else {
                // Strong solar elevation curve across the day: low dim golden
                // dawn/sunset -> crisp bright high noon.
                let sun_elev = tracked_dir.y.clamp(0.0, 1.0);
                let amb = 0.025 + 0.24 * sun_elev.powf(0.75);
                let dir_l = 0.12 + 0.72 * sun_elev.powf(0.65);
                let warm = 1. - 0.28 * (1. - sun_elev).powf(2.0);
                [amb, dir_l, 1., warm]
            }
        } else {
            [
                0.17 + 0.38 * daylight,
                0.07 + 0.38 * daylight,
                1.,
                1. - 0.18 * twilight,
            ]
        };
        // The region's authored light, resolved once for every consumer below.
        let region_light = camera.regional_light.or(self.retained_regional_light);
        let authored = region_light
            .map(|l| l.material_direction().toward_sun())
            .unwrap_or([0.6, -0.4, 0.8]);
        // The raw word is kept for the status line; `+0x80` is not pinned, so a
        // word with neither disc bit never reaches the native latch (the sun
        // would silently disappear) and the viewer feeds `0x18` instead.
        let source_flags = region_light.map(|l| l.celestial_flags).unwrap_or(0x18);
        self.celestial_flags = source_flags;
        // World-tab switch: a zone authored without bit 3 has no sun disc in the
        // client either, so this exists to tell that apart from a viewer defect -
        // turn it on where the sun vanishes and the disc comes back.
        let latched_flags = if camera.ignore_celestial_flags || source_flags & 0x18 == 0 {
            0x18
        } else {
            source_flags
        };
        self.celestial_visibility
            .update(camera.logic_delta_ms, latched_flags);
        // Disc placement follows the render path 0x4b3e00: each object uses its
        // own recovered elevation curve and the shared regional azimuth.
        // `sun_dir` is a light direction, which 0x4b60b0 stores negated.
        let (sky_sun, sky_moon) = match crate::sky_time::evaluate(camera.time_of_day, authored) {
            Some(state) => {
                let fade = |sun: bool| {
                    if camera.celestial_discs {
                        self.celestial_visibility.fade(sun)
                    } else {
                        0.
                    }
                };
                // `.w` is the shine strength the shader tints the additive
                // shine quad with. Only the sun has one: `0x4b3e00` builds its
                // stage-1 texture factor as `(1 - [+0x70]) * 5.0` (times 0.8 on
                // the night set) from `sunshine.bmp`. The moon's block at
                // `0x4b4049` halves its `+0x48` colour and scales nothing; its
                // halo is `moonflare.bmp` plus the recovered `sunflare`/`flares`
                // chain, both drawn by the sky shader.
                let shine = crate::sky_celestial::glow_texture_factor(
                    state.night_strength,
                    state.night_flag,
                );
                let shine = (shine / 5.).clamp(0., 1.);
                (
                    [fade(true), state.sun_elevation, state.azimuth, shine],
                    [fade(false), state.moon_elevation, state.azimuth, 0.],
                )
            }
            None => ([0.; 4], [0.; 4]),
        };
        // The frame snapshot keeps the legacy single-disc summary for the
        // capture tests; the sky itself now consumes the per-object values above.
        let celestial = crate::client_sun::sky_object_direction(camera.time_of_day, authored)
            .unwrap_or([0., -1., 0.])
            .map(|x| -x);
        let celestial_alpha = if camera.celestial_discs {
            self.celestial_visibility.alpha(camera.time_of_day)
        } else {
            0.
        };
        // P5.07: the native sky driver (`0x4203f4..0x420807`) returns while a
        // swap is in flight and otherwise installs the day or night triple for
        // the clock phase. The viewer's phase is the model day/night factor the
        // fog channels and the celestial clock already use, so a time-slider
        // move and a region change reach the sky through the same clock. `drive`
        // only issues a swap; `step` is the native once-per-frame tick
        // (`0x79a040`), and nothing else in the frame may call either.
        let phase = crate::environment::night_factor(camera.time_of_day).clamp(0., 1.);
        // The byte read at `0x4204db`. The client derives it from the sky clock,
        // and its two roles (pick the branch, choose the pre-swap) only change
        // *which* of the two counted swaps runs, so the viewer keys it off the
        // same clock phase the driver reads. The authored flag word at
        // `0x420992` gates disc visibility and is NOT used here: nothing in the
        // driver tests it, and every region box carries one constant word.
        let day = crate::environment::daylight(camera.time_of_day) >= 0.5;
        crate::sky_transition::drive(
            &mut self.sky_transition,
            phase,
            day,
            crate::sky_transition::DAY_CLOCK_MS,
        );
        // A native fade is minutes long (up to half a game day), so it is
        // replayed on elapsed time, not once per rendered frame: `0x8f14bc` says
        // one tick is 1/30 s and `0x79a040` is the object's per-frame update.
        self.sky_transition
            .step_ms(camera.logic_delta_ms, &mut self.sky_tick_residual);
        // The same tick rebuilds `A3DSky`'s stage-0 texture matrix (`0x79a0e0`
        // driven by `0x79a040`): both accumulators of the descriptor at `+0x4cc`
        // advance by `rate / 30` per 30 Hz tick, so at an arbitrary frame rate
        // the slide is `rate` per second. The descriptor's angle slot is zero,
        // so there is no rotation to replay. `A3DSky::Render` (`0x799a40`) hangs
        // the matrix on texture stage 0, which is the ceiling only; the curtain
        // inherits the identity stage-1 matrix and keeps its authored UVs.
        let drift_step =
            crate::sky_gpu::SKY_DRIFT_RATE * (camera.logic_delta_ms.max(0) as f32 / 1000.);
        self.sky_drift[0] += drift_step;
        self.sky_drift[1] += drift_step;
        // World-tab override: publish one pinned `sky.lst` row. The machine
        // above still advances underneath, so returning to `Auto` resumes the
        // client's own ladder instead of snapping to a stale set, but nothing it
        // requests can reach the shader while a row is pinned. `Auto` is
        // `0x4203f4`; the pinned row draws with no incoming set, so it never
        // fades.
        let sets = camera
            .sky_override
            .sets()
            .unwrap_or_else(|| crate::sky_transition::frame_sets(&self.sky_transition));
        // P5.08: one snapshot, two uploads. The reflected buffer receives the
        // same hour, sets, blend, celestial direction and alpha; only the ray
        // basis differs, so the sky cannot disagree between views. `view_sets`
        // is the documented gate: a view can only read the snapshot, never
        // re-derive the fade (`0x7cca50` and the reflection target both draw the
        // same sky object).
        let main_sets = crate::sky_transition::view_sets(sets, Pass::Main.is_secondary());
        let reflected_sets =
            crate::sky_transition::view_sets(sets, Pass::Reflection.is_secondary());
        // One authored sky set covers both phases, so the dusk/night darkening is
        // the recovered regional light colour instead of a second texture set. It
        // never falls below the region's ambient level, and the recovered switch
        // weight drives it too, so a region without a lighting record still gets a
        // night sky.
        let night_weight = crate::sky_time::night_weight(camera.time_of_day).unwrap_or(0.);
        let sky_light = region_light
            .map(|l| {
                [
                    l.ambient[0].max(l.diffuse[0]),
                    l.ambient[1].max(l.diffuse[1]),
                    l.ambient[2].max(l.diffuse[2]),
                ]
            })
            .unwrap_or([1.; 3]);
        let shade = 1.0 - 0.72 * night_weight.clamp(0.0, 1.0);
        let tint = [
            sky_light[0] * shade,
            sky_light[1] * shade,
            sky_light[2] * shade,
        ];
        let frame = crate::sky_gpu::SkyFrame {
            hour: camera.time_of_day,
            night_weight,
            sun: sky_sun,
            moon: sky_moon,
            // The 38.16-72.5 degree band has no native mesh; the client covers it
            // with something drawn at 0x799f88 that this build does not, so the
            // viewer blends the frame's atmospheric fog into the cap's own rim
            // colour across that band.
            background: camera.air_fog.color,
            fog_enabled: camera.atmospheric_fog,
            tint,
            disc_brightness: if camera.celestial_discs {
                camera.celestial_brightness
            } else {
                0.
            },
            drift: self.sky_drift,
        };
        self.last_sky_frame = Some((frame, main_sets));
        self.sky
            .update(&self.queue, direction, w, h, frame, main_sets, false);
        if camera.water_reflections {
            self.sky
                .update(&self.queue, direction, w, h, frame, reflected_sets, true);
        }
        // Use the actual uploaded window. The native window shifts at map
        // edges; recomputing a clamped camera square discarded the wrong area.
        let win = self.lod.window;
        let x0 = (win.x0 * TILE).min(self.world_width - 1);
        let x1 = (win.x1 * TILE).min(self.world_width - 1);
        let y0 = (win.y0 * TILE).min(self.world_height - 1);
        let y1 = (win.y1 * TILE).min(self.world_height - 1);
        let bounds = [
            (x0 as f32 - self.world_width as f32 * 0.5) * self.world_spacing,
            (x1 as f32 - self.world_width as f32 * 0.5) * self.world_spacing,
            (self.world_height as f32 * 0.5 - y1 as f32) * self.world_spacing,
            (self.world_height as f32 * 0.5 - y0 as f32) * self.world_spacing,
        ];
        // Preview only: the client scalar modulates the old sampled-motion
        // blend; it is not the DLL's live leaf-rocking implementation.
        static TREE_WIND: std::sync::OnceLock<crate::tree_wind::ClientWind> =
            std::sync::OnceLock::new();
        let tree_blend = crate::tree_wind::preview_blend(
            TREE_WIND.get_or_init(crate::tree_wind::ClientWind::new),
            elapsed,
            camera.tree_wind_strength,
            camera.client_tree_wind_preview,
        );
        let tree_bounds = [camera.pos.x, camera.pos.z, tree_blend, elapsed];
        let (region_ambient, region_diffuse, mut region_direction) = camera.region_uniform();
        if self.raywatcher_overrides.suppress_baked_shadows {
            region_direction = [
                tracked_dir.x,
                tracked_dir.y,
                tracked_dir.z,
                region_direction[3],
            ];
        }
        let grass_eye = [
            camera.pos.x,
            camera.pos.y,
            camera.pos.z,
            if camera.grass_distance_fade { 1. } else { 0. },
        ];
        // x is the recovered grass clock (`+0x15c`) for diagnostics, y is the
        // on/off gate the shader tests (`> 0.5`). The client has no user scale:
        // its target is authored data (+0x6c..0x74 = 1.0, -0.5, 0.0). The
        // viewer's amplitude slider therefore scales the published history
        // below instead of pretending to be a native gain.
        let grass_wind = [
            self.grass_wind_state.time(),
            if camera.grass_wind_enabled { 1. } else { 0. },
            if camera.area_grass_lightmaps && !self.raywatcher_overrides.suppress_baked_shadows {
                1.
            } else {
                0.
            },
            0.,
        ];
        let grass_history = self
            .grass_wind_state
            .history_scaled(if camera.grass_wind_enabled {
                camera.grass_wind_amplitude
            } else {
                1.
            });
        // Fit authored outdoor fog to the terrain window used by this frame.
        // The bounds value is always the uploaded LOD window, independent of
        // the optional memory-saving terrain-cutoff setting. Tying fog fitting
        // to that setting made edge-only fog return when cutoff was disabled.
        let mut active_fog = camera.active_fog();
        let fog_window_cap = if camera.underwater_depth <= 0. {
            crate::terrain_cutoff::fog_cap(
                bounds,
                camera.pos.to_array(),
                w as f32 / h.max(1) as f32,
            )
        } else {
            None
        };
        if active_fog.enabled {
            if let Some(cap) = fog_window_cap {
                let [start, end] =
                    crate::terrain_cutoff::fit_fog(active_fog.start, active_fog.end, cap);
                active_fog.start = start;
                active_fog.end = end;
            }
        }
        let (mut fog_range, fog_color) = (active_fog.range(), active_fog.color4());
        // Uniform fog_range.w is the terrain day/night factor; the shader reads
        // it instead of overloading sun.w (the lightmap-availability flag).
        fog_range[3] = camera.terrain_day_night;
        let active_fog_range = active_fog.range();
        let active_fog_color = active_fog.color4();
        let clip = [
            0.,
            0.,
            1., // horizontal projection flip reverses winding
            if camera.model_backface_culling {
                0.
            } else {
                1.
            },
        ];
        let snapshot = FrameSnapshot {
            elapsed,
            elapsed64,
            logic_delta_ms: camera.logic_delta_ms,
            direction,
            daylight,
            twilight,
            sun,
            light,
            bounds,
            tree_bounds,
            region_ambient,
            region_diffuse,
            region_direction,
            grass_eye,
            grass_wind,
            grass_history,
            fog_range,
            fog_color,
            active_fog_range,
            active_fog_color,
            clip,
            glow_parameters,
            celestial_alpha,
            authored,
            celestial,
            time_advances: 1,
            light_publications: 1,
            overrides: self.raywatcher_overrides,
            pbr_pt_pos: self.raywatcher_active_point_lights.first().map_or([0.; 4], |pl| [pl.position.x, pl.position.y, pl.position.z, pl.radius]),
            pbr_pt_col: self.raywatcher_active_point_lights.first().map_or([0.; 4], |pl| [pl.colour.x, pl.colour.y, pl.colour.z, pl.intensity]),
        };
        self.frame = snapshot;
        snapshot
    }
    fn update_mesh(&mut self, mut m: MeshData) -> Result<(), String> {
        if let Some(mut upload) = m.terrain_upload.take() {
            self.terrain_gpu.update_residency(
                &self.device,
                &self.queue,
                &self.uniform,
                &self.reflected_uniform,
                &upload,
            )?;
            upload.materials.release_gpu_source();
        }
        let (terrain_blocks_kept, terrain_blocks_uploaded, spans) = self
            .terrain_gpu
            .update_block_arena(&self.device, &self.queue, &m.terrain_blocks)?;
        self.terrain_gpu
            .update_cull_spans(&self.device, &self.queue, &spans);
        crate::diag!(
            TimingLoad,
            "terrain GPU block arena: {} unchanged slots kept, {} block uploads",
            terrain_blocks_kept,
            terrain_blocks_uploaded
        );
        self.water_run_cache.clear();
        self.grass.update(&self.device, &self.queue, m.grass);
        // A pre-pack source key lets unchanged local scenery bypass atlas
        // allocation, pixel copies and world-space mesh expansion entirely.
        // When it changes, retain the per-page key fallback so partial page
        // overlap still reuses the GPU resources it can.
        let mut kept_pages = 0usize;
        let mut uploaded_pages = 0usize;
        if m.local_scenery_unchanged {
            kept_pages = self.local_pages.len();
        } else {
            let keys = std::mem::take(&mut m.local_page_keys);
            let previous: Vec<crate::world_objects::GpuPage> =
                std::mem::take(&mut self.local_pages);
            let mut reused: HashMap<u64, Vec<crate::world_objects::GpuPage>> = HashMap::new();
            for (key, page) in self.local_page_keys.drain(..).zip(previous) {
                reused.entry(key).or_default().push(page);
            }
            let mut local_pages: Vec<Option<crate::world_objects::GpuPage>> =
                (0..m.local_pages.len()).map(|_| None).collect();
            let mut pending_uploads = Vec::new();
            for (index, (page, &key)) in m.local_pages.into_iter().zip(keys.iter()).enumerate() {
                match reused.get_mut(&key).and_then(|pages| pages.pop()) {
                    Some(page) => {
                        kept_pages += 1;
                        local_pages[index] = Some(page);
                    }
                    None => pending_uploads.push((index, page)),
                }
            }
            // The free-list is shared with the old/new renderer during an in-process
            // swap. Hold it only for this bounded page replacement batch.
            let mut atlas_pool = self
                .local_atlas_pool
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for page in reused.into_values().flatten() {
                atlas_pool.recycle(page);
            }
            for (index, page) in pending_uploads {
                uploaded_pages += 1;
                local_pages[index] = Some(crate::world_objects::GpuPage::upload_reusing(
                    &self.device,
                    &self.queue,
                    &self.shared.layout,
                    &self.shared.sampler,
                    &self.uniform,
                    &self.reflected_uniform,
                    page,
                    &mut atlas_pool,
                ));
            }
            self.local_pages = local_pages
                .into_iter()
                .map(|page| page.expect("every local scenery page was kept or uploaded"))
                .collect();
            self.local_page_keys = keys;
            self.local_page_source_keys = std::mem::take(&mut m.local_page_source_keys);
        }
        self.local_scenery_key = if m.local_scenery_skipped {
            0
        } else {
            m.local_scenery_key
        };
        let grass_atlas_state = if m.grass_atlas_changed {
            "re-uploaded"
        } else {
            "kept"
        };
        crate::diag!(
            TimingLoad,
            "world update: {} scenery pages kept, {} uploaded, pre-pack reuse={}, grass atlas {}",
            kept_pages,
            uploaded_pages,
            m.local_scenery_unchanged,
            grass_atlas_state
        );
        self.write_world_buffers(&m.vertices, &m.indices);
        self.count = m.indices.len() as u32;
        self.center = m.center;
        self.tree_center = m.tree_center;
        self.detail = m.detail;
        self.lod = m.lod;
        self.local_scenery_skipped = m.local_scenery_skipped;
        self.spans = spans;
        self.terrain_end = m.terrain_end;
        self.object_start = m.object_start;
        self.water_start = m.water_start;
        self.water_batches = m.water_batches;
        if m.grass_atlas_changed {
            crate::grass_mips::upload(&self.queue, &self.atlas, &m.atlas, &m.grass_mips, ATLAS);
            self.grass_atlas_key = m.grass_atlas_key;
        }
        Ok(())
    }

    /// Upload the non-terrain geometry, growing its buffers only when needed.
    /// Terrain lives in its separate persistent per-block GPU arena.
    fn write_world_buffers(&mut self, vertices: &[Vertex], indices: &[u32]) {
        let vertex_bytes = std::mem::size_of_val(vertices) as u64;
        let index_bytes = std::mem::size_of_val(indices) as u64;
        if self.vertex_capacity < vertex_bytes {
            self.vertex_capacity =
                world_buffer_capacity(vertices.len(), std::mem::size_of::<Vertex>());
            self.vertex = crate::mem_stats::TrackedGpuBuffer::new(
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("near terrain vertices"),
                    size: self.vertex_capacity,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                crate::mem_stats::Category::Other,
            );
        }
        if self.index_capacity < index_bytes {
            self.index_capacity = world_buffer_capacity(indices.len(), std::mem::size_of::<u32>());
            self.index = crate::mem_stats::TrackedGpuBuffer::new(
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("near terrain indices"),
                    size: self.index_capacity,
                    usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                crate::mem_stats::Category::Other,
            );
        }
        if !vertices.is_empty() {
            self.queue
                .write_buffer(&self.vertex, 0, bytemuck::cast_slice(vertices));
        }
        if !indices.is_empty() {
            self.queue
                .write_buffer(&self.index, 0, bytemuck::cast_slice(indices));
        }
    }
    fn prepare_opaque_culling(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        regular_pipeline: &wgpu::RenderPipeline,
        sdr_pipeline: &wgpu::RenderPipeline,
        world_pages: &[crate::world_objects::GpuPage],
        world_done: bool,
        world_draw_cmds: &mut [crate::world_objects::WorldDrawList;
                 crate::world_objects::WORLD_VIEWS],
        local_pages: &mut [crate::world_objects::GpuPage],
        encoder: &mut wgpu::CommandEncoder,
        pass_kind: Pass,
        frustum: &[[f32; 4]; 6],
        cull_slot: usize,
        reflected: bool,
        hiz: Option<(&crate::hiz::Pyramid, [[f32; 4]; 4])>,
        subpixel: Option<([[f32; 4]; 4], u32, u32)>,
    ) {
        let slot = crate::world_objects::GpuPage::world_view_slot(pass_kind);
        if world_done {
            let list = &mut world_draw_cmds[slot];
            crate::world_objects::GpuPage::prepare_world_culled(
                device, queue, encoder, list, frustum, false, cull_slot, hiz, subpixel,
            );
            crate::world_objects::GpuPage::prepare_world_culled_bundles(
                device,
                format,
                regular_pipeline,
                sdr_pipeline,
                world_pages,
                list,
                frustum,
                false,
                reflected,
            );
            // No SDR commands means no SDR output preparation, bind group or
            // compute dispatch; the draw path has the same early-out.
            if list.any_sdr {
                crate::world_objects::GpuPage::prepare_world_culled(
                    device, queue, encoder, list, frustum, true, cull_slot, hiz, subpixel,
                );
                crate::world_objects::GpuPage::prepare_world_culled_bundles(
                    device,
                    format,
                    regular_pipeline,
                    sdr_pipeline,
                    world_pages,
                    list,
                    frustum,
                    true,
                    reflected,
                );
            }
        } else {
            for page in local_pages {
                page.prepare_selected_culled(device, pass_kind, frustum, false);
                page.prepare_selected_culled_bundles(
                    device,
                    format,
                    regular_pipeline,
                    sdr_pipeline,
                    pass_kind,
                    frustum,
                    false,
                    reflected,
                );
                if page.has_sdr() {
                    page.prepare_selected_culled(device, pass_kind, frustum, true);
                    page.prepare_selected_culled_bundles(
                        device,
                        format,
                        regular_pipeline,
                        sdr_pipeline,
                        pass_kind,
                        frustum,
                        true,
                        reflected,
                    );
                }
            }
        }
    }

    fn draw_opaque(
        &self,
        e: &mut wgpu::CommandEncoder,
        label: &str,
        view: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        bind: &wgpu::BindGroup,
        reflected: bool,
        sky_reflected: bool,
        pass_kind: Pass,
        view_runs: ViewRuns,
        terrain_depth_source: Option<&wgpu::Texture>,
        clear_color: Option<wgpu::Color>,
        frustum: &[[f32; 4]; 6],
        // The water's extra views are read only by the water surface, inside
        // `water_view_scissor`'s rectangle. `None` draws the whole attachment.
        scissor: Option<[u32; 4]>,
        distance_cull: Option<([f32; 3], f32)>,
    ) {
        let mut p = e.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear_color.unwrap_or(wgpu::Color {
                        r: 0.18,
                        g: 0.32,
                        b: 0.48,
                        a: 1.,
                    })),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let Some([x, y, w, h]) = scissor {
            p.set_scissor_rect(x, y, w, h);
        }
        if clear_color.is_none() {
            // The water shader samples the reflected background at displaced
            // screen UVs, all inside the water scissor rectangle, so the sky
            // shares that scissor with the world geometry instead of shading
            // the whole target for nobody.
            self.sky.draw(&mut p, sky_reflected);
        }
        // Each pass submits only the blocks its own matrix keeps (`block+0x74`);
        // the caller has queued the matching records for this submit.
        let (runs, far_runs) = match view_runs {
            ViewRuns::Full => (Some(self.full_terrain_runs.as_slice()), None),
            ViewRuns::Main => (
                Some(self.terrain_runs.as_slice()),
                Some(self.far_terrain_runs.as_slice()),
            ),
            ViewRuns::Water => (
                Some(self.water_terrain_runs.as_slice()),
                Some(self.water_far_terrain_runs.as_slice()),
            ),
            ViewRuns::Reflected => (
                Some(self.reflected_terrain_runs.as_slice()),
                Some(self.reflected_far_runs.as_slice()),
            ),
            ViewRuns::Map => (
                Some(self.map_terrain_runs.as_slice()),
                Some(self.map_far_runs.as_slice()),
            ),
        };
        self.terrain_gpu.draw(&mut p, reflected, runs, far_runs);
        drop(p);
        if let Some(source) = terrain_depth_source {
            self.water.copy_terrain_depth(e, source);
        }
        let mut p = e.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("opaque scenery after terrain"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let Some([x, y, w, h]) = scissor {
            p.set_scissor_rect(x, y, w, h);
        }
        if !ui_test() && !skip_trees_test() {
            self.far_trees.draw(&mut p, reflected);
        }
        self.grass
            .draw(&mut p, bind, Some(&self.terrain_gpu.grass_light_bind));
        p.set_pipeline(&self.shared.scenery_pipeline);
        p.set_bind_group(0, bind, &[]);
        p.set_vertex_buffer(0, self.vertex.slice(..));
        p.set_index_buffer(self.index.slice(..), wgpu::IndexFormat::Uint32);
        let local_end = if self.world_done {
            self.object_start
        } else {
            self.water_start
        };
        p.draw_indexed(self.terrain_end..local_end, 0, 0..1);
        if !self.world_done {
            for page in &self.local_pages {
                page.draw_selected_culled(&mut p, reflected, pass_kind, frustum, false, true);
            }
        }
        // Do not submit world pages on top of the same locally streamed
        // ornaments while preload is in progress: the coplanar duplicates
        // caused depth flicker. Switch atomically only after all pages arrive.
        if self.world_done {
            // The view's commands were folded once when the world finished
            // loading: its placements are frozen, so nothing here is per-frame
            // work beyond the page binds and the draws themselves.
            let slot = crate::world_objects::GpuPage::world_view_slot(pass_kind);
            crate::world_objects::GpuPage::draw_world_culled(
                &self.world_pages,
                &self.world_draw_cmds[slot],
                &mut p,
                reflected,
                frustum,
                false,
                true,
                distance_cull,
            );
        }
        // The `.sdr.` water/lava curtains draw in their own blended pass over
        // the finished scene: `fs_sdr` keeps only kind 2.02/2.12 and drops
        // every other fragment, so replaying the same ranges is free, and the
        // `fs` entry dropped those kinds in the pass above so the sheet is
        // never drawn twice. Order is terrain/streamed, then pages, exactly as
        // the unblended pass above — the sheet blends over the whole world
        // once, the client's visible result for a curtain.
        let has_local_sdr = self.terrain_end < local_end;
        let has_page_sdr = if self.world_done {
            let slot = crate::world_objects::GpuPage::world_view_slot(pass_kind);
            self.world_draw_cmds[slot].any_sdr
        } else {
            self.local_pages.iter().any(|page| page.has_sdr())
        };
        if has_local_sdr || has_page_sdr {
            p.set_pipeline(&self.shared.sdr_blend_pipeline);
            if has_local_sdr {
                p.set_bind_group(0, bind, &[]);
                p.set_vertex_buffer(0, self.vertex.slice(..));
                p.set_index_buffer(self.index.slice(..), wgpu::IndexFormat::Uint32);
                p.draw_indexed(self.terrain_end..local_end, 0, 0..1);
            }
            if has_page_sdr {
                if !self.world_done {
                    for page in &self.local_pages {
                        page.draw_selected_culled(
                            &mut p, reflected, pass_kind, frustum, true, true,
                        );
                    }
                } else {
                    let slot = crate::world_objects::GpuPage::world_view_slot(pass_kind);
                    crate::world_objects::GpuPage::draw_world_culled(
                        &self.world_pages,
                        &self.world_draw_cmds[slot],
                        &mut p,
                        reflected,
                        frustum,
                        true,
                        true,
                        distance_cull,
                    );
                }
            }
        }
    }
    fn draw_models(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        uniform: &Uniform,
        camera: &Camera,
        view: Pass,
        advance: bool,
        frustum: &[[f32; 4]; 6],
        // The unjittered view-projection, so a sheet's published motion is the
        // camera's real motion and not the sub-pixel jitter of the frame.
        unjittered_vp: Mat4,
    ) {
        // WaterEffect 0 (shipped default) hides EC models and home ornaments
        // in reflection/refraction (0x5b2015, 0x5b2336). RenderContext carries
        // the recovered level-2 / underwater class gates; per-placement flags
        // are applied by world_objects::GpuPage::draw_selected.
        let context = RenderContext::new(NATIVE_DEFAULT_WATER_EFFECT, camera.underwater_depth > 0.);
        if !allows_class_with_context(view, ModelClass::EcModel, context) {
            return;
        }
        // Effects outside this radius are unloaded and publish no lights. The
        // radius is in ECWLD blocks, using the scene's authored block size.
        let world_radius = self.detail.radius.max(1) as f32 * self.model_scene.block_size.max(1.);
        if let Some(light) = camera.regional_light {
            self.retained_regional_light = Some(light);
        }
        let light = camera.regional_light.or(self.retained_regional_light);
        let resident_bounds = self.resident_bounds();
        if let Some(models) = &mut self.models {
            models.set_view_center(camera.pos.x, camera.pos.z, world_radius);
            models.set_resident_bounds(resident_bounds);
            models.set_effects_enabled(camera.world_effects);
            models.set_effect_distance(camera.effect_distance);
            models.set_show_all_effects(camera.show_all_effects);
        }
        // The effects the map authored are not a lighting feature and must not
        // wait for an environment record. `environments.lighting` returns None
        // whenever no region matches the eye — an area with no EC-BSD row, or one
        // the selector has not resolved yet — and nesting the whole model and
        // effect pass behind it meant such a map played no water, fire, mist or
        // glow at all. Lighting falls back to the neutral frame below; the
        // geometry always runs.
        let (Some(models), light) = (&mut self.models, light) else {
            return;
        };
        {
            // Reuse the root logic tick used by regions and the glow presenter.
            // A fresh wall-time sample here both bypassed the 250ms cap and
            // included all asset-loading time on the first receiving-model draw.
            // Water passes reuse the sampled pose; never tick again per view.
            let delta = if advance { camera.logic_delta_ms } else { 0 };
            let frame = receiving_model_frame(uniform, camera, light);
            // Deferred single-submit frames keep each pass's effect constants in
            // its own ring slot so a later pass cannot overwrite an earlier one.
            let view_slot = match view {
                Pass::Main => 0,
                Pass::Reflection => 1,
                Pass::Refraction => 2,
                _ => 3,
            };
            models.set_frustum(Some(*frustum));
            // The advancing main view has supplied the union of every active
            // mirror/refraction frustum. Hook parents remain exempt in World.
            models.set_pose_culling(true);
            models.set_keep_unbounded(crate::objects::unbounded_textures());
            let mut update_timing = models.update_pass_gpu(
                &self.device,
                &self.queue,
                encoder,
                frame,
                camera.pos.to_array(),
                &self.model_lights,
                crate::environment::night_factor(camera.time_of_day),
                delta,
                advance,
                view_slot,
            );
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("world receiving-model pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let model_render_started = Instant::now();
            // In the main view, defer blended GFX effects until after the water
            // surface has rendered and written depth so opaque water never
            // overwrites effects visible in front of or above it.
            if matches!(view, Pass::Main) {
                models.draw_models_only(&mut pass);
            } else {
                models.draw(&mut pass);
            }
            update_timing.model_render_pass_encode_ms =
                model_render_started.elapsed().as_secs_f64() * 1000.0;
            crate::diag!(
                TimingFrame,
                "models {:?}: pose advance {:.3} ms ({} owners, {} workers); effect simulation {:.3} ms ({} owners, {} workers, {} quads); effect upload {:.3} ms; per-model prep {:.3} ms; staged uploads {:.3} ms; skin compute record {:.3} ms; model render encode {:.3} ms; model update/visibility encode {:.3} ms",
                view,
                update_timing.pose_advance_ms,
                update_timing.pose_owners_visited,
                update_timing.pose_workers_used,
                update_timing.effect_simulation_ms,
                update_timing.effect_owners_advanced,
                update_timing.effect_workers_used,
                update_timing.effect_quads_produced,
                update_timing.effect_upload_ms,
                update_timing.model_prepare_ms,
                update_timing.model_staged_upload_ms,
                update_timing.model_skin_compute_record_ms,
                update_timing.model_render_pass_encode_ms,
                update_timing.model_draw_encode_ms
            );
        }
    }

    /// Render main-view blended GFX effects and their motion vectors *after*
    /// water planes and shore foam have drawn, so water never overwrites
    /// effects in front of or above it while underwater effects remain occluded
    /// by the water depth buffer.
    fn draw_main_effects(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        target_raw: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        unjittered_vp: Mat4,
    ) {
        let Some(models) = &mut self.models else {
            return;
        };
        if !models.effects_enabled() || models.effect_quad_count() == 0 {
            return;
        }
        models.restore_main_effect_frame(&self.queue);
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("world GFX effects (post-water)"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_raw,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            models.draw_effects(&mut pass);
        }
        let size = self.object_mv.size();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("world effect sheet motion"),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: &self.object_mv_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: &self.object_coverage_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                }),
            ],
            // Tested, never written: a sheet behind a wall or water claims nothing.
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        models.draw_effect_motion(
            &self.queue,
            &mut pass,
            unjittered_vp.to_cols_array_2d(),
            (size.width, size.height),
        );
    }

    /// The host player is not an ornamental EC model: WaterEffect 0 must not
    /// suppress it. Native host-player reflection/refraction uses its feet-based
    /// profession AABB, independently of the world-model class gate above.
    /// Add-on pass. Each module decides for itself whether it appears in this
    /// pass; the host only supplies the frame and the water-visibility gates the
    /// Walker needs. Enabling one add-on never depends on another being on.
    fn draw_addons(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        uniform: &Uniform,
        camera: &Camera,
        view: Pass,
        // Restrict a water view's add-on pass to the rectangle the water reads;
        // `None` draws over the whole target as before.
        scissor: Option<[u32; 4]>,
    ) {
        let walker = match view {
            Pass::Reflection => self
                .modules
                .walker_visible_in_water_pass(uniform.clip[0], true),
            Pass::Refraction => self
                .modules
                .walker_visible_in_water_pass(uniform.clip[0], false),
            _ => self.modules.walker_active(),
        };
        let population = self.modules.populator_active();
        if !walker && !population {
            return;
        }
        if let Some(light) = camera.regional_light {
            self.retained_regional_light = Some(light);
        }
        {
            let light = camera.regional_light.or(self.retained_regional_light);
            let frame = receiving_model_frame(uniform, camera, light);
            // Each view pass owns one constant ring slot; the frame's passes are
            // recorded into deferred encoders and submitted together, so a shared
            // slot would let the last pass's matrix/clip overwrite the others.
            let view_slot = match view {
                Pass::Main => 0,
                Pass::Reflection => 1,
                Pass::Refraction => 2,
                _ => 3,
            };
            if walker {
                self.modules.render_walker(
                    &self.device,
                    &self.queue,
                    self.module_format,
                    encoder,
                    target,
                    depth,
                    frame,
                    view_slot,
                    scissor,
                );
            }
            if population && matches!(view, Pass::Main) {
                self.modules.render_population(
                    &self.device,
                    &self.queue,
                    self.module_format,
                    encoder,
                    target,
                    depth,
                    frame,
                );
            }
        }
    }

    /// Rasterise moving actor triangles (Walker + Populator) into the shared
    /// object-motion attachments. Runs after the add-on pass in the main view.
    fn record_actor_motion(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        camera: &Camera,
        w: u32,
        h: u32,
        unjittered_vp: Mat4,
    ) {
        self.actor_motion_active = false;
        if !self.motion_consumers_active {
            return;
        }
        self.actor_motion_vertices.clear();
        if self.modules.walker_active() {
            let motion = self.modules.walker_actor_motion();
            self.actor_motion_vertices.extend_from_slice(motion);
        }
        if self.modules.populator_active() {
            let motion = self.modules.populator_actor_motion();
            self.actor_motion_vertices.extend_from_slice(motion);
        }
        let cur_vp = unjittered_vp.to_cols_array_2d();
        if self.actor_motion_vertices.is_empty() {
            if let Some(gpu) = self.actor_motion.as_mut() {
                gpu.prev_vp = Some(cur_vp);
            }
            return;
        }
        if self.actor_motion.is_none() {
            let device = self.device.clone();
            let queue = self.queue.clone();
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("actor motion shader"),
                source: wgpu::ShaderSource::Wgsl(ACTOR_MOTION_SHADER.into()),
            });
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("actor motion layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
            let uniform = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("actor motion params"),
                size: std::mem::size_of::<ActorMotionParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("actor motion bind"),
                layout: &layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                }],
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("actor motion pipeline layout"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            let attributes = [
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 12,
                    shader_location: 1,
                },
            ];
            let targets = [
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rg16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::R8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
            ];
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("actor motion pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs"),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: 24,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &attributes,
                    })],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs"),
                    targets: &targets,
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            });
            queue.write_buffer(
                &uniform,
                0,
                bytemuck::bytes_of(&ActorMotionParams {
                    cur_vp,
                    prev_vp: cur_vp,
                    mv_size: [w as f32, h as f32, 0., 0.],
                }),
            );
            self.actor_motion = Some(ActorMotionGpu {
                pipeline,
                bind,
                uniform,
                vertex: None,
                vertex_capacity: 0,
                prev_vp: None,
            });
        }
        let device = self.device.clone();
        let queue = self.queue.clone();
        let Some(gpu) = self.actor_motion.as_mut() else {
            return;
        };
        let previous = gpu.prev_vp.unwrap_or(cur_vp);
        gpu.prev_vp = Some(cur_vp);
        queue.write_buffer(
            &gpu.uniform,
            0,
            bytemuck::bytes_of(&ActorMotionParams {
                cur_vp,
                prev_vp: previous,
                mv_size: [w as f32, h as f32, 0., 0.],
            }),
        );
        let count = self.actor_motion_vertices.len();
        if gpu.vertex_capacity < count || gpu.vertex.is_none() {
            let capacity = count.next_power_of_two().max(1024);
            gpu.vertex = Some(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("actor motion vertices"),
                    contents: bytemuck::cast_slice(&self.actor_motion_vertices),
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                }),
            );
            gpu.vertex_capacity = capacity;
        } else if let Some(vertex) = gpu.vertex.as_ref() {
            queue.write_buffer(vertex, 0, bytemuck::cast_slice(&self.actor_motion_vertices));
        }
        let _ = camera;
        let Some(vertex) = gpu.vertex.as_ref() else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("actor motion pass"),
            color_attachments: &[
                Some(wgpu::RenderPassColorAttachment {
                    view: &self.object_mv_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: &self.object_coverage_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                }),
            ],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&gpu.pipeline);
        pass.set_bind_group(0, &gpu.bind, &[]);
        pass.set_vertex_buffer(0, vertex.slice(..));
        pass.draw(0..count as u32, 0..1);
        self.actor_motion_active = true;
    }

    /// Render the actual loaded terrain and scenery from a north-up orthographic camera.
    /// Water is drawn as its real client grid with a flat color in this map pass.
    fn render_minimap(
        &mut self,
        target: &wgpu::TextureView,
        map_depth: &wgpu::TextureView,
        camera: &Camera,
        range: f32,
        full_world: bool,
    ) {
        let started = Instant::now();
        let matrix = if full_world {
            let w = self.world_width as f32 * self.world_spacing;
            let h = self.world_height as f32 * self.world_spacing;
            ::glam::camera::rh::proj::directx::orthographic(
                w * 0.5,
                -w * 0.5,
                -h * 0.5,
                h * 0.5,
                20000.,
                1.,
            ) * ::glam::camera::rh::view::look_to_mat4(
                Vec3::new(0., 10000., 0.),
                Vec3::NEG_Y,
                Vec3::Z,
            )
        } else {
            minimap_matrix(camera.pos.x, camera.pos.z, range)
        };
        // The minimap is an orthographic window of `range` around the eye, so
        // the same conservative block test the main view uses keeps only the
        // part of the world that can reach a map pixel. The full map shows the
        // whole range by definition and keeps the full index list.
        let mut e = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("minimap"),
            });
        let view_runs = if full_world || range <= 0. {
            self.queue_full_runs();
            ViewRuns::Full
        } else {
            self.queue_map_runs(matrix, &mut e);
            ViewRuns::Map
        };
        let frame = self.frame;
        debug_assert!(
            frame.time_advances > 0,
            "minimap needs a main-frame snapshot"
        );
        let uniform = frame.uniform(
            matrix,
            [0., -1., 0., frame.daylight],
            frame.clip,
            [0.; 4],
            [0.; 4],
            [0., 1., 0., 0.],
        );
        self.queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
        let frustum = crate::world_objects::frustum_planes_from_matrix(matrix.to_cols_array());
        self.far_trees
            .update_resident_frustum(&self.queue, &mut e, frustum);
        Self::prepare_opaque_culling(
            &self.device,
            &self.queue,
            self.shared.format,
            &self.shared.scenery_pipeline,
            &self.shared.sdr_blend_pipeline,
            &self.world_pages,
            self.world_done,
            &mut self.world_draw_cmds,
            &mut self.local_pages,
            &mut e,
            if full_world {
                Pass::FullMap
            } else {
                Pass::Minimap
            },
            &frustum,
            1,
            false,
            None,
            None,
        );
        self.draw_opaque(
            &mut e,
            "minimap top down",
            target,
            map_depth,
            &self.bind,
            false,
            false,
            if full_world {
                Pass::FullMap
            } else {
                Pass::Minimap
            },
            view_runs,
            None,
            None,
            &frustum,
            // The map image is read as a whole, so there is nothing to scissor.
            None,
            None,
        );
        {
            let mut pass = e.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("minimap water grids"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: map_depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.shared.pipeline);
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_vertex_buffer(0, self.vertex.slice(..));
            pass.set_index_buffer(self.index.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(self.water_start..self.count, 0, 0..1);
        }
        self.queue.submit(Some(e.finish()));
        if crate::diagnostics::enabled(crate::diagnostics::Channel::TimingFrame) {
            self.frame_budget.note(STAGE_MINIMAP, started);
            self.frame_budget.passes += 1;
        }
    }
    /// Re-queues the main view's indirect terrain records for the next submit.
    /// Every pass drawn through the main matrix (`Main`, `Fog` and both
    /// refraction passes) submits with these; the water reflection overwrites
    /// the buffer with its mirrored view, so each plane puts them back first.
    fn queue_main_runs(&mut self, matrix: Mat4, encoder: &mut wgpu::CommandEncoder) {
        let gpu_culling = self.terrain_gpu.gpu_culling_enabled();
        self.terrain_gpu.prepare_runs(
            &self.device,
            &self.queue,
            (!gpu_culling).then_some(self.terrain_runs.as_slice()),
            (!gpu_culling).then_some(self.far_terrain_runs.as_slice()),
        );
        self.terrain_gpu
            .prepare_gpu_culled_near(&self.queue, encoder, &self.spans, matrix);
        self.terrain_gpu
            .prepare_gpu_culled_far(&self.queue, encoder, matrix);
    }
    /// Queue every resident near block for the full-world minimap. Arena slots
    /// are sparse by design, so a full draw must still use explicit block ranges.
    fn queue_full_runs(&mut self) {
        self.full_terrain_runs.clear();
        self.full_terrain_runs.extend(
            self.spans
                .iter()
                .filter(|span| span.count > 0)
                .map(|span| (span.start, span.count)),
        );
        self.terrain_gpu.prepare_runs(
            &self.device,
            &self.queue,
            Some(&self.full_terrain_runs),
            None,
        );
    }
    /// Culls both terrain meshes to the top-down map's window and queues those
    /// records. `matrix` is the map's orthographic projection.
    fn queue_map_runs(&mut self, matrix: Mat4, encoder: &mut wgpu::CommandEncoder) {
        let gpu_culling = self.terrain_gpu.gpu_culling_enabled();
        if !gpu_culling {
            crate::terrain_residency::visible_block_runs_into(
                &self.spans,
                matrix,
                &mut self.map_terrain_runs,
            );
        }
        if !gpu_culling {
            self.terrain_gpu
                .visible_far_runs_into(matrix, &mut self.map_far_runs);
        } else {
            self.map_far_runs.clear();
        }
        self.terrain_gpu.prepare_runs(
            &self.device,
            &self.queue,
            (!gpu_culling).then_some(self.map_terrain_runs.as_slice()),
            (!gpu_culling).then_some(self.map_far_runs.as_slice()),
        );
        self.terrain_gpu
            .prepare_gpu_culled_near(&self.queue, encoder, &self.spans, matrix);
        self.terrain_gpu
            .prepare_gpu_culled_far(&self.queue, encoder, matrix);
    }
    /// Queue only the terrain blocks the water surface can sample. This
    /// prevents water's small scissor rectangle from still submitting the
    /// entire main-view terrain set.
    fn queue_water_main_runs(
        &mut self,
        matrix: Mat4,
        extent: (u32, u32),
        scissor: Option<[u32; 4]>,
        cache_index: usize,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        let rect = water_scissor_ndc_rect(extent, scissor);
        let key = (matrix.to_cols_array(), rect);
        if self.water_run_cache.len() <= cache_index {
            self.water_run_cache
                .resize_with(cache_index + 1, WaterRunCache::default);
        }
        let cache = &mut self.water_run_cache[cache_index];
        if cache.key != Some(key) {
            if let Some(rect) = rect {
                crate::terrain_residency::visible_block_runs_rect_into(
                    &self.spans,
                    matrix,
                    rect,
                    &mut cache.near,
                );
                self.terrain_gpu
                    .visible_far_runs_rect_into(matrix, rect, &mut cache.far);
            } else {
                crate::terrain_residency::visible_block_runs_into(
                    &self.spans,
                    matrix,
                    &mut cache.near,
                );
                self.terrain_gpu
                    .visible_far_runs_into(matrix, &mut cache.far);
            }
            cache.key = Some(key);
        }
        self.water_terrain_runs.clone_from(&cache.near);
        self.water_far_terrain_runs.clone_from(&cache.far);
        if self.terrain_gpu.gpu_culling_enabled() {
            // Re-run GPU culling on the refraction encoder so near_args and
            // far_args are written in command-buffer order rather than via
            // queue.write_buffer (which runs before the whole frame submit).
            let culling_matrix = rect
                .map(|rect| scissor_crop_matrix(rect) * matrix)
                .unwrap_or(matrix);
            self.terrain_gpu.prepare_gpu_culled_near(
                &self.queue,
                encoder,
                &self.spans,
                culling_matrix,
            );
            self.terrain_gpu
                .prepare_gpu_culled_far(&self.queue, encoder, culling_matrix);
        } else {
            self.terrain_gpu.prepare_runs(
                &self.device,
                &self.queue,
                Some(&self.water_terrain_runs),
                Some(&self.water_far_terrain_runs),
            );
        }
    }

    /// Culls both terrain meshes for the water reflection's mirrored view
    /// (`matrix * flip`) and queues those records. The symmetry plane is the
    /// water height, so this runs once per reflected submit.
    fn queue_reflected_runs(
        &mut self,
        matrix: Mat4,
        extent: (u32, u32),
        scissor: Option<[u32; 4]>,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        let rect = water_scissor_ndc_rect(extent, scissor);
        let culling_matrix = rect
            .map(|rect| scissor_crop_matrix(rect) * matrix)
            .unwrap_or(matrix);
        let gpu_culling = self.terrain_gpu.gpu_culling_enabled();
        if !gpu_culling {
            if let Some(rect) = rect {
                crate::terrain_residency::visible_block_runs_rect_into(
                    &self.spans,
                    matrix,
                    rect,
                    &mut self.reflected_terrain_runs,
                );
                self.terrain_gpu.visible_far_runs_rect_into(
                    matrix,
                    rect,
                    &mut self.reflected_far_runs,
                );
            } else {
                crate::terrain_residency::visible_block_runs_into(
                    &self.spans,
                    matrix,
                    &mut self.reflected_terrain_runs,
                );
                self.terrain_gpu
                    .visible_far_runs_into(matrix, &mut self.reflected_far_runs);
            }
        } else {
            self.reflected_far_runs.clear();
        }
        self.terrain_gpu.prepare_runs(
            &self.device,
            &self.queue,
            (!gpu_culling).then_some(self.reflected_terrain_runs.as_slice()),
            (!gpu_culling).then_some(self.reflected_far_runs.as_slice()),
        );
        self.terrain_gpu
            .prepare_gpu_culled_near(&self.queue, encoder, &self.spans, culling_matrix);
        self.terrain_gpu
            .prepare_gpu_culled_far(&self.queue, encoder, culling_matrix);
    }
    /// Compile Raywatcher's device-specific pipelines off the render thread as
    /// soon as the viewer starts rendering, not when the user first enables the
    /// module. The shader SPIR-V cache removes front-end compilation; retaining
    /// this bundle also removes lazy native pipeline creation from the enable path.
    fn prewarm_raywatcher_pipelines(&mut self) {
        // The device-lifetime cache outlives each map-specific Renderer. If a
        // world swap happened while prewarm was running, the replacement
        // Renderer can immediately adopt the bundle instead of compiling again.
        if self.raywatcher_pipelines.is_none() && self.raywatcher_pipelines_init.is_none() {
            self.raywatcher_pipelines = self
                .shared
                .raywatcher_pipelines
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone();
            if self.raywatcher_pipelines.is_some() {
                eprintln!(
                    "[Raywatcher] reusing device-lifetime pipeline bundle from the previous world renderer"
                );
            }
        }
        if self.raywatcher_pipelines.is_some() {
            if self.modules.raywatcher().settings().mode.enabled() {
                self.modules
                    .raywatcher_mut()
                    .set_init_progress(Some((0.35, "Raywatcher GPU pipelines are ready".into())));
            }
            return;
        }
        if self.raywatcher_pipelines_init_failed {
            return;
        }
        if self.raywatcher_pipelines_init.is_none()
            && self
                .shared
                .raywatcher_pipelines_initializing
                .compare_exchange(
                    false,
                    true,
                    std::sync::atomic::Ordering::AcqRel,
                    std::sync::atomic::Ordering::Acquire,
                )
                .is_ok()
        {
            if self.modules.raywatcher().settings().mode.enabled() {
                self.modules.raywatcher_mut().set_init_progress(Some((
                    0.15,
                    "Compiling Raywatcher GPU pipelines in the background".into(),
                )));
            }
            let worker_device = std::sync::Arc::clone(&self.device);
            let worker_shared = std::sync::Arc::clone(&self.shared);
            let (tx, rx) = std::sync::mpsc::channel();
            let spawn = std::thread::Builder::new()
                .name("pwe-raywatcher-pipeline-prewarm".to_string())
                .spawn(move || {
                    eprintln!("[Raywatcher] starting background pipeline prewarm");
                    let started = std::time::Instant::now();
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        std::sync::Arc::new(crate::modules::raywatcher::gpu::Pipelines::new(
                            &worker_device,
                        ))
                    }))
                    .map_err(|payload| {
                        let detail = payload
                            .downcast_ref::<&str>()
                            .copied()
                            .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                            .unwrap_or("unknown panic");
                        format!("Raywatcher pipeline prewarm panicked: {detail}")
                    });
                    if let Ok(pipelines) = &result {
                        *worker_shared
                            .raywatcher_pipelines
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner()) =
                            Some(std::sync::Arc::clone(pipelines));
                    }
                    worker_shared
                        .raywatcher_pipelines_initializing
                        .store(false, std::sync::atomic::Ordering::Release);
                    eprintln!(
                        "[Raywatcher] background pipeline prewarm took {:.2}s (success={})",
                        started.elapsed().as_secs_f32(),
                        result.is_ok()
                    );
                    if tx.send(result).is_err() {
                        eprintln!(
                            "[Raywatcher] pipeline prewarm receiver was dropped; shared cache remains available"
                        );
                    }
                });
            match spawn {
                Ok(_) => self.raywatcher_pipelines_init = Some(rx),
                Err(error) => {
                    self.shared
                        .raywatcher_pipelines_initializing
                        .store(false, std::sync::atomic::Ordering::Release);
                    self.raywatcher_pipelines_init_failed = true;
                    self.modules
                        .raywatcher_mut()
                        .set_gpu_init_error(Some(format!(
                            "Could not start Raywatcher pipeline prewarm: {error}"
                        )));
                    eprintln!("[Raywatcher] could not start pipeline prewarm ({error})");
                }
            }
        }
        match self
            .raywatcher_pipelines_init
            .as_ref()
            .map(|rx| rx.try_recv())
        {
            Some(Ok(Ok(pipelines))) => {
                self.raywatcher_pipelines = Some(std::sync::Arc::clone(&pipelines));
                *self
                    .shared
                    .raywatcher_pipelines
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(pipelines);
                self.raywatcher_pipelines_init = None;
                eprintln!("[Raywatcher] device-lifetime pipeline bundle is ready for reuse");
                if self.modules.raywatcher().settings().mode.enabled() {
                    self.modules.raywatcher_mut().set_init_progress(Some((
                        0.35,
                        "GPU pipelines ready; waiting for the ray scene".into(),
                    )));
                }
            }
            Some(Ok(Err(error))) => {
                self.raywatcher_pipelines_init = None;
                self.raywatcher_pipelines_init_failed = true;
                self.modules
                    .raywatcher_mut()
                    .set_gpu_init_error(Some(error.clone()));
                self.modules
                    .raywatcher_mut()
                    .set_hardware_initializing(false);
                eprintln!("[Raywatcher] {error}");
            }
            Some(Err(std::sync::mpsc::TryRecvError::Disconnected)) => {
                self.raywatcher_pipelines_init = None;
                self.raywatcher_pipelines_init_failed = true;
                self.modules.raywatcher_mut().set_gpu_init_error(Some(
                    "Raywatcher pipeline prewarm worker disconnected without a result".into(),
                ));
                self.modules
                    .raywatcher_mut()
                    .set_hardware_initializing(false);
            }
            Some(Err(std::sync::mpsc::TryRecvError::Empty)) | None => {
                // Pipeline prewarming starts before the user enables Raywatcher.
                // If Hardware is selected while that shared worker is already
                // running, the start-only progress update above happened while
                // the module was Off. Re-publish the pending stage every frame
                // so the settings tab catches up regardless of enable timing.
                if self.modules.raywatcher().settings().mode.enabled()
                    && self.raywatcher_pipelines.is_none()
                    && self
                        .shared
                        .raywatcher_pipelines_initializing
                        .load(std::sync::atomic::Ordering::Acquire)
                {
                    self.modules.raywatcher_mut().set_init_progress(Some((
                        0.15,
                        "Compiling Raywatcher GPU pipelines in the background (shared device prewarm)…"
                            .into(),
                    )));
                }
            }
        }
    }

    /// Decide this frame's ray traces and tell the raster pass which original
    /// effects to leave off.
    ///
    /// Called *before* the world pass: an effect the module replaces must not
    /// draw at all, and the decision has to exist by then. The trace itself runs
    /// afterwards (see [`Self::raywatcher_record`]) because it consumes the
    /// motion vectors and depth the world pass writes.
    fn raywatcher_plan(
        &mut self,
        render_extent: (u32, u32),
        reset_history: bool,
    ) -> crate::modules::raywatcher::frame::RasterOverrides {
        use crate::modules::raywatcher::frame::RasterOverrides;
        self.prewarm_raywatcher_pipelines();
        let (availability, sdk_probe_pending) = {
            // The providers are probed from the DLLs that are present, not by
            // creating a context: a context is created on the first traced
            // frame, and the tab has to be right before then.
            let (dlss, fsr) = crate::modules::raywatcher::reconstruct::probe_offline(
                self.modules.raywatcher().sdk_dir(),
                cfg!(windows),
            );
            (
                (dlss.available, fsr.available),
                dlss.note == "Checking SDK files in background...",
            )
        };
        // Probe DXR Tier 1.1 once per session, but never call the native
        // driver/COM capability path on the render thread. A slow driver check
        // must not freeze the window when Raywatcher first becomes available.
        if self.raywatcher_hw_probe.is_none() && self.raywatcher_hw_probe_init.is_none() {
            let worker_device = std::sync::Arc::clone(&self.device);
            let (tx, rx) = std::sync::mpsc::channel();
            match std::thread::Builder::new()
                .name("pwe-raywatcher-dxr-probe".to_string())
                .spawn(move || {
                    let result = crate::modules::raywatcher::dxr::probe_hardware_rt(&worker_device);
                    if tx.send(result).is_err() {
                        eprintln!("[Raywatcher] result receiver disconnected before background work completed");
                    }
                }) {
                Ok(_) => self.raywatcher_hw_probe_init = Some(rx),
                Err(err) => {
                    self.raywatcher_hw_probe = Some((
                        false,
                        Some(format!("Could not start DXR capability probe ({err})")),
                    ));
                }
            }
        }
        if self.raywatcher_hw_probe.is_none() {
            match self
                .raywatcher_hw_probe_init
                .as_ref()
                .map(|rx| rx.try_recv())
            {
                Some(Ok(result)) => {
                    self.raywatcher_hw_probe_init = None;
                    self.raywatcher_hw_probe = Some(result);
                }
                Some(Err(std::sync::mpsc::TryRecvError::Empty)) => {
                    self.modules.raywatcher_mut().set_hardware_probing(true);
                    self.raywatcher_frame_plan = crate::modules::raywatcher::plan::Plan::OFF;
                    return RasterOverrides::NONE;
                }
                Some(Err(std::sync::mpsc::TryRecvError::Disconnected)) | None => {
                    self.raywatcher_hw_probe_init = None;
                    self.raywatcher_hw_probe = Some((
                        false,
                        Some("DXR capability probe worker exited without a result".to_string()),
                    ));
                }
            }
        }
        if sdk_probe_pending {
            self.modules.raywatcher_mut().set_hardware_probing(true);
            self.raywatcher_frame_plan = crate::modules::raywatcher::plan::Plan::OFF;
            return RasterOverrides::NONE;
        }
        self.modules.raywatcher_mut().set_hardware_probing(false);
        let (ray_queries, hw_note) = self
            .raywatcher_hw_probe
            .as_ref()
            .expect("DXR probe result is cached before planning")
            .clone();
        {
            let module = self.modules.raywatcher_mut();
            module.configure(ray_queries, availability);
            module.set_hardware_note(hw_note);
            if reset_history {
                module.reset_history();
            }
        }
        let plan = self
            .modules
            .raywatcher()
            .plan(render_extent, !reset_history);
        // Update even on the disabled path: the render loop uses this exact
        // flag to avoid creating/submitting an empty Raywatcher command encoder.
        self.raywatcher_frame_plan = plan;
        if !plan.trace {
            if self.modules.raywatcher().settings().mode.enabled() {
                self.modules.raywatcher_mut().set_init_progress(Some((
                    0.0,
                    "Hardware mode is selected, but no ray-traced effect is enabled. Enable Shadows, Lighting, Reflections, AO or GI to start tracing.".into(),
                )));
            } else {
                self.modules.raywatcher_mut().set_init_progress(None);
            }
            // Keep the expensive GPU/DXR state and harvested scene resident while
            // the feature is switched off. Toggling must not destroy the BVH,
            // acceleration structures, pipelines or render targets and then
            // rebuild them on the next frame. Only temporal canopy layers are
            // invalidated: they must not reuse stale view-dependent fog after
            // an arbitrary period with tracing disabled.
            if let Some(gpu) = self.raywatcher_gpu.as_mut() {
                gpu.invalidate_canopy();
            }
            // First-use setup may finish while the feature is off. Adopt the
            // completed GPU object instead of keeping only its pipelines (or
            // dropping its DXR initialization state). The regular enabled path
            // will resize it and reconcile the scene before dispatch.
            if let Some(rx) = self.raywatcher_gpu_init.as_ref() {
                match rx.try_recv() {
                    Ok(Ok((gpu, pipelines))) => {
                        self.raywatcher_pipelines = Some(std::sync::Arc::clone(&pipelines));
                        *self
                            .shared
                            .raywatcher_pipelines
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(pipelines);
                        self.raywatcher_gpu = Some(gpu);
                        self.raywatcher_gpu_init = None;
                        self.raywatcher_gpu_init_scene = None;
                    }
                    Ok(Err(_)) | Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        self.raywatcher_gpu_init = None;
                        self.raywatcher_gpu_init_scene = None;
                        self.raywatcher_scene = None;
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => {}
                }
            } else if self.raywatcher_gpu.is_none() {
                // No resident GPU object and no live initializer means there
                // is nothing warm to resume. Clear the scene identity so the
                // next enable performs a clean first-use initialization.
                self.raywatcher_scene = None;
                self.raywatcher_gpu_init_scene = None;
            }
            // Deliberately retain raywatcher_scene, the harvester cache, and
            // any in-flight DXR worker. Scene signatures are checked again when
            // tracing resumes, so a world change cannot make stale geometry
            // authoritative; keeping the cache avoids needless same-world
            // harvesting and acceleration-structure reconstruction.
            self.raywatcher_gpu_init_failed = false;
            self.raywatcher_gpu_init_failed_hardware = false;
            self.modules.raywatcher_mut().set_gpu_init_error(None);
            self.modules
                .raywatcher_mut()
                .set_hardware_initializing(false);
            return RasterOverrides::NONE;
        }
        // This plan is decided before the raster pass, but its replacement
        // pixels are produced afterwards. Keep every original raster term until
        // a complete RT frame from the previous iteration exists. That closes
        // the one-frame hole during first-use initialization and scene/AS swaps.
        // Decide raster replacement from the backend that can dispatch now,
        // not merely from a stale previous-frame-ready bit. An active DXR
        // tracer remains usable while its replacement scene builds; first-use
        // initialization and missing software BVHs keep the raster path on.
        let hardware_mode = self.modules.raywatcher().effective_mode()
            == crate::modules::raywatcher::plan::RayTracingMode::Hardware;
        // Temporal-history invalidation is independent from pipeline/output
        // readiness. The renderer records a fresh RT frame with history_valid=0;
        // briefly restoring native raster here caused the visible RT on/off blink
        // whenever a fast but legitimate camera movement crossed the cut threshold.
        let rt_output_ready = self.raywatcher_gpu.as_ref().is_some_and(|gpu| {
            gpu.render_extent() == render_extent
                && gpu.can_replace_raster_effects()
                && gpu.can_trace_this_frame(hardware_mode)
        });
        RasterOverrides::for_plan_when_ready(&plan, rt_output_ready)
    }

    /// Trace and filter this frame's rays, then write the result into the world
    /// target the upscaler reads.
    ///
    /// Runs once after the main world render and before the upscaler. The
    /// world's reflection/refraction views have already completed inside
    /// Renderer::render; this hook is not called from those per-view passes, so
    /// Raywatcher's optional canopy dispatch is main-view only. Raywatcher never
    /// changes the render extent, disables upscaling or touches frame generation.
    #[allow(clippy::too_many_arguments)]
    fn raywatcher_record(
        &mut self,
        camera: &Camera,
        encoder: &mut wgpu::CommandEncoder,
        render_extent: (u32, u32),
        matrix: Mat4,
        inverse_matrix: Mat4,
        unjittered_vp: Mat4,
        jitter: (f32, f32),
        reset_history: bool,
        map_space: Option<&crate::navigation::MapSpace>,
        destination: &wgpu::Texture,
        present_view: &wgpu::TextureView,
        present_format: wgpu::TextureFormat,
        present_extent: (u32, u32),
        timestamp_queries: Option<&wgpu::QuerySet>,
    ) -> bool {
        use crate::modules::raywatcher::frame::{
            CelestialShafts, FrameParams, LightingRecord, Sun,
        };
        let plan = self.raywatcher_frame_plan;
        if !plan.trace {
            return false;
        }
        let reset_history = reset_history || self.modules.raywatcher_mut().take_history_reset();
        let settings = self.modules.raywatcher().settings().clone();
        let hardware_mode = self.modules.raywatcher().effective_mode()
            == crate::modules::raywatcher::plan::RayTracingMode::Hardware;
        // --- The scene. Frustum-wide chunked LOD terrain + real near meshes +
        //     per-chunk building/tree proxies + reflective water planes out to
        //     `camera.far`, rebuilt only when the camera chunk, view sector, or
        //     loaded world pages change.
        let config = crate::modules::raywatcher::harvest::HarvestConfig::default();
        let view_forward = camera.direction();
        let view_distance = if settings.ray_length > 0. {
            settings
                .ray_length
                .clamp(128.0, crate::modules::raywatcher::plan::MAX_RAY_LENGTH)
        } else {
            crate::modules::raywatcher::plan::DEFAULT_RAY_LENGTH
        };
        // Once whole-world pages are loaded, ignore `local_pages.len()` so
        // crossing a terrain block boundary does not spam BVH/BLAS rebuilds.
        let active_pages_len = if self.world_done {
            self.world_pages.len() as u64
        } else {
            self.local_pages.len() as u64
        };
        // DXR owns acceleration for Hardware scenes. Building a second CPU
        // BVH for the old per-frame Software fallback duplicated an expensive
        // scene build and competed with BLAS/TLAS preparation. Hardware frames
        // now hold the last RT image (or raster) during rebuilds. If DXR fails,
        // switch back to a CPU-BVH scene so Software can take over safely.
        let hardware_failed = self
            .raywatcher_gpu
            .as_ref()
            .is_some_and(|gpu| gpu.hardware_failed());
        // Both canopy fog and independent god rays consume the shared
        // compute-BVH light-visibility maps, even when the main transport uses
        // DXR. Keep the CPU BVH whenever either volumetric consumer is enabled.
        let skip_cpu_bvh = crate::modules::raywatcher::plan::should_skip_cpu_bvh_for_hardware(
            hardware_mode,
            hardware_failed,
            settings.volumetrics_active(),
        );
        let content_hash = (active_pages_len << 16)
            ^ (self.water_batches.len() as u64)
            ^ (u64::from(skip_cpu_bvh) << 61)
            ^ (u64::from(self.world_done) << 62);
        let t_rw_frame = std::time::Instant::now();
        // Poll any completed background BVH build without blocking the frame.
        drop(self.raywatcher_harvest.poll_background_build());
        if !settings.diagnostics_log {
            self.raywatcher_diag_last_write = None;
        } else if self
            .raywatcher_diag_last_write
            .is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(4))
        {
            self.raywatcher_diag_last_write = Some(std::time::Instant::now());
            use std::fmt::Write as _;
            let detail_radius = view_distance.clamp(512.0, 1024.0);
            let pages_slice = if self.world_done {
                &self.world_pages[..]
            } else {
                &self.local_pages[..]
            };
            let mut report = String::with_capacity(4096);
            writeln!(
                report,
                "=== Raywatcher RT Diagnostics ===\ncamera=({:.1}, {:.1}, {:.1}) detail_radius={:.0} world_done={} static_model_lights={} cached_effect_lights={}",
                camera.pos.x,
                camera.pos.y,
                camera.pos.z,
                detail_radius,
                self.world_done,
                self.model_lights.lights.len(),
                self.raywatcher_eff_light_cache.len(),
            ).expect("writing diagnostic text into String is infallible");
            let mut sum_pages = 0usize;
            let mut thumb_pages = 0usize;
            let mut sum_tris = 0usize;
            let mut sum_opaque = 0usize;
            let mut sum_masked = 0usize;
            let mut sum_semi = 0usize;
            let mut sum_drop = 0usize;
            let mut sum_degen = 0usize;
            let mut sum_untex = 0usize;
            let mut suspect_pages: Vec<(f32, String)> = Vec::new();
            for (pi, page) in pages_slice.iter().enumerate() {
                let d = page.rt_diag();
                sum_pages += 1;
                if d.used_thumb_atlas {
                    thumb_pages += 1;
                }
                sum_tris += d.total_tris;
                sum_opaque += d.opaque_tris;
                sum_masked += d.masked_tris;
                sum_semi += d.semi_unmasked_tris;
                sum_drop += d.dropped_transparent_tris;
                sum_degen += d.degenerate_tris;
                sum_untex += d.untextured_tris;
                if d.semi_unmasked_tris > 0
                    || d.untextured_tris > 0
                    || d.degenerate_tris > 16
                    || d.masked_tris > 0
                {
                    let (bmin, bmax) = page.page_bounds();
                    let pmin = glam::Vec3::from_array(bmin);
                    let pmax = glam::Vec3::from_array(bmax);
                    let clamped = camera.pos.clamp(pmin, pmax);
                    let page_dist = camera.pos.distance(clamped);
                    if page_dist <= detail_radius {
                        suspect_pages.push((
                            page_dist,
                            format!(
                                "  page#{pi}: dist={page_dist:.1}u thumb={} tris={} opaque={} masked={} semi_unmasked={} dropped_alpha={} degen={} untex={} bounds=({:.0},{:.0},{:.0})..({:.0},{:.0},{:.0})",
                                d.used_thumb_atlas,
                                d.total_tris,
                                d.opaque_tris,
                                d.masked_tris,
                                d.semi_unmasked_tris,
                                d.dropped_transparent_tris,
                                d.degenerate_tris,
                                d.untextured_tris,
                                bmin[0], bmin[1], bmin[2],
                                bmax[0], bmax[1], bmax[2],
                            ),
                        ));
                    }
                }
            }
            suspect_pages.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            suspect_pages.truncate(64);
            writeln!(
                report,
                "\n[BMD / World Objects] pages={} (thumb_atlas={}) tris={} opaque={} masked={} semi_unmasked={} dropped_alpha={} degenerate={} untextured={}",
                sum_pages,
                thumb_pages,
                sum_tris,
                sum_opaque,
                sum_masked,
                sum_semi,
                sum_drop,
                sum_degen,
                sum_untex,
            ).expect("writing diagnostic text into String is infallible");
            if suspect_pages.is_empty() {
                writeln!(
                    report,
                    "  (no nearby foliage/suspect BMD pages within {detail_radius:.0}u)"
                )
                .expect("writing diagnostic text into String is infallible");
            } else {
                writeln!(
                    report,
                    "  nearest foliage/suspect pages within {detail_radius:.0}u (showing {}):",
                    suspect_pages.len()
                )
                .expect("writing diagnostic text into String is infallible");
                for (_, line) in suspect_pages {
                    writeln!(report, "{line}")
                        .expect("writing diagnostic text to String is infallible");
                }
            }
            writeln!(report, "\n[SpeedTree / FarTrees]")
                .expect("writing diagnostic text to String is infallible");
            report.push_str(&self.far_trees.diagnostics_report(camera.pos, detail_radius));
            let log_dir =
                crate::diagnostics::dir().unwrap_or_else(crate::diagnostics::default_log_dir);
            let log_path = log_dir.join("raywatcher-diag.log");
            if let Err(error) = std::fs::create_dir_all(&log_dir) {
                eprintln!(
                    "[Raywatcher] cannot create diagnostics directory {}: {error}",
                    log_dir.display()
                );
            } else if let Err(error) = std::fs::write(&log_path, report) {
                eprintln!(
                    "[Raywatcher] cannot write diagnostics report {}: {error}",
                    log_path.display()
                );
            }
        }
        if self.raywatcher_harvest.needs_frustum_rebuild(
            config,
            camera.pos,
            camera.direction(),
            view_distance,
            0,
            content_hash,
        ) && !self.raywatcher_harvest.is_building_in_background()
        {
            use crate::modules::raywatcher::harvest::{MeshTriangle, WaterSurface};
            // The shared map is a 2048-unit square; its corners lie about
            // 1448 units from the camera. Include that diagonal in the page
            // candidate radius while the worker retains a strict triangle cap.
            let detail_radius = view_distance.clamp(512.0, 1448.2);
            let detail_radius_sq = detail_radius * detail_radius;
            const REAL_MESH_TRI_BUDGET: usize = 900_000;

            let mut real_meshes = Vec::new();
            let mut page_tris = Vec::new();
            let proxies = Vec::new();
            let pages_slice = if self.world_done {
                &self.world_pages[..]
            } else {
                &self.local_pages[..]
            };
            let mut candidate_pages: Vec<(f32, usize)> = pages_slice
                .iter()
                .enumerate()
                .filter_map(|(idx, page)| {
                    let (pmin, pmax) = page.page_bounds();
                    let bmin = Vec3::from_array(pmin);
                    let bmax = Vec3::from_array(pmax);
                    let center = (bmin + bmax) * 0.5;
                    let half = (bmax - bmin) * 0.5;
                    let dist_sq = (camera.pos - center).abs().max(half).distance_squared(half);
                    if dist_sq <= detail_radius_sq {
                        Some((dist_sq, idx))
                    } else {
                        None
                    }
                })
                .collect();
            candidate_pages.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            // Queue ALL candidate pages within `detail_radius`: atlas pages span
            // large regions, and `harvest.rs` distance-culls individual triangles
            // on the background worker so nearby big buildings on later pages are
            // never dropped when earlier pages are dense.
            for (_, idx) in candidate_pages {
                let page = &pages_slice[idx];
                let tris = page.rt_triangles();
                if !tris.is_empty() {
                    page_tris.push(page.rt_triangles_arc());
                }
            }
            // Do not emit coarse axis-aligned bounding boxes (`InstanceProxy`):
            // solid boxes create rectangular shadow blocks and boxy water
            // reflections. Real meshes already cover the full detail bubble.
            // Share immutable SpeedTree RT geometry with the existing background
            // scene worker. Expanding nearby placements and camera-facing LODs can
            // involve hundreds of thousands of triangles; do not do that on the
            // render/UI thread when Hardware is enabled.
            let tree_species = self.far_trees.rt_species_snapshot();
            let tree_harvest = crate::modules::raywatcher::harvest::TreeHarvestConfig {
                eye: camera.pos,
                view_direction: camera.direction(),
                max_distance: detail_radius.min(640.0),
                lod_scale: self.detail.tree_lod_scale
                    * lod_scale(self.detail.scenery_quality, Class::Trees),
                triangle_budget: 420_000,
            };
            // Diagnostics log is written immediately on toggle-on and every 4s above.

            // Reflective water surfaces across the visible frustum.
            let water: Vec<WaterSurface> = self
                .water_batches
                .iter()
                .map(|w| WaterSurface {
                    bounds: w.bounds,
                    height: w.height,
                })
                .collect();

            let base_cell = map_space.map(|s| s.spacing).unwrap_or(2.0);
            let ground_box: Option<Box<dyn Fn(f32, f32) -> f32 + Send>> =
                map_space.cloned().map(|ms| {
                    Box::new(move |x: f32, z: f32| ms.ground(x, z))
                        as Box<dyn Fn(f32, f32) -> f32 + Send>
                });

            self.raywatcher_harvest.start_background_frustum_build(
                config,
                camera.pos,
                view_forward,
                matrix,
                view_distance,
                base_cell,
                0,
                content_hash,
                ground_box,
                page_tris,
                REAL_MESH_TRI_BUDGET,
                real_meshes,
                proxies,
                water,
                tree_species,
                tree_harvest,
                skip_cpu_bvh,
            );
        }
        let scene_building = self.raywatcher_harvest.is_building_in_background();
        self.modules
            .raywatcher_mut()
            .set_scene_building(scene_building);
        if scene_building && hardware_mode && self.raywatcher_pipelines.is_some() {
            self.modules.raywatcher_mut().set_init_progress(Some((
                0.45,
                "Building the ray-tracing scene from loaded terrain, models and foliage; the original raster world remains visible…"
                    .into(),
            )));
        }
        // Keep the last complete world scene active while the asynchronous
        // harvester prepares an updated snapshot. A camera turn must never
        // suppress the whole Raywatcher composite (lighting, shadows, fog,
        // reflections) for the duration of a BVH/BLAS build.
        let harvested_scene = self.raywatcher_harvest.cached().cloned();
        let scene_ready = harvested_scene.is_some();
        // Start GPU/DXR preparation while the CPU scene harvester is still
        // building the real world. The empty bootstrap scene is never traced
        // or presented; once harvesting completes, set_scene() uploads the
        // real geometry and reuses the prepared DXR pipeline/resources.
        let scene = harvested_scene.unwrap_or_else(|| {
            self.raywatcher_gpu_init_scene.clone().unwrap_or_else(|| {
                std::sync::Arc::new(crate::modules::raywatcher::bvh::SceneGeometry::build(
                    Vec::new(),
                    Vec::new(),
                ))
            })
        });
        if raywatcher_gpu_retry_suppressed(
            self.raywatcher_gpu_init_failed,
            self.raywatcher_gpu_init_failed_hardware,
            hardware_mode,
        ) {
            // Do not restart a failed shader/PSO setup for every new scene
            // snapshot while the camera moves. Toggle Raywatcher off/on or
            // change backend to explicitly retry the same device setup.
            self.modules
                .raywatcher_mut()
                .set_hardware_initializing(false);
            return false;
        }
        if self.raywatcher_gpu_init_failed {
            self.raywatcher_gpu_init_failed = false;
            self.raywatcher_scene = None;
            self.modules.raywatcher_mut().set_gpu_init_error(None);
        }
        let same_world = self
            .raywatcher_scene
            .as_ref()
            .is_some_and(|old| std::sync::Arc::ptr_eq(old, &scene));
        let depth_extent = (self.depth.width().max(1), self.depth.height().max(1));
        if !same_world {
            if let Some(gpu) = self.raywatcher_gpu.as_mut() {
                gpu.set_scene(&self.device, &self.queue, scene.clone());
                self.raywatcher_scene = Some(scene.clone());
            } else if self.raywatcher_gpu_init.is_some() {
                // First-use GPU/DXR initialization is tied to the previous
                // scene snapshot. Keep its receiver and single worker alive;
                // when it finishes, apply this newest scene to the returned
                // tracer rather than launching another full initializer.
                self.raywatcher_scene = Some(scene.clone());
                self.modules
                    .raywatcher_mut()
                    .set_hardware_initializing(hardware_mode);
            } else {
                // The shared pipeline bundle is built asynchronously while the
                // viewer is loading. Leave native raster untouched until that
                // one-time prewarm completes, then build only scene/target state.
                let Some(worker_pipelines) = self.raywatcher_pipelines.clone() else {
                    self.modules
                        .raywatcher_mut()
                        .set_hardware_initializing(!self.raywatcher_pipelines_init_failed);
                    if hardware_mode {
                        self.modules.raywatcher_mut().set_init_progress(Some((
                            0.2,
                            "Waiting for Raywatcher GPU pipeline compilation".into(),
                        )));
                    }
                    return false;
                };
                let worker_device = std::sync::Arc::clone(&self.device);
                let worker_shared = std::sync::Arc::clone(&self.shared);
                let worker_scene = scene.clone();
                let worker_extent = depth_extent;
                let worker_grid = plan.grid;
                // The Raywatcher composite writes into RenderScale's texture.
                // Capture its exact format so its matching PSOs are ready before
                // the first traced frame instead of being compiled on that frame.
                let worker_output_format = destination.format();
                let worker_hardware = hardware_mode;
                self.modules.raywatcher_mut().set_gpu_init_error(None);
                let triangle_count = worker_scene.triangles.len();
                let (tx, rx) = std::sync::mpsc::channel();
                let spawn = std::thread::Builder::new()
                    .name("pwe-raywatcher-gpu-init".to_string())
                    .spawn(move || {
                        let started = std::time::Instant::now();
                        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            // Validate the entire first-use setup, including
                            // the output-format render pipelines created after
                            // Pipelines::new. If any cached SPIR-V module is rejected,
                            // rebuild every Raywatcher resource from the original WGSL.
                            let mut active_pipelines = std::sync::Arc::clone(&worker_pipelines);
                            let worker_scope =
                                worker_device.push_error_scope(wgpu::ErrorFilter::Validation);
                            let targets_started = std::time::Instant::now();
                            eprintln!(
                                "[Raywatcher] Creating GPU targets for render {}x{} / grid {}x{}",
                                worker_extent.0,
                                worker_extent.1,
                                worker_grid.0,
                                worker_grid.1
                            );
                            let mut gpu =
                                crate::modules::raywatcher::gpu::RaywatcherGpu::new_with_pipelines(
                                    std::sync::Arc::clone(&worker_device),
                                    worker_scene.clone(),
                                    worker_extent,
                                    worker_grid,
                                    worker_output_format,
                                    std::sync::Arc::clone(&active_pipelines),
                                );
                            eprintln!(
                                "[Raywatcher] GPU target and bind-group creation completed in {:.1}s",
                                targets_started.elapsed().as_secs_f32()
                            );
                            // Do not allow a lost or permanently stalled device to
                            // keep the first-use worker (and Raywatcher startup) waiting
                            // forever. ErrorScopeGuard pops itself during unwind.
                            if let Err(error) = worker_device.poll(wgpu::PollType::Wait {
                                submission_index: None,
                                timeout: Some(std::time::Duration::from_secs(30)),
                            }) {
                                panic!(
                                    "[Raywatcher] GPU target setup did not become idle within 30s: {error}"
                                );
                            }
                            if let Some(error) =
                                pollster::block_on(worker_scope.pop())
                            {
                                eprintln!(
                                    "[Raywatcher] complete cached GPU setup rejected ({error}); rebuilding with WGSL"
                                );
                                drop(gpu);
                                let fallback_scope =
                                    worker_device.push_error_scope(wgpu::ErrorFilter::Validation);
                                let fallback_pipelines = std::sync::Arc::new(
                                    crate::modules::raywatcher::gpu::Pipelines::build(
                                        &worker_device,
                                        false,
                                    ),
                                );
                                gpu =
                                    crate::modules::raywatcher::gpu::RaywatcherGpu::new_with_pipelines(
                                        std::sync::Arc::clone(&worker_device),
                                        worker_scene.clone(),
                                        worker_extent,
                                        worker_grid,
                                        worker_output_format,
                                        std::sync::Arc::clone(&fallback_pipelines),
                                    );
                                // Keep the validated fallback bundle in Renderer too.
                                // Otherwise every later toggle retries the rejected
                                // SPIR-V bundle and recompiles this WGSL fallback.
                                active_pipelines = fallback_pipelines;
                                if let Err(error) = worker_device.poll(wgpu::PollType::Wait {
                                    submission_index: None,
                                    timeout: Some(std::time::Duration::from_secs(30)),
                                }) {
                                    panic!(
                                        "[Raywatcher] WGSL fallback GPU setup did not become idle within 30s: {error}"
                                    );
                                }
                                if let Some(fallback_error) =
                                    pollster::block_on(fallback_scope.pop())
                                {
                                    panic!(
                                        "Raywatcher WGSL GPU setup failed validation: {fallback_error}"
                                    );
                                }
                            }
                            // Publish the validated bundle before building the
                            // scene acceleration structures; a world swap during a
                            // long DXR build can already reuse these device PSOs.
                            *worker_shared
                                .raywatcher_pipelines
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner()) =
                                Some(std::sync::Arc::clone(&active_pipelines));
                            if worker_hardware {
                                let dxr_started = std::time::Instant::now();
                                eprintln!(
                                    "[Raywatcher] Starting DXR pipeline and static scene BLAS/TLAS initialization"
                                );
                                gpu.initialize_hardware();
                                eprintln!(
                                    "[Raywatcher] DXR initialization returned after {:.1}s (hardware_ready={})",
                                    dxr_started.elapsed().as_secs_f32(),
                                    gpu.can_trace_this_frame(true)
                                );
                            }
                            (gpu, active_pipelines)
                        }))
                        .map_err(|payload| {
                            let detail = payload
                                .downcast_ref::<&str>()
                                .copied()
                                .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                                .unwrap_or("unknown panic");
                            format!("Raywatcher GPU initialization panicked: {detail}")
                        });
                        eprintln!(
                            "[Raywatcher] First-use GPU setup took {:.1}s ({} triangles, hardware_requested={}, success={})",
                            started.elapsed().as_secs_f32(),
                            triangle_count,
                            worker_hardware,
                            result.is_ok()
                        );
                        if tx.send(result).is_err() {
                            eprintln!("[Raywatcher] result receiver disconnected before background work completed");
                        }
                    });
                match spawn {
                    Ok(_) => {
                        self.raywatcher_gpu_init = Some(rx);
                        self.raywatcher_gpu_init_scene = Some(scene.clone());
                        self.raywatcher_scene = Some(scene.clone());
                        self.modules.raywatcher_mut().set_init_progress(Some((
                            0.65,
                            if worker_hardware {
                                "Creating GPU targets and building the DXR acceleration structure"
                                    .into()
                            } else {
                                "Creating GPU targets and preparing software tracing".into()
                            },
                        )));
                        self.modules
                            .raywatcher_mut()
                            .set_hardware_initializing(worker_hardware);
                    }
                    Err(err) => {
                        self.raywatcher_gpu_init_scene = None;
                        self.raywatcher_gpu_init_failed = true;
                        self.raywatcher_gpu_init_failed_hardware = worker_hardware;
                        self.raywatcher_scene = Some(scene.clone());
                        self.modules
                            .raywatcher_mut()
                            .set_gpu_init_error(Some(format!(
                                "Could not start GPU initialization worker: {err}"
                            )));
                        self.modules
                            .raywatcher_mut()
                            .set_hardware_initializing(false);
                        eprintln!("[Raywatcher] Could not start GPU initialization worker ({err})");
                    }
                }
                return false;
            }
        }

        if self.raywatcher_gpu.is_none() {
            match self.raywatcher_gpu_init.as_ref().map(|rx| rx.try_recv()) {
                Some(Ok(Ok((mut gpu, pipelines)))) => {
                    self.raywatcher_gpu_init = None;
                    // Persist whichever bundle actually passed full GPU setup
                    // validation (cached SPIR-V or the original-WGSL fallback).
                    self.raywatcher_pipelines = Some(std::sync::Arc::clone(&pipelines));
                    *self
                        .shared
                        .raywatcher_pipelines
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(pipelines);
                    let built_scene = self.raywatcher_gpu_init_scene.take();
                    if !built_scene
                        .as_ref()
                        .is_some_and(|built| std::sync::Arc::ptr_eq(built, &scene))
                    {
                        // The worker finished an obsolete scene. Reuse its
                        // expensive GPU/DXR state and queue one serialized
                        // scene rebuild for the current world snapshot.
                        gpu.set_scene(&self.device, &self.queue, scene.clone());
                    }
                    gpu.resize(&self.device, depth_extent, plan.grid);
                    let still_initializing = gpu.hardware_initializing();
                    let hardware_ready = hardware_mode && gpu.can_trace_this_frame(true);
                    self.raywatcher_gpu = Some(gpu);
                    self.raywatcher_scene = Some(scene.clone());
                    self.raywatcher_gpu_init_failed = false;
                    self.raywatcher_gpu_init_failed_hardware = false;
                    self.modules.raywatcher_mut().set_gpu_init_error(None);
                    self.modules
                        .raywatcher_mut()
                        .set_hardware_initializing(still_initializing);
                    if still_initializing {
                        self.modules.raywatcher_mut().set_init_progress(Some((
                            0.85,
                            "Building DXR acceleration structures on the GPU".into(),
                        )));
                    } else if hardware_ready {
                        self.modules
                            .raywatcher_mut()
                            .set_init_progress(Some((1.0, "Hardware ray tracing is ready".into())));
                    } else {
                        self.modules.raywatcher_mut().set_init_progress(None);
                    }
                }
                Some(Ok(Err(err))) => {
                    self.raywatcher_gpu_init = None;
                    self.raywatcher_gpu_init_scene = None;
                    self.raywatcher_gpu_init_failed = true;
                    self.raywatcher_gpu_init_failed_hardware = hardware_mode;
                    self.raywatcher_scene = Some(scene.clone());
                    self.modules
                        .raywatcher_mut()
                        .set_gpu_init_error(Some(err.clone()));
                    self.modules
                        .raywatcher_mut()
                        .set_hardware_initializing(false);
                    eprintln!("[Raywatcher] Background GPU initialization failed: {err}");
                    return false;
                }
                Some(Err(std::sync::mpsc::TryRecvError::Empty)) => {
                    self.modules
                        .raywatcher_mut()
                        .set_hardware_initializing(hardware_mode);
                    if hardware_mode {
                        self.modules.raywatcher_mut().set_init_progress(Some((
                            0.65,
                            "Creating GPU targets and building the DXR acceleration structure"
                                .into(),
                        )));
                    }
                    return false;
                }
                Some(Err(std::sync::mpsc::TryRecvError::Disconnected)) | None => {
                    self.raywatcher_gpu_init = None;
                    self.raywatcher_gpu_init_scene = None;
                    self.raywatcher_gpu_init_failed = true;
                    self.raywatcher_gpu_init_failed_hardware = hardware_mode;
                    self.raywatcher_scene = Some(scene.clone());
                    self.modules.raywatcher_mut().set_gpu_init_error(Some(
                        "GPU initialization worker disconnected before returning a result".into(),
                    ));
                    self.modules
                        .raywatcher_mut()
                        .set_hardware_initializing(false);
                    eprintln!("[Raywatcher] Background GPU initialization worker disconnected");
                    return false;
                }
            }
        } else if let Some(gpu) = self.raywatcher_gpu.as_mut() {
            gpu.resize(&self.device, depth_extent, plan.grid);
        }
        // Never dispatch against the temporary bootstrap scene. The raster
        // world remains authoritative until the harvester publishes real data.
        if !scene_ready {
            return false;
        }
        // Refresh the 512x512 top-down real textured terrain albedo map whenever
        // the camera moves to a new 192u snap anchor (once on load, then ~0 ms/frame).
        let terrain_refresh = self
            .raywatcher_gpu
            .as_ref()
            .and_then(|g| g.terrain_map_refresh_anchor(camera.pos.x, camera.pos.z));
        if let Some((ax, az)) = terrain_refresh {
            let prev = std::mem::replace(
                encoder,
                self.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("raywatcher terrain map"),
                    }),
            );
            self.queue.submit(Some(prev.finish()));
            let tmat = minimap_matrix(
                ax,
                az,
                crate::modules::raywatcher::gpu::TERRAIN_MAP_HALF_EXTENT,
            );
            self.queue_map_runs(tmat, encoder);
            let mut tframe = self.frame;
            tframe.daylight = 1.0;
            tframe.sun = [0.0, 1.0, 0.0, -1.0];
            tframe.light = [0.55, 0.45, 1.0, 1.0];
            tframe.fog_range = [1e6, 2e6, 0.0, 0.0];
            let tuniform = tframe.uniform(
                tmat,
                [0.0, -1.0, 0.0, 1.0],
                [0.0; 4],
                [0.0; 4],
                [0.0; 4],
                [0.0, 1.0, 0.0, 0.0],
            );
            self.queue
                .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&tuniform));
            if let Some(gpu) = self.raywatcher_gpu.as_mut() {
                let (cview, dview) =
                    gpu.prepare_terrain_map_targets(&self.device, destination.format());
                let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("raywatcher terrain albedo map"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: cview,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: dview,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                self.terrain_gpu.draw(
                    &mut rp,
                    false,
                    Some(self.map_terrain_runs.as_slice()),
                    Some(self.map_far_runs.as_slice()),
                );
                drop(rp);
                gpu.finish_terrain_map_blit(&self.device, encoder, (ax, az));
            }
        }
        let Some(gpu) = self.raywatcher_gpu.as_mut() else {
            return false;
        };
        // --- The frame parameters.
        // Use the exact camera-relative fog range/color already published to
        // raster passes. This keeps RT and raster on the same horizon, without
        // deriving fog distance from terrain residency or world bounds.
        let fog_range = crate::modules::raywatcher::frame::effective_fog_range(
            self.frame.active_fog_range[2] > 0.5,
            self.frame.active_fog_range[0],
            self.frame.active_fog_range[1],
        );
        let fog_colour = Vec3::new(
            self.frame.active_fog_color[0],
            self.frame.active_fog_color[1],
            self.frame.active_fog_color[2],
        );
        let lighting = LightingRecord::derive(
            camera.time_of_day,
            crate::environment::daylight(camera.time_of_day),
            camera.regional_light.as_ref(),
            fog_colour,
            fog_range,
        );
        let region_light_rw = camera.regional_light.or(self.retained_regional_light);
        let authored_rw = region_light_rw
            .map(|l| l.material_direction().toward_sun())
            .unwrap_or([0.6, -0.4, 0.8]);
        let (cel_dir, cel_col, cel_int, is_moon) =
            crate::modules::raywatcher::frame::tracked_celestial_light(
                camera.time_of_day,
                authored_rw,
                region_light_rw.as_ref(),
            );
        let celestial_shafts = crate::sky_time::evaluate(camera.time_of_day, authored_rw)
            .map(|state| {
                let (sun_visible, moon_visible) =
                    crate::modules::raywatcher::frame::celestial_shaft_visibility(
                        state.sun_elevation,
                        state.moon_elevation,
                    );
                crate::modules::raywatcher::frame::CelestialShafts {
                    sun_direction: Vec3::from_array(
                        crate::sky_celestial::center_direction(
                            crate::sky_celestial::DiscKind::Sun,
                            &state,
                            state.night_strength,
                        )
                        .unwrap_or_else(|_| {
                            crate::sky_celestial::direction(state.sun_elevation, state.azimuth)
                        }),
                    )
                    .normalize_or_zero(),
                    moon_direction: Vec3::from_array(
                        crate::sky_celestial::center_direction(
                            crate::sky_celestial::DiscKind::Moon,
                            &state,
                            state.night_strength,
                        )
                        .unwrap_or_else(|_| {
                            crate::sky_celestial::direction(state.moon_elevation, state.azimuth)
                        }),
                    )
                    .normalize_or_zero(),
                    sun_visible,
                    moon_visible,
                }
            })
            .unwrap_or_else(CelestialShafts::default);
        // Preserve the environment before surface-lighting darkening. Night GI
        // intentionally approaches black, but ambient fog must remain isotropic
        // instead of disappearing whenever the active source is Sun/Moon-gated.
        let fog_ambient = lighting.environment();
        let mut lighting = lighting;
        lighting.direction = cel_dir;
        lighting.diffuse = cel_col;
        if is_moon {
            // Pitch-black night ambient so moon shadows and unlit interiors drop to true dark.
            lighting.ambient = glam::Vec3::new(0.006, 0.008, 0.014);
        } else {
            let sun_elev = cel_dir.y.clamp(0.0, 1.0);
            let amb_scale = 0.14 + 0.86 * sun_elev.powf(0.7);
            lighting.ambient *= amb_scale;
        }
        let transport = crate::modules::raywatcher::shade::TransportConfig::new(
            lighting,
            settings.ambient_strength,
            settings.bounce_strength,
            settings.reflection_roughness_cutoff,
            2e-3,
        );
        let sun = Sun {
            direction: cel_dir,
            colour: cel_col,
            angular_radius: settings.sun_radius_degrees.to_radians(),
            intensity: cel_int,
        };
        let params = FrameParams {
            eye: camera.pos,
            inv_view_projection: inverse_matrix,
            view_projection: matrix,
            extent: render_extent,
            grid: plan.grid,
            near: CAMERA_NEAR,
            far: view_distance,
            jitter,
            frame: self.modules.raywatcher().frame_index(),
            history_valid: u32::from(!reset_history),
            sun,
            celestial_shafts,
            fog_ambient,
            water_fog_end: camera.underwater_fog.end,
            lighting,
            bounces: plan.bounces,
            samples: plan.samples,
        };
        let denoise = crate::modules::raywatcher::denoise::DenoiseConfig {
            iterations: plan.denoise_iterations,
            ..Default::default()
        };
        if plan.debug_view == crate::modules::raywatcher::plan::DebugView::RasterOnly {
            // Phase 0 baseline check: leave the raster world target completely
            // untouched so the user can compare against RT off.
            self.modules.raywatcher_mut().next_frame();
            if std::env::var_os("PWE_RT_DEBUG").is_some() {
                let frame_ms = t_rw_frame.elapsed().as_secs_f64() * 1000.0;
                if frame_ms > self.raywatcher_worst_frame_ms {
                    self.raywatcher_worst_frame_ms = frame_ms;
                    eprintln!(
                        "[Raywatcher] worst_cpu_frame_ms={:.2} (bg_building={})",
                        self.raywatcher_worst_frame_ms,
                        self.raywatcher_harvest.is_building_in_background(),
                    );
                }
            }
            return false;
        }
        if params.frame == 0 {
            let probe_world = camera.pos + camera.direction() * 25.0;
            let err = crate::modules::raywatcher::frame::depth_unprojection_error(
                matrix,
                params.inv_view_projection,
                probe_world,
            );
            if std::env::var_os("PWE_RT_DEBUG").is_some() || err > 0.05 {
                eprintln!(
                    "[Raywatcher] Phase 0 depth-unprojection reference error at 25u: {:.6} u",
                    err
                );
            }
        }
        let layered = !plan.replace_raster
            && plan.debug_view == crate::modules::raywatcher::plan::DebugView::None;
        // Always snapshot the untouched 1:1 raster world target so both layered
        // mode and opt-in `replace_raster` anchor to real textures/geometry
        // (never coarse proxy boxes).
        if let Some((sky_frame, sky_sets)) = self.last_sky_frame {
            gpu.update_sky_env(
                &self.device,
                &self.queue,
                encoder,
                &self.sky,
                self.cloud.as_ref(),
                destination.format(),
                sky_frame,
                sky_sets,
                camera.pos,
                camera.cloud_detail,
                crate::environment::daylight(camera.time_of_day),
                camera.active_fog(),
            );
        }
        gpu.capture_raster(
            &self.device,
            encoder,
            destination,
            plan.effects.reflections || plan.effects.global_illumination,
        );
        // The G-buffer only needs planes that can contribute pixels in this view.
        // Filtering before the 16-plane cap prevents off-screen batches from
        // evicting a visible lake/river plane from the water classifier.
        let active_water = &mut self.raywatcher_water_scratch;
        active_water.clear();
        active_water.extend(
            self.water_batches
                .iter()
                .filter(|w| w.visible(matrix))
                .map(|w| crate::modules::raywatcher::harvest::WaterSurface {
                    bounds: w.bounds,
                    height: w.height,
                }),
        );
        prioritize_raywatcher_water_surfaces(active_water, camera.pos);
        let need_point_lights = plan.effects.lighting
            || plan.point_light_shadows
            || !layered
            || plan.debug_view == crate::modules::raywatcher::plan::DebugView::PointLights;
        let point_lights = &mut self.raywatcher_point_light_candidates;
        point_lights.clear();
        let active_point_lights = &mut self.raywatcher_active_point_lights;
        active_point_lights.clear();
        if need_point_lights {
            // Boost #30: Pre-size light list + fast 1D XZ reject before 3D distance.
            let night = crate::environment::night_factor(camera.time_of_day);
            for l in &self.model_lights.lights {
                // Retail flag 1 (`l.flags & 1 != 0`) marks night-only lamps/lanterns
                // (see `SceneLights::query`); skip them completely during daytime so
                // turned-off lamps never light or reflect in water at noon.
                let time_scale = if l.flags & 1 != 0 { night } else { 1.0 };
                if time_scale <= 0.02 {
                    continue;
                }
                let radius = l.range.max(0.0);
                if radius <= 0.05 {
                    continue;
                }
                let max_d = params.far + radius;
                let dx = l.position[0] - camera.pos.x;
                if dx.abs() > max_d {
                    continue;
                }
                let dz = l.position[2] - camera.pos.z;
                if dz.abs() > max_d {
                    continue;
                }
                let dy = l.position[1] - camera.pos.y;
                let dist_sq = dx * dx + dy * dy + dz * dz;
                if dist_sq > max_d * max_d {
                    continue;
                }
                let colour = glam::Vec3::new(
                    l.diffuse[0].max(0.0),
                    l.diffuse[1].max(0.0),
                    l.diffuse[2].max(0.0),
                ) * time_scale;
                if colour.length_squared() <= 1e-5 {
                    continue;
                }
                let raw_int = l.diffuse[3];
                let base_int = if raw_int > 0.01 {
                    raw_int.clamp(0.65, 8.0)
                } else {
                    1.6
                };
                let intensity = base_int * time_scale;
                point_lights.push((
                    dist_sq,
                    crate::modules::raywatcher::frame::PointLight {
                        position: glam::Vec3::from_array(l.position),
                        radius,
                        colour,
                        intensity,
                        casts_shadow: true,
                    },
                ));
            }
            if let Some(models) = &self.models {
                for dl in models.dynamic_lights() {
                    let radius = dl.radius.max(0.0);
                    if radius <= 0.05 {
                        continue;
                    }
                    let max_d = params.far + radius;
                    let dx = dl.position[0] - camera.pos.x;
                    if dx.abs() > max_d {
                        continue;
                    }
                    let dz = dl.position[2] - camera.pos.z;
                    if dz.abs() > max_d {
                        continue;
                    }
                    let dy = dl.position[1] - camera.pos.y;
                    let dist_sq = dx * dx + dy * dy + dz * dz;
                    if dist_sq > max_d * max_d {
                        continue;
                    }
                    let colour = glam::Vec3::new(
                        dl.color[0].max(0.0),
                        dl.color[1].max(0.0),
                        dl.color[2].max(0.0),
                    );
                    if colour.length_squared() <= 1e-5 {
                        continue;
                    }
                    let raw_int = dl.color[3];
                    let intensity = if raw_int > 0.01 {
                        raw_int.clamp(0.65, 8.0)
                    } else {
                        1.6
                    };
                    point_lights.push((
                        dist_sq,
                        crate::modules::raywatcher::frame::PointLight {
                            position: glam::Vec3::from_array(dl.position),
                            radius,
                            colour,
                            intensity,
                            casts_shadow: true,
                        },
                    ));
                }
            }
            // Reserve up to 24 slots for static/dynamic point lights and leave 24..48
            // slots for active world effects (Archosaur ring beams, wandering lights,
            // dungeon entry circles, portals, torches, and 3D effect models).
            // Opt #29: O(N) partial selection when > 48 lights (avoids full O(N log N) sort).
            if point_lights.len() > 48 {
                point_lights.select_nth_unstable_by(48, |a, b| a.0.total_cmp(&b.0));
                point_lights.truncate(48);
            }
            let eff_slots = 128usize.saturating_sub(point_lights.len());
            let walker_light_quads = self.modules.walker_effect_quads();
            let walker_static_quads = self.modules.walker_static_effect_quads();
            let walker_lights = self.modules.walker_active();
            if eff_slots > 0 && (self.models.is_some() || walker_lights) {
                {
                    // Cluster value: (pos_sum, bmin, bmax, weighted_col_sum, col_w_sum, max_radius, max_lum, count)
                    let grid = &mut self.raywatcher_eff_light_clusters;
                    grid.clear();
                    let seen_cells = &mut self.raywatcher_eff_light_seen;
                    seen_cells.clear();
                    let max_eff_d = params.far + 64.0;
                    let max_eff_d_sq = max_eff_d * max_eff_d;
                    if let Some(models) = &self.models {
                        let effect_meshes = models.effect_meshes();
                        for q in models.effect_quads() {
                            // Accept additive (dest=2/4, src=2), alpha-blended glowing orbs/flares (dest=6),
                            // and opaque/self-lit lamp effects (dest=1/3/7/9, e.g. City of Raging Tides lamps).
                            let is_additive = q.destination_blend == 2
                                || q.source_blend == 2
                                || q.destination_blend == 4;

                            let mesh = match q.mesh_index {
                                Some(index) => match effect_meshes.get(index as usize) {
                                    Some(mesh) => Some(mesh),
                                    None => continue,
                                },
                                None => None,
                            };
                            let (center, extent, vert_rgba, mat_emissive) = if let Some(mesh) = mesh
                            {
                                if mesh.vertices.is_empty() {
                                    continue;
                                }
                                let mut vmin = glam::Vec3::splat(f32::INFINITY);
                                let mut vmax = glam::Vec3::splat(f32::NEG_INFINITY);
                                // Stride large meshes so centroid/bounds stay O(1).
                                let step = (mesh.vertices.len() / 24).max(1);
                                let mut idx = 0usize;
                                while idx < mesh.vertices.len() {
                                    let p = glam::Vec3::from_array(mesh.vertices[idx].position);
                                    vmin = vmin.min(p);
                                    vmax = vmax.max(p);
                                    idx += step;
                                }
                                let c = (vmin + vmax) * 0.5;
                                let ext = (vmax - vmin).length().clamp(1.0, 28.0);
                                let em = mesh
                                    .material
                                    .map(|m| {
                                        glam::Vec3::new(
                                            m.emissive[0].max(0.0),
                                            m.emissive[1].max(0.0),
                                            m.emissive[2].max(0.0),
                                        )
                                    })
                                    .unwrap_or(glam::Vec3::ZERO);
                                (c, ext, q.color, em)
                            } else {
                                let p0 = glam::Vec3::from_array(q.positions[0]);
                                if (p0.x - camera.pos.x).abs() > max_eff_d
                                    || (p0.z - camera.pos.z).abs() > max_eff_d
                                {
                                    continue;
                                }
                                let p1 = glam::Vec3::from_array(q.positions[1]);
                                let p2 = glam::Vec3::from_array(q.positions[2]);
                                let p3 = glam::Vec3::from_array(q.positions[3]);
                                let c = (p0 + p1 + p2 + p3) * 0.25;
                                let ext = p0.distance(p3).max(p1.distance(p2)).clamp(0.6, 24.0);
                                // Read per-corner vertex_colors when present (A3DGridDecalEx
                                // beams, rings, curtains, dungeon entry circles).
                                let rgba = if let Some(vc) = q.vertex_colors {
                                    [
                                        (vc[0][0] + vc[1][0] + vc[2][0] + vc[3][0]) * 0.25,
                                        (vc[0][1] + vc[1][1] + vc[2][1] + vc[3][1]) * 0.25,
                                        (vc[0][2] + vc[1][2] + vc[2][2] + vc[3][2]) * 0.25,
                                        (vc[0][3] + vc[1][3] + vc[2][3] + vc[3][3]) * 0.25,
                                    ]
                                } else {
                                    q.color
                                };
                                (c, ext, rgba, glam::Vec3::ZERO)
                            };

                            let is_mesh = q.mesh_index.is_some();
                            let raw_tex = glam::Vec3::from_array(
                                models.effect_texture_emissive_id(q.texture_id),
                            );
                            let tex_rgb = if raw_tex.x.max(raw_tex.y).max(raw_tex.z) < 0.05 {
                                glam::Vec3::ONE
                            } else {
                                raw_tex
                            };
                            add_effect_light_sample(
                                camera.pos,
                                max_eff_d_sq,
                                grid,
                                center,
                                extent,
                                vert_rgba,
                                tex_rgb,
                                mat_emissive,
                                is_mesh,
                                is_additive,
                            );
                        }
                    }
                    if walker_lights {
                        // Walker animated GFX quads (flight wings/sword, mount and
                        // equipment effects) cast real point lights through Raywatcher.
                        for q in walker_light_quads {
                            if q.mesh_index.is_some() {
                                continue;
                            }
                            let p0 = glam::Vec3::from_array(q.positions[0]);
                            if (p0.x - camera.pos.x).abs() > max_eff_d
                                || (p0.z - camera.pos.z).abs() > max_eff_d
                            {
                                continue;
                            }
                            let p1 = glam::Vec3::from_array(q.positions[1]);
                            let p2 = glam::Vec3::from_array(q.positions[2]);
                            let p3 = glam::Vec3::from_array(q.positions[3]);
                            let center = (p0 + p1 + p2 + p3) * 0.25;
                            let extent = p0.distance(p3).max(p1.distance(p2)).clamp(0.6, 24.0);
                            let rgba = if let Some(vc) = q.vertex_colors {
                                [
                                    (vc[0][0] + vc[1][0] + vc[2][0] + vc[3][0]) * 0.25,
                                    (vc[0][1] + vc[1][1] + vc[2][1] + vc[3][1]) * 0.25,
                                    (vc[0][2] + vc[1][2] + vc[2][2] + vc[3][2]) * 0.25,
                                    (vc[0][3] + vc[1][3] + vc[2][3] + vc[3][3]) * 0.25,
                                ]
                            } else {
                                q.color
                            };
                            let is_additive = q.destination_blend == 2
                                || q.source_blend == 2
                                || q.destination_blend == 4;
                            let tex_rgb = self.models.as_ref().map_or(glam::Vec3::ONE, |m| {
                                let raw = glam::Vec3::from_array(
                                    m.effect_texture_emissive_id(q.texture_id),
                                );
                                if raw.x.max(raw.y).max(raw.z) < 0.05 {
                                    glam::Vec3::ONE
                                } else {
                                    raw
                                }
                            });
                            add_effect_light_sample(
                                camera.pos,
                                max_eff_d_sq,
                                grid,
                                center,
                                extent,
                                rgba,
                                tex_rgb,
                                glam::Vec3::ZERO,
                                false,
                                is_additive,
                            );
                        }
                        for q in walker_static_quads {
                            let p0 = glam::Vec3::from_array(q.vertices[0].position);
                            if (p0.x - camera.pos.x).abs() > max_eff_d
                                || (p0.z - camera.pos.z).abs() > max_eff_d
                            {
                                continue;
                            }
                            let p1 = glam::Vec3::from_array(q.vertices[1].position);
                            let p2 = glam::Vec3::from_array(q.vertices[2].position);
                            let p3 = glam::Vec3::from_array(q.vertices[3].position);
                            let center = (p0 + p1 + p2 + p3) * 0.25;
                            let extent = p0.distance(p3).max(p1.distance(p2)).clamp(0.6, 24.0);
                            let colors = &q.vertices;
                            let rgba = [
                                (colors[0].color[0]
                                    + colors[1].color[0]
                                    + colors[2].color[0]
                                    + colors[3].color[0])
                                    * 0.25,
                                (colors[0].color[1]
                                    + colors[1].color[1]
                                    + colors[2].color[1]
                                    + colors[3].color[1])
                                    * 0.25,
                                (colors[0].color[2]
                                    + colors[1].color[2]
                                    + colors[2].color[2]
                                    + colors[3].color[2])
                                    * 0.25,
                                (colors[0].color[3]
                                    + colors[1].color[3]
                                    + colors[2].color[3]
                                    + colors[3].color[3])
                                    * 0.25,
                            ];
                            let is_additive = q.destination_blend == 2
                                || q.source_blend == 2
                                || q.destination_blend == 4;
                            add_effect_light_sample(
                                camera.pos,
                                max_eff_d_sq,
                                grid,
                                center,
                                extent,
                                rgba,
                                glam::Vec3::ONE,
                                glam::Vec3::ZERO,
                                false,
                                is_additive,
                            );
                        }
                    }
                    // Temporally smooth & holdover effect lights so particle spawn/despawn
                    // gaps and animated flame pulses never cause strobing or flickering.
                    let night_boost = if crate::environment::night_factor(camera.time_of_day) > 0.4
                    {
                        1.30
                    } else {
                        1.0
                    };
                    for (&cell, &(pos_sum, bmin, bmax, col_sum, col_w, max_rad, max_lum, cnt)) in
                        grid.iter()
                    {
                        if cnt == 0 || col_w <= 1e-5 {
                            continue;
                        }
                        let pos = pos_sum / cnt as f32;
                        let span = (bmax - bmin).length();
                        let radius = (max_rad + span * 0.85).clamp(18.0, 68.0);
                        let mut colour = col_sum / col_w;
                        let peak = colour.x.max(colour.y).max(colour.z).max(1e-4);
                        if peak > 1.0 {
                            colour /= peak;
                        } else if peak < 0.75 {
                            colour *= (0.75 / peak).min(2.2);
                        }
                        let size_boost = (1.0 + span * 0.03).min(1.45);
                        let intensity =
                            ((1.60 + max_lum * 2.00) * size_boost * night_boost).clamp(1.60, 5.0);
                        seen_cells.insert(cell);
                        self.raywatcher_eff_light_cache
                            .entry(cell)
                            .and_modify(|c| {
                                c.pos = c.pos.lerp(pos, 0.18);
                                c.colour = c.colour.lerp(colour, 0.18);
                                c.radius = c.radius + (radius - c.radius) * 0.18;
                                c.intensity = c.intensity + (intensity - c.intensity) * 0.18;
                                c.miss_frames = 0;
                            })
                            .or_insert(CachedEffectLight {
                                pos,
                                colour,
                                radius,
                                intensity: intensity * 0.40,
                                miss_frames: 0,
                            });
                    }
                    let prune_d = params.far + 128.0;
                    let prune_d_sq = prune_d * prune_d;
                    self.raywatcher_eff_light_cache.retain(|cell, c| {
                        if !seen_cells.contains(cell) {
                            c.miss_frames += 1;
                            c.intensity *= 0.86;
                        }
                        c.miss_frames < 10
                            && c.intensity >= 0.08
                            && c.pos.distance_squared(camera.pos) <= prune_d_sq
                    });
                    let eff_lights = &mut self.raywatcher_effect_light_candidates;
                    eff_lights.clear();
                    eff_lights.extend(self.raywatcher_eff_light_cache.values().filter_map(|c| {
                        let dist_sq = c.pos.distance_squared(camera.pos);
                        let max_d = params.far + c.radius;
                        if dist_sq > max_d * max_d {
                            return None;
                        }
                        Some((
                            dist_sq,
                            crate::modules::raywatcher::frame::PointLight {
                                position: c.pos,
                                radius: c.radius,
                                colour: c.colour,
                                intensity: c.intensity,
                                casts_shadow: true,
                            },
                        ))
                    }));
                    eff_lights.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                    eff_lights.truncate(eff_slots);
                    point_lights.extend(eff_lights.drain(..));
                }
            }
            active_point_lights.extend(point_lights.drain(..).map(|(_, light)| light));
            // Dynamic RT Camera Light (Hotkey: L): always placed at slot 0 so it never gets culled.
            if settings.camera_light_enabled {
                let cam_int = settings.camera_light_intensity.clamp(0.5, 100.0);
                // When Walker is active, place the camera light slightly ahead and above the
                // third-person character so it lights the world instead of blasting the
                // character's back into a glowing silhouette.
                let cam_light_pos = if self.modules.walker_active() {
                    camera.pos + camera.direction() * 6.2 + glam::Vec3::new(0.0, 1.35, 0.0)
                } else {
                    camera.pos + camera.direction() * 1.2
                };
                let cam_light = crate::modules::raywatcher::frame::PointLight {
                    position: cam_light_pos,
                    radius: (18.0 + cam_int * 2.4).clamp(22.0, 180.0),
                    colour: crate::modules::raywatcher::plan::camera_light_rgb(
                        settings.camera_light_warmness,
                    ),
                    intensity: cam_int,
                    casts_shadow: true,
                };
                active_point_lights.insert(0, cam_light);
            }
        }
        let walker_pos = self.modules.walker_world_pos();
        self.raywatcher_dyn_rt_verts.clear();
        if walker_pos.is_some() {
            self.modules
                .walker_rt_triangles(&mut self.raywatcher_dyn_rt_verts, 4096);
        }
        // Walker geometry is inserted first. Capture this prefix so the
        // Raywatcher receiver mask never includes any later Populator actors.
        let walker_rt_vertex_count = self.raywatcher_dyn_rt_verts.len();
        if self.modules.populator_active() {
            self.modules.populator_rt_triangles(
                camera.pos,
                &mut self.raywatcher_dyn_rt_verts,
                16_384,
            );
        }
        // Raywatcher consumes the same shared object-motion surfaces as the
        // upscalers. Both precipitation and blended GFX sheets write them; do
        // not skip the copy just because the weather override is clear.
        let ray_weather = camera.weather_override.apply(camera.regional_light.map_or(
            crate::client_weather::WeatherSelection::default(),
            |light| light.weather_selection(),
        ));
        let effect_quad_count = self
            .models
            .as_ref()
            .map_or(0, |models| models.effect_quad_count());
        let has_object_motion = crate::client_weather::object_motion_sources_present(
            ray_weather,
            camera.underwater_depth > 0.0,
            effect_quad_count,
        ) || self.actor_motion_active;
        gpu.record(
            &self.device,
            &self.queue,
            encoder,
            &params,
            &plan,
            &settings,
            timestamp_queries,
            hardware_mode,
            &transport,
            &denoise,
            &self.object_mv,
            &self.object_coverage,
            &self.depth,
            active_water.as_slice(),
            active_point_lights.as_slice(),
            unjittered_vp,
            has_object_motion,
            walker_pos,
            &self.raywatcher_dyn_rt_verts[..walker_rt_vertex_count],
            &self.raywatcher_dyn_rt_verts,
        );
        let dxr_initializing = gpu.hardware_initializing();
        let dxr_failed = gpu.hardware_failed();
        self.modules
            .raywatcher_mut()
            .set_hardware_initializing(dxr_initializing);
        if dxr_initializing {
            self.modules.raywatcher_mut().set_init_progress(Some((
                0.85,
                "Building DXR acceleration structures on the GPU".into(),
            )));
        } else if hardware_mode && !dxr_failed && gpu.can_trace_this_frame(true) {
            self.modules
                .raywatcher_mut()
                .set_init_progress(Some((1.0, "Hardware ray tracing is ready".into())));
        } else if !hardware_mode {
            self.modules.raywatcher_mut().set_init_progress(None);
        }
        if dxr_failed {
            self.modules.raywatcher_mut().set_gpu_init_error(Some(
                "DXR initialization failed; check the Raywatcher log. Software fallback is being used when a CPU BVH is available.".into(),
            ));
        }
        if !gpu.traced_last_frame {
            return false;
        }
        let mut dlss_rr_ran = false;
        if plan.reconstruction
            == crate::modules::raywatcher::plan::RayReconstruction::DlssRayReconstruction
        {
            // Flush the trace encoder before NGX DLSS Ray Reconstruction runs
            // on the native DX12 command queue so it reads the freshly traced
            // ray grid and G-buffer guides.
            let pending = std::mem::replace(
                encoder,
                self.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("raywatcher post-rr"),
                    }),
            );
            self.queue.submit(Some(pending.finish()));
            let sdk_dir = self.modules.raywatcher().sdk_dir().to_path_buf();
            let view = camera.view_matrix();
            // Pass UNJITTERED projection to DLSS RR (jitter is already supplied via P_JITTER_X/Y).
            let proj = unjittered_vp * view.inverse();
            // Invariant: `raywatcher_record` bails out at the `let Some(gpu) =
            // self.raywatcher_gpu.as_mut() else { return; }` guard above and
            // nothing between there and here clears the option, so the GPU
            // state is always present when a DLSS-RR plan runs. The fallback
            // below only covers a reconstruct failure, never a missing GPU.
            debug_assert!(self.raywatcher_gpu.is_some());
            if let Some(gpu) = self.raywatcher_gpu.as_mut() {
                dlss_rr_ran = gpu.reconstruct_dlss_rr(
                    &self.device,
                    &self.queue,
                    encoder,
                    &sdk_dir,
                    &params,
                    &self.object_mv_view,
                    &self.object_coverage_view,
                    &self.depth_view,
                    reset_history,
                    layered,
                    plan.effects.reflections,
                    unjittered_vp,
                    view.to_cols_array_2d(),
                    proj.to_cols_array_2d(),
                    present_extent,
                );
                if !dlss_rr_ran {
                    if let Some(queries) = timestamp_queries {
                        encoder.write_timestamp(queries, crate::gpu::GPU_QUERY_RAY_DENOISE_START);
                    }
                    gpu.record_denoise(
                        &self.device,
                        &self.queue,
                        encoder,
                        &params,
                        &denoise,
                        &self.object_mv,
                        &self.object_coverage,
                        &self.depth,
                        settings.volumetrics_active(),
                        unjittered_vp,
                        has_object_motion,
                        timestamp_queries,
                    );
                    if let Some(queries) = timestamp_queries {
                        encoder.write_timestamp(queries, crate::gpu::GPU_QUERY_RAY_DENOISE_END);
                    }
                }
                let rr_err = gpu.dlss_rr_error().map(str::to_string);
                self.modules.raywatcher_mut().set_dlss_rr_error(rr_err);
            }
        }
        let rt_water_reflections = camera.water_reflections
            && camera.underwater_depth <= 0.0
            && self.raywatcher_overrides.reflection_pass;
        if dlss_rr_ran {
            // RR already upscaled to display resolution. Present it directly and
            // skip the regular upscaler for this frame.
            if let Some(gpu) = self.raywatcher_gpu.as_mut() {
                gpu.composite_rr_to_view(
                    &self.device,
                    &self.queue,
                    encoder,
                    present_view,
                    present_format,
                    present_extent,
                    layered,
                    rt_water_reflections,
                );
            }
            self.modules.raywatcher_mut().next_frame();
            return true;
        }
        // Composite the denoised RT lighting layer over the untouched raster
        // world target (or blit directly when DLSS RR already composited or
        // when `replace_raster` was explicitly opted into).
        if let Some(gpu) = self.raywatcher_gpu.as_mut() {
            gpu.composite_to(
                &self.device,
                &self.queue,
                encoder,
                destination,
                layered,
                dlss_rr_ran,
                rt_water_reflections,
            );
        }
        self.modules.raywatcher_mut().next_frame();
        false
    }

    fn render(
        &mut self,
        target: &wgpu::TextureView,
        target_raw: &wgpu::TextureView,
        matrix: Mat4,
        inverse_matrix: Mat4,
        camera: &Camera,
        w: u32,
        h: u32,
        // The camera moved discontinuously: every temporal consumer is told to
        // forget its history this frame, and the object-motion producers have to
        // obey the same cut or they hand the motion-vector pass a vector built
        // against a view that no longer exists.
        gpu_timestamps: Option<&wgpu::QuerySet>,
        reset_history: bool,
    ) {
        // Where this frame's CPU time goes, stage by stage. One line a second on
        // the `TimingFrame` channel; see `FrameBudget`.
        let mut stage_ms = [0f64; STAGE_COUNT];
        let mut lap_at = crate::diagnostics::enabled(crate::diagnostics::Channel::TimingFrame)
            .then(Instant::now);
        let mut frame_commands: Vec<FinishedCommand> = Vec::with_capacity(8);
        let mut e = self.device.create_command_encoder(&Default::default());
        self.scene_passes = 1;
        self.water_scissored = 0;
        self.water_scissor_cover = 0.;
        // Per-frame, per-view visibility of the resident terrain (`0x77e250`):
        // the same block walk the client runs before the level rule.
        // Both buffers are reused: this runs for every view of every frame.
        let spans = &self.spans;
        let terrain_runs = &mut self.terrain_runs;
        let terrain_gpu = &self.terrain_gpu;
        let far_terrain_runs = &mut self.far_terrain_runs;
        let far_span_count = terrain_gpu.far_span_count();
        let gpu_culls_near = terrain_gpu.gpu_culling_enabled();
        let fog_check_enabled = crate::diagnostics::enabled(crate::diagnostics::Channel::FogCheck);
        if gpu_culls_near && !fog_check_enabled {
            // Both near and far span bounds are compacted by the GPU later in
            // this command buffer. Do not walk either immutable span list on
            // the CPU just to discard the resulting draw records.
            terrain_runs.clear();
            far_terrain_runs.clear();
        } else if parallelize_terrain_culling(spans.len(), far_span_count) {
            // Keep the two large culls parallel when diagnostics request the
            // CPU reference path or the adapter lacks multi-draw indirect.
            crate::world_models_gpu::run_persistent_pair(
                || crate::terrain_residency::visible_block_runs_into(spans, matrix, terrain_runs),
                || terrain_gpu.visible_far_runs_into(matrix, far_terrain_runs),
            );
        } else {
            crate::terrain_residency::visible_block_runs_into(spans, matrix, terrain_runs);
            terrain_gpu.visible_far_runs_into(matrix, far_terrain_runs);
        }
        // Snapshot counts before releasing the disjoint field borrows; the
        // renderer's following &mut self calls must not overlap these borrows.
        let terrain_run_count = if fog_check_enabled || !gpu_culls_near {
            terrain_runs.len()
        } else {
            0
        };
        let far_terrain_run_count = if fog_check_enabled || !gpu_culls_near {
            far_terrain_runs.len()
        } else {
            0
        };
        let span_count = spans.len();
        // One indirect record per run, so the terrain itself is one call per mesh
        // instead of one call per run.
        self.queue_main_runs(matrix, &mut e);
        lap(STAGE_VISIBILITY, &mut stage_ms, &mut lap_at);
        // Raywatcher's decision is already on `self.raywatcher_overrides`: it was
        // made before this call, because the world pass must know which effects
        // not to draw. `begin_frame` copies it onto the snapshot, which is what
        // every uniform in this frame is made from.
        let frame = self.begin_frame(camera, w, h);
        self.weather.advance(camera.logic_delta_ms);
        let selected_weather = camera.regional_light.map_or(
            crate::client_weather::WeatherSelection::default(),
            |light| light.weather_selection(),
        );
        // The World tab's override replaces the area's own flag bits before any
        // view consumes them, so the main, reflection and above-water passes all
        // see one selection. `Auto` is the client's `0x421520` answer.
        let selected_weather = camera.weather_override.apply(selected_weather);
        let main_weather = if camera.underwater_depth > 0.0 {
            crate::client_weather::WeatherSelection::default()
        } else {
            selected_weather
        };
        let glow_parameters = frame.glow_parameters;
        let direction = frame.direction;
        let daylight = frame.daylight;
        let bounds = frame.bounds;
        let tree_bounds = frame.tree_bounds;
        let sun = frame.sun;
        let light = frame.light;
        // Only real scene effects allocate the chain; the retained screen-space
        // fog diagnostic is not an input (production fog is per material).
        let use_post = crate::view_settings::post_required_ex(
            camera.bloom,
            camera.sharpen,
            camera.underwater_depth > 0.,
            camera.client_gamma,
            camera.auto_pbr && camera.auto_pbr_contact_ao,
        );
        let post_view = if use_post {
            Some(self.post.scene_view())
        } else {
            None
        };
        let scene_target = post_view.as_ref().unwrap_or(target);
        let post_raw = if use_post {
            Some(self.post.scene_raw_view())
        } else {
            None
        };
        let scene_target_raw = post_raw.as_ref().unwrap_or(target_raw);
        // Fog is a uniform state of the main scene pass, not a separate view.
        let main_pass = if camera.active_fog().enabled {
            Pass::Fog
        } else {
            Pass::Main
        };
        let mut main_frame = frame;
        if let Some(pl) = self.raywatcher_active_point_lights.first() {
            main_frame.pbr_pt_pos = [pl.position.x, pl.position.y, pl.position.z, pl.radius];
            main_frame.pbr_pt_col = [pl.colour.x, pl.colour.y, pl.colour.z, pl.intensity];
        }
        let normal = main_frame.uniform(
            matrix,
            [direction.x, direction.y, direction.z, daylight],
            frame.clip,
            frame.fog_range,
            [
                frame.fog_color[0],
                frame.fog_color[1],
                frame.fog_color[2],
                if camera.auto_pbr {
                    camera.auto_pbr_terrain_relief * self.auto_pbr_budget.scale()
                } else {
                    0.
                },
            ],
            // The world atlases are mipmapped and the world is drawn below the
            // display resolution whenever an upscaler runs; the bias is what
            // keeps the mip choice tied to the display size.
            [
                crate::render_scale::mip_bias(),
                crate::render_scale::mip_gradient_scale(),
                crate::auto_pbr::pack_params_ex(camera.auto_pbr, camera.auto_pbr_intensity, camera.auto_pbr_relief * self.auto_pbr_budget.scale(), camera.auto_pbr_specular, camera.auto_pbr_wetness, camera.auto_pbr_debug),
                0.,
            ],
        );
        // The two 10-point depth probes are debug-only; do not run them on normal frames.
        if crate::diagnostics::enabled(crate::diagnostics::Channel::FogCheck) {
            let fog_window_cap = crate::terrain_cutoff::fog_cap(
                frame.bounds,
                camera.pos.to_array(),
                w as f32 / h.max(1) as f32,
            );
            let fog_fit_expected = camera.active_fog().enabled
                && camera.underwater_depth <= 0.
                && fog_window_cap.is_some();
            let fog_fit_changed = (frame.active_fog_range[0] - camera.active_fog().start).abs()
                > 0.01
                || (frame.active_fog_range[1] - camera.active_fog().end).abs() > 0.01;
            // Sample the exact camera-space depth the terrain shader evaluates at a
            // 3x3 grid over the resident window, plus the camera's XZ position. The
            // two Y planes bracket the common camera-to-ground offset without
            // requiring any environment variable or visual diagnostic mode.
            let fog_probe_eye = fog_depth_probe(
                matrix,
                frame.bounds,
                camera.pos.to_array(),
                camera.pos.y,
                frame.active_fog_range,
            );
            let fog_probe_eye_minus_160 = fog_depth_probe(
                matrix,
                frame.bounds,
                camera.pos.to_array(),
                camera.pos.y - 160.,
                frame.active_fog_range,
            );
            // A focused capture for the long-standing outdoor-fog regression. Keep
            // the authored source, camera-selected result and bytes sent to the
            // terrain shader in one timestamped record so they can be compared
            // without guessing which stage changed the values.
            crate::diag!(
                FogCheck,
                "camera=({:.3},{:.3},{:.3}) yaw={:.6} pitch={:.6} far={:.3} viewport={}x{} underwater_depth={:.3} atmospheric_fog={} air_authored=(start={:.3},end={:.3},color={:?},density={:.6}) underwater_authored=(start={:.3},end={:.3},color={:?},density={:.6}) active_camera=(enabled={},start={:.3},end={:.3},color={:?}) frame_fog_range={:?} frame_active_fog_range={:?} frame_fog_color={:?} frame_active_fog_color={:?} gpu_uniform_fog_range={:?} gpu_uniform_fog_color={:?} main_pass_fogged={} matrix_cols={:?} daylight={:.4} terrain_cutoff={} fog_window_cap={:?} fog_fit_expected={} fog_fit_changed={} fog_depth_probe_eye={:?} fog_depth_probe_eye_minus_160={:?} bounds={:?} terrain_runs={} far_terrain_runs={} spans={} water_batches={} use_post={} water_reflections={} bloom={} sharpen={} reset_history={} depth_contract=terrain_fs_uses_camera_matrix_world_position_depth",
                camera.pos.x, camera.pos.y, camera.pos.z, camera.yaw, camera.pitch,
                camera.far, w, h, camera.underwater_depth, camera.atmospheric_fog,
                camera.air_fog.start, camera.air_fog.end, camera.air_fog.color, camera.air_fog.density,
                camera.underwater_fog.start, camera.underwater_fog.end, camera.underwater_fog.color, camera.underwater_fog.density,
                camera.active_fog().enabled, camera.active_fog().start, camera.active_fog().end, camera.active_fog().color,
                frame.fog_range, frame.active_fog_range, frame.fog_color, frame.active_fog_color,
                normal.fog_range, normal.fog_color, camera.active_fog().enabled, matrix.to_cols_array(),
                daylight, self.detail.terrain_cutoff, fog_window_cap, fog_fit_expected, fog_fit_changed, fog_probe_eye, fog_probe_eye_minus_160, frame.bounds, terrain_run_count, far_terrain_run_count, span_count,
                self.water_batches.len(), use_post, camera.water_reflections, camera.bloom,
                camera.sharpen, reset_history
            );
        }

        self.queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&normal));
        let rt_water_reflections = camera.water_reflections
            && camera.underwater_depth <= 0.0
            && self.raywatcher_overrides.reflection_pass;
        let water_fog = crate::water_gpu::surface_fog_range(frame.fog_range, rt_water_reflections);
        self.water.update(
            &self.queue,
            &crate::water_gpu::WaterUniform {
                matrix: matrix.to_cols_array_2d(),
                inverse_matrix: inverse_matrix.to_cols_array_2d(),
                eye_time: [camera.pos.x, camera.pos.y, camera.pos.z, frame.elapsed],
                size: [
                    w as f32,
                    h as f32,
                    camera.far,
                    if camera.water_reflections { 1. } else { 0. },
                ],
                animation: [
                    crate::water_gpu::normal_phase(frame.elapsed64),
                    camera.underwater_fog.end,
                    0.,
                    crate::water_gpu::normal_offset_angle(frame.elapsed64),
                ],
                edge_mode: [if camera.water_reflections { 1. } else { 0. }, 0., 0., 0.],
                // Use the same effective (terrain-window-fitted) fog range and
                // colour as terrain, so water disappears at the same view depth.
                fog: water_fog,
                fog_color: frame.fog_color,
            },
        );
        self.simple_water.update(
            &self.queue,
            matrix,
            frame.elapsed64,
            frame.fog_range,
            frame.fog_color,
        );
        let reflection = self.water.reflection();
        let reflect_depth = self.water.depth();
        let refraction = self.water.refraction();
        let scene_color = self.water.scene();
        let scene_depth = self.depth_view.clone();
        let resident_bounds = self.resident_bounds();
        // The main view's unjittered view-projection. `matrix` carries the
        // upscaler's sub-pixel jitter, and a motion vector must not: it describes
        // where the surface was, not where this frame sampled it. Same expression
        // the caller derives its own `unjittered_vp` from, so the vectors agree
        // with the ones the reprojection pass writes.
        let unjittered_vp = camera.matrix(w, h, camera.far);
        if let Some(queries) = gpu_timestamps {
            e.write_timestamp(queries, GPU_QUERY_SCENE_START);
        }
        // Tree LOD is a compute pass whose indirect arguments are consumed by
        // the main scene draw below. Record it into this frame encoder rather
        // than submitting a separate command buffer before rendering.
        let frustum = crate::world_objects::frustum_planes_from_matrix(matrix.to_cols_array());
        self.far_trees.update_resident_lods(
            &self.queue,
            &mut e,
            camera.pos.to_array(),
            self.detail.tree_lod_scale * lod_scale(self.detail.scenery_quality, Class::Trees),
            resident_bounds,
            frustum,
        );
        // The object-motion attachment is cleared here, before any pass that may
        // write it, so a frame with no producer still hands the motion-vector
        // pass a zeroed surface instead of the previous frame's vectors.
        // Skip both full-resolution attachment clears when no temporal upscaler,
        // TAA, frame generator, or Raywatcher pass reads them this frame.
        if self.motion_consumers_active {
            let _pass = e.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("object motion clear"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.object_mv_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.object_coverage_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    }),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        // One frustum for the whole frame: the main scene, its models and both
        // refraction passes all read the same matrix, and this used to be
        // extracted from it three times per frame.
        // Classify water batches once for this view. The same visible set drives
        // the main depth-copy decision, optional refraction copy, and later water
        // rendering; repeating the four-corner clip test in each consumer wastes
        // CPU time in zones with many authored water surfaces.
        let mut visible = std::mem::take(&mut self.visible_water_batches);
        visible.clear();
        visible.extend(
            self.water_batches
                .iter()
                .filter(|b| b.visible(matrix))
                .cloned(),
        );
        let has_visible_complex_water = visible.iter().any(|b| !b.simple);
        // When there is no mirrored scene view, camera uniforms are stable for
        // every command buffer in this frame. Collect the main scene, water
        // surfaces, shoreline and post chain and submit them together.
        let defer_frame_submit = true;

        // The main depth is copied into the water's `terrain_depth` for the edge
        // reconstruction, which only the water surface reads (and only when it is
        // above the plane). No water plane on screen, no reader.
        let water_edge_reads_terrain_depth = has_visible_complex_water;
        lap(STAGE_SETUP, &mut stage_ms, &mut lap_at);
        let hiz_matrix = matrix.to_cols_array_2d();
        // Hi-Z reuse is deliberately restricted to an exactly unchanged main
        // view with no animated model/tree/effect/weather or water contributors.
        // If anything can move independently of the camera, we fall back to
        // frustum-only culling rather than trusting stale occluders.
        let hiz_safe_for_static_view = !reset_history
            && self.world_done
            && self.hiz_view_projection == Some(hiz_matrix)
            && !self
                .models
                .as_ref()
                .is_some_and(|world| world.has_dynamic_occluders())
            && self.far_trees.batch_count() == 0
            && self.cloud.is_none()
            && !camera.world_effects
            && !self.modules.walker_active()
            && !self.modules.populator_active();
        let main_hiz = if hiz_safe_for_static_view {
            self.hiz.as_ref().map(|pyramid| (pyramid, hiz_matrix))
        } else {
            None
        };
        Self::prepare_opaque_culling(
            &self.device,
            &self.queue,
            self.shared.format,
            &self.shared.scenery_pipeline,
            &self.shared.sdr_blend_pipeline,
            &self.world_pages,
            self.world_done,
            &mut self.world_draw_cmds,
            &mut self.local_pages,
            &mut e,
            main_pass,
            &frustum,
            0,
            false,
            main_hiz,
            Some((hiz_matrix, w, h)),
        );
        self.draw_opaque(
            &mut e,
            "main scene",
            &scene_color,
            &scene_depth,
            &self.bind,
            false,
            false,
            main_pass,
            ViewRuns::Main,
            if water_edge_reads_terrain_depth {
                Some(&self.depth)
            } else {
                None
            },
            None,
            &frustum,
            None,
            {
                let f = camera.active_fog();
                (f.enabled && f.end > 0.0).then(|| (camera.pos.to_array(), f.end * 1.15))
            },
        );
        lap(STAGE_OPAQUE, &mut stage_ms, &mut lap_at);
        let model_target = self.water.scene_raw();
        self.draw_models(
            &mut e,
            &model_target,
            &scene_depth,
            &normal,
            camera,
            Pass::Main,
            true,
            &frustum,
            unjittered_vp,
        );
        lap(STAGE_MODELS, &mut stage_ms, &mut lap_at);
        self.draw_addons(
            &mut e,
            &model_target,
            &scene_depth,
            &normal,
            camera,
            Pass::Main,
            None,
        );
        self.record_actor_motion(&mut e, camera, w, h, unjittered_vp);
        lap(STAGE_ADDONS, &mut stage_ms, &mut lap_at);
        if let Some(cloud) = &self.cloud {
            cloud.draw(
                &self.queue,
                &mut e,
                &scene_color,
                &scene_depth,
                matrix,
                camera.yaw,
                camera.pitch,
                camera.cloud_detail,
                daylight,
                camera.active_fog(),
                normal.clip,
                // Write cloud depth coverage only when a motion-vector,
                // temporal upscaler, frame-gen, or Raywatcher pass reads it.
                self.motion_consumers_active,
                None,
            );
        }
        self.weather.draw(
            &self.queue,
            &mut e,
            &scene_color,
            &scene_depth,
            // Main view only: this depth is what the motion-vector pass and the
            // upscalers read, and this pass also records each particle's own
            // motion in the object-motion attachment.
            &self.object_mv_view,
            &self.object_coverage_view,
            (w, h),
            unjittered_vp,
            matrix,
            camera.pos,
            camera.yaw,
            camera.pitch,
            camera.active_fog(),
            normal.clip,
            main_weather,
            self.motion_consumers_active,
            reset_history,
            None,
        );
        // Water renders after pyramid.encode(), so visible water planes do not
        // contaminate the opaque depth pyramid used for static occlusion.
        let hiz_frame_is_static = crate::indirect_args::multi_draw(&self.device)
            && self.world_done
            && self.models.is_none()
            && self.far_trees.batch_count() == 0
            && self.cloud.is_none()
            && !camera.world_effects
            && !self.modules.walker_active()
            && !self.modules.populator_active();
        if hiz_frame_is_static {
            if let Some(pyramid) = self.hiz.as_ref() {
                // Identical static views reuse their existing pyramid rather
                // than rebuilding the same reduction every frame.
                if self.hiz_view_projection != Some(hiz_matrix) {
                    pyramid.encode(&self.device, &mut e, &scene_depth);
                    self.hiz_view_projection = Some(hiz_matrix);
                }
            } else {
                self.hiz_view_projection = None;
            }
        } else {
            self.hiz_view_projection = None;
        }
        // Two full-resolution copies that only the water and the post chain can
        // read, so neither runs when nothing reads it: the refraction copy feeds
        // the per-plane refraction renders and the water surface's own sampling,
        // and both of those exist only for a visible non-simple water plane. A
        // land view — or any view with the water off screen — used to pay for a
        // full-frame texture copy every frame. The depth copy is the post chain's
        // input and only that (`sample_depth` is read by `PostGpu::render`
        // alone), so it follows `use_post`.
        // With reflections on, every visible non-simple plane renders its own
        // refraction target (clearing all of it) before its surface is drawn, so
        // this copy can never be read: the only frame that needs it is one with
        // reflections off, where no per-plane pass runs and the surface still
        // samples the refraction by screen UV.
        if !camera.water_reflections && has_visible_complex_water {
            self.water.copy_scene_to_refraction(&mut e);
        }
        // All production PostGpu::render calls disable screen-space fog, and
        // `fog_scene` is the only post shader that reads `@binding(3) depth`.
        // Skip the full-resolution Depth32Float copy (8.3 MiB @ 1080p /
        // 33.2 MiB @ 4K per frame) unless a caller enables screen-space fog.
        let post_reads_depth = false;
        if use_post && post_reads_depth {
            self.water.copy_depth(&mut e, &self.depth);
        }
        self.water.blit(&mut e, scene_target);
        if let Some(queries) = gpu_timestamps {
            e.write_timestamp(queries, GPU_QUERY_SCENE_END);
        }
        if defer_frame_submit {
            frame_commands.push(FinishedCommand::from_encoder(e));
        } else {
            self.queue.submit(Some(e.finish()));
        }
        lap(STAGE_ATMOSPHERE, &mut stage_ms, &mut lap_at);
        // Diagnostic mode for exercising window/input UI on memory-limited software GPUs.
        if ui_test() {
            if use_post {
                if let Some(command) = self.post.render(
                    &self.device,
                    &self.queue,
                    target,
                    &self.water.sample_depth(),
                    w,
                    h,
                    frame.elapsed,
                    camera.far,
                    camera.underwater_depth,
                    camera.active_environment_fog(),
                    false, // no screen-space fog; scene geometry uses material fog
                    false,
                    camera.bloom,
                    camera.bloom_strength,
                    glow_parameters,
                    camera.client_gamma,
                    camera.gamma_setting,
                ) {
                    frame_commands.push(FinishedCommand::Ready(command));
                }
            }
            submit_finished_commands(&self.queue, &mut frame_commands);
            self.visible_water_batches = visible;
            self.end_frame(stage_ms, lap_at);
            return;
        }

        // The reflection texture is reused only after its previous water draw is
        // submitted. Each distinct height gets its own mirror and clip plane.
        visible.sort_by(|a, b| {
            b.distance_squared(camera.pos)
                .total_cmp(&a.distance_squared(camera.pos))
        });
        if water_debug() {
            static LOG_ONCE: std::sync::Once = std::sync::Once::new();
            LOG_ONCE.call_once(|| {
                eprintln!(
                    "Visible water reflection planes: {:?}",
                    visible.iter().map(|b| b.height).collect::<Vec<_>>()
                );
            });
        }
        if !camera.water_reflections {
            let mut e = self.device.create_command_encoder(&Default::default());
            for batch in &visible {
                if batch.simple {
                    self.simple_water.draw(
                        &mut e,
                        scene_target_raw,
                        &scene_depth,
                        &self.vertex,
                        &self.index,
                        batch.start,
                        batch.end,
                    );
                    continue;
                }
                self.water.draw_water(
                    &mut e,
                    scene_target,
                    &scene_depth,
                    &self.vertex,
                    &self.index,
                    batch.start,
                    batch.end,
                );
            }
            frame_commands.push(FinishedCommand::from_encoder(e));
            lap(STAGE_EXTRA_VIEWS, &mut stage_ms, &mut lap_at);
            if let Some(shore) = &self.shore {
                let mut shore_enc = self.device.create_command_encoder(&Default::default());
                shore.draw_into(
                    &mut shore_enc,
                    &self.queue,
                    scene_target_raw,
                    &scene_depth,
                    matrix,
                    camera.pos,
                    1. - daylight,
                    frame.elapsed,
                    self.resident_bounds(),
                    frame.fog_range,
                    frame.fog_color,
                );
                if use_post {
                    frame_commands.push(FinishedCommand::from_encoder(shore_enc));
                } else {
                    frame_commands.push(FinishedCommand::Ready(shore_enc.finish()));
                }
            }
            {
                let mut fx_enc = self.device.create_command_encoder(&Default::default());
                self.draw_main_effects(&mut fx_enc, scene_target_raw, &scene_depth, unjittered_vp);
                frame_commands.push(FinishedCommand::Ready(fx_enc.finish()));
            }
            if use_post {
                let mut post_enc = self.device.create_command_encoder(&Default::default());
                self.post.render_into(
                    &self.device,
                    &self.queue,
                    &mut post_enc,
                    target,
                    &self.water.sample_depth(),
                    w,
                    h,
                    frame.elapsed,
                    camera.far,
                    camera.underwater_depth,
                    camera.active_environment_fog(),
                    false, // no screen-space fog; scene geometry uses material fog
                    false,
                    camera.bloom,
                    camera.bloom_strength,
                    glow_parameters,
                    camera.client_gamma,
                    camera.gamma_setting,
                );
                frame_commands.push(FinishedCommand::Ready(post_enc.finish()));
            }
            submit_finished_commands(&self.queue, &mut frame_commands);
            self.visible_water_batches = visible;
            lap(STAGE_POST, &mut stage_ms, &mut lap_at);
            self.end_frame(stage_ms, lap_at);
            return;
        }
        // How far the water surface samples away from itself, in UV: the shader
        // displaces by the full decoded X/Z normal vector times `edge² * 0.25`.
        // normal_extent measures that vector length (up to sqrt(2)); the extra
        // 0.01 covers the linear-filter footprint at the scissor boundary.
        let water_margin = (0.25 * self.water.normal_extent() + 0.01).clamp(0.02, 0.37);
        // One scissor rectangle for all water passes of this frame, so the shared
        // reflection/refraction targets are written over every texel any visible
        // water surface can sample. `None` keeps the full target as before.
        let water_scissor = water_view_scissor_union(matrix, w, h, &visible, water_margin);
        // One main pass, then a mirror and a refraction pass per non-simple plane
        // below. Nothing here is duplicated work to remove — a mirror is a mirror
        // — but the count is what decides how much world the frame rasterises, so
        // it goes into the `TimingFrame` line rather than staying invisible.
        self.reflection_frame_index = self.reflection_frame_index.wrapping_add(1);
        let reflection_view_key = matrix.to_cols_array_2d();
        let reflection_plane_key = visible.first().map(|batch| batch.height);
        let reflection_scene_is_static = camera.water_reflections
            && !rt_water_reflections
            && camera.underwater_depth <= 0.0
            && visible.len() == 1
            && !visible[0].simple
            && !self
                .models
                .as_ref()
                .is_some_and(|world| world.has_dynamic_occluders())
            && self.far_trees.batch_count() == 0
            && self.cloud.is_none()
            && !camera.world_effects
            && !self.modules.walker_active()
            && !self.modules.populator_active();
        let reflection_cache_matches = reflection_scene_is_static
            && self.reflection_cached_view == Some(reflection_view_key)
            && self.reflection_cached_plane == reflection_plane_key;
        let skip_reflection_update = reflection_cache_matches;
        if !reflection_scene_is_static {
            self.reflection_cached_view = None;
            self.reflection_cached_plane = None;
        }
        self.scene_passes = 1 + visible
            .iter()
            .filter(|batch| !batch.simple)
            .map(|_| if rt_water_reflections { 1 } else { 2 })
            .sum::<u32>();
        if skip_reflection_update {
            self.scene_passes = self.scene_passes.saturating_sub(1);
        }
        let reflected_uniform_size = std::mem::size_of::<Uniform>() as u64;
        let reflected_staging_stride = reflected_uniform_size.next_multiple_of(256);
        let mut reflected_stage_slot = 0usize;
        let mut simple_encoder: Option<wgpu::CommandEncoder> = None;
        for (batch_idx, batch) in visible.iter().enumerate() {
            if batch.simple {
                if simple_encoder.is_none() {
                    let enc = self.device.create_command_encoder(&Default::default());
                    simple_encoder = Some(enc);
                }
                let e = simple_encoder.as_mut().unwrap();
                self.simple_water.draw(
                    e,
                    scene_target_raw,
                    &scene_depth,
                    &self.vertex,
                    &self.index,
                    batch.start,
                    batch.end,
                );
                continue;
            }
            if let Some(e) = simple_encoder.take() {
                frame_commands.push(FinishedCommand::from_encoder(e));
            }
            let plane = batch.height;
            // Both refraction branches draw through the main matrix, and the
            // water surface reads their output by screen UV displaced by at most
            // a quarter. Everything outside this rectangle is shaded today and
            // read by nobody.
            let refraction_scissor: Option<[u32; 4]> = water_scissor;
            let refraction_frustum = water_scissor_ndc_rect((w, h), refraction_scissor)
                .map(|rect| scissor_frustum(matrix, rect))
                .unwrap_or(frustum);
            if let Some([_, _, sw, sh]) = refraction_scissor {
                self.water_scissored += 1;
                self.water_scissor_cover += (sw as f32 * sh as f32) / (w as f32 * h as f32);
            }
            // Render the same plane-specific view at every camera distance.
            // A screen-space copy of the main scene is not an equivalent
            // refraction source: its sky/fog and above/below-water clipping
            // differ from the native water view. The scissor bounds the work.
            if !self.terrain_gpu.gpu_culling_enabled() && !frame_commands.is_empty() {
                submit_finished_commands(&self.queue, &mut frame_commands);
            }
            let mut re = self.device.create_command_encoder(&Default::default());
            self.queue_water_main_runs(matrix, (w, h), refraction_scissor, batch_idx, &mut re);
            if camera.pos.y > plane {
                // Client 0x7cc6ac-0x7cc8b5: render below this plane into
                // refraction, cleared to the region's water fog color. Fog
                // distances start just beyond the eye-to-plane height and
                // extend by 55% of the configured underwater fog end.
                let fog_range = crate::water_gpu::refraction_fog_range(
                    camera.pos.y,
                    plane,
                    camera.underwater_fog.end,
                );
                let mut refracted = normal;
                refracted.clip = [plane, -1., 1., normal.clip[3]];
                // Clipped refraction binds the water fog color with the
                // plane-relative range for every material of that pass.
                let pass_fog = crate::fog_matrix::refraction_fog(
                    crate::fog_matrix::Fog {
                        start: camera.underwater_fog.start,
                        end: camera.underwater_fog.end,
                        color: camera.underwater_fog.color,
                        enabled: true,
                    },
                    fog_range[0],
                    fog_range[1],
                );
                refracted.fog_range = pass_fog.range();
                refracted.fog_color = pass_fog.color4();
                if reflected_stage_slot >= 16 {
                    if !frame_commands.is_empty() {
                        submit_finished_commands(&self.queue, &mut frame_commands);
                    }
                    reflected_stage_slot = 0;
                }
                let reflected_offset = reflected_stage_slot as u64 * reflected_staging_stride;
                reflected_stage_slot += 1;
                self.queue.write_buffer(
                    &self.reflected_staging,
                    reflected_offset,
                    bytemuck::bytes_of(&refracted),
                );
                let water_is_srgb = self.water.is_srgb();
                let linear = |x: f32| -> f64 {
                    let x = x.clamp(0., 1.);
                    if !water_is_srgb {
                        return x as f64;
                    }
                    if x <= 0.04045 {
                        (x / 12.92) as f64
                    } else {
                        (((x + 0.055) / 1.055).powf(2.4)) as f64
                    }
                };
                let fog = camera.underwater_fog.color;
                re.copy_buffer_to_buffer(
                    &self.reflected_staging,
                    reflected_offset,
                    &self.reflected_uniform,
                    0,
                    reflected_uniform_size,
                );
                self.far_trees.update_resident_lods(
                    &self.queue,
                    &mut re,
                    camera.pos.to_array(),
                    self.detail.tree_lod_scale
                        * lod_scale(self.detail.scenery_quality, Class::Trees),
                    resident_bounds,
                    refraction_frustum,
                );
                Self::prepare_opaque_culling(
                    &self.device,
                    &self.queue,
                    self.shared.format,
                    &self.shared.scenery_pipeline,
                    &self.shared.sdr_blend_pipeline,
                    &self.world_pages,
                    self.world_done,
                    &mut self.world_draw_cmds,
                    &mut self.local_pages,
                    &mut re,
                    Pass::Refraction,
                    &refraction_frustum,
                    1 + batch_idx * 2,
                    true,
                    None,
                    Some((matrix.to_cols_array_2d(), w, h)),
                );
                self.draw_opaque(
                    &mut re,
                    "underwater refraction",
                    &refraction,
                    &reflect_depth,
                    &self.reflected_bind,
                    true,
                    false,
                    // Queued as `refracted = normal`: the main matrix, so the
                    // main view's blocks are the right set.
                    Pass::Refraction,
                    ViewRuns::Water,
                    None,
                    Some(wgpu::Color {
                        r: linear(fog[0]),
                        g: linear(fog[1]),
                        b: linear(fog[2]),
                        a: 1.,
                    }),
                    &refraction_frustum,
                    refraction_scissor,
                    Some((camera.pos.to_array(), fog_range[1].max(16.0) + 16.0)),
                );
                let model_view = self.water.refraction_raw();
                self.draw_addons(
                    &mut re,
                    &model_view,
                    &reflect_depth,
                    &refracted,
                    camera,
                    Pass::Refraction,
                    refraction_scissor,
                );
                // Append edge-alpha rendering to the refraction command
                // buffer. It targets the same refraction image and must run
                // after the clipped scene, so a separate queue submission is
                // unnecessary; command order within this encoder is sufficient.
                self.water.render_edge(
                    &mut re,
                    &self.queue,
                    matrix,
                    plane,
                    bounds,
                    &reflect_depth,
                    self.terrain_gpu.edge_mesh(),
                    self.terrain_gpu.near_mesh(),
                    crate::terrain_gpu::near_terrain_base_vertex,
                    refraction_scissor,
                    &self.water_far_terrain_runs,
                    &self.water_terrain_runs,
                );
                frame_commands.push(FinishedCommand::from_encoder(re));
            } else {
                // Client 0x7cca50 renders the sky and the scene above this
                // water height into its refraction target, using air fog.
                let mut above = normal;
                above.clip = [plane, 1., 1., normal.clip[3]];
                // 0x7cca50: the below-surface scene is drawn with air fog even
                // while the camera is underwater.
                let above_fog = crate::fog_matrix::below_surface_fog(camera.outdoor_fog());
                above.fog_range = above_fog.range();
                above.fog_color = above_fog.color4();
                if reflected_stage_slot >= 16 {
                    if !frame_commands.is_empty() {
                        submit_finished_commands(&self.queue, &mut frame_commands);
                    }
                    reflected_stage_slot = 0;
                }
                let reflected_offset = reflected_stage_slot as u64 * reflected_staging_stride;
                reflected_stage_slot += 1;
                self.queue.write_buffer(
                    &self.reflected_staging,
                    reflected_offset,
                    bytemuck::bytes_of(&above),
                );
                re.copy_buffer_to_buffer(
                    &self.reflected_staging,
                    reflected_offset,
                    &self.reflected_uniform,
                    0,
                    reflected_uniform_size,
                );
                self.far_trees
                    .update_resident_frustum(&self.queue, &mut re, refraction_frustum);
                Self::prepare_opaque_culling(
                    &self.device,
                    &self.queue,
                    self.shared.format,
                    &self.shared.scenery_pipeline,
                    &self.shared.sdr_blend_pipeline,
                    &self.world_pages,
                    self.world_done,
                    &mut self.world_draw_cmds,
                    &mut self.local_pages,
                    &mut re,
                    Pass::Refraction,
                    &refraction_frustum,
                    1 + batch_idx * 2,
                    true,
                    None,
                    Some((matrix.to_cols_array_2d(), w, h)),
                );
                self.draw_opaque(
                    &mut re,
                    "above-water refraction",
                    &refraction,
                    &reflect_depth,
                    &self.reflected_bind,
                    true,
                    false,
                    // Queued as `above = normal`: the main matrix again.
                    Pass::Refraction,
                    ViewRuns::Water,
                    None,
                    None,
                    &refraction_frustum,
                    refraction_scissor,
                    (above_fog.enabled && above_fog.end > 0.0)
                        .then(|| (camera.pos.to_array(), above_fog.end * 1.15)),
                );
                if let Some(cloud) = &self.cloud {
                    cloud.draw(
                        &self.queue,
                        &mut re,
                        &refraction,
                        &reflect_depth,
                        matrix,
                        camera.yaw,
                        camera.pitch,
                        camera.cloud_detail,
                        daylight,
                        above_fog,
                        above.clip,
                        // The refraction view's depth is not a motion-vector
                        // input; leave it untouched.
                        false,
                        refraction_scissor,
                    );
                }
                self.weather.draw(
                    &self.queue,
                    &mut re,
                    &refraction,
                    &reflect_depth,
                    &self.object_mv_view,
                    &self.object_coverage_view,
                    (w, h),
                    unjittered_vp,
                    matrix,
                    camera.pos,
                    camera.yaw,
                    camera.pitch,
                    above_fog,
                    above.clip,
                    selected_weather,
                    // The refraction view's depth feeds the water, not the
                    // motion vectors.
                    false,
                    false,
                    refraction_scissor,
                );
                // Ornamental EC models enter refraction only from underwater;
                // the host player follows its own AABB gate in either view.
                let model_view = self.water.refraction_raw();
                if camera.underwater_depth > 0. {
                    self.draw_models(
                        &mut re,
                        &model_view,
                        &reflect_depth,
                        &above,
                        camera,
                        Pass::Refraction,
                        false,
                        &refraction_frustum,
                        unjittered_vp,
                    );
                }
                self.draw_addons(
                    &mut re,
                    &model_view,
                    &reflect_depth,
                    &above,
                    camera,
                    Pass::Refraction,
                    refraction_scissor,
                );
                self.water.draw_water(
                    &mut re,
                    scene_target,
                    &scene_depth,
                    &self.vertex,
                    &self.index,
                    batch.start,
                    batch.end,
                );
                frame_commands.push(FinishedCommand::from_encoder(re));
                continue;
            }
            if rt_water_reflections {
                // Above-water refraction is already rendered. Batch the water
                // surface draw into `simple_encoder` so we skip redundant
                // per-batch command encoders and queue submissions.
                let e = simple_encoder
                    .get_or_insert_with(|| self.device.create_command_encoder(&Default::default()));
                self.water.draw_water(
                    e,
                    scene_target,
                    &scene_depth,
                    &self.vertex,
                    &self.index,
                    batch.start,
                    batch.end,
                );
                continue;
            }
            if skip_reflection_update {
                // Only one static plane is visible and the reflected camera is
                // unchanged. Keep the last half-resolution reflection and batch
                // this frame's water surface draw without a separate submit.
                let e = simple_encoder
                    .get_or_insert_with(|| self.device.create_command_encoder(&Default::default()));
                self.water.draw_water(
                    e,
                    scene_target,
                    &scene_depth,
                    &self.vertex,
                    &self.index,
                    batch.start,
                    batch.end,
                );
                continue;
            }
            let flip = Mat4::from_translation(Vec3::new(0., 2. * plane, 0.))
                * Mat4::from_scale(Vec3::new(1., -1., 1.));
            let reflected_frustum =
                crate::world_objects::frustum_planes_from_matrix((matrix * flip).to_cols_array());
            let reflected = Uniform {
                matrix: (matrix * flip).to_cols_array_2d(),
                direction: [direction.x, -direction.y, direction.z, daylight],
                // The water reflection cancels the main projection's X flip,
                // so the original front-face winding applies again.
                clip: [
                    plane,
                    if camera.pos.y >= plane { 1. } else { -1. },
                    0.,
                    if camera.model_backface_culling {
                        0.
                    } else {
                        1.
                    },
                ],
                bounds,
                tree_bounds,
                sun,
                light,
                region_ambient: frame.region_ambient,
                region_diffuse: frame.region_diffuse,
                region_direction: frame.region_direction,
                grass_eye: [
                    camera.pos.x,
                    camera.pos.y,
                    camera.pos.z,
                    if camera.grass_distance_fade { 1. } else { 0. },
                ],
                grass_wind: frame.grass_wind,
                grass_history: frame.grass_history,
                fog_range: frame.fog_range,
                fog_color: frame.fog_color,
                lod: [0., 1., 0., 0.],
                pbr_pt_pos: [0.; 4],
                pbr_pt_col: [0.; 4],
            };
            if reflected_stage_slot >= 16 {
                if !frame_commands.is_empty() {
                    submit_finished_commands(&self.queue, &mut frame_commands);
                }
                reflected_stage_slot = 0;
            }
            let reflected_offset = reflected_stage_slot as u64 * reflected_staging_stride;
            reflected_stage_slot += 1;
            self.queue.write_buffer(
                &self.reflected_staging,
                reflected_offset,
                bytemuck::bytes_of(&reflected),
            );
            let reflection_extent = self.water.reflection_extent();
            let reflection_scissor = scale_water_scissor(water_scissor, (w, h), reflection_extent);
            let reflection_frustum = water_scissor_ndc_rect(reflection_extent, reflection_scissor)
                .map(|rect| scissor_frustum(matrix * flip, rect))
                .unwrap_or(reflected_frustum);
            let mut e = self.device.create_command_encoder(&Default::default());
            e.copy_buffer_to_buffer(
                &self.reflected_staging,
                reflected_offset,
                &self.reflected_uniform,
                0,
                reflected_uniform_size,
            );
            self.queue_reflected_runs(matrix * flip, reflection_extent, reflection_scissor, &mut e);
            // Reflections are a lower-detail view: mirror the camera across the
            // water plane and advance tree LOD boundaries sooner to avoid
            // spending main-view geometry on half-resolution targets.
            let reflection_camera = [camera.pos.x, 2. * plane - camera.pos.y, camera.pos.z];
            self.far_trees.update_resident_lods_for_view(
                &self.queue,
                &mut e,
                reflection_camera,
                self.detail.tree_lod_scale
                    * lod_scale(self.detail.scenery_quality, Class::Trees)
                    * 0.7,
                resident_bounds,
                reflection_frustum,
                true,
            );
            Self::prepare_opaque_culling(
                &self.device,
                &self.queue,
                self.shared.format,
                &self.shared.scenery_pipeline,
                &self.shared.sdr_blend_pipeline,
                &self.world_pages,
                self.world_done,
                &mut self.world_draw_cmds,
                &mut self.local_pages,
                &mut e,
                Pass::Reflection,
                &reflection_frustum,
                2 + batch_idx * 2,
                true,
                None,
                Some((
                    (matrix * flip).to_cols_array_2d(),
                    reflection_extent.0,
                    reflection_extent.1,
                )),
            );
            let reflection_fog = camera.active_fog();
            let reflection_dist_cull = Some((
                reflection_camera,
                if reflection_fog.enabled && reflection_fog.end > 0.0 {
                    reflection_fog.end.min(1024.0) * 1.1
                } else {
                    1024.0
                },
            ));
            self.draw_opaque(
                &mut e,
                "reflection",
                &reflection,
                &reflect_depth,
                &self.reflected_bind,
                true,
                true,
                // `matrix * flip` mirrors the view, so this submit draws the
                // reflected block set queued just above it.
                Pass::Reflection,
                ViewRuns::Reflected,
                None,
                None,
                &reflection_frustum,
                // The mirror is read at `screen ± 0.25` by the same surface, so
                // the same rectangle applies through the mirrored matrix.
                reflection_scissor,
                reflection_dist_cull,
            );
            if let Some(cloud) = &self.cloud {
                cloud.draw(
                    &self.queue,
                    &mut e,
                    &reflection,
                    &reflect_depth,
                    matrix * flip,
                    camera.yaw,
                    -camera.pitch,
                    camera.cloud_detail,
                    daylight,
                    camera.active_fog(),
                    reflected.clip,
                    // The mirror's depth feeds the water, not the upscalers.
                    false,
                    reflection_scissor,
                );
            }
            self.weather.draw(
                &self.queue,
                &mut e,
                &reflection,
                &reflect_depth,
                &self.object_mv_view,
                &self.object_coverage_view,
                reflection_extent,
                unjittered_vp,
                matrix * flip,
                camera.pos,
                camera.yaw,
                -camera.pitch,
                camera.active_fog(),
                reflected.clip,
                selected_weather,
                // The mirror's depth feeds the water, not the motion vectors.
                false,
                false,
                reflection_scissor,
            );
            let model_view = self.water.reflection_raw();
            self.draw_models(
                &mut e,
                &model_view,
                &reflect_depth,
                &reflected,
                camera,
                Pass::Reflection,
                false,
                &reflection_frustum,
                unjittered_vp,
            );
            self.draw_addons(
                &mut e,
                &model_view,
                &reflect_depth,
                &reflected,
                camera,
                Pass::Reflection,
                reflection_scissor,
            );
            self.water.draw_water(
                &mut e,
                scene_target,
                &scene_depth,
                &self.vertex,
                &self.index,
                batch.start,
                batch.end,
            );
            if reflection_scene_is_static {
                self.reflection_cached_view = Some(reflection_view_key);
                self.reflection_cached_plane = reflection_plane_key;
            }
            frame_commands.push(FinishedCommand::from_encoder(e));
        }
        if let Some(e) = simple_encoder {
            frame_commands.push(FinishedCommand::from_encoder(e));
        }
        self.visible_water_batches = visible;
        lap(STAGE_EXTRA_VIEWS, &mut stage_ms, &mut lap_at);
        if let Some(shore) = &self.shore {
            let mut shore_enc = self.device.create_command_encoder(&Default::default());
            shore.draw_into(
                &mut shore_enc,
                &self.queue,
                scene_target_raw,
                &scene_depth,
                matrix,
                camera.pos,
                1. - daylight,
                frame.elapsed,
                self.resident_bounds(),
                frame.fog_range,
                frame.fog_color,
            );
            if use_post {
                frame_commands.push(FinishedCommand::from_encoder(shore_enc));
            } else {
                frame_commands.push(FinishedCommand::Ready(shore_enc.finish()));
            }
        }
        {
            let mut fx_enc = self.device.create_command_encoder(&Default::default());
            self.draw_main_effects(&mut fx_enc, scene_target_raw, &scene_depth, unjittered_vp);
            frame_commands.push(FinishedCommand::Ready(fx_enc.finish()));
        }
        if use_post {
            let mut post_enc = self.device.create_command_encoder(&Default::default());
            self.post.render_into(
                &self.device,
                &self.queue,
                &mut post_enc,
                target,
                &self.water.sample_depth(),
                w,
                h,
                frame.elapsed,
                camera.far,
                camera.underwater_depth,
                camera.active_environment_fog(),
                false, // no screen-space fog; scene geometry uses material fog
                false,
                camera.bloom,
                camera.bloom_strength,
                glow_parameters,
                camera.client_gamma,
                camera.gamma_setting,
            );
            frame_commands.push(FinishedCommand::Ready(post_enc.finish()));
        }
        submit_finished_commands(&self.queue, &mut frame_commands);
        lap(STAGE_POST, &mut stage_ms, &mut lap_at);
        self.end_frame(stage_ms, lap_at);
    }

    /// Close one frame's stage samples: whatever the last stage did not claim is
    /// "rest" (the encoder finish, the present-side work and the branches this
    /// frame skipped), then the budget decides whether a second has passed.
    fn end_frame(&mut self, mut stage_ms: [f64; STAGE_COUNT], lap_at: Option<Instant>) {
        if !crate::diagnostics::enabled(crate::diagnostics::Channel::TimingFrame) {
            self.frame_budget.reset();
            return;
        }
        let Some(lap_at) = lap_at else {
            // The channel was enabled after this renderer pass began; start a
            // fresh window on the next frame rather than mixing partial timings.
            self.frame_budget.reset();
            return;
        };
        stage_ms[STAGE_REST] += lap_at.elapsed().as_secs_f64() * 1000.;
        let pages = self.world_pages.len();
        let passes = self.scene_passes;
        let scissored = self.water_scissored;
        let cover = if scissored > 0 {
            self.water_scissor_cover / scissored as f32
        } else {
            0.
        };
        self.frame_budget.add(stage_ms, passes, scissored, cover);
        self.frame_budget.report(pages);
    }
}
fn water_depth(areas: &[crate::water::WaterArea], pos: Vec3) -> f32 {
    areas
        .iter()
        .filter(|a| a.height > pos.y && a.contains_xz(pos.x, pos.z))
        .map(|a| a.height - pos.y)
        .min_by(|a, b| a.total_cmp(b))
        .unwrap_or(0.)
}
/// Distance to the near plane, in world units. Passed to `perspective_rh` as its
/// `z_far` argument (see `projection_matrix`) and reported to the upscalers as
/// `cameraNear`.
const CAMERA_NEAR: f32 = 1.0;
/// Vertical field of view of the world camera, in radians (70°, the client's
/// own world FOV).
const CAMERA_FOV_Y_RADIANS: f32 = 70.0 * std::f32::consts::PI / 180.0;

struct Camera {
    pos: Vec3,
    yaw: f32,
    pitch: f32,
    far: f32,
    time_of_day: f32,
    water_reflections: bool,
    /// World-tab switch for the map's own animated effects. The light producers
    /// those roots carry are published either way.
    world_effects: bool,
    /// Retail `SCNRES_EFFECT` distance for the client's effect fade, in world
    /// units; `0` leaves every root at its authored alpha.
    effect_distance: f32,
    /// When true, ignores activation radius, terrain cutoff bounds, and
    /// distance fade so every installed world effect renders at any distance.
    show_all_effects: bool,
    atmospheric_fog: bool,
    celestial_discs: bool,
    /// How strongly the discs are drawn; the texture itself by default.
    celestial_brightness: f32,
    /// Viewer switch: draw both discs whatever the area's flag word says.
    ignore_celestial_flags: bool,
    /// World-tab overrides. `Auto` on both is the client's own behaviour.
    weather_override: crate::client_weather::WeatherOverride,
    sky_override: crate::sky_transition::SkyOverride,
    cloud_detail: bool,
    bloom: bool,
    sharpen: bool,
    auto_pbr: bool,
    auto_pbr_intensity: f32,
    auto_pbr_relief: f32,
    auto_pbr_specular: f32,
    auto_pbr_wetness: f32,
    auto_pbr_terrain_relief: f32,
    auto_pbr_contact_ao: bool,
    auto_pbr_debug: u8,
    bloom_strength: f32,
    bloom_mode: u8,
    bloom_tint: u32,
    bloom_brightness_fade: f32,
    bloom_opacity_fade: f32,
    client_gamma: bool,
    gamma_setting: f32,
    underwater_depth: f32,
    underwater_fog: crate::environment::Fog,
    air_fog: crate::environment::Fog,
    terrain_lightmaps: bool,
    /// Terrain day/night blend, published as `fog_range.w` for the terrain
    /// shader. This is the viewer's stand-in for the client's `ps c3.a`
    /// (`env+0x198`): the client derives it from a light matrix the viewer has no
    /// analogue for, so it follows the app clock instead. Kept as its own field
    /// so the native factor can replace the *source* without touching the
    /// shader, the uniform layout or the availability flag in `sun.w`.
    terrain_day_night: f32,
    model_backface_culling: bool,
    tree_wind_strength: f32,
    client_tree_wind_preview: bool,
    /// Native wind has no user amplitude, only the on/off gate the old
    /// "Grass wind" slider now provides.
    grass_wind_enabled: bool,
    /// Viewer-only multiplication of the published wind history. The client
    /// has no such scale; 1.0 is the recovered amplitude.
    grass_wind_amplitude: f32,
    regional_tree_lighting: bool,
    grass_distance_fade: bool,
    area_grass_lightmaps: bool,
    regional_light: Option<crate::environment::RegionalLight>,
    logic_delta_ms: u32,
}
impl Camera {
    fn new(t: &Terrain) -> Self {
        let x = t.width / 2;
        let y = t.height / 2;
        Self {
            pos: Vec3::new(0., t.heights.at(y * t.width + x) + 160., 0.),
            yaw: 0.,
            pitch: -0.15,
            far: 16000.,
            time_of_day: 12.,
            water_reflections: true,
            world_effects: true,
            effect_distance: 0.,
            show_all_effects: false,
            atmospheric_fog: true,
            celestial_discs: false,
            celestial_brightness: 1.,
            ignore_celestial_flags: false,
            weather_override: crate::client_weather::WeatherOverride::Auto,
            sky_override: crate::sky_transition::SkyOverride::Auto,
            cloud_detail: true,
            bloom: false,
            sharpen: false,
            auto_pbr: false,
            auto_pbr_intensity: 0.80,
            auto_pbr_relief: 0.72,
            auto_pbr_specular: 0.75,
            auto_pbr_wetness: 0.65,
            auto_pbr_terrain_relief: 1.0,
            auto_pbr_contact_ao: true,
            auto_pbr_debug: 0,
            bloom_strength: 1.,
            bloom_mode: 0,
            bloom_tint: 0xffffffff,
            bloom_brightness_fade: 0.,
            bloom_opacity_fade: 0.,
            client_gamma: false,
            gamma_setting: 41.,
            underwater_depth: 0.,
            underwater_fog: Default::default(),
            air_fog: Default::default(),
            terrain_lightmaps: true,
            terrain_day_night: 0.,
            model_backface_culling: true,
            tree_wind_strength: 0.2,
            client_tree_wind_preview: false,
            grass_wind_enabled: false,
            grass_wind_amplitude: 1.,
            regional_tree_lighting: false,
            grass_distance_fade: true,
            area_grass_lightmaps: true,
            regional_light: None,
            logic_delta_ms: 0,
        }
    }
    fn authored_air_fog(&self) -> crate::fog_matrix::Fog {
        crate::fog_matrix::Fog {
            start: self.air_fog.start,
            end: self.air_fog.end,
            color: self.air_fog.color,
            enabled: true,
        }
    }
    /// The selected region's authored atmosphere. Finite-residency fitting
    /// happens later, where the renderer knows the resident bounds and viewport.
    fn outdoor_fog(&self) -> crate::fog_matrix::Fog {
        self.authored_air_fog()
    }
    fn active_fog(&self) -> crate::fog_matrix::Fog {
        // Every pass obtains the same camera-relative air horizon here. Water
        // retains its separate authored underwater range.
        if self.underwater_depth > 0. {
            crate::fog_matrix::camera_fog(
                true,
                self.atmospheric_fog,
                self.authored_air_fog(),
                crate::fog_matrix::Fog {
                    start: self.underwater_fog.start,
                    end: self.underwater_fog.end,
                    color: self.underwater_fog.color,
                    enabled: true,
                },
            )
        } else {
            crate::fog_matrix::camera_fog(
                false,
                self.atmospheric_fog,
                self.outdoor_fog(),
                crate::fog_matrix::Fog {
                    start: self.underwater_fog.start,
                    end: self.underwater_fog.end,
                    color: self.underwater_fog.color,
                    enabled: true,
                },
            )
        }
    }
    /// Preserve the legacy post-processing API's environment fog type while
    /// sharing the exact same camera-relative distance and colour as raster.
    /// Density remains the authored environment value for the post shader.
    fn active_environment_fog(&self) -> crate::environment::Fog {
        let active = self.active_fog();
        let mut fog = if self.underwater_depth > 0. {
            self.underwater_fog
        } else {
            self.air_fog
        };
        fog.start = active.start;
        fog.end = active.end;
        fog.color = active.color;
        fog
    }

    fn fog_uniform(&self) -> ([f32; 4], [f32; 4]) {
        let f = self.active_fog();
        (f.range(), f.color4())
    }
    fn region_uniform(&self) -> ([f32; 4], [f32; 4], [f32; 4]) {
        if let Some(l) = self.regional_light.filter(|_| self.regional_tree_lighting) {
            let d = Vec3::from_array(l.toward_sun).normalize_or_zero();
            if d.length_squared() > 0.5 {
                return (
                    [l.ambient[0], l.ambient[1], l.ambient[2], 1.],
                    [l.diffuse[0], l.diffuse[1], l.diffuse[2], 0.],
                    [d.x, d.y, d.z, 0.],
                );
            }
        }
        ([0.; 4], [0.; 4], [0.; 4])
    }
    fn direction(&self) -> Vec3 {
        let (s, c) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vec3::new(s * cp, sp, -c * cp)
    }
    fn view_matrix(&self) -> Mat4 {
        ::glam::camera::rh::view::look_to_mat4(self.pos, self.direction(), Vec3::Y)
    }
    fn projection_matrix(&self, w: u32, h: u32, far: f32) -> Mat4 {
        // Client world is left-handed; a right-handed view must reverse screen X.
        // `perspective_rh` takes (fov_y, aspect, z_near, z_far); passing the far
        // plane as `z_near` and `CAMERA_NEAR` as `z_far` is what makes this a
        // reversed-Z projection (near→1, far→0) in the [0, 1] convention wgpu
        // uses. Every upscaler is told the same three numbers through
        // `CameraLens`, so their depth linearisation matches this matrix.
        Mat4::from_scale(Vec3::new(-1., 1., 1.))
            * ::glam::camera::rh::proj::directx::perspective(
                CAMERA_FOV_Y_RADIANS,
                w as f32 / h.max(1) as f32,
                far,
                CAMERA_NEAR,
            )
    }

    /// The lens this camera's projection is built from.
    fn lens(&self) -> crate::fsr::CameraLens {
        crate::fsr::CameraLens {
            near: CAMERA_NEAR,
            far: self.far,
            fov_y_radians: CAMERA_FOV_Y_RADIANS,
        }
    }
    fn matrix(&self, w: u32, h: u32, far: f32) -> Mat4 {
        self.projection_matrix(w, h, far) * self.view_matrix()
    }
}
/// Recreate the wgpu present path after frame generation released the hwnd.
/// The swapchain is rebuilt from the current adapter and size so the sRGB
/// format choice matches the first creation exactly.
fn recreate_surface(
    instance: &wgpu::Instance,
    window: &Arc<winit::window::Window>,
    adapter: &wgpu::Adapter,
    device: &wgpu::Device,
    config: &wgpu::SurfaceConfiguration,
) -> Result<wgpu::Surface<'static>, String> {
    let surface = instance
        .create_surface(window.clone())
        .map_err(|error| error.to_string())?;
    let caps = surface.get_capabilities(adapter);
    let surface_format = *caps
        .formats
        .iter()
        .find(|x| x.is_srgb())
        .unwrap_or(&caps.formats[0]);
    let mut cfg = surface
        .get_default_config(adapter, config.width.max(1), config.height.max(1))
        .ok_or("surface configuration unavailable")?;
    cfg.format = surface_format;
    cfg.desired_maximum_frame_latency = 2;
    if surface_format.is_srgb() {
        cfg.view_formats.push(surface_format.remove_srgb_suffix());
    }
    surface.configure(device, &cfg);
    Ok(surface)
}

/// The Win32 hwnd of `window`, for handing the window to the frame
/// generation swapchain.
#[cfg(windows)]
fn window_hwnd(window: &winit::window::Window) -> Result<*mut std::ffi::c_void, String> {
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};
    let handle = window.window_handle().map_err(|error| error.to_string())?;
    match handle.as_raw() {
        RawWindowHandle::Win32(handle) => Ok(handle.hwnd.get() as *mut std::ffi::c_void),
        _ => Err("the window is not a Win32 window".to_string()),
    }
}

/// Frame generation is only supported on Windows.
#[cfg(not(windows))]
fn window_hwnd(_window: &winit::window::Window) -> Result<*mut std::ffi::c_void, String> {
    Err("frame generation requires a Win32 window".to_string())
}

/// Normal viewer input needs a focused window and no blocking menu or
/// non-interactive loading overlay. Kept pure so the focus policy is testable
/// without a GPU, a window, or a running game client.
fn normal_input_allowed(window_focused: bool, menu_open: bool, loading: bool) -> bool {
    window_focused && !menu_open && !loading
}

/// Display metadata changes rarely; avoid querying the OS on every rendered frame.
const MONITOR_INFO_REFRESH_INTERVAL: std::time::Duration = std::time::Duration::from_secs(1);

fn should_render_window(is_minimized: Option<bool>) -> bool {
    is_minimized != Some(true)
}

/// Background redraws are throttled only when the OS window is not focused.
/// Full keeps the ordinary display-driven cadence.
fn background_redraw_allowed(
    window_focused: bool,
    activity: BackgroundActivity,
    last_background_redraw: Option<Instant>,
    now: Instant,
) -> bool {
    if window_focused {
        return true;
    }
    activity.interval().is_none_or(|interval| {
        last_background_redraw.is_none_or(|last| now.saturating_duration_since(last) >= interval)
    })
}

/// Background worker polling cadence when the window is not focused or is
/// minimized. Full remains unthrottled for a visible, unfocused window.
fn background_poll_interval(
    window_focused: bool,
    minimized: bool,
    activity: BackgroundActivity,
) -> Option<std::time::Duration> {
    if window_focused && !minimized {
        return None;
    }
    activity
        .interval()
        .or_else(|| minimized.then_some(std::time::Duration::from_millis(16)))
}

#[cfg(test)]
mod background_activity_tests {
    use super::{
        background_poll_interval, background_redraw_allowed, should_render_window,
        BackgroundActivity,
    };
    use std::time::{Duration, Instant};

    #[test]
    fn only_a_confirmed_minimized_state_suppresses_rendering() {
        assert!(!should_render_window(Some(true)));
        assert!(should_render_window(Some(false)));
        assert!(should_render_window(None));
    }

    #[test]
    fn background_redraw_rates_are_respected_without_throttling_foreground() {
        let start = Instant::now();
        assert!(background_redraw_allowed(
            false,
            BackgroundActivity::Reduced,
            None,
            start
        ));
        assert!(!background_redraw_allowed(
            false,
            BackgroundActivity::Reduced,
            Some(start),
            start + Duration::from_millis(40),
        ));
        assert!(background_redraw_allowed(
            false,
            BackgroundActivity::Reduced,
            Some(start),
            start + Duration::from_millis(67),
        ));
        assert!(!background_redraw_allowed(
            false,
            BackgroundActivity::Minimal,
            Some(start),
            start + Duration::from_millis(900),
        ));
        assert!(background_redraw_allowed(
            false,
            BackgroundActivity::Full,
            Some(start),
            start + Duration::from_millis(1),
        ));
        assert!(background_redraw_allowed(
            true,
            BackgroundActivity::Minimal,
            Some(start),
            start + Duration::from_millis(1),
        ));
    }

    #[test]
    fn background_polling_respects_mode_and_keeps_full_minimized_maintenance_alive() {
        assert_eq!(
            background_poll_interval(true, false, BackgroundActivity::Full),
            None
        );
        assert_eq!(
            background_poll_interval(false, false, BackgroundActivity::Reduced),
            Some(Duration::from_nanos(66_666_667))
        );
        assert_eq!(
            background_poll_interval(false, false, BackgroundActivity::Minimal),
            Some(Duration::from_secs(1))
        );
        assert_eq!(
            background_poll_interval(true, true, BackgroundActivity::Full),
            Some(Duration::from_millis(16))
        );
    }
}

/// Mouse-look additionally requires cursor capture.
fn camera_motion_allowed(
    window_focused: bool,
    captured: bool,
    menu_open: bool,
    loading: bool,
) -> bool {
    normal_input_allowed(window_focused, menu_open, loading) && captured
}

/// Query the OS primary mouse button state on Windows so egui never stays
/// stuck selecting or dragging if a child HWND misses a WM_LBUTTONUP event.
#[cfg(windows)]
fn primary_mouse_button_held() -> bool {
    const VK_LBUTTON: i32 = 0x01;
    extern "system" {
        fn GetAsyncKeyState(v_key: i32) -> i16;
    }
    // SAFETY: GetAsyncKeyState reads the virtual key state without memory side effects.
    (unsafe { GetAsyncKeyState(VK_LBUTTON) } as u16 & 0x8000) != 0
}

/// Capture or release the pointer for the renderer. Windows needs the host's
/// screen-space client rectangle because the renderer itself is a child HWND;
/// other platforms retain Winit's normal locked/confined cursor handling.
fn set_cursor_capture(
    window: &winit::window::Window,
    host_window: usize,
    capture: bool,
) -> Result<(), String> {
    #[cfg(windows)]
    let result = {
        // Keep Winit's internal grabbed flag in sync, then apply confinement
        // against the top-level host rather than the renderer child HWND.
        let mode = if capture {
            CursorGrabMode::Confined
        } else {
            CursorGrabMode::None
        };
        let winit_result = window
            .set_cursor_grab(mode)
            .map_err(|error| error.to_string());
        let host_result = crate::windows_setup::set_host_cursor_clip(host_window, capture);
        match (winit_result, host_result) {
            (_, Ok(())) => Ok(()),
            (Ok(()), Err(error)) => Err(error),
            (Err(winit_error), Err(host_error)) => {
                Err(format!("{host_error} (Winit cursor state: {winit_error})"))
            }
        }
    };

    #[cfg(not(windows))]
    let result = if capture {
        window
            .set_cursor_grab(CursorGrabMode::Locked)
            .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined))
            .map_err(|error| error.to_string())
    } else {
        window
            .set_cursor_grab(CursorGrabMode::None)
            .map_err(|error| error.to_string())
    };

    if capture {
        // A failed native clip must leave a visible, usable pointer.
        if result.is_ok() {
            window.set_cursor_visible(false);
        }
    } else {
        // Always restore visibility on release, even if ClipCursor reports an
        // error while the host is being torn down.
        window.set_cursor_visible(true);
    }
    result
}

/// Fall back to the ID when a catalog record has been removed mid-session.
fn selected_map_label(catalog: &crate::world_catalog::Catalog, id: &str) -> String {
    catalog
        .maps
        .iter()
        .find(|map| map.id.eq_ignore_ascii_case(id))
        .map(|map| map.display_name.clone())
        .unwrap_or_else(|| "(metadata unavailable)".into())
}

/// A child signals readiness only after its visible window has presented a
/// usable frame, not when its data structures merely exist in memory.
fn signal_handoff_first_frame(signaled: &mut bool, host_window: usize) {
    if *signaled || !crate::world_handoff::is_handoff_child() {
        return;
    }
    *signaled = true;
    // The host is shared with every process in the handoff chain. Publish it
    // only after the replacement has presented a complete frame, so the parent
    // never hides the outgoing renderer while this child is still blank.
    #[cfg(windows)]
    crate::world_handoff::publish_window_handle(host_window);
    crate::world_handoff::publish_progress("First world frame is ready.");
    crate::world_handoff::signal_ready();
}

/// Steps the old process must take as soon as a replacement world is ready.
/// Winit 0.29 dispatches `AboutToWait` immediately before a blocking wait, so
/// a bare `target.exit()` there can leave the old window visible until an
/// unrelated message wakes the loop. `Poll` makes that wait non-blocking and
/// hiding the window prevents a lingering frame behind the replacement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HandoffReadyExit {
    hide_old_window: bool,
    poll_before_exit: bool,
    exit_event_loop: bool,
}
fn handoff_ready_exit_plan() -> HandoffReadyExit {
    HandoffReadyExit {
        hide_old_window: true,
        poll_before_exit: true,
        exit_event_loop: true,
    }
}
/// Bring the old renderer child back after a handoff that did not produce a world.
///
/// A replacement only publishes the shared host handle after its renderer has
/// presented a complete frame. If a later watcher or process failure occurs,
/// the old renderer may already have been hidden; restore it so the error is
/// reported in the still-live application window. Showing an already visible
/// window is a no-op, and `winit` 0.29 has no `is_visible` getter to check first.
fn restore_old_window(window: &winit::window::Window) {
    window.set_visible(true);
    window.focus_window();
}

/// Distinguish a real camera cut from legal free-flight movement. The position
/// allowance includes simultaneous X/Y/Z input and the current boost speed;
/// large continuous steps therefore do not repeatedly invalidate temporal RT.
fn camera_cut_detected(
    previous_position: Vec3,
    current_position: Vec3,
    previous_direction: Vec3,
    current_direction: Vec3,
    frame_dt: f32,
    movement_speed: f32,
) -> bool {
    let max_continuous_step = movement_speed.max(0.0) * frame_dt.clamp(0.0, 0.1) * 3.0f32.sqrt();
    let position_cut_threshold = 64.0f32.max(max_continuous_step * 1.5 + 8.0);
    // A look direction may legitimately cross 90 degrees in one fast mouse
    // update. Treat only an almost complete reversal as a cut; large but
    // continuous turns are handled by bounded per-pixel history reprojection.
    let turned_around = previous_direction
        .normalize_or_zero()
        .dot(current_direction.normalize_or_zero())
        < -0.9;
    current_position.distance_squared(previous_position)
        > position_cut_threshold * position_cut_threshold
        || turned_around
}

fn close_old_window_after_handoff_ready(
    target: &winit::event_loop::ActiveEventLoop,
    window: &winit::window::Window,
) {
    let plan = handoff_ready_exit_plan();
    if plan.hide_old_window {
        window.set_visible(false);
    }
    if plan.poll_before_exit {
        target.set_control_flow(winit::event_loop::ControlFlow::Poll);
    }
    if plan.exit_event_loop {
        target.exit();
    }
}

/// The loading UI shown while a replacement world is prepared in-process.
///
/// The current world stays visible behind this retained overlay while CPU-side
/// map data and the initial terrain mesh are prepared on a worker. The overlay
/// is built once per change; only its bar and status text animate per frame.
struct WorldLoadingOverlay {
    /// The client's picture with the darkened strip already blended in.
    picture: Option<egui::TextureHandle>,
    /// Destination, for the title line.
    destination: String,
    /// Picture basename, shown so a pin can be chosen by eye.
    picture_name: String,
    /// Bar sweep, advanced by the animation tick.
    phase: f32,
    /// Last DirectStorage and totals strings, refreshed on the tick.
    direct_storage: String,
    totals: String,
    graph: String,
}

/// Build the loading UI for one destination.
///
/// `element` is the destination's `element` folder, which is where its
/// `surfaces.pck` lives. The picture is matched against the destination name and
/// falls back to a random picture when the archive names nothing after it, which
/// is the retail client's case: its loading art is the numbered `载入` family and
/// nothing in `configs.pck` pairs it with a map. `status` is returned with the
/// first frame's text already filled in.
fn build_world_loading_overlay(
    ctx: &egui::Context,
    element: &std::path::Path,
    destination: &crate::world_catalog::WorldMap,
    size: (u32, u32),
) -> (WorldLoadingOverlay, String) {
    let (width, height) = (size.0.max(2), size.1.max(2));
    let location = crate::loading_screen::Location::new(
        &destination.id,
        &destination.display_name,
        &destination.name,
    );
    let word = crate::loading_screen::random_word();
    let (picture, picture_name, note) = match crate::loading_screen::choose_for_location(
        element,
        &location.needles,
        crate::loading_screen::pinned_picture().as_ref(),
        width,
        height,
        word,
    ) {
        Ok((picture, source)) => {
            // The log line names the reason, so a destination that fell back
            // to a random picture is distinguishable from a real match.
            eprintln!(
                "Loading screen for {}: {} ({source})",
                location.label, picture.path
            );
            match crate::loading_screen::decode(element, &picture)
                .and_then(|image| crate::loading_screen::fill(&image, width, height))
            {
                Ok(fitted) => {
                    let name = picture
                        .path
                        .rsplit('/')
                        .next()
                        .unwrap_or(&picture.path)
                        .to_string();
                    (Some(fitted), name, source.to_string())
                }
                Err(error) => {
                    eprintln!("Loading screen picture could not be used: {error}");
                    (None, "(none)".to_string(), "unavailable".to_string())
                }
            }
        }
        Err(error) => {
            eprintln!("Loading screen artwork unavailable: {error}");
            (None, "(none)".to_string(), "unavailable".to_string())
        }
    };
    let direct_storage =
        crate::direct_storage_readout::state_line(crate::direct_storage_readout::stats());
    let totals = world_loading_totals();
    let graph = "Read throughput (MiB/s): sampling...".to_string();
    let texture = picture.as_ref().map(|fitted| {
        let pixels = fitted.as_raw().clone();
        let colour = egui::ColorImage::from_rgba_unmultiplied(
            [fitted.width() as usize, fitted.height() as usize],
            &pixels,
        );
        ctx.load_texture(
            "world-loading-picture",
            colour,
            egui::TextureOptions::LINEAR,
        )
    });
    let overlay = WorldLoadingOverlay {
        picture: texture,
        destination: location.label.clone(),
        picture_name,
        phase: 0.,
        direct_storage,
        totals,
        graph,
    };
    let status = format!("Starting {} ({note})...", location.label);
    (overlay, status)
}

/// Draw the loading UI's text and bar over the picture.
///
/// The layout mirrors [`crate::loading_overlay::lines`] and the bar sits at the
/// same `height - 26` the standalone window uses, so the two paths show the same
/// screen and can be compared in a screenshot. Text is drawn directly with the
/// painter rather than as widgets because the overlay is non-interactive and
/// must not affect layout of anything beneath it.
fn draw_world_loading_text(
    ctx: &egui::Context,
    screen: egui::Rect,
    overlay: &WorldLoadingOverlay,
    status: &str,
) {
    let height = screen.height();
    let strip_top = screen.top() + (height - crate::loading_overlay::STRIP_HEIGHT as f32).max(0.0);
    egui::Area::new(egui::Id::new("world-swap-loading-text"))
        .fixed_pos(screen.min)
        .order(egui::Order::Foreground)
        .interactable(false)
        .show(ctx, |ui| {
            let painter = ui.painter();
            let x = screen.left() + 18.0;
            let row = |dy: f32| strip_top + dy;
            let rows: [(f32, &str, egui::FontId, egui::Color32); 4] = [
                (
                    14.0,
                    overlay.direct_storage.as_str(),
                    egui::FontId::proportional(15.0),
                    egui::Color32::from_rgb(235, 240, 245),
                ),
                (
                    34.0,
                    overlay.graph.as_str(),
                    egui::FontId::monospace(13.0),
                    egui::Color32::from_rgb(200, 215, 225),
                ),
                (
                    54.0,
                    overlay.totals.as_str(),
                    egui::FontId::proportional(13.0),
                    egui::Color32::from_rgb(200, 215, 225),
                ),
                (
                    82.0,
                    status,
                    egui::FontId::proportional(17.0),
                    egui::Color32::from_rgb(255, 236, 190),
                ),
            ];
            for (dy, text, font, colour) in rows {
                painter.text(
                    egui::pos2(x, row(dy)),
                    egui::Align2::LEFT_TOP,
                    text,
                    font,
                    colour,
                );
            }
            // Destination and picture, so a session pin can be chosen by eye.
            painter.text(
                egui::pos2(x, screen.bottom() - 30.0),
                egui::Align2::LEFT_TOP,
                format!("{}  •  {}", overlay.destination, overlay.picture_name),
                egui::FontId::proportional(13.0),
                egui::Color32::from_rgb(190, 205, 215),
            );
            painter.text(
                egui::pos2(screen.right() - 18.0, screen.bottom() - 30.0),
                egui::Align2::RIGHT_TOP,
                "This window will close when the new world is ready.",
                egui::FontId::proportional(13.0),
                egui::Color32::from_rgb(160, 175, 185),
            );
            // The indeterminate bar, on the same rows the standalone window
            // invalidates for its animation.
            let inset = 18.0_f32.min(screen.width() / 4.0);
            let track = egui::Rect::from_min_size(
                egui::pos2(screen.left() + inset, screen.bottom() - 26.0),
                egui::vec2(
                    (screen.width() - inset * 2.0).max(0.0),
                    crate::loading_overlay::BAR_THICKNESS as f32,
                ),
            );
            painter.rect_filled(track, 0.0, egui::Color32::from_white_alpha(38));
            let (start, end) =
                crate::loading_overlay::bar_segment(track.width().max(0.0) as u32, overlay.phase);
            if end > start {
                painter.rect_filled(
                    egui::Rect::from_min_size(
                        egui::pos2(track.left() + start as f32, track.top()),
                        egui::vec2((end - start) as f32, track.height()),
                    ),
                    0.0,
                    egui::Color32::from_rgb(255, 214, 120),
                );
            }
        });
}

/// The DirectStorage totals line, worded exactly like the loading window's.
fn world_loading_totals() -> String {
    let stats = crate::direct_storage_readout::stats();
    format!(
        "DirectStorage: {} reads / {:.2} MiB | attempts: {} | fallback: {} | active: {}",
        stats.successes,
        stats.bytes as f64 / (1024.0 * 1024.0),
        stats.attempts,
        stats.fallbacks,
        stats.active
    )
}

/// Samples DirectStorage throughput while a replacement world loads.
///
/// The standalone window samples on its own 500 ms tick; the in-viewer overlay
/// runs on the viewer's frame loop, so the sampling interval is carried here
/// instead of being implied by a timer. Keeping it a plain struct with an
/// explicit `Instant` means the graph can be exercised in a unit test.
struct ThroughputSampler {
    samples: std::collections::VecDeque<f64>,
    previous_bytes: u64,
    last_sample: std::time::Instant,
}

impl ThroughputSampler {
    fn new() -> Self {
        Self {
            samples: std::collections::VecDeque::with_capacity(32),
            previous_bytes: 0,
            last_sample: std::time::Instant::now(),
        }
    }

    /// Add a sample if `interval` has passed, returning the graph line.
    fn poll(&mut self, interval: std::time::Duration) -> Option<String> {
        let now = std::time::Instant::now();
        let elapsed = now.duration_since(self.last_sample);
        if elapsed < interval {
            return None;
        }
        let stats = crate::direct_storage_readout::stats();
        let rate = crate::loading_graph::mib_per_second(
            stats.bytes.saturating_sub(self.previous_bytes),
            elapsed.as_secs_f64(),
        );
        self.previous_bytes = stats.bytes;
        self.last_sample = now;
        if self.samples.len() == 32 {
            self.samples.pop_front();
        }
        self.samples.push_back(rate);
        let peak = self.samples.iter().copied().fold(0.0f64, f64::max);
        Some(format!(
            "MiB/s (last 16s; peak {peak:.1}): {}",
            crate::loading_graph::sparkline(self.samples.make_contiguous())
        ))
    }
}

/// Worker channels for rebuilding the current map's resident terrain window.
/// foreground owner and keeps its own files/focus state; the child only
/// publishes progress, its HWND, and readiness after a usable frame.
type StreamRequest = (f32, f32, DetailSettings, u64, bool, u64, Vec<(u64, u64)>);

fn start_world_streamer(
    mut terrain: crate::Terrain,
    vegetation_authored_mips: bool,
) -> Result<
    (
        std::sync::mpsc::Sender<StreamRequest>,
        std::sync::mpsc::Receiver<Result<MeshData, String>>,
    ),
    String,
> {
    let (request_tx, request_rx) = std::sync::mpsc::channel::<StreamRequest>();
    let (result_tx, result_rx) = std::sync::mpsc::sync_channel::<Result<MeshData, String>>(1);
    std::thread::Builder::new()
        .name("world-streaming".into())
        .spawn(move || {
            let mut residency = crate::terrain_residency::Residency::default();
            while let Ok((
                x,
                z,
                detail,
                grass_atlas_key,
                skip_local_scenery,
                local_scenery_hint,
                local_page_cache_hint,
            )) = request_rx.recv()
            {
                let started = Instant::now();
                let result = build(
                    &mut terrain,
                    x,
                    z,
                    detail,
                    &mut residency,
                    vegetation_authored_mips,
                    grass_atlas_key,
                    skip_local_scenery,
                    local_scenery_hint,
                    &local_page_cache_hint,
                );
                crate::diag!(
                    TimingLoad,
                    "Background terrain build at ({x:.1},{z:.1}) took {:.2}s",
                    started.elapsed().as_secs_f32()
                );
                if result_tx.send(result).is_err() {
                    break;
                }
            }
        })
        .map_err(|error| format!("cannot start world streaming thread: {error}"))?;
    Ok((request_tx, result_rx))
}

struct PreparedWorldSwap {
    terrain: crate::Terrain,
    renderer: Renderer,
}

fn spawn_world_swap(
    client_root: std::path::PathBuf,
    map_id: String,
    all_to_vram: bool,
    detail: DetailSettings,
    vegetation_authored_mips: bool,
    device: std::sync::Arc<wgpu::Device>,
    queue: std::sync::Arc<wgpu::Queue>,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    shared: std::sync::Arc<RendererShared>,
) -> Result<std::sync::mpsc::Receiver<Result<PreparedWorldSwap, String>>, String> {
    crate::world_catalog::validate_selection(&map_id)?;
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    std::thread::Builder::new()
        .name(format!("world-load-{map_id}"))
        .spawn(move || {
            // The whole preparation is recoverable, not only terrain file loading:
            // block stitching, model setup and GPU resource creation can also fail.
            // Retry the main world after any returned error or worker panic while
            // leaving the currently displayed renderer untouched.
            let result = crate::world_load::load_with_main_world_fallback_notified(
                &map_id,
                |world_id, notice| {
                    let mut terrain =
                        crate::terrain(&client_root, all_to_vram, Some(world_id), notice)?;
                    let spawn_camera = Camera::new(&terrain);
                    let mut residency = crate::terrain_residency::Residency::default();
                    let mesh = build(
                        &mut terrain,
                        spawn_camera.pos.x,
                        spawn_camera.pos.z,
                        detail,
                        &mut residency,
                        vegetation_authored_mips,
                        0,
                        false,
                        0,
                        &[],
                    )?;
                    // Renderer resource creation and GPU uploads are part of this
                    // attempt too; an error here retries the main world just like
                    // a malformed terrain source does.
                    let renderer = Renderer::new(
                        std::sync::Arc::clone(&device),
                        std::sync::Arc::clone(&queue),
                        format,
                        width,
                        height,
                        mesh,
                        &mut terrain,
                        vegetation_authored_mips,
                        Some(std::sync::Arc::clone(&shared)),
                    )?;
                    Ok(PreparedWorldSwap { terrain, renderer })
                },
            )
            .map(|(prepared, _notice)| prepared);
            if tx.send(result).is_err() {
                eprintln!(
                    "[WorldSwap] receiver closed before the replacement world finished loading"
                );
            }
        })
        .map_err(|error| format!("cannot start in-process world loader: {error}"))?;
    Ok(rx)
}

fn spawn_world_handoff(
    client_root: &std::path::Path,
    map_id: &str,
    focused: bool,
    host_window: usize,
) -> Result<
    (
        crate::world_handoff::Files,
        std::sync::mpsc::Receiver<crate::world_handoff::Message>,
    ),
    String,
> {
    let validated = crate::world_catalog::validate_selection(map_id)?;
    let id = validated.to_ascii_lowercase();
    let exe = std::env::current_exe().map_err(|e| format!("cannot find viewer executable: {e}"))?;
    let files = crate::world_handoff::Files::new();
    files.set_focused(focused);
    let mut command = std::process::Command::new(exe);
    command.arg(client_root).arg("--world").arg(&id);
    #[cfg(windows)]
    command
        .arg("--host-window")
        .arg(host_window.to_string())
        .arg("--host-child");
    #[cfg(not(windows))]
    let _host_window = host_window;
    files.configure(&mut command);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // Do not flash a console window behind the GUI replacement.
        command.creation_flags(0x08000000);
    }
    let child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            files.cleanup();
            return Err(format!(
                "could not launch the replacement world process: {error}"
            ));
        }
    };
    let (tx, rx) = std::sync::mpsc::channel();
    if let Err(error) = files
        .clone()
        .watch(child, tx, crate::world_handoff::timeout())
    {
        files.cleanup();
        return Err(error);
    }
    Ok((files, rx))
}

/// The neutral light a map gets when no environment record answers: full white
/// ambient and diffuse from straight above, which is the every-material default
/// the client's own shaders fall back to. Geometry — and therefore every effect
/// the map places — draws under it instead of being skipped.
fn neutral_regional_light() -> crate::environment::RegionalLight {
    crate::environment::RegionalLight {
        ambient: [1., 1., 1.],
        diffuse: [1., 1., 1.],
        specular: [0., 0., 0.],
        toward_sun: [0., -1., 0.],
        celestial_flags: 0,
    }
}
fn receiving_model_frame_with(
    uniform: &Uniform,
    camera: &Camera,
    light: crate::environment::RegionalLight,
) -> crate::model_draw_gpu::Frame {
    // Authored EC-BSD direction only; the animated celestial curve is not a
    // material-light input for either core world models or add-on characters.
    let d = light.material_direction().travel();
    crate::model_draw_gpu::Frame {
        blend_enabled: false,
        matrix: uniform.matrix,
        lighting: crate::model_material::Lighting {
            environment_ambient: [light.ambient[0], light.ambient[1], light.ambient[2], 1.],
            additional_ambient: [0.; 4],
            directional_diffuse: [light.diffuse[0], light.diffuse[1], light.diffuse[2], 1.],
            point_ambient: [0.; 4],
            point_diffuse: [0.; 4],
            transparency: -1.,
            point_enabled: false,
        },
        direction: d,
        point_position: [0.; 3],
        attenuation: [0., 0.4, 0.],
        eye_direction: uniform.direction[..3].try_into().unwrap(),
        eye_position: camera.pos.to_array(),
        directional_specular: [light.specular[0], light.specular[1], light.specular[2], 1.],
        specular_variant: true,
        vertex_fog: crate::fog_matrix::MODEL_VERTEX_FOG,
        fog_color: uniform.fog_color,
        fog_range: uniform.fog_range,
        // Water attenuation is limited to camera-above-water clipped refraction.
        water_fog: [
            uniform.clip[0],
            0.075,
            if uniform.clip[1] < -0.5 && camera.pos.y > uniform.clip[0] {
                1.
            } else {
                0.
            },
            crate::auto_pbr::pack_params_ex(camera.auto_pbr, camera.auto_pbr_intensity, camera.auto_pbr_relief, camera.auto_pbr_specular, camera.auto_pbr_wetness, camera.auto_pbr_debug),
        ],
        clip_plane: [0., uniform.clip[1], 0., -uniform.clip[0] * uniform.clip[1]],
        reverse_front: uniform.clip[2] != 0.,
        alpha_compare: 5,
        alpha_reference: 84. / 255.,
        lod_bias: crate::render_scale::mip_bias(),
        view_slot: None,
    }
}
fn receiving_model_frame(
    uniform: &Uniform,
    camera: &Camera,
    light: Option<crate::environment::RegionalLight>,
) -> crate::model_draw_gpu::Frame {
    receiving_model_frame_with(
        uniform,
        camera,
        light.unwrap_or_else(neutral_regional_light),
    )
}
/// Backends to request for the viewer's instance. Windows renders on the
/// D3D12 API: `Backends::DX12` only, so a working DX12 driver can never be
/// silently bypassed. If no DX12 adapter exists (very old drivers), the
/// caller falls back to `Backends::all()` with a printed warning. `WGPU_BACKEND`
/// always wins, which is what the CI GPU checks use.
fn preferred_backends() -> wgpu::Backends {
    wgpu::Backends::from_env().unwrap_or({
        #[cfg(windows)]
        {
            wgpu::Backends::DX12
        }
        #[cfg(not(windows))]
        {
            wgpu::Backends::all()
        }
    })
}

struct EncoderFinishJob {
    encoder: wgpu::CommandEncoder,
    tx: std::sync::mpsc::Sender<wgpu::CommandBuffer>,
}

struct ParallelEncoderPool {
    state: std::sync::Arc<(
        std::sync::Mutex<std::collections::VecDeque<EncoderFinishJob>>,
        std::sync::Condvar,
    )>,
}

impl ParallelEncoderPool {
    fn global() -> Option<&'static Self> {
        static POOL: std::sync::OnceLock<Option<ParallelEncoderPool>> = std::sync::OnceLock::new();
        POOL.get_or_init(|| {
            let workers = std::thread::available_parallelism()
                .map(|n| n.get().saturating_sub(1).clamp(1, 6))
                .unwrap_or(0);
            if workers < 2 {
                return None;
            }
            let state = std::sync::Arc::new((
                std::sync::Mutex::new(std::collections::VecDeque::<EncoderFinishJob>::new()),
                std::sync::Condvar::new(),
            ));
            for i in 0..workers {
                let shared = std::sync::Arc::clone(&state);
                let _ = std::thread::Builder::new()
                    .name(format!("pwe-enc-finish-{i}"))
                    .spawn(move || loop {
                        let job = {
                            let (lock, cv) = &*shared;
                            let mut queue = match lock.lock() {
                                Ok(g) => g,
                                Err(_) => return,
                            };
                            while queue.is_empty() {
                                queue = match cv.wait(queue) {
                                    Ok(g) => g,
                                    Err(_) => return,
                                };
                            }
                            queue.pop_front()
                        };
                        if let Some(job) = job {
                            let _ = job.tx.send(job.encoder.finish());
                        }
                    });
            }
            Some(Self { state })
        })
        .as_ref()
    }

    fn dispatch(
        &self,
        encoder: wgpu::CommandEncoder,
    ) -> std::sync::mpsc::Receiver<wgpu::CommandBuffer> {
        let (tx, rx) = std::sync::mpsc::channel();
        let (lock, cv) = &*self.state;
        if let Ok(mut queue) = lock.lock() {
            queue.push_back(EncoderFinishJob { encoder, tx });
            cv.notify_one();
        } else {
            panic!("parallel encoder finisher mutex poisoned");
        }
        rx
    }
}

enum FinishedCommand {
    Ready(wgpu::CommandBuffer),
    Pending(std::sync::mpsc::Receiver<wgpu::CommandBuffer>),
}

impl FinishedCommand {
    fn from_encoder(encoder: wgpu::CommandEncoder) -> Self {
        if let Some(pool) = ParallelEncoderPool::global() {
            Self::Pending(pool.dispatch(encoder))
        } else {
            Self::Ready(encoder.finish())
        }
    }

    fn resolve(self) -> wgpu::CommandBuffer {
        match self {
            Self::Ready(buf) => buf,
            Self::Pending(rx) => rx
                .recv()
                .expect("parallel encoder finisher worker exited before finishing encoder"),
        }
    }
}

fn submit_finished_commands(queue: &wgpu::Queue, commands: &mut Vec<FinishedCommand>) {
    if commands.is_empty() {
        return;
    }
    let resolved: Vec<wgpu::CommandBuffer> =
        commands.drain(..).map(FinishedCommand::resolve).collect();
    queue.submit(resolved);
}

fn make_instance() -> wgpu::Instance {
    wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: preferred_backends(),
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    })
}

async fn adapter(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'_>>,
) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue), String> {
    let a = if let Ok(name) = std::env::var("WGPU_ADAPTER_NAME") {
        let query = name.to_lowercase();
        instance
            .enumerate_adapters(wgpu::Backends::all())
            .await
            .into_iter()
            .find(|a| {
                a.get_info().name.to_lowercase().contains(&query)
                    && surface.map_or(true, |s| a.is_surface_supported(s))
            })
            .ok_or_else(|| format!("No compatible GPU adapter contains {name:?}"))?
    } else {
        instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::from_env()
                    .unwrap_or(wgpu::PowerPreference::HighPerformance),
                compatible_surface: surface,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|_| "No compatible GPU adapter")?
    };
    eprintln!("GPU adapter: {:?}", a.get_info());
    let adapter_limits = a.limits();
    let mut required_limits =
        wgpu::Limits::downlevel_defaults().using_resolution(adapter_limits.clone());
    // Raywatcher's trace pass binds 5 write-only storage textures and 4 storage
    // buffers; downlevel_defaults() caps storage textures at 4, which triggers
    // a wgpu validation error on both hardware and software modes.
    required_limits.max_storage_textures_per_shader_stage = adapter_limits
        .max_storage_textures_per_shader_stage
        .max(required_limits.max_storage_textures_per_shader_stage);
    required_limits.max_storage_buffers_per_shader_stage = adapter_limits
        .max_storage_buffers_per_shader_stage
        .max(required_limits.max_storage_buffers_per_shader_stage);
    required_limits.max_sampled_textures_per_shader_stage = adapter_limits
        .max_sampled_textures_per_shader_stage
        .max(required_limits.max_sampled_textures_per_shader_stage);
    required_limits.max_storage_buffer_binding_size = adapter_limits
        .max_storage_buffer_binding_size
        .max(required_limits.max_storage_buffer_binding_size);
    required_limits.max_buffer_size = adapter_limits
        .max_buffer_size
        .max(required_limits.max_buffer_size);
    required_limits.max_color_attachments = adapter_limits
        .max_color_attachments
        .max(required_limits.max_color_attachments);
    required_limits.max_color_attachment_bytes_per_sample = adapter_limits
        .max_color_attachment_bytes_per_sample
        .max(required_limits.max_color_attachment_bytes_per_sample);
    let (d, q) = a
        .request_device(&wgpu::DeviceDescriptor {
            label: None,
            // The tree batches are one `multi_draw_indexed_indirect` call
            // when the adapter has these; `FarTrees` falls back to one
            // indirect draw per batch when it does not.
            required_features: a.features()
                & (wgpu::Features::TEXTURE_COMPRESSION_BC
                    | wgpu::Features::empty()
                    | wgpu::Features::INDIRECT_FIRST_INSTANCE
                    | wgpu::Features::TIMESTAMP_QUERY
                    | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
                    | wgpu::Features::PIPELINE_CACHE),
            required_limits,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        })
        .await
        .map_err(|e| e.to_string())?;

    // Preserve native device-loss details in the session log. This is
    // especially important on D3D12, where an allocation failure can
    // otherwise surface only as a generic resource-creation error.
    d.set_device_lost_callback(|reason, message| {
        let msg = format!("[WGPU] DEVICE LOST reason={reason:?} message={message}");
        eprintln!("{msg}");
        crate::diagnostics::session(msg);
    });
    let error_deduper =
        std::sync::Arc::new(std::sync::Mutex::new(UncapturedErrorDeduper::default()));
    d.on_uncaptured_error(std::sync::Arc::new(move |error| {
        let raw = format!("{error:?}");
        let mut deduper = error_deduper
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(msg) = deduper.record(&raw, Instant::now()) {
            eprintln!("{msg}");
            crate::diagnostics::session(msg);
        }
    }));

    Ok((a, d, q))
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunExit {
    /// A replacement world has taken over the shared host window. Keep this
    /// process alive only to let the original host owner pump its close message.
    HandoffComplete,
    /// The user closed the viewer or the host window was closed externally.
    CloseHost,
}

pub fn run(
    mut t: Terrain,
    all_to_vram: bool,
    host_window: usize,
    #[cfg(windows)] loading: Option<crate::windows_setup::LoadingWindow>,
) -> Result<RunExit, String> {
    #[cfg(not(windows))]
    let _host_window = host_window;
    let gpu_load_started = Instant::now();
    let mut last_gpu_load_mark = gpu_load_started;
    macro_rules! gpu_load_mark {
        ($phase:literal) => {{
            let now = Instant::now();
            eprintln!(
                "[LoadTiming][gpu] {}: +{:.3}s (total {:.3}s)",
                $phase,
                now.duration_since(last_gpu_load_mark).as_secs_f64(),
                now.duration_since(gpu_load_started).as_secs_f64()
            );
            last_gpu_load_mark = now;
        }};
    }
    let mut current_map = t.map.clone();
    let mut map_dir = t.map_dir.clone();
    let client_root = t.client_root.clone();
    let startup_notice = t.startup_notice.clone();
    let mut catalog = crate::world_catalog::discover(&t.element);
    // Only safe single-folder IDs can be persisted or passed to a replacement
    // process. A raw directory name with spaces/slashes stays loadable as the
    // current direct map, but is not offered as a selector option.
    catalog
        .maps
        .retain(|map| crate::world_catalog::valid_world_id(&map.id));
    if crate::world_catalog::valid_world_id(&current_map.id)
        && !catalog
            .maps
            .iter()
            .any(|map| map.id.eq_ignore_ascii_case(&current_map.id))
    {
        catalog.maps.push(current_map.clone());
    }
    if let Some(warning) = &catalog.warning {
        eprintln!("World catalog: {warning}");
    }
    crate::world_handoff::publish_progress(&format!(
        "Preparing {} ({}) GPU world...",
        current_map.display_name, current_map.id
    ));
    #[cfg(windows)]
    crate::windows_setup::loading_progress("Preparing GPU world and textures...".into());
    let event_loop = EventLoop::new().map_err(|e| e.to_string())?;
    let builder = Window::default_attributes()
        .with_title("Perfect World Explorer — WASD fly, E/Q altitude, arrows look, Shift speed")
        .with_visible(false);
    #[cfg(windows)]
    let builder = builder.with_decorations(false).with_resizable(false);
    #[cfg(windows)]
    let builder = {
        let (width, height) = crate::windows_setup::host_client_size(host_window);
        let hwnd = std::num::NonZeroIsize::new(host_window as isize)
            .ok_or_else(|| "The persistent host window handle is null".to_string())?;
        let parent = RawWindowHandle::Win32(Win32WindowHandle::new(hwnd));
        // SAFETY: the host HWND is validated before entering gpu::run and is
        // retained by the original process until every renderer child exits.
        let builder = unsafe { builder.with_parent_window(Some(parent)) };
        builder.with_inner_size(winit::dpi::PhysicalSize::new(width.max(1), height.max(1)))
    };
    #[cfg(not(windows))]
    let builder = builder.with_maximized(true);
    let window = Arc::new(
        event_loop
            .create_window(builder)
            .map_err(|e| e.to_string())?,
    );
    let mut instance = make_instance();
    let mut surface = instance
        .create_surface(window.clone())
        .map_err(|e| e.to_string())?;
    let mut adapter_result = pollster::block_on(adapter(&instance, Some(&surface)));
    if let Err(error) = &adapter_result {
        if std::env::var_os("WGPU_BACKEND").is_none() {
            eprintln!(
                "Perfect World Explorer: no D3D12 adapter ({error}); falling back to all backends"
            );
            let fallback = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::all(),
                ..wgpu::InstanceDescriptor::new_without_display_handle()
            });
            surface = fallback
                .create_surface(window.clone())
                .map_err(|e| format!("surface unavailable on the fallback backend: {e}"))?;
            instance = fallback;
            adapter_result = pollster::block_on(adapter(&instance, Some(&surface)));
        }
    }
    let (adapter, device, queue) = adapter_result?;
    gpu_load_mark!("window, surface, adapter, and device setup");
    let software_adapter = adapter.get_info().device_type == wgpu::DeviceType::Cpu;
    #[cfg(windows)]
    let adapter_luid = crate::fsr::raw_dx12(&device)
        .ok()
        .map(|(raw_device, _)| unsafe {
            let ptr = raw_device.as_mut_ptr();
            let ds_disabled = std::env::var_os("PW_DISABLE_DIRECTSTORAGE")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
            if !ds_disabled {
                crate::pck::direct_storage::set_d3d12_device(ptr as *mut core::ffi::c_void);
            }
            let luid = (*ptr).GetAdapterLuid();
            (luid.LowPart, luid.HighPart)
        });
    #[cfg(not(windows))]
    let adapter_luid = None;
    let mut memory_monitor = crate::mem_stats::DxgiMemoryMonitor::new(adapter_luid);
    let mut process_cpu_sampler = crate::mem_stats::ProcessCpuSampler::new();
    let app_title = format!(
        "Perfect World Explorer — {} — click mouse to look, Esc menu, WASD fly",
        adapter.get_info().name
    );
    window.set_title(&app_title);
    #[cfg(windows)]
    crate::windows_setup::set_host_title(host_window, &app_title);
    let caps = surface.get_capabilities(&adapter);
    let surface_format = *caps
        .formats
        .iter()
        .find(|x| x.is_srgb())
        .unwrap_or(&caps.formats[0]);
    // Every material shader returns linear color and the render target performs
    // the single encode. When the swapchain has no sRGB format, composition
    // happens in an sRGB intermediate that is encoded once at presentation
    // (`present_encode`); a UNORM swapchain is never written with linear values.
    let format = crate::present_encode::render_format(surface_format);
    let size = window.inner_size();
    let mut config = surface
        .get_default_config(&adapter, size.width.max(1), size.height.max(1))
        .ok_or("surface configuration unavailable")?;
    config.format = surface_format;
    // Every current latency strategy (VSync and XeLL) presents at sync
    // interval 1. Start with FIFO rather than selecting Mailbox/Immediate here
    // and reconfiguring the surface on the first redraw.
    config.present_mode = wgpu::PresentMode::Fifo;
    config.desired_maximum_frame_latency = 2;
    if surface_format.is_srgb() {
        config
            .view_formats
            .push(surface_format.remove_srgb_suffix());
    }
    surface.configure(&device, &config);
    let mut camera = Camera::new(&t);
    camera.underwater_fog = t
        .environments
        .underwater(camera.pos.to_array(), camera.time_of_day);
    camera.air_fog = t
        .environments
        .atmosphere(camera.pos.to_array(), camera.time_of_day);
    let mut settings = ViewSettings::load_with_default_fog(t.environments.auto_fog_enabled());
    if settings.antialiasing == crate::view_settings::Antialiasing::TaaU {
        settings.upscaling = crate::UpscaleMethod::Off;
        settings.resolution_scale = settings.resolution_scale.clamp(50.0, 100.0);
    }
    if settings.upscaling != crate::UpscaleMethod::Off
        && (settings.antialiasing.is_fixed_scale() || settings.antialiasing.is_supersampling())
    {
        settings.antialiasing = crate::view_settings::Antialiasing::Off;
    }
    if matches!(
        settings.antialiasing,
        crate::view_settings::Antialiasing::Fxaa
            | crate::view_settings::Antialiasing::Mlaa
            | crate::view_settings::Antialiasing::Smaa
    ) && settings.upscaling != crate::UpscaleMethod::Off
        && settings.upscaling != crate::UpscaleMethod::Fsr1
    {
        settings.antialiasing = crate::view_settings::Antialiasing::Off;
    }
    crate::terrain_upload::set_anisotropy(settings.anisotropy);
    crate::vegetation_material::set_anisotropy(settings.anisotropy);
    crate::world_models_gpu::set_anisotropy(settings.anisotropy);
    // Facts for the Graphics-tab upscaler gating. The adapter is not moved
    // into the renderer, so it is still available here.
    let gpu_facts = crate::GpuFacts::from_parts(
        adapter.get_info().vendor,
        adapter.get_info().device,
        adapter.get_info().name.as_str(),
        &format!("{:?}", adapter.get_info().backend),
        adapter.get_info().device_type == wgpu::DeviceType::Cpu,
    );
    let sdk_report = crate::probe_sdk(&settings.upscale_sdk_dir);
    let native_aa_provider = match settings.antialiasing {
        crate::view_settings::Antialiasing::Dlaa => Some(crate::UpscaleMethod::Dlss),
        crate::view_settings::Antialiasing::Fsr3NativeAa => Some(crate::UpscaleMethod::Fsr3),
        crate::view_settings::Antialiasing::Fsr4NativeAa => Some(crate::UpscaleMethod::Fsr4),
        crate::view_settings::Antialiasing::XessNativeAa => Some(crate::UpscaleMethod::Xess),
        _ => None,
    };
    if let Some(provider) = native_aa_provider {
        if settings.upscaling != provider
            || !crate::support(provider, &gpu_facts, &sdk_report).is_available()
            || !crate::quality_available(provider, crate::UpscaleQuality::NativeAa)
        {
            settings.antialiasing = crate::view_settings::Antialiasing::Off;
            settings.upscaling = crate::UpscaleMethod::Off;
        } else {
            settings.upscale_quality = crate::UpscaleQuality::NativeAa;
        }
    }
    // The axial card rule is read by the player, not by this loop, so it has to
    // be published before the first effect is built as well as on every change.
    crate::gfx_player::set_shaft_mode(settings.effect_shaft);
    let vegetation_authored_mips = settings.vegetation_authored_mips
        || std::env::var_os("PW_VEGETATION_AUTHORED_MIPS").is_some();
    let mut residency = crate::terrain_residency::Residency::default();
    // Nothing is uploaded yet, so the first build always materialises the atlas.
    // The whole-world preload has not started either, so the local scenery is
    // part of this first mesh (`skip_local_scenery: false`).
    crate::mem_stats::report("world-load-start");
    memory_monitor.sample();
    memory_monitor.log("world-load-start");
    let m = build(
        &mut t,
        camera.pos.x,
        camera.pos.z,
        settings.detail,
        &mut residency,
        vegetation_authored_mips,
        0,
        false,
        0,
        &[],
    )?;
    gpu_load_mark!("initial terrain mesh build");
    let device = std::sync::Arc::new(device);
    let queue = std::sync::Arc::new(queue);
    let gpu_bc_supported = device
        .features()
        .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
    crate::world_page_cache::set_gpu_bc_supported(gpu_bc_supported);
    if gpu_bc_supported {
        crate::scenery_bc_gpu::init_global(&device);
        crate::world_objects::set_gpu_bc_uploader(|dev, q, levels, has_alpha, tex| {
            let fmt = if has_alpha {
                crate::scenery_bc_gpu::GpuBcFormat::Bc3
            } else {
                crate::scenery_bc_gpu::GpuBcFormat::Bc1
            };
            crate::scenery_bc_gpu::try_encode_global_mips(dev, q, levels, fmt, tex)
        });
    }
    let mut renderer = Renderer::new(
        std::sync::Arc::clone(&device),
        std::sync::Arc::clone(&queue),
        format,
        config.width,
        config.height,
        m,
        &mut t,
        vegetation_authored_mips,
        None,
    )?;
    gpu_load_mark!("renderer and GPU resource initialization");
    let mut gpu_frame_profiler = GpuFrameProfiler::new(&renderer.device, &renderer.queue);
    if gpu_frame_profiler.is_none() {
        crate::diag!(
            TimingFrame,
            "GPU encoder timestamp queries unavailable on this adapter (requires TIMESTAMP_QUERY and TIMESTAMP_QUERY_INSIDE_ENCODERS); CPU frame timings remain active"
        );
    }
    memory_monitor.sample();
    crate::mem_stats::report("world-load-end");
    memory_monitor.log("world-load-end");
    // Resolution scaling: the world renders into an offscreen target at a
    // scaled extent and is bilinearly blitted to the full-size composition
    // view each frame. `applied_extent` is tracked so a window resize or a
    // slider change reallocates the offscreen and world targets exactly once.
    let max_texture_dimension = renderer.device.limits().max_texture_dimension_2d;
    let slider_extent = crate::render_scale::scaled_extent(
        config.width,
        config.height,
        if settings.upscaling == crate::UpscaleMethod::Off {
            settings
                .antialiasing
                .render_scale(settings.resolution_scale)
        } else {
            settings.resolution_scale
        },
        max_texture_dimension,
    );
    // The extent the world is actually drawn at. It equals `applied_extent`
    // while a provider is alive, and the plain (Off) extent when the provider
    // the settings ask for is not running — see the `upscaler_running` block in
    // the redraw loop. Keeping it in one variable is what stops the world,
    // depth, water and post targets from being reallocated every frame.
    // The provider x mode table (`crate::modes`) decides which modes exist. A
    // saved mode the selected provider does not advertise — a config file
    // written while another provider was active — degrades to the nearest ratio
    // that provider does offer, here, so the extent the world renders at and
    // the mode handed to `CreateFeature` can never disagree.
    settings.upscale_quality =
        crate::nearest_available(settings.upscaling, settings.upscale_quality);
    let mut applied_extent = crate::render_extent(
        slider_extent,
        (config.width, config.height),
        max_texture_dimension,
        settings.upscaling,
        settings.upscale_quality,
        &gpu_facts,
        &sdk_report,
    );
    let mut world_extent = applied_extent;
    let mut render_scale = crate::render_scale::RenderScale::new(
        &renderer.device,
        format,
        applied_extent.0,
        applied_extent.1,
        config.width,
        config.height,
    );
    if applied_extent != (config.width, config.height) {
        resize_world_targets(&mut renderer, applied_extent.0, applied_extent.1);
    }
    // Optional FSR path. Created lazily inside the redraw loop once the
    // session selects it; recreated whenever the render extent moves. A
    // failure is sticky for the session and falls back to the bilinear
    // blit instead of retrying every frame.
    let mut fsr_upscaler: Option<crate::fsr::FsrUpscaler> = None;
    let mut fsr_failed = false;
    let mut fsr_fail_reason: Option<String> = None;
    let mut xess_upscaler: Option<crate::xess::XessUpscaler> = None;
    let mut xess_failed = false;
    let mut xess_fail_reason: Option<String> = None;
    let mut dlss_upscaler: Option<crate::dlss::DlssUpscaler> = None;
    let mut dlss_failed = false;
    let mut dlss_fail_reason: Option<String> = None;
    // A single failed init used to disable a provider for the rest of the
    // session. NGX and XeSS both refuse to initialise on the first frame of
    // some runs (the driver is still bringing its runtime up), so each
    // provider gets a small budget of delayed retries before "failed" is final.
    let mut last_upscaler_state: Option<String> = None;
    let mut xess_retries: u32 = 0;
    let mut xess_retry_at: Option<Instant> = None;
    let mut dlss_retries: u32 = 0;
    let mut dlss_retry_at: Option<Instant> = None;
    // Frame generation drops wgpu's swapchain (the SDK creates its own proxy
    // for the hwnd); `surface` is recreated when the pipeline is created or
    // destroyed. A failure disables it until the Frame generation setting is
    // changed again: the setting tracker below clears `fg_failed`, so a
    // transient hand-over problem (a swapchain still holding the window, a
    // resize in flight) is retryable without restarting.
    let mut framegen: Option<crate::fsr::FrameGeneration> = None;
    // Caps application-rendered frames to refresh / effective FG multiplier.
    // The vendor swapchain remains the only presentation owner.
    let mut frame_pacer = crate::framegen_pacing::FramePacer::default();
    let mut fg_failed = false;
    let mut fg_fail_reason: Option<String> = None;
    let mut xess_framegen: Option<crate::xess::XessFrameGeneration> = None;
    let mut xess_fg_failed = false;
    let mut xess_fg_fail_reason: Option<String> = None;
    // DLSS Frame Generation: NGX owns the feature, the viewer owns a flip-model
    // swapchain for the window (DXGI allows one per hwnd, so it excludes the
    // other two frame generators while it is active).
    let mut dlss_framegen: Option<crate::dlss::DlssFrameGeneration> = None;
    let mut dlss_fg_failed = false;
    let mut dlss_fg_fail_reason: Option<String> = None;
    // Graphics -> Latency -> XeLL owns a XeLL context of its own, unless XeSS
    // Frame Generation is active (it must create one itself, and two contexts
    // on the same device/window are not supported). `crate::latency_owner`
    // decides; a failed creation is sticky for the session and leaves the
    // vsync'd present path untouched.
    let mut latency: Option<crate::latency::LatencySession> = None;
    let mut latency_failed = false;
    let mut latency_fail_reason: Option<String> = None;
    let mut surface: Option<wgpu::Surface<'static>> = Some(surface);
    // Sample camera motion on simulation updates, but consume a cut only
    // after a valid render target has been acquired.
    let mut camera_cut_tracker = CameraCutTracker::new(camera.pos, camera.direction());
    // Settings the sticky failure flags are keyed to (see below).
    let mut applied_upscaling = settings.upscaling;
    let mut applied_frame_gen = settings.frame_generation;
    // The frame multiplier is part of a frame generator's construction, so a
    // change to it tears the active one down and builds it again.
    let mut applied_frame_multiplier = settings.frame_multiplier;
    let mut applied_effective_multiplier = settings.frame_multiplier;
    let mut applied_latency = settings.latency;
    // Frame generation takes the window over from wgpu, which presupposes
    // that wgpu has presented on it at least once.
    let mut presented_once = false;
    let mut first_frame_timing_logged = false;
    let mut display_gamma: Option<crate::display_gamma::DisplayGamma> = None;
    // Only allocated for UNORM-only swapchains; None is the normal sRGB route.
    let mut present_encode: Option<crate::present_encode::PresentEncode> =
        if crate::color_chain::present_encode_required(surface_format.is_srgb()) {
            Some(crate::present_encode::PresentEncode::new(
                &renderer.device,
                surface_format,
                config.width,
                config.height,
            ))
        } else {
            None
        };
    let mut zones_path = crate::world_catalog::named_file(&map_dir, "precinct.clt");
    let mut ui_zones = crate::music::Zones::open(&zones_path).ok();
    let mut music = crate::music::MusicPlayer::new_for_map(&t.element, &zones_path);
    let mut ambience = crate::music::AmbiencePlayer::new_for_map(&t.element, &zones_path);
    let mut world_audio = crate::world_audio::WorldAudio::new(&t.element, &t.scene);
    #[cfg(windows)]
    let loading = loading;
    #[cfg(windows)]
    let mut loading_stop_requested = false;
    #[cfg(windows)]
    if loading
        .as_ref()
        .is_some_and(|loading| loading.restores_host_after_load())
    {
        // Keep the loading child at its native image size and picker position
        // through terrain and GPU preparation. Only now restore the renderer's
        // saved size/mode; normal windowed restores retain the picker origin,
        // so the loading image does not jump while the renderer starts behind it.
        crate::windows_setup::prepare_host_window(host_window, settings.fullscreen);
    }
    window.set_visible(true);
    #[cfg(windows)]
    if let Ok(hwnd) = window_hwnd(&window) {
        // ShowWindow can place a child at the top of its siblings. Move it to
        // the bottom immediately afterwards so the loading child (or outgoing
        // renderer) remains visible until this surface has presented a frame.
        crate::windows_setup::set_child_window_z_order(hwnd as usize, false);
    }
    if crate::world_handoff::is_handoff_child() {
        crate::world_handoff::publish_progress("Preparing the first visible frame...");
    }
    let mut water_areas = t.water.clone();
    let mut environments = t.environments.clone();
    let mut fog_transition =
        crate::environment::FogTransition::new(&environments, camera.pos.to_array());
    let mut regional_streaming = environments.streaming();
    let mut streamed_transition = regional_streaming.as_mut().map(|active| {
        crate::environment::FogTransition::new_streamed(
            &environments,
            active,
            camera.pos.to_array(),
        )
    });
    let mut whole_element = t.element.clone();
    let mut map_space = crate::navigation::MapSpace {
        width: t.width,
        height: t.height,
        spacing: t.grid_spacing,
        heights: t.heights.clone(),
    };
    let mut whole_ornaments = t.objects.ornaments.clone();
    renderer.modules = crate::modules::Modules::new(
        whole_element.clone(),
        map_dir.clone(),
        map_space.clone(),
        water_areas.clone(),
        &t.scene,
        whole_ornaments.to_vec(),
    );
    renderer
        .modules
        .raywatcher_mut()
        .sync_sdk_dir(&settings.upscale_sdk_dir);
    // Add-ons get read access to the world's effect catalogue the moment the
    // world has one: the same grouped index the World tab's census uses, so a
    // module can look up what the map ships without opening the archive
    // itself. Playing an effect stays the host's job for now.
    if let Some(models) = &mut renderer.models {
        renderer
            .modules
            .set_effect_catalog(models.effect_catalog().clone());
        // The world's effects drape their ground sheets over this grid
        // (`A3DDecalEx`'s ground branch), and the renderer is the only thing
        // that has it. The grid is shared, so its copy is a refcount bump.
        let heights = map_space.clone();
        models.set_terrain(move |x: f32, z: f32| Some(heights.ground(x, z)));
    }
    let destinations_path = crate::world_catalog::named_file(&map_dir, "world_targets.txt");
    let mut destinations: Result<Vec<crate::navigation::Destination>, String> =
        match crate::navigation::destinations_for_world(
            &destinations_path,
            &current_map.instance_ids,
        ) {
            Ok(mut list) => {
                if list.is_empty() {
                    // A map with no `world_targets.txt` still has precinct
                    // zones, and those are the real destinations: each one's
                    // authored centre, or a point inside its own polygon when
                    // the file is version 6 and carries no centre line. A zone
                    // with neither cannot be flown to, so it is skipped rather
                    // than listed as a blank row.
                    if let Some(zones) = &ui_zones {
                        let mut fallback_id = 90_000u32;
                        for zone in &zones.zones {
                            let name = zone.name.trim();
                            let Some(position) = zone.fallback_position() else {
                                continue;
                            };
                            if name.is_empty() {
                                continue;
                            }
                            list.push(crate::navigation::Destination {
                                id: fallback_id,
                                name: crate::world_place_names::english(name).to_string(),
                                position,
                            });
                            fallback_id += 1;
                        }
                    }
                }
                if list.is_empty() {
                    // Last resort, and it must still be on the ground: the old
                    // fixed +30 above the origin dropped the camera into empty
                    // sky on maps whose terrain does not start at zero.
                    list.push(crate::navigation::Destination {
                        id: 0,
                        name: format!("{} centre", current_map.display_name),
                        position: [0., map_space.ground(0., 0.) + 3., 0.],
                    });
                }
                Ok(list)
            }
            Err(error) => Err(error),
        };
    // Start whole-world object building lazily inside the render loop once the
    // window is already presenting frames so startup does not hitch after
    // title change.
    let mut world_rx: Option<std::sync::mpsc::Receiver<crate::world_objects::Message>> = None;
    let mut world_cancel: Option<Arc<std::sync::atomic::AtomicBool>> = None;
    let mut world_enabled = false;
    let mut world_started_at: Option<std::time::Instant> = None;
    let mut world_status = String::from("Off");
    let mut world_last_log_at = std::time::Instant::now();
    let mut world_last_logged_pages = 0usize;
    let world_upload_budget_setting = std::env::var("PW_WORLD_UPLOAD_BUDGET_MS").ok();
    let world_upload_budget_ms =
        parse_world_upload_budget_ms(world_upload_budget_setting.as_deref());
    // The expensive atlas and scene rebuild runs off the UI thread. At most one
    // request is in flight; once it completes, the latest camera position is used.
    let (mut width, mut height, mut spacing) = (t.width, t.height, t.grid_spacing);
    // The request carries the grass-atlas signature the renderer holds. The
    // worker is what decides whether the rebuilt atlas differs, and it can only
    // know that from the renderer: the pixels and their mip tiles are the
    // largest thing the streaming path uploads, and a camera crossing a block
    // almost never changes them.
    // The last element says whether the whole-world preload owns the scenery, so
    // the worker can leave the local half of the mesh out (see `build`).
    // Taken before `t` is moved into the streaming thread below, so the UI can
    // still find the client's fonts.
    let mut element_dir = t.element.clone();
    let (mut request_tx, mut result_rx) = start_world_streamer(t, vegetation_authored_mips)?;
    let egui_ctx = egui::Context::default();
    // Keep individual labels and TextEdit inputs selectable/copyable while
    // disabling egui 0.38's cross-widget drag selection. Frame UI runs through
    // `egui_ctx.run_ui` so `LabelSelectionState` lifecycle hooks execute.
    egui_ctx.all_styles_mut(|style| {
        style.interaction.selectable_labels = true;
        style.interaction.multi_widget_text_select = false;
    });
    egui_ctx.plugin_or_default::<egui::text_selection::LabelSelectionState>();
    let mut egui_tessellation_cache = EguiTessellationCache::default();
    // The interface is drawn with egui's built-in Latin faces, and a zone name,
    // an item name or a message straight out of the client is Chinese. Without
    // the client's own font each such glyph is a tofu box: `Entering` over a
    // Chinese-named area read `Entering _ _ _`, three boxes for three
    // characters. Nameplates installed a CJK face for their own labels only,
    // which is why overhead names were fine and the banner was not. The face is
    // registered on the first frame -- see `ui_fonts_installed` below.
    let mut ui_fonts_installed = false;
    let mut egui_state = egui_winit::State::new(
        egui_ctx.clone(),
        egui::ViewportId::ROOT,
        &*window,
        Some(window.scale_factor() as f32),
        None,
        None,
    );
    let mut egui_renderer = egui_wgpu::Renderer::new(
        &renderer.device,
        format,
        egui_wgpu::RendererOptions::default(),
    );
    let map_texture = crate::mem_stats::TrackedGpuTexture::estimated(
        renderer.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("live minimap"),
            size: wgpu::Extent3d {
                width: 320,
                height: 320,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        }),
        crate::mem_stats::Category::RenderTarget,
    );
    // The client's minimap tiles are 2 world units per texel (`original_minimap`
    // composites them at their native 256px). A 512-unit view - twice the default
    // half-width - is therefore 256 texels, so a 256px HUD shows the artwork one
    // texel per screen pixel instead of rescaling it.
    const MINIMAP_HUD: f32 = 256.;
    let map_view = map_texture.create_view(&Default::default());
    let map_depth_tex = tracked_depth(&renderer.device, 320, 320);
    let map_depth = map_depth_tex.create_view(&Default::default());
    let map_id = egui_renderer.register_native_texture(
        &renderer.device,
        &map_view,
        wgpu::FilterMode::Linear,
    );
    // The full-map render target follows the selected map's aspect. Prefer the
    // `configs/instance.txt` region-grid hint when present (mainland 8x11,
    // instances usually 1x1), then the loaded terrain dimensions; never reuse
    // the mainland's 1024x1408 artwork for an instance coordinate space.
    let terrain_aspect = (width as f32 / height.max(1) as f32).clamp(0.1, 10.);
    let catalog_aspect =
        (current_map.cols.max(1) as f32 / current_map.rows.max(1) as f32).clamp(0.1, 10.);
    let mut map_aspect = if catalog_aspect.is_finite() {
        catalog_aspect
    } else {
        terrain_aspect
    };
    let (mut full_map_width, mut full_map_height) = if map_aspect >= 1. {
        (
            1408u32,
            ((1408f32 / map_aspect).round() as u32).clamp(256, 1408),
        )
    } else {
        (
            ((1408f32 * map_aspect).round() as u32).clamp(256, 1408),
            1408u32,
        )
    };
    let mut full_map_texture = crate::mem_stats::TrackedGpuTexture::estimated(
        renderer.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("selected-world overhead map"),
            size: wgpu::Extent3d {
                width: full_map_width,
                height: full_map_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        }),
        crate::mem_stats::Category::RenderTarget,
    );
    let mut full_map_view = full_map_texture.create_view(&Default::default());
    let mut full_map_id = egui_renderer.register_native_texture(
        &renderer.device,
        &full_map_view,
        wgpu::FilterMode::Linear,
    );
    // Client map artwork, loaded on demand in a worker thread. The world map and
    // the minimap come from different asset sets (`surfaces/maps/` and
    // `surfaces/minimaps/world/`), so each keeps its own texture and its own
    // request flag.
    let mut original_map_id: Option<egui::TextureHandle> = None;
    let mut original_map_error: Option<String> = None;
    let mut original_map_rx: Option<std::sync::mpsc::Receiver<Result<image::RgbaImage, String>>> =
        None;
    let mut original_map_requested = false;
    let mut original_minimap_id: Option<egui::TextureHandle> = None;
    let mut original_minimap_error: Option<String> = None;
    let mut original_minimap_rx: Option<
        std::sync::mpsc::Receiver<Result<image::RgbaImage, String>>,
    > = None;
    let mut original_minimap_requested = false;
    let mut map_click_teleport = false;
    let mut map_zoom = 1.0f32;
    let mut map_refresh = Instant::now() - std::time::Duration::from_secs(10);
    let mut teleport_query = String::new();
    let mut last_zone: Option<usize> = None;
    let mut zone_initialized = false;
    let mut zone_check = Instant::now() - std::time::Duration::from_secs(1);
    let mut zone_banner: Option<(String, Instant)> = None;
    let mut settings_tab = 0usize;
    let mut fullscreen_applied = settings.fullscreen;
    let mut menu_page = MenuPage::Main;
    let mut streaming = false;
    let mut keys = HashSet::new();
    let mut captured = false;
    let mut egui_primary_down = false;
    let mut egui_force_primary_release = false;
    let mut egui_needs_release_flush = false;
    // On Windows, the renderer is a child HWND and Winit's active/focused
    // state does not reliably represent the persistent top-level host.
    #[cfg(windows)]
    let mut window_focused = crate::windows_setup::host_window_is_foreground(host_window);
    #[cfg(not(windows))]
    let mut window_focused = false;
    let mut world_loading_active = false;
    let mut world_loading_status = String::from("Preparing the selected world...");
    let mut world_change_notice = startup_notice;
    let mut world_change_error: Option<String> = None;
    let mut selected_world_ui = current_map.id.clone();
    let mut prefetch_selection = current_map.id.clone();
    let mut map_zone = current_map.id.clone();
    let mut handoff_files: Option<crate::world_handoff::Files> = None;
    // The picture and DirectStorage readout the in-viewer loading overlay shows
    // while a replacement world starts. Built on the change, then only the bar
    // phase and the status text change per frame.
    let mut world_loading_overlay: Option<WorldLoadingOverlay> = None;
    let mut world_loading_sampler = ThroughputSampler::new();
    let mut handoff_rx: Option<std::sync::mpsc::Receiver<crate::world_handoff::Message>> = None;
    let mut world_swap_rx: Option<std::sync::mpsc::Receiver<Result<PreparedWorldSwap, String>>> =
        None;
    let mut handoff_ready_signaled = false;
    let handoff_completed = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let handoff_completed_signal = handoff_completed.clone();
    let mut saved_settings = settings.clone();
    let mut last_settings_save = Instant::now();
    let mut last = Instant::now();
    let mut next_background_tick: Option<Instant> = None;
    let mut last_background_redraw: Option<Instant> = None;
    let mut last_lod_check: Option<LodCheckKey> = None;
    let mut frame_pacing = FramePacingBudget::default();
    let mut last_mem_sample = Instant::now();
    let mut last_mem_report = Instant::now();
    let mut last_process_cpu_sample = Instant::now();
    let mut process_cpu_timing_was_enabled = false;
    let mut region_tick_ms = renderer.started.elapsed().as_millis() as u64;
    let mut last_minimap_key: Option<MinimapKey> = None;
    // NVAPI is optional. A positive result is used only in Auto mode; if the
    // driver/API is unavailable or the current monitor cannot be resolved,
    // the safe fixed-refresh FIFO path remains active.
    #[cfg(windows)]
    let mut nvapi_vrr_detector = crate::framegen_pacing::NvidiaVrrDetector::new();
    let mut last_auto_vrr_report: Option<(String, Option<bool>)> = None;
    // Display metadata changes rarely; avoid querying the OS and allocating a
    // fresh monitor-name String on every rendered frame.
    let mut monitor_info_checked = Instant::now() - MONITOR_INFO_REFRESH_INTERVAL;
    let mut monitor_refresh_millihertz: Option<u32> = None;
    let mut monitor_display_name: Option<String> = None;
    let mut automatic_cap_log_pending: Option<(f64, u32, u32, bool)> = None;
    event_loop
        .run(move |event, target| match event {
            Event::WindowEvent { event, window_id } if window_id == window.id() => {
                #[cfg(windows)]
                let event = match event {
                    WindowEvent::Focused(_) => WindowEvent::Focused(
                        crate::windows_setup::host_window_is_foreground(host_window),
                    ),
                    event => event,
                };
                #[cfg(windows)]
                if !window_focused
                    && matches!(
                        &event,
                        WindowEvent::MouseInput {
                            state: ElementState::Pressed,
                            ..
                        }
                    )
                    && crate::windows_setup::host_window_is_foreground(host_window)
                {
                    // The click that activates the host should also be eligible
                    // to capture the pointer; do not require a second click.
                    window_focused = true;
                    keys.clear();
                    if let Some(files) = &handoff_files {
                        files.set_focused(true);
                    }
                }
                if world_loading_active && matches!(&event, WindowEvent::KeyboardInput { .. }) {
                    keys.clear();
                    return;
                }
                if let WindowEvent::MouseInput {
                    state: ElementState::Pressed,
                    button: MouseButton::Right,
                    ..
                } = &event
                {
                    if window_focused && !world_loading_active {
                        menu_page = menu_page.right_click(captured);
                        keys.clear();
                        if captured {
                            if let Err(error) = set_cursor_capture(&window, host_window, false) {
                                eprintln!("[Input] releasing mouse capture failed: {error}");
                            }
                            captured = false;
                        }
                        if input_debug() {
                            eprintln!("Right-click menu: {:?}", menu_page);
                        }
                    }
                    if egui_primary_down {
                        egui_force_primary_release = true;
                    }
                    return;
                }
                if let WindowEvent::KeyboardInput {ref event,..}=event {
                    if event.physical_key == PhysicalKey::Code(KeyCode::Escape) && event.state == ElementState::Pressed && !event.repeat && !world_loading_active {
                        menu_page=menu_page.escape();keys.clear();
                        if captured {let _=set_cursor_capture(&window,host_window,false);captured=false;}
                        if input_debug() {eprintln!("Escape menu: {:?}",menu_page);}
                        if egui_primary_down {
                            egui_force_primary_release = true;
                        }
                        return;
                    }
                }
                if let WindowEvent::KeyboardInput {ref event,..}=event {
                    // F8 marks the spot: the pose goes into session.log and into
                    // every channel that is on, so a report has a position and a
                    // time instead of a description of one.
                    if event.physical_key==PhysicalKey::Code(KeyCode::F8) && event.state==ElementState::Pressed && !event.repeat {
                        crate::diagnostics::mark(format!("camera ({:.1}, {:.1}, {:.1}) yaw {:.3} pitch {:.3} time {:.2}", camera.pos.x, camera.pos.y, camera.pos.z, camera.yaw, camera.pitch, camera.time_of_day));
                    }
                }
                if let WindowEvent::KeyboardInput {ref event,..}=event {
                    if event.physical_key == PhysicalKey::Code(KeyCode::KeyL) && event.state == ElementState::Pressed && !event.repeat && !world_loading_active && !menu_page.is_open() {
                        renderer.modules.raywatcher_mut().toggle_camera_light();
                    }
                    if event.physical_key==PhysicalKey::Code(KeyCode::KeyM) && event.state==ElementState::Pressed && !event.repeat && !world_loading_active && (menu_page!=MenuPage::Teleports) {
                        menu_page=if menu_page==MenuPage::WorldMap {MenuPage::Closed} else {MenuPage::WorldMap};
                        keys.clear(); map_refresh=Instant::now()-std::time::Duration::from_secs(10);
                        if captured {let _=set_cursor_capture(&window,host_window,false);captured=false;}
                        if egui_primary_down {
                            egui_force_primary_release = true;
                        }
                        return;
                    }
                }
                // Track keys before the menu's early return. Walker hotkey
                // rebinding runs while movement input is disabled, so discarding
                // these events here leaves its capture on "Press a key" forever.
                if window_focused && !world_loading_active {
                    if let WindowEvent::KeyboardInput { ref event, .. } = event {
                        if let PhysicalKey::Code(k) = event.physical_key {
                            if event.state == ElementState::Pressed {
                                keys.insert(k);
                            } else {
                                keys.remove(&k);
                            }
                        }
                    }
                } else {
                    keys.clear();
                }
                match &event {
                    WindowEvent::MouseInput {
                        button: MouseButton::Left,
                        state,
                        ..
                    } => {
                        egui_primary_down = *state == ElementState::Pressed;
                        if egui_primary_down {
                            egui_force_primary_release = false;
                        }
                    }
                    WindowEvent::CursorLeft { .. } | WindowEvent::Focused(false) => {
                        if egui_primary_down {
                            egui_force_primary_release = true;
                        }
                    }
                    _ => {}
                }
                // egui must receive focus changes even while the menu is closed;
                // otherwise it believes the window is unfocused and ignores clicks.
                if menu_page.is_open() || matches!(event,WindowEvent::Focused(_) | WindowEvent::CursorLeft{..} | WindowEvent::MouseInput{state:ElementState::Released,..}) {
                    let response=egui_state.on_window_event(&window,&event);
                    if menu_page.is_open() && (response.consumed || matches!(event,WindowEvent::KeyboardInput{..})) && !matches!(event, WindowEvent::RedrawRequested | WindowEvent::Resized(_) | WindowEvent::CloseRequested | WindowEvent::Focused(_)) {return;}
                }
                match event {
                WindowEvent::CloseRequested => { if let Err(e)=settings.save(){eprintln!("Settings save: {e}");} target.exit(); },
                WindowEvent::KeyboardInput { .. } => {}
                WindowEvent::MouseWheel { delta, .. } if normal_input_allowed(window_focused, menu_page.is_open(), world_loading_active) && captured => {
                    let steps = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,
                        MouseScrollDelta::PixelDelta(position) => position.y as f32 / 120.0,
                    };
                    renderer.modules.walker_zoom(steps);
                }
                WindowEvent::MouseInput {
                    state: ElementState::Pressed,
                    button: MouseButton::Left,
                    ..
                } if normal_input_allowed(window_focused, menu_page.is_open(), world_loading_active) && !captured => {
                    match set_cursor_capture(&window, host_window, true) {
                        Ok(()) => {
                            captured = true;
                            if input_debug() {
                                eprintln!("Mouse captured");
                            }
                        }
                        Err(error) => eprintln!("Could not capture mouse: {error}"),
                    }
                }
                WindowEvent::Focused(focused) => {
                    window_focused = focused;
                    // Clear on both gain and loss: a key released in another
                    // application never sends us its KeyUp event.
                    keys.clear();
                    if !focused {
                        if let Err(error) = set_cursor_capture(&window, host_window, false) {
                            eprintln!("[Input] releasing mouse capture failed: {error}");
                        }
                        captured = false;
                    }
                    if let Some(files) = &handoff_files {
                        files.set_focused(focused);
                    }
                }
                WindowEvent::Resized(s) if s.width > 0 && s.height > 0 => {
                    #[cfg(windows)]
                    if captured && window_focused {
                        if let Err(error) = set_cursor_capture(&window, host_window, true) {
                            eprintln!("[Input] could not update mouse confinement after resize: {error}");
                        }
                    }
                    config.width = s.width;
                    config.height = s.height;
                    if let Some(surface) = surface.as_ref() {
                        surface.configure(&renderer.device, &config);
                    }
                    // Scaled world targets are reallocated by the next redraw,
                    // which notices the new window extent (see below).
                    if let Some(gamma)=display_gamma.as_mut() {gamma.resize(&renderer.device,s.width,s.height);}
                    if let Some(encode)=present_encode.as_mut() {encode.resize(&renderer.device,s.width,s.height);}
                }
                WindowEvent::RedrawRequested => {
                    // A minimized window has no visible frame to update. Ignore
                    // redraws requested by the OS as well as our own scheduler.
                    if !should_render_window(window.is_minimized()) {
                        return;
                    }
                    if !window_focused {
                        let now = Instant::now();
                        if !background_redraw_allowed(
                            false,
                            settings.background_activity,
                            last_background_redraw,
                            now,
                        ) {
                            return;
                        }
                        last_background_redraw = Some(now);
                    } else {
                        last_background_redraw = None;
                    }
                    // Read the diagnostics mask once. All timing-only clocks
                    // below are optional, so ordinary rendering avoids creating
                    // and sampling Instants for values it will immediately drop.
                    let timing_enabled =
                        crate::diagnostics::enabled(crate::diagnostics::Channel::TimingFrame);
                    let frame_started = timing_enabled.then(Instant::now);
                    // Refresh is supplied by winit for the monitor containing
                    // this window. The selected/effective multiplier is the
                    // same one passed to the vendor FG context below.
                    if monitor_info_checked.elapsed() >= MONITOR_INFO_REFRESH_INTERVAL {
                        let current_monitor = window.current_monitor();
                        monitor_refresh_millihertz = current_monitor
                            .as_ref()
                            .and_then(|monitor| monitor.refresh_rate_millihertz());
                        monitor_display_name =
                            current_monitor.as_ref().and_then(|monitor| monitor.name());
                        monitor_info_checked = Instant::now();
                    }
                    #[cfg(windows)]
                    let nvapi_vrr_enabled = nvapi_vrr_detector.as_mut().and_then(|detector| {
                        detector.is_vrr_enabled(monitor_display_name.as_deref())
                    });
                    #[cfg(not(windows))]
                    let nvapi_vrr_enabled: Option<bool> = None;
                    if settings.latency == crate::LatencyMode::Auto {
                        let display_key = monitor_display_name
                            .clone()
                            .unwrap_or_else(|| "<unknown display>".to_string());
                        let status = (display_key.clone(), nvapi_vrr_enabled);
                        if last_auto_vrr_report.as_ref() != Some(&status) {
                            match nvapi_vrr_enabled {
                                Some(true) => crate::diag!(
                                    TimingFrame,
                                    "Auto latency: NVIDIA NVAPI reports VRR enabled on {display_key}"
                                ),
                                Some(false) => crate::diag!(
                                    TimingFrame,
                                    "Auto latency: NVIDIA NVAPI reports VRR disabled on {display_key}; using fixed-refresh pacing"
                                ),
                                None => crate::diag!(
                                    TimingFrame,
                                    "Auto latency: active-display VRR state unavailable for {display_key}; using fixed-refresh pacing"
                                ),
                            }
                            last_auto_vrr_report = Some(status);
                        }
                    }
                    let effective_multiplier = crate::effective_frame_multiplier(
                        settings.frame_generation,
                        settings.frame_multiplier,
                        &gpu_facts,
                        &sdk_report,
                        monitor_refresh_millihertz,
                    );
                    // VRR is an explicit user choice in Graphics -> Latency.
                    // Only FSR/XeSS expose a documented proxy-swapchain
                    // tearing path; exclusive fullscreen is excluded.
                    let vrr_requested = settings.latency == crate::LatencyMode::Vrr
                        || (settings.latency == crate::LatencyMode::Auto
                            && nvapi_vrr_enabled == Some(true));
                    let prefer_vrr = vrr_requested
                        && (match settings.frame_generation {
                            // AMD's FSR swapchain documents VRR/tearing only
                            // for fullscreen presentation; borderless qualifies.
                            crate::FrameGenMethod::Fsr => settings.fullscreen,
                            // XeSS-FG supports all refresh modes; DXGI allows
                            // tearing in windowed and borderless presentation.
                            crate::FrameGenMethod::Xess => true,
                            _ => false,
                        });
                    let frame_generation_uses_vrr = framegen
                        .as_ref()
                        .is_some_and(|fg| fg.uses_vrr())
                        || xess_framegen
                            .as_ref()
                            .is_some_and(|fg| fg.uses_vrr());
                    // Recreate proxy contexts when the user changes the VRR
                    // choice or the window moves into/out of exclusive mode.
                    // Compare the requested policy, not the accepted flag, so
                    // an unsupported system does not trigger a rebuild loop.
                    let frame_generation_vrr_policy_changed = framegen
                        .as_ref()
                        .is_some_and(|fg| fg.requested_vrr() != prefer_vrr)
                        || xess_framegen
                            .as_ref()
                            .is_some_and(|fg| fg.requested_vrr() != prefer_vrr);
                    let frame_generation_running = settings.frame_generation
                        != crate::FrameGenMethod::Off
                        && (framegen.is_some()
                            || xess_framegen.is_some()
                            || dlss_framegen.is_some());
                    // XeSS Frame Generation owns a mandatory Intel XeLL context
                    // whose `xellSleep` paces the CPU directly; Intel requires
                    // competing wait-based limiters to be disabled while XeLL is
                    // active or the two sleeps beat against each other.
                    let target_base_fps = if frame_generation_running
                        && xess_framegen.is_none()
                        && settings.latency.automatic_frame_pacing()
                    {
                        monitor_refresh_millihertz.map(|refresh_millihz| {
                            crate::framegen_pacing::max_base_fps(
                                f64::from(refresh_millihz) / 1000.0,
                                effective_multiplier.multiplier(),
                                if frame_generation_uses_vrr { 3.0 } else { 0.0 },
                            )
                        })
                    } else {
                        None
                    };
                    let pacing_target_changed = frame_pacer.set_target_fps(target_base_fps);
                    if pacing_target_changed {
                        automatic_cap_log_pending = target_base_fps.map(|target_fps| (
                            target_fps,
                            effective_multiplier.multiplier(),
                            monitor_refresh_millihertz.unwrap_or(0),
                            frame_generation_uses_vrr,
                        ));
                    }
                    // Auto uses NVIDIA's positive per-display VRR signal;
                    // explicit VRR is the cross-vendor override. FSR/XeSS use
                    // tearing only when DXGI accepted a flagged proxy descriptor.
                    // DLSS remains FIFO under its direct NGX present contract.
                    let pacing_wait_started = timing_enabled.then(Instant::now);
                    let frame_cap_wait_ms = frame_pacer.wait();
                    if frame_cap_wait_ms > 0.0 && timing_enabled {
                        if let Some((target_fps, multiplier, refresh_millihz, uses_vrr)) =
                            automatic_cap_log_pending.take()
                        {
                            crate::diag!(
                                TimingFrame,
                                "Frame-generation automatic {} cap: {:.2} base FPS x{} = {:.2} nominal output FPS at {} Hz; limiter waited {:.2} ms",
                                if uses_vrr { "VRR" } else { "fixed-refresh" },
                                target_fps,
                                multiplier,
                                target_fps * f64::from(multiplier),
                                f64::from(refresh_millihz) / 1000.0,
                                frame_cap_wait_ms,
                            );
                        }
                    }
                    // FSR Frame Generation exposes DXGI's frame-latency
                    // waitable object. Wait before doing any CPU/GPU work for
                    // this frame so the render thread cannot build an unbounded
                    // queue behind the proxy swapchain's pacing thread.
                    if let Some(fg) = framegen.as_ref() {
                        fg.wait_for_frame_latency();
                    }
                    // DLSS-G owns the same DXGI waitable-object contract in its
                    // direct NGX swapchain path; wait before simulation/render too.
                    if let Some(fg) = dlss_framegen.as_ref() {
                        fg.wait_for_frame_latency();
                    }
                    // XeSS Frame Generation: xellSleep must be called once per
                    // frame before any simulation or render work for it.
                    if let Some(fg) = xess_framegen.as_mut() {
                        fg.begin_frame();
                    }
                    // Same edge for the standalone XeLL session (Graphics ->
                    // Latency -> XeLL without XeSS Frame Generation).
                    if let Some(session) = latency.as_mut() {
                        session.begin_frame();
                    }
                    fsr_framegen_stage_diag(framegen.as_ref(), "resumed after pacing waits");
                    let pacing_wait_ms = elapsed_ms(pacing_wait_started);
                    // The ordinary wgpu surface remains FIFO in every mode.
                    // VRR is applied only to the FSR/XeSS-owned proxy swapchains;
                    // VSync and XeLL keep sync interval 1 on the standard surface.
                    let wanted_present_mode = settings.latency.present_mode();
                    if config.present_mode != wanted_present_mode {
                        config.present_mode = wanted_present_mode;
                        if let Some(active_surface) = surface.as_ref() {
                            active_surface.configure(&renderer.device, &config);
                        }
                    }
                    // One place handles both a window resize and a Graphics-tab
                    // scale change: reallocate only when the scaled extent moves.
                    let slider_extent = crate::render_scale::scaled_extent(config.width, config.height, if settings.upscaling == crate::UpscaleMethod::Off { settings.antialiasing.render_scale(settings.resolution_scale) } else { settings.resolution_scale }, max_texture_dimension);
                    settings.upscale_quality =
                        crate::nearest_available(settings.upscaling, settings.upscale_quality);
                    let wanted_extent = crate::render_extent(slider_extent, (config.width, config.height), max_texture_dimension, settings.upscaling, settings.upscale_quality, &gpu_facts, &sdk_report);
                    applied_extent = wanted_extent;
                    // Recreate the FSR context lazily; a pure window resize
                    // can move the display extent even when the render
                    // extent holds.
                    let want_fsr_version = settings.upscaling.ffx_major().unwrap_or(0);
                    if let Some(fsr) = fsr_upscaler.as_ref() {
                        if fsr.render_extent() != applied_extent
                            || fsr.display_extent() != (config.width, config.height)
                            || fsr.version_major() != want_fsr_version
                        {
                            fsr_upscaler = None;
                        }
                    }
                    let want_fsr = settings.upscaling.is_ffx_fsr()
                        && !fsr_failed
                        && crate::support(settings.upscaling, &gpu_facts, &sdk_report).is_available();
                    if want_fsr && fsr_upscaler.is_none() {
                        match crate::fsr::FsrUpscaler::new(&renderer.device, &renderer.queue, &settings.upscale_sdk_dir, applied_extent, (config.width, config.height), format, want_fsr_version) {
                            Ok(up) => fsr_upscaler = Some(up),
                            Err(error) => {
                                crate::fsr::diag(&format!("FSR unavailable, rendering at native resolution instead: {error}"));
                                fsr_fail_reason = Some(error);
                                fsr_failed = true;
                            }
                        }
                    } else if !want_fsr {
                        fsr_upscaler = None;
                    }
                    // Recreate the XeSS context lazily on the same schedule.
                    if let Some(xess) = xess_upscaler.as_ref() {
                        if xess.render_extent() != applied_extent
                            || xess.display_extent() != (config.width, config.height)
                        {
                            xess_upscaler = None;
                        }
                    }
                    // Delayed retries: a sticky failure is only final after the
                    // budget is spent (three attempts, three seconds apart).
                    if xess_failed
                        && xess_retries < 3
                        && xess_retry_at.map_or(true, |t| t.elapsed().as_secs() >= 3)
                    {
                        xess_retries += 1;
                        xess_retry_at = Some(Instant::now());
                        xess_failed = false;
                        xess_fail_reason = None;
                    }
                    if dlss_failed
                        && dlss_retries < 3
                        && dlss_retry_at.map_or(true, |t| t.elapsed().as_secs() >= 3)
                    {
                        dlss_retries += 1;
                        dlss_retry_at = Some(Instant::now());
                        dlss_failed = false;
                        dlss_fail_reason = None;
                    }
                    let want_xess = settings.upscaling == crate::UpscaleMethod::Xess
                        && !xess_failed
                        && crate::support(settings.upscaling, &gpu_facts, &sdk_report).is_available();
                    if want_xess && xess_upscaler.is_none() {
                        match crate::xess::XessUpscaler::new(&renderer.device, &renderer.queue, &settings.upscale_sdk_dir, applied_extent, (config.width, config.height), format, settings.upscale_quality) {
                            Ok(up) => xess_upscaler = Some(up),
                            Err(error) => {
                                crate::xess::diag(&format!("XeSS unavailable, rendering at native resolution instead: {error}"));
                                xess_fail_reason = Some(error);
                                xess_failed = true;
                                // First retry in three seconds, not on the next frame.
                                xess_retry_at = Some(Instant::now());
                            }
                        }
                    } else if !want_xess {
                        xess_upscaler = None;
                    }
                    // Recreate the DLSS (NGX) context lazily on the same
                    // schedule: DLSS feature creation is bound to the render
                    // and display extents.
                    if let Some(dlss) = dlss_upscaler.as_ref() {
                        // Compared against what the settings *asked* for, not
                        // what DLSS chose: NGX's optimal settings decide the
                        // render size and can differ by a pixel from the
                        // settings table's ratio, and comparing the effective
                        // extent would rebuild the feature every single frame.
                        if dlss.requested_extent() != applied_extent
                            || dlss.display_extent() != (config.width, config.height)
                        {
                            dlss_upscaler = None;
                        }
                    }
                    // Below 32x32 NGX refuses the feature outright (§3.3.1 of the
                    // DLSS guide), and a minimised window is not a reason to
                    // spend the retry budget or to record a failure the user
                    // would then read in the Graphics tab.
                    let dlss_window_big_enough = config.width >= 32 && config.height >= 32;
                    let want_dlss = settings.upscaling == crate::UpscaleMethod::Dlss
                        && !dlss_failed
                        && dlss_window_big_enough
                        && crate::support(settings.upscaling, &gpu_facts, &sdk_report).is_available();
                    if want_dlss && dlss_upscaler.is_none() {
                        match crate::dlss::DlssUpscaler::new(&renderer.device, &renderer.queue, &settings.upscale_sdk_dir, applied_extent, (config.width, config.height), format, settings.upscale_quality) {
                            Ok(up) => dlss_upscaler = Some(up),
                            Err(error) => {
                                crate::dlss::diag(&format!("DLSS unavailable, rendering at native resolution instead: {error}"));
                                dlss_fail_reason = Some(error);
                                dlss_failed = true;
                                dlss_retry_at = Some(Instant::now());
                            }
                        }
                    } else if !want_dlss {
                        dlss_upscaler = None;
                    }
                    // The world is drawn at the extent of the provider that is
                    // actually *alive*, not at the one the settings ask for
                    // (`applied_extent` comes from the support table and keeps
                    // answering e.g. 1280x720 even when the provider failed to
                    // initialise). Without this, a failed provider left the world
                    // at 1280x720 while the present path fell back to a bilinear
                    // stretch — blurrier than Upscaling Off, and identical to it
                    // at a 1.0x ratio. FSR 1 has no context object (it is the
                    // in-tree EASU+RCAS pass inside `RenderScale::blit`), so it
                    // counts as running only while `crate::fsr1_eligible`.
                    let upscaler_running = fsr_upscaler.is_some()
                        || xess_upscaler.is_some()
                        || dlss_upscaler.is_some()
                        || (settings.upscaling == crate::UpscaleMethod::Fsr1
                            && crate::fsr1_eligible(applied_extent, (config.width, config.height)));
                    // DLSS evaluates at the render size NGX's optimal settings
                    // returned, which is not necessarily the settings table's
                    // guess; the world has to be drawn at the size the feature
                    // will actually be handed.
                    let live_extent = dlss_upscaler
                        .as_ref()
                        .map(|dlss| dlss.render_extent())
                        .unwrap_or(applied_extent);
                    let wanted_world = if upscaler_running {
                        live_extent
                    } else {
                        slider_extent
                    };
                    if wanted_world != world_extent {
                        world_extent = wanted_world;
                        resize_world_targets(&mut renderer, world_extent.0, world_extent.1);
                    }
                    render_scale.resize(
                        &renderer.device,
                        world_extent.0,
                        world_extent.1,
                        config.width,
                        config.height,
                    );
                    // Mip bias for the world atlases (programming guide, "Mip
                    // bias"): a temporal upscaler is given the guide's
                    // `log2(render/display) - 1`, the resolution slider on its
                    // own only the ratio. `world_extent` is the extent the world
                    // is really drawn at, so a failed provider cannot leave a
                    // stale bias behind.
                    crate::render_scale::set_mip_bias(
                        world_extent,
                        (config.width, config.height),
                        upscaler_running
                            || renderer.modules.raywatcher().temporal_reconstruction_active(),
                    );
                    // A changed Frame generation or Latency setting clears
                    // the sticky failure of that feature, so the new choice
                    // is really attempted instead of inheriting the previous
                    // one's verdict. Without this a single failed hand-over
                    // disables frame generation for the rest of the session.
                    // A different upscaler is a different failure domain: the
                    // sticky "failed -> bilinear" verdict belongs to the provider
                    // that failed. Without this, a DLSS failure stayed on screen
                    // underneath a perfectly working XeSS badge, and a provider
                    // that failed once could never be retried in that session.
                    if settings.upscaling != applied_upscaling {
                        applied_upscaling = settings.upscaling;
                        fsr_failed = false;
                        fsr_fail_reason = None;
                        xess_failed = false;
                        xess_fail_reason = None;
                        dlss_failed = false;
                        dlss_fail_reason = None;
                    }
                    let multiplier_changed = settings.frame_multiplier != applied_frame_multiplier;
                    if settings.frame_generation != applied_frame_gen {
                        applied_frame_gen = settings.frame_generation;
                        fg_failed = false;
                        fg_fail_reason = None;
                        xess_fg_failed = false;
                        xess_fg_fail_reason = None;
                        dlss_fg_failed = false;
                        dlss_fg_fail_reason = None;
                    }
                    if multiplier_changed {
                        applied_frame_multiplier = settings.frame_multiplier;
                    }
                    if settings.latency != applied_latency {
                        applied_latency = settings.latency;
                        latency_failed = false;
                        latency_fail_reason = None;
                    }
                    // Preserve valid requests and otherwise use the highest
                    // preset this GPU/provider/refresh combination can serve.
                    let effective_multiplier_changed =
                        effective_multiplier != applied_effective_multiplier;
                    if effective_multiplier_changed {
                        applied_effective_multiplier = effective_multiplier;
                    }
                    // Frame generation transitions (enable / disable / extent
                    // change). Runs before any surface access this frame.
                    // Avoid creating new whole-world D3D12 buffers after FSR's
                    // asynchronous proxy Present has started. The hardware capture
                    // shows the first page uploads before the first Present, while
                    // the next page's CreateCommittedResource fails immediately
                    // afterwards. Keep the standard swapchain until the preload
                    // has finished (or failed/cancelled), then activate FSR normally.
                    let whole_world_preload_pending = settings.whole_world
                        && !settings.detail.terrain_cutoff
                        && !renderer.detail.terrain_cutoff
                        && (!world_enabled
                            || (world_started_at.is_some() && !renderer.world_done));
                    let want_fg = settings.frame_generation == crate::FrameGenMethod::Fsr
                        && presented_once
                        && !fg_failed
                        && !whole_world_preload_pending
                        && crate::support_framegen(
                            crate::FrameGenMethod::Fsr,
                            settings.upscaling,
                            &gpu_facts,
                            &sdk_report,
                        )
                        .is_available();
                    let fg_extent_changed = multiplier_changed
                        || effective_multiplier_changed
                        || frame_generation_vrr_policy_changed
                        || framegen.as_ref().is_some_and(|fg| {
                            fg.size() != (config.width, config.height)
                                || fg.render_extent() != world_extent
                        });
                    if (!want_fg || fg_extent_changed) && framegen.is_some() {
                        if let Some(fg) = framegen.as_mut() {
                            let stop_reason = if settings.frame_generation
                                != crate::FrameGenMethod::Fsr
                            {
                                "the selected frame-generation mode changed away from FSR"
                            } else if whole_world_preload_pending {
                                "whole-world preload is still pending; FSR activation is deferred"
                            } else if !want_fg {
                                "FSR is no longer eligible under the current GPU, SDK, or session state"
                            } else {
                                "render/display extent, frame multiplier, or VRR policy changed; recreating the FSR proxy"
                            };
                            fg.log_stop_reason(stop_reason);
                        }
                        framegen = None; // Destroying drops the FFX contexts and releases the proxy.
                        match recreate_surface(&instance, &window, &adapter, &renderer.device, &config) {
                            Ok(s) => surface = Some(s),
                            Err(error) => {
                                crate::fsr::diag(&format!("Recreating the swapchain failed; presentation unavailable: {error}"));
                                fg_failed = true;
                            }
                        }
                    }
                    // XeSS Frame Generation transitions (enable / disable /
                    // extent change). Same one-swapchain-per-hwnd rule.
                    let want_xess_fg = settings.frame_generation == crate::FrameGenMethod::Xess
                        && presented_once
                        && !xess_fg_failed
                        && crate::support_framegen(
                            crate::FrameGenMethod::Xess,
                            settings.upscaling,
                            &gpu_facts,
                            &sdk_report,
                        )
                        .is_available();
                    let xess_fg_extent_changed = multiplier_changed
                        || effective_multiplier_changed
                        || frame_generation_vrr_policy_changed
                        || xess_framegen.as_ref().is_some_and(|fg| {
                            fg.size() != (config.width, config.height)
                                || fg.render_extent() != world_extent
                        });
                    if (!want_xess_fg || xess_fg_extent_changed) && xess_framegen.is_some() {
                        xess_framegen = None; // Destroying drops XeSS-FG, the proxy and then XeLL.
                        match recreate_surface(&instance, &window, &adapter, &renderer.device, &config) {
                            Ok(s) => surface = Some(s),
                            Err(error) => {
                                crate::xess::diag(&format!("Recreating the swapchain failed; presentation unavailable: {error}"));
                                xess_fg_failed = true;
                            }
                        }
                    }
                    if want_xess_fg && xess_framegen.is_none() {
                        surface = None;
                        match window_hwnd(&window) {
                            Ok(hwnd) => match crate::xess::XessFrameGeneration::new(
                                &renderer.device,
                                &renderer.queue,
                                &settings.upscale_sdk_dir,
                                hwnd,
                                world_extent,
                                (config.width, config.height),
                                surface_format,
                                format,
                                effective_multiplier.generated(),
                                prefer_vrr,
                            ) {
                                Ok(mut fg) => {
                                    crate::xess::diag("XeSS frame generation active (proxy swapchain on the HWND)");
                                    // `begin_frame()` already ran earlier this frame while
                                    // `xess_framegen` was `None`; open frame 1 now so XeLL
                                    // markers stay balanced from the very first present.
                                    fg.begin_frame();
                                    xess_framegen = Some(fg);
                                }
                                Err(error) => {
                                    crate::xess::diag(&format!("XeSS frame generation unavailable, using the standard present path: {error}"));
                                    xess_fg_fail_reason = Some(error);
                                    xess_fg_failed = true;
                                    match recreate_surface(&instance, &window, &adapter, &renderer.device, &config) {
                                        Ok(s) => surface = Some(s),
                                        Err(error) => {
                                            crate::xess::diag(&format!("Recreating the swapchain failed; presentation unavailable: {error}"));
                                        }
                                    }
                                }
                            },
                            Err(error) => {
                                crate::xess::diag(&format!("XeSS frame generation unavailable (no Win32 hwnd): {error}"));
                                xess_fg_fail_reason = Some(error);
                                xess_fg_failed = true;
                                match recreate_surface(&instance, &window, &adapter, &renderer.device, &config) {
                                    Ok(s) => surface = Some(s),
                                    Err(error) => {
                                        crate::xess::diag(&format!("Recreating the swapchain failed; presentation unavailable: {error}"));
                                    }
                                }
                            }
                        }
                    }
                    // DLSS Frame Generation. Same one-swapchain-per-hwnd rule as
                    // the other two: the wgpu surface is dropped first.
                    let want_dlss_fg = settings.frame_generation
                        == crate::FrameGenMethod::Dlss
                        && presented_once
                        && !dlss_fg_failed
                        && crate::support_framegen(
                            crate::FrameGenMethod::Dlss,
                            settings.upscaling,
                            &gpu_facts,
                            &sdk_report,
                        )
                        .is_available();
                    let dlss_fg_extent_changed = multiplier_changed
                        || effective_multiplier_changed
                        || dlss_framegen.as_ref().is_some_and(|fg| {
                            fg.size() != (config.width, config.height)
                                || fg.render_extent() != world_extent
                        });
                    if (!want_dlss_fg || dlss_fg_extent_changed) && dlss_framegen.is_some() {
                        dlss_framegen = None; // Releases the NGX feature and the swapchain.
                        match recreate_surface(&instance, &window, &adapter, &renderer.device, &config) {
                            Ok(s) => surface = Some(s),
                            Err(error) => {
                                crate::dlss::diag(&format!("Recreating the swapchain failed; presentation unavailable: {error}"));
                                dlss_fg_failed = true;
                            }
                        }
                    }
                    if want_dlss_fg && dlss_framegen.is_none() {
                        surface = None;
                        match window_hwnd(&window) {
                            Ok(hwnd) => match crate::dlss::DlssFrameGeneration::new(
                                &renderer.device,
                                &renderer.queue,
                                &settings.upscale_sdk_dir,
                                hwnd,
                                world_extent,
                                (config.width, config.height),
                                surface_format,
                                format,
                                effective_multiplier.generated(),
                            ) {
                                Ok(fg) => {
                                    crate::dlss::diag("DLSS Frame Generation active (flip-model swapchain on the HWND)");
                                    dlss_framegen = Some(fg);
                                }
                                Err(error) => {
                                    crate::dlss::diag(&format!("DLSS Frame Generation unavailable, using the standard present path: {error}"));
                                    dlss_fg_fail_reason = Some(error);
                                    dlss_fg_failed = true;
                                    match recreate_surface(&instance, &window, &adapter, &renderer.device, &config) {
                                        Ok(s) => surface = Some(s),
                                        Err(error) => {
                                            crate::dlss::diag(&format!("Recreating the swapchain failed; presentation unavailable: {error}"));
                                        }
                                    }
                                }
                            },
                            Err(error) => {
                                crate::dlss::diag(&format!("DLSS Frame Generation unavailable (no Win32 hwnd): {error}"));
                                dlss_fg_fail_reason = Some(error);
                                dlss_fg_failed = true;
                                match recreate_surface(&instance, &window, &adapter, &renderer.device, &config) {
                                    Ok(s) => surface = Some(s),
                                    Err(error) => {
                                        crate::dlss::diag(&format!("Recreating the swapchain failed; presentation unavailable: {error}"));
                                    }
                                }
                            }
                        }
                    }
                    if want_fg && framegen.is_none() {
                        // DX12 allows exactly one swapchain per hwnd; drop ours
                        // so FFX can create its proxy for the same window.
                        surface = None;
                        match window_hwnd(&window) {
                            Ok(hwnd) => match crate::fsr::FrameGeneration::new(
                                &renderer.device,
                                &renderer.queue,
                                &settings.upscale_sdk_dir,
                                hwnd,
                                world_extent,
                                (config.width, config.height),
                                surface_format,
                                format,
                                prefer_vrr,
                            ) {
                                Ok(fg) => {
                                    // Do not consume the initially-signalled
                                    // waitable here. The first RedrawRequested
                                    // waits exactly once, before its first render.
                                    crate::fsr::diag("FSR frame generation active (proxy swapchain on the HWND)");
                                    framegen = Some(fg);
                                }
                                Err(error) => {
                                    crate::fsr::diag(&format!("FSR frame generation unavailable, using the standard present path: {error}"));
                                    fg_fail_reason = Some(error);
                                    fg_failed = true;
                                    match recreate_surface(&instance, &window, &adapter, &renderer.device, &config) {
                                        Ok(s) => surface = Some(s),
                                        Err(error) => {
                                            crate::fsr::diag(&format!("Recreating the swapchain failed; presentation unavailable: {error}"));
                                        }
                                    }
                                }
                            },
                            Err(error) => {
                                crate::fsr::diag(&format!("FSR frame generation unavailable (no Win32 hwnd): {error}"));
                                fg_fail_reason = Some(error);
                                fg_failed = true;
                                match recreate_surface(&instance, &window, &adapter, &renderer.device, &config) {
                                    Ok(s) => surface = Some(s),
                                    Err(error) => {
                                        crate::fsr::diag(&format!("Recreating the swapchain failed; presentation unavailable: {error}"));
                                    }
                                }
                            }
                        }
                    }
                    fsr_framegen_stage_diag(framegen.as_ref(), "frame-generation lifecycle checks complete");
                    // Latency transitions. The owner rule decides whether the
                    // viewer runs XeLL itself, leaves it to XeSS Frame
                    // Generation, or does not run it at all.
                    // Only XeLL creates a context. XeSS Frame Generation owns
                    // its required XeLL context, so a second sleep path is
                    // never layered on top of its proxy presenter.
                    let want_latency = matches!(
                        crate::latency_owner(settings.latency, settings.frame_generation),
                        crate::LatencyOwner::Independent
                    ) && settings.latency == crate::LatencyMode::Xell
                        && !latency_failed
                        && crate::support_latency(
                            settings.latency,
                            settings.frame_generation,
                            &gpu_facts,
                            &sdk_report,
                        )
                        .is_available();
                    if !want_latency {
                        // Dropping the session destroys the XeLL context; the
                        // swapchain is untouched, so nothing else changes.
                        latency = None;
                    } else if latency.is_none() {
                        match crate::latency::LatencySession::new(
                            &renderer.device,
                            &settings.upscale_sdk_dir,
                        ) {
                            Ok(mut session) => {
                                // `begin_frame()` already ran earlier this frame while
                                // `latency` was `None`; open frame 1 now so XeLL never
                                // receives render/present markers for frame_id 0.
                                session.begin_frame();
                                latency = Some(session);
                            }
                            Err(error) => {
                                crate::latency::diag(&format!(
                                    "XeLL unavailable, presenting with VSync pacing instead: {error}"
                                ));
                                latency_fail_reason = Some(error);
                                latency_failed = true;
                            }
                        }
                    }
                    fsr_framegen_stage_diag(framegen.as_ref(), "latency-owner transition completed");
                    // Camera movement and simulation intentionally cap large
                    // deltas so window drags/debugger pauses cannot teleport the
                    // viewer. Keep the raw interval separately for vendor temporal
                    // inputs later in the frame.
                    let simulation_elapsed_seconds = last.elapsed().as_secs_f32();
                    last = Instant::now();
                    let dt = simulation_elapsed_seconds.clamp(0.0, 0.1);
                    let movement_speed = settings.camera_speed
                        * if keys.contains(&KeyCode::ShiftLeft) { settings.boost } else { 1.0 };
                    if settings != saved_settings && last_settings_save.elapsed().as_secs_f32() >= 1. {
                        if let Err(e)=settings.save(){eprintln!("Settings save: {e}");} else {saved_settings=settings.clone();}
                        last_settings_save=Instant::now();
                    }
                    // Add-ons get an optional camera-owner hook. `None` leaves
                    // the original free-flight controls completely untouched.
                    let input_allowed = normal_input_allowed(
                        window_focused,
                        menu_page.is_open(),
                        world_loading_active,
                    );
                    let empty_keys: HashSet<KeyCode> = HashSet::new();
                    let active_keys: &HashSet<KeyCode> =
                        if input_allowed { &keys } else { &empty_keys };
                    fsr_framegen_stage_diag(framegen.as_ref(), "before add-on update");
                    let addon_camera = renderer.modules.update(dt, input_allowed, active_keys, camera.yaw, camera.pitch, camera.pos);
                    fsr_framegen_stage_diag(framegen.as_ref(), "add-on update completed");
                    renderer.modules.update_walker_audio(settings.effects_enabled, settings.effects_volume);
                    fsr_framegen_stage_diag(framegen.as_ref(), "walker audio update completed");
                    if input_allowed && addon_camera.is_some() {
                        camera.pos = addon_camera.unwrap();
                    } else if input_allowed {
                        let speed = if active_keys.contains(&KeyCode::ShiftLeft) {
                            settings.camera_speed * settings.boost
                        } else {
                            settings.camera_speed
                        };
                        let (s, c) = camera.yaw.sin_cos();
                        let f = Vec3::new(s, 0., -c);
                        let r = Vec3::new(-c, 0., -s);
                        if active_keys.contains(&KeyCode::KeyW) {
                            camera.pos += f * speed * dt
                        }
                        if active_keys.contains(&KeyCode::KeyS) {
                            camera.pos -= f * speed * dt
                        }
                        if active_keys.contains(&KeyCode::KeyA) {
                            camera.pos -= r * speed * dt
                        }
                        if active_keys.contains(&KeyCode::KeyD) {
                            camera.pos += r * speed * dt
                        }
                        if active_keys.contains(&KeyCode::KeyE) || active_keys.contains(&KeyCode::Space) {
                            camera.pos.y += speed * dt
                        }
                        if active_keys.contains(&KeyCode::KeyQ) || active_keys.contains(&KeyCode::ControlLeft) {
                            camera.pos.y -= speed * dt
                        }
                    }
                    if active_keys.contains(&KeyCode::ArrowLeft) {
                        camera.yaw += dt
                    }
                    if active_keys.contains(&KeyCode::ArrowRight) {
                        camera.yaw -= dt
                    }
                    if active_keys.contains(&KeyCode::ArrowUp) {
                        camera.pitch = (camera.pitch + dt).min(1.5)
                    }
                    if active_keys.contains(&KeyCode::ArrowDown) {
                        camera.pitch = (camera.pitch - dt).max(-1.5)
                    }
                    // Compare after movement/input updates. The tracker retains
                    // a cut across failed surface acquisitions until a rendered
                    // frame consumes the history reset.
                    camera_cut_tracker.observe(camera.pos, camera.direction(), dt, movement_speed);
                    fsr_framegen_stage_diag(framegen.as_ref(), "camera input and cut tracking completed");
                    if streaming {
                        match result_rx.try_recv() {
                            Ok(Ok(mesh)) => {
                                let upload_started = Instant::now();
                                if let Err(e) = renderer.update_mesh(mesh) {
                                    eprintln!("Terrain residency upload failed: {e}");
                                    target.exit(); return;
                                }
                                crate::diag!(
                                    TimingLoad,
                                    "Terrain GPU residency upload took {:.2} ms",
                                    upload_started.elapsed().as_secs_f64() * 1000.0
                                );
                                streaming = false;
                            }
                            Ok(Err(e)) => {
                                eprintln!("Streaming error: {e}");
                                target.exit();
                                return;
                            }
                            Err(std::sync::mpsc::TryRecvError::Empty) => {}
                            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                                eprintln!("World streaming worker exited");
                                target.exit();
                                return;
                            }
                        }
                    }
                    fsr_framegen_stage_diag(framegen.as_ref(), "terrain streaming result processing completed");
                    // `0x77e360` runs for every resident block on every frame and
                    // the window origin follows the camera's block, so re-select
                    // both per frame and rebuild only when the drawn mesh would
                    // differ. The in-flight flag rate-limits the rebuilds.
                    let camera_xz = [camera.pos.x, camera.pos.z];
                    let aim = if streaming
                        || !lod_check_needed(
                            last_lod_check.as_ref(),
                            camera_xz,
                            &settings.detail,
                        )
                    {
                        None
                    } else {
                        last_lod_check = Some(LodCheckKey {
                            camera_xz,
                            detail: settings.detail.clone(),
                        });
                        let (win, levels) = lod_levels(
                            width,
                            height,
                            spacing,
                            camera_xz,
                            settings.detail.radius,
                        );
                        Some(LodState {
                            window: win,
                            levels,
                        })
                    };
                    // The whole-world preload draws the scenery, so the local
                    // half of the mesh is dead weight while it holds: skip it in
                    // the build instead of packing and uploading ornament
                    // atlases nothing samples. Crossing into or out of that
                    // state changes what the mesh should contain, so it is part
                    // of the staleness test and not just of the request.
                    // The preload takes the scenery over only once it has
                    // pages to draw. `world_done` is raised on the worker's
                    // `Done` message, which can arrive with zero pages — a
                    // client whose ornament models this build cannot resolve
                    // produces exactly that. Keying the hand-over on it alone
                    // released every local page while the whole-world path had
                    // nothing to put in their place, which is the 1.5.2 report
                    // of a world with no buildings at all.
                    let skip_local_scenery =
                        renderer.world_done && !renderer.world_pages.is_empty();
                    let stale = !streaming
                        && (renderer.detail != settings.detail
                            || renderer.local_scenery_skipped != skip_local_scenery
                            || aim.as_ref().is_some_and(|aim| aim != &renderer.lod));
                    if stale {
                        let request = (
                            camera.pos.x,
                            camera.pos.z,
                            settings.detail,
                            renderer.grass_atlas_key,
                            skip_local_scenery,
                            renderer.local_scenery_key,
                            renderer.local_page_source_keys
                                .iter()
                                .copied()
                                .zip(renderer.local_page_keys.iter().copied())
                                .collect(),
                        );
                        if request_tx.send(request).is_err() {
                            eprintln!("World streaming worker exited");
                            target.exit();
                            return;
                        }
                        streaming = true;
                    }
                    fsr_framegen_stage_diag(framegen.as_ref(), "LOD request scheduling completed");
                    music.update(settings.music_enabled,settings.music_volume,camera.pos.x,camera.pos.z);
                    fsr_framegen_stage_diag(framegen.as_ref(), "music update completed");
                    ambience.update(settings.ambience_enabled,settings.sound_volume,camera.pos.x,camera.pos.z,crate::environment::daylight(settings.time_of_day)<0.5);
                    fsr_framegen_stage_diag(framegen.as_ref(), "ambience update completed");
                    world_audio.update(settings.effects_enabled,settings.effects_volume,camera.pos.to_array(),camera.yaw,crate::environment::night_factor(settings.time_of_day));
                    fsr_framegen_stage_diag(framegen.as_ref(), "world audio update completed");
                    if zone_check.elapsed()>=std::time::Duration::from_millis(350){
                        zone_check=Instant::now();let zone=ui_zones.as_ref().and_then(|z|z.find(camera.pos.x,camera.pos.z));
                        if (!zone_initialized || zone!=last_zone) && settings.show_zone_entry {if let Some(i)=zone {if let Some(db)=&ui_zones {let name=crate::world_place_names::english(db.zones[i].name.trim());if !name.is_empty(){zone_banner=Some((name.to_string(),Instant::now()));}}}}
                        zone_initialized=true;last_zone=zone;
                    }
                    if !settings.show_zone_entry {zone_banner=None;}
                    if settings.fullscreen != fullscreen_applied {
                        #[cfg(windows)]
                        crate::windows_setup::set_host_fullscreen(host_window, settings.fullscreen);
                        #[cfg(not(windows))]
                        window.set_fullscreen(if settings.fullscreen {
                            Some(Fullscreen::Borderless(window.current_monitor()))
                        } else {
                            None
                        });
                        fullscreen_applied = settings.fullscreen;
                    }
                    fsr_framegen_stage_diag(framegen.as_ref(), "zone and fullscreen updates completed");

                    let want_world=settings.whole_world && !settings.detail.terrain_cutoff && !renderer.detail.terrain_cutoff;
                    if want_world != world_enabled {
                        world_enabled=want_world;
                        if let Some(c)=world_cancel.take(){c.store(true,std::sync::atomic::Ordering::Relaxed);}
                        world_rx=None;renderer.world_pages.clear();renderer.world_draw_cmds=Default::default();renderer.world_done=false;
                        if world_enabled {
                         crate::mem_stats::report("world-load-start");
                         memory_monitor.sample();
                         memory_monitor.log("world-load-start");
                         let (tx, rx) = std::sync::mpsc::sync_channel(
                             if crate::objects::unbounded_textures() { 16 } else { 4 },
                         );
                         let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
                            let c=cancel.clone();let root=whole_element.clone();let ornaments=whole_ornaments.clone();
                            std::thread::Builder::new().name("whole-world-objects".into()).spawn(move ||crate::world_objects::build(root,ornaments,tx,c)).expect("world preload thread");
                            world_rx=Some(rx);world_cancel=Some(cancel);world_started_at=Some(std::time::Instant::now());world_last_log_at=std::time::Instant::now();world_last_logged_pages=0;world_status=String::from("Loading world objects...");
                            if settings.frame_generation == crate::FrameGenMethod::Fsr {
                                crate::fsr::diag("FSR frame generation activation deferred until whole-world GPU page uploads finish");
                            }
                        } else {world_started_at=None;world_status=String::from("Off");}
                    }
                fsr_framegen_stage_diag(framegen.as_ref(), "whole-world load state transition completed");
                let world_upload_started = timing_enabled.then(Instant::now);
                let mut world_upload_failure: Option<String> = None;
                if let Some(rx) = &world_rx {
                    let world_upload_diag_frame = framegen
                        .as_ref()
                        .map(|fg| fg.frames_presented())
                        .filter(|&frame_id| frame_id < 3);
                    let mut world_upload_queue_polls = 0usize;
                    fsr_framegen_detail_diag(
                        framegen.as_ref(),
                        "queue processing entered",
                    );
                    // Favor completing the explicitly requested whole-world
                    // preload, but keep the default upload slice to 4 ms so
                    // streaming cannot consume multiple display intervals.
                    // The first page is always allowed to make progress; raise
                    // PW_WORLD_UPLOAD_BUDGET_MS on machines prioritizing preload speed.
                    // Adaptive preload upload drain: when no explicit override is set,
                    // push 8 ms / 256 pages while idle during initial world streaming,
                    // stepping right back to 4 ms / 128 pages once the user interacts.
                    let (effective_upload_budget_ms, max_pages_this_frame) =
                        if world_upload_budget_setting.is_none() {
                            if keys.is_empty() && !captured {
                                (8, 256usize)
                            } else {
                                (4, 128usize)
                            }
                        } else {
                            (world_upload_budget_ms, 128usize)
                        };
                    let upload_deadline = std::time::Instant::now()
                        + std::time::Duration::from_millis(effective_upload_budget_ms);
                    let mut uploaded_this_frame = 0usize;
                    while uploaded_this_frame < max_pages_this_frame
                        && (uploaded_this_frame == 0 || std::time::Instant::now() < upload_deadline)
                    {
                        match rx.try_recv() {
                            Ok(crate::world_objects::Message::Page(page)) => {
                                // FFX requires an enabled frame configuration before
                                // streamed GPU uploads that overlap this redraw's
                                // PrepareV2/Present sequence.
                                let configure_error = framegen
                                    .as_mut()
                                    .and_then(|fg| fg.configure_for_frame(true).err());
                                if let Some(error) = configure_error {
                                    let reason = format!(
                                        "FSR could not configure before whole-world page upload: {error}"
                                    );
                                    crate::fsr::diag(&reason);
                                    if let Some(fg) = framegen.as_mut() {
                                        fg.log_stop_reason(&reason);
                                    }
                                    fg_fail_reason = Some(reason);
                                    framegen = None;
                                    fg_failed = true;
                                    match recreate_surface(
                                        &instance,
                                        &window,
                                        &adapter,
                                        &renderer.device,
                                        &config,
                                    ) {
                                        Ok(s) => surface = Some(s),
                                        Err(surface_error) => {
                                            crate::fsr::diag(&format!(
                                                "Recreating the swapchain after FSR configure failure failed: {surface_error}"
                                            ));
                                        }
                                    }
                                }
                                fsr_framegen_detail_diag(framegen.as_ref(), "whole-world GPU page upload begin");
                                let processed = page.processed;
                                let upload_started = std::time::Instant::now();
                                let uploaded = crate::world_objects::GpuPage::upload_world(
                                    &renderer.device,
                                    &renderer.queue,
                                    &renderer.shared.layout,
                                    &renderer.shared.sampler,
                                    &renderer.uniform,
                                    &renderer.reflected_uniform,
                                    &renderer.world_pages,
                                    page,
                                );
                                fsr_framegen_detail_diag(framegen.as_ref(), "whole-world GPU page upload completed");
                                let upload_ms = upload_started.elapsed().as_secs_f64() * 1000.0;
                                if upload_ms >= 5.0 {
                                    crate::diag!(
                                        TimingFrame,
                                        "[World] GPU page upload CPU {:.2} ms (page {})",
                                        upload_ms,
                                        renderer.world_pages.len() + 1
                                    );
                                }
                                renderer.world_pages.push(uploaded);
                                uploaded_this_frame += 1;
                                world_status = format!(
                                    "Loading: {processed}/{} objects, {} GPU chunks (latest upload {:.1} ms)",
                                    whole_ornaments.len(),
                                    renderer.world_pages.len(),
                                    upload_ms
                                );
                                if world_last_log_at.elapsed() >= std::time::Duration::from_secs(1)
                                    || renderer.world_pages.len() >= world_last_logged_pages + 128
                                {
                                    eprintln!("{world_status}");
                                    world_last_log_at = std::time::Instant::now();
                                    world_last_logged_pages = renderer.world_pages.len();
                                }
                            }
                            Ok(crate::world_objects::Message::CacheInvalid) => {
                                renderer.world_pages.clear();
                                renderer.world_draw_cmds = Default::default();
                                world_status = String::from("World cache invalid; rebuilding pages...");
                                fsr_framegen_detail_diag(
                                    framegen.as_ref(),
                                    "CacheInvalid handling completed",
                                );
                            }
                            Ok(crate::world_objects::Message::Done {
                                processed,
                                skipped,
                                stats,
                                world_draw_cmds,
                            }) => {
                                fsr_framegen_detail_diag(
                                    framegen.as_ref(),
                                    &format!(
                                        "Done message received: processed={processed}, skipped={skipped}, pages={}, uploaded_pages={}, cache_hit={}",
                                        stats.pages,
                                        renderer.world_pages.len(),
                                        stats.cache_hit
                                    ),
                                );
                                // A preload that finished with nothing to draw
                                // has not taken the scenery over. Leaving
                                // `world_done` set made the renderer skip every
                                // local page for the rest of the session while
                                // the whole-world path drew an empty list, and
                                // said so only on stderr — the 1.5.2 report of
                                // a world with no buildings is that state. The
                                // local pages have to survive this branch, so
                                // the check runs before they are released.
                                if renderer.world_pages.is_empty() {
                                    renderer.world_done = false;
                                    renderer.world_draw_cmds = Default::default();
                                    world_rx = None;
                                    world_cancel = None;
                                    world_started_at = None;
                                    let unavailable = stats.unavailable_models.len();
                                    let unavailable_detail = if unavailable == 0 {
                                        String::new()
                                    } else {
                                        format!(
                                            "; {unavailable} unavailable scenery models: {}",
                                            stats.unavailable_examples.join("; ")
                                        )
                                    };
                                    world_status = format!(
                                        "World preload built no pages; local scenery kept ({processed} objects processed, {skipped} without a usable mesh; {}{unavailable_detail})",
                                        stats.status_line(),
                                    );
                                    crate::diag!(TimingLoad, "{world_status}");
                                    eprintln!("{world_status}");
                                    break;
                                }
                                renderer.world_draw_cmds = world_draw_cmds;
                                fsr_framegen_detail_diag(
                                    framegen.as_ref(),
                                    "Done handling: draw commands installed",
                                );
                                let index_bytes_saved = renderer.world_pages.iter()
                                    .map(crate::world_objects::GpuPage::index_bytes_saved)
                                    .sum::<u64>();
                                eprintln!("[MEM] world_index_bytes_saved={:.1} MiB",
                                    index_bytes_saved as f64 / (1024.0 * 1024.0));
                                fsr_framegen_detail_diag(
                                    framegen.as_ref(),
                                    "Done handling: CPU range/source release begin",
                                );
                                for page in &mut renderer.world_pages {
                                    page.release_cpu_ranges();
                                    page.release_cpu_sources();
                                }
                                fsr_framegen_detail_diag(
                                    framegen.as_ref(),
                                    "Done handling: CPU range/source release completed",
                                );
                                renderer.local_pages.clear();
                                renderer.local_pages.shrink_to_fit();
                                renderer.local_page_keys.clear();
                                fsr_framegen_detail_diag(
                                    framegen.as_ref(),
                                    "Done handling: local page state cleared",
                                );
                                renderer.world_done = true;
                                fsr_framegen_detail_diag(
                                    framegen.as_ref(),
                                    "Done handling: world_done set; memory sample begin",
                                );
                                memory_monitor.sample();
                                fsr_framegen_detail_diag(
                                    framegen.as_ref(),
                                    "Done handling: memory sample completed",
                                );
                                crate::mem_stats::report("world-load-end");
                                memory_monitor.log("world-load-end");
                                let elapsed = world_started_at
                                    .take()
                                    .map(|started| started.elapsed().as_secs_f64());
                                let bc_supported = renderer.device.features()
                                    .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
                                let atlas_gpu_bytes = if bc_supported {
                                    stats.atlas_compressed_bytes
                                        .saturating_add(stats.atlas_fallback_bytes)
                                } else {
                                    stats.atlas_bytes
                                };
                                let atlas_saved_percent = if stats.atlas_bytes > 0 {
                                    (1.0 - atlas_gpu_bytes as f64 / stats.atlas_bytes as f64) * 100.0
                                } else {
                                    0.0
                                };
                                let atlas_detail = if bc_supported {
                                    format!(
                                        "scenery atlas {} MiB BC1/BC3 + {} MiB RGBA fallback ({} MiB before; {:.1}% saved; {} BC1 / {} BC3 pages)",
                                        stats.atlas_compressed_bytes >> 20,
                                        stats.atlas_fallback_bytes >> 20,
                                        stats.atlas_bytes >> 20,
                                        atlas_saved_percent,
                                        stats.atlas_bc1_pages,
                                        stats.atlas_bc3_pages,
                                    )
                                } else {
                                    format!(
                                        "scenery atlas {} MiB RGBA (adapter has no BC support; {} MiB compressed candidate)",
                                        stats.atlas_bytes >> 20,
                                        stats.atlas_compressed_bytes >> 20,
                                    )
                                };
                                let load_detail = if stats.cache_hit {
                                    format!("warm page cache; {atlas_detail}")
                                } else {
                                    format!("{atlas_detail}; peak decoded-texture residency {} MiB / {} MiB, {} evictions",
                                        stats.residency.peak_resident_bytes >> 20,
                                        stats.residency.budget_bytes >> 20,
                                        stats.residency.evictions)
                                };
                                let unavailable = stats.unavailable_models.len();
                                let unavailable_detail = if unavailable == 0 {
                                    String::new()
                                } else {
                                    format!(
                                        "; {unavailable} unavailable scenery models: {}",
                                        stats.unavailable_examples.join("; ")
                                    )
                                };
                                let counters_line = stats.status_line();
                                let elapsed_text = elapsed
                                    .map(|seconds| format!("{seconds:.1}s"))
                                    .unwrap_or_else(|| "time unavailable".to_string());
                                world_status = format!(
                                    "Loaded {processed} objects in {elapsed_text}{}; {skipped} meshes use fallback texture; {} geometry chunks ({} pages); {counters_line}; {load_detail}{unavailable_detail}",
                                    if stats.cache_hit { " (warm page cache)" } else { "" },
                                    renderer.world_pages.len(),
                                    stats.pages,
                                );
                                eprintln!("{world_status}");
                                fsr_framegen_detail_diag(
                                    framegen.as_ref(),
                                    "Done handling: status emitted",
                                );
                                break;
                            }
                            Ok(crate::world_objects::Message::Error(e)) => {
                                fsr_framegen_detail_diag(
                                    framegen.as_ref(),
                                    &format!("Error message received: {e}"),
                                );
                                world_started_at = None;
                                world_status = format!("World load failed: {e}");
                                eprintln!("{world_status}");
                                break;
                            }
                            Err(error) => {
                                fsr_framegen_detail_diag(
                                    framegen.as_ref(),
                                    &format!("queue poll ended: {error:?}"),
                                );
                                break;
                            }
                        }
                    }
                    fsr_framegen_detail_diag(
                        framegen.as_ref(),
                        &format!(
                            "queue processing loop exited (uploaded {}, existing pages {})",
                            uploaded_this_frame,
                            renderer.world_pages.len()
                        ),
                    );
                }
                if let Some(error) = world_upload_failure {
                    if let Some(cancel) = world_cancel.as_ref() {
                        cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                    world_rx = None;
                    world_cancel = None;
                    world_started_at = None;
                    // Do not leave a partially uploaded whole-world set active.
                    // Local pages remain intact until a complete preload succeeds.
                    renderer.world_pages.clear();
                    renderer.world_draw_cmds = Default::default();
                    renderer.world_done = false;
                    world_status = format!(
                        "Whole-world GPU upload failed; local scenery retained: {error}"
                    );
                    crate::diag!(TimingLoad, "{world_status}");
                    eprintln!("{world_status}");
                }
                fsr_framegen_stage_diag(framegen.as_ref(), "whole-world upload queue processing completed");
                let world_upload_cpu_ms = elapsed_ms(world_upload_started);
                    camera.far = if world_enabled {settings.far.max(32000.)} else {settings.far};
                    // Time pass: the client's own clock, replayed on wall-clock
                    // time. `sky_time::advance` is 1/600 authored hour per real
                    // second at 1x, which is `CECSunMoon::Tick`'s
                    // 1/14,400,000-per-millisecond day fraction.
                    if settings.time_pass_enabled {
                        settings.time_of_day = crate::sky_time::advance(
                            settings.time_of_day,
                            dt,
                            settings.time_pass_speed,
                        );
                    }
                    // The decoded-texture caches read this switch, not the
                    // settings struct, so keep it in step with the checkbox: the
                    // whole-world preload and later streamed batches honour it
                    // without a restart. (The terrain half is decided when the
                    // world loads.)
                    crate::objects::set_unbounded_textures(settings.all_to_vram);
                    camera.time_of_day = settings.time_of_day;
                    camera.tree_wind_strength=settings.tree_wind_strength;camera.client_tree_wind_preview=settings.client_tree_wind_preview;camera.grass_wind_enabled=settings.grass_wind_enabled;camera.grass_wind_amplitude=settings.grass_wind_amplitude;
                    camera.regional_tree_lighting=settings.regional_tree_lighting;
                    camera.grass_distance_fade=settings.grass_distance_fade;
                    camera.area_grass_lightmaps=settings.area_grass_lightmaps;
                    camera.water_reflections=settings.water_reflections;
                    camera.world_effects=settings.world_effects;
                    camera.effect_distance=settings.effect_distance;
                    camera.show_all_effects=settings.show_all_effects;
                    crate::gfx_player::set_shaft_mode(settings.effect_shaft);
                    camera.atmospheric_fog=settings.atmospheric_fog;
                    camera.celestial_discs=settings.celestial_discs;
                    camera.celestial_brightness=settings.celestial_brightness;
                    camera.ignore_celestial_flags=settings.ignore_celestial_flags;
                    camera.weather_override=settings.weather_override;
                    camera.sky_override=settings.sky_override;
                    camera.cloud_detail=settings.cloud_detail;
                    camera.bloom=settings.bloom;
                    camera.bloom_strength=settings.bloom_strength;
                    camera.bloom_mode=settings.bloom_mode;
                    camera.bloom_tint=settings.bloom_tint;
                    camera.bloom_brightness_fade=settings.bloom_brightness_fade;
                    camera.bloom_opacity_fade=settings.bloom_opacity_fade;
                    camera.sharpen=settings.sharpen;
                    camera.auto_pbr=settings.auto_pbr;
                    camera.auto_pbr_intensity=settings.auto_pbr_intensity;
                    camera.auto_pbr_relief=settings.auto_pbr_relief;
                    camera.auto_pbr_specular=settings.auto_pbr_specular;
                    camera.auto_pbr_wetness=settings.auto_pbr_wetness;
                    camera.auto_pbr_terrain_relief=settings.auto_pbr_terrain_relief;
                    camera.auto_pbr_contact_ao=settings.auto_pbr_contact_ao;
                    camera.auto_pbr_debug=settings.auto_pbr_debug;
                    let whole_frame_gamma=crate::display_gamma::enabled(settings.client_gamma, settings.fullscreen);
                    let frame_gamma_setting=settings.gamma_setting;
                    if whole_frame_gamma && display_gamma.is_none() {display_gamma=Some(crate::display_gamma::DisplayGamma::new(&renderer.device,format,config.width,config.height));}
                    if !whole_frame_gamma {display_gamma=None;}
                    // Retail skips the display ramp in windowed mode; in fullscreen it
                    // belongs after bloom, maps and UI, never in the scene-only pass.
                    // `color_chain` makes the mutually exclusive ownership testable.
                    camera.client_gamma=crate::color_chain::scene_chain_ramp(false,whole_frame_gamma);
                    camera.gamma_setting=settings.gamma_setting;
                    camera.terrain_lightmaps=settings.terrain_lightmaps;
                    // The blend source is the app clock until the client's light
                    // matrix is reconstructed: full daylight is the day endpoint
                    // (factor 0) and full night the night endpoint (factor 1).
                    camera.terrain_day_night=crate::terrain_shading::viewer_day_night_factor(
                        crate::environment::daylight(camera.time_of_day));
                    camera.model_backface_culling=settings.model_backface_culling;
                    camera.underwater_depth=water_depth(&water_areas,camera.pos);
                    let region_tick = renderer.started.elapsed().as_millis().min(u64::MAX as u128) as u64;
                    let region_delta = crate::environment::frame_ms(region_tick.saturating_sub(region_tick_ms));
                    region_tick_ms = region_tick;
                    camera.logic_delta_ms = region_delta;
                    fsr_framegen_stage_diag(framegen.as_ref(), "camera and regional clock state prepared");
                    let legacy_fog=fog_transition.update_ms(&environments,camera.pos.to_array(),camera.time_of_day,region_delta);
                    let streamed_fog=match (streamed_transition.as_mut(),regional_streaming.as_mut()) {
                        (Some(transition),Some(active))=>Some(transition.update_streamed_ms(&environments,active,camera.pos.to_array(),camera.time_of_day,region_delta)),
                        _=>None,
                    };
                    if settings.streamed_regions && streamed_fog.is_some() {
                        (camera.air_fog,camera.underwater_fog)=streamed_fog.unwrap();
                        camera.regional_light=streamed_transition.as_ref().and_then(|t|t.lighting(camera.time_of_day));
                    } else {
                        (camera.air_fog,camera.underwater_fog)=legacy_fog;
                        camera.regional_light=fog_transition.lighting(camera.time_of_day);
                    }
                    fsr_framegen_stage_diag(framegen.as_ref(), "regional fog and lighting transitions completed");
                    if menu_page==MenuPage::WorldMap && settings.world_map_style==MapStyle::Original && !original_map_requested {
                        original_map_requested=true;
                        let root=whole_element.clone();let zone=map_zone.clone();let (tx,rx)=std::sync::mpsc::channel();
                        std::thread::spawn(move || {let _=tx.send(crate::navigation::original_map_for_map(&root,&zone));});
                        original_map_rx=Some(rx);
                    }
                    if settings.minimap_style==MapStyle::Original && !original_minimap_requested {
                        original_minimap_requested=true;
                        let root=whole_element.clone();let zone=map_zone.clone();let (tx,rx)=std::sync::mpsc::channel();
                        std::thread::spawn(move || {let _=tx.send(crate::navigation::original_minimap_for_map(&root,&zone));});
                        original_minimap_rx=Some(rx);
                    }
                    if let Some(rx)=&original_map_rx {if let Ok(result)=rx.try_recv(){
                        match result { Ok(img)=>{let size=[img.width() as usize,img.height() as usize];let pixels=img.into_raw();let color=egui::ColorImage::from_rgba_unmultiplied(size,&pixels);original_map_id=Some(egui_ctx.load_texture("original world map",color,egui::TextureOptions::LINEAR));},Err(e)=>{eprintln!("Original map: {e}");original_map_error=Some(e);}}
                        original_map_rx=None;
                    }}
                    if let Some(rx)=&original_minimap_rx {if let Ok(result)=rx.try_recv(){
                        match result { Ok(img)=>{let size=[img.width() as usize,img.height() as usize];let pixels=img.into_raw();let color=egui::ColorImage::from_rgba_unmultiplied(size,&pixels);original_minimap_id=Some(egui_ctx.load_texture("original minimap",color,egui::TextureOptions::LINEAR));},Err(e)=>{eprintln!("Original minimap: {e}");original_minimap_error=Some(e);}}
                        original_minimap_rx=None;
                    }}
                    fsr_framegen_stage_diag(framegen.as_ref(), "asynchronous map texture updates completed");
                    // Acquire the frame. Frame generation owns presentation:
                    // no wgpu swapchain exists in that mode, so there is
                    // nothing to acquire — the pipeline presents instead.
                    let surface_acquire_started = timing_enabled.then(Instant::now);
                    let frame = if framegen.is_some()
                        || xess_framegen.is_some()
                        || dlss_framegen.is_some()
                    {
                        None
                    } else if let Some(active_surface) = surface.as_ref() {
                        match active_surface.get_current_texture() {
                            wgpu::CurrentSurfaceTexture::Success(frame) => Some(frame),
                            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => { active_surface.configure(&renderer.device, &config); Some(frame) }
                            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => { active_surface.configure(&renderer.device, &config); None }
                            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded | wgpu::CurrentSurfaceTexture::Validation => None,
                        }
                    } else {
                        eprintln!("surface: presentation unavailable (no swapchain)");
                        None
                    };
                    let surface_acquire_cpu_ms = elapsed_ms(surface_acquire_started);
                    fsr_framegen_stage_diag(framegen.as_ref(), "render target selection complete");
                    if framegen.is_some() || xess_framegen.is_some() || dlss_framegen.is_some() || frame.is_some() {
                            // Begin both clocks only after a valid render target is
                            // available. Failed redraws must not shorten the next
                            // temporal-input delta or hide a missed output interval.
                            let rendered_frame_started = Instant::now();
                            let frame_interval_ms = frame_pacing.begin_frame(rendered_frame_started);
                            let rendered_frame_elapsed_seconds =
                                (frame_interval_ms / 1000.0) as f32;
                            let camera_jumped = camera_cut_tracker.take_pending();
                            if camera_jumped {
                                if let Some(fsr) = fsr_upscaler.as_mut() {
                                    fsr.reset_history();
                                }
                                if let Some(xess) = xess_upscaler.as_mut() {
                                    xess.reset_history();
                                }
                                if let Some(dlss) = dlss_upscaler.as_mut() {
                                    dlss.reset_history();
                                }
                            }
                            let gpu_timestamp_slot = gpu_frame_profiler
                                .as_mut()
                                .and_then(|profiler| profiler.begin_frame(&renderer.device, &renderer.queue));
                            let surface_view = frame
                                .as_ref()
                                .map(|frame| frame.texture.create_view(&Default::default()));
                            // (composition, UI surface): DLSS Frame Generation
                            // has no separate UI surface — the UI is part of the
                            // frame it interpolates, so it passes `None`.
                            let fg_views = framegen
                                .as_ref()
                                .map(|fg| (fg.compose_view(), Some(fg.ui_view())))
                                .or_else(|| {
                                    xess_framegen
                                        .as_ref()
                                        .map(|fg| (fg.compose_view(), Some(fg.ui_view())))
                                })
                                .or_else(|| {
                                    dlss_framegen
                                        .as_ref()
                                        .map(|fg| (fg.compose_view(), Some(fg.ui_view())))
                                });
                            // Frame generators can keep the UI in the
                            // composition instead of a separate surface the
                            // swapchain blends back in: the proxy then
                            // composites nothing and the model interpolates
                            // the frame as presented. `ui_in_composition`
                            // reports which side a provider landed on.
                            let xefg_ui_in_composition = framegen
                                .as_ref()
                                .map(|fg| fg.ui_in_composition())
                                .or_else(|| {
                                    xess_framegen.as_ref().map(|fg| fg.ui_in_composition())
                                })
                                .or_else(|| {
                                    dlss_framegen.as_ref().map(|fg| fg.ui_in_composition())
                                })
                                .unwrap_or(false);
                            // FSR frame generation hands the UI its own surface
                            // *pre-filled with the scene*: the UI pass composites
                            // on top of that copy and the result is the
                            // presented frame, while the scene goes to FFX as
                            // `HUDLessColor`.
                            let ui_surface_prefilled = framegen
                                .as_ref()
                                .map(|fg| fg.ui_surface_prefilled())
                                .or_else(|| {
                                    xess_framegen.as_ref().map(|fg| fg.ui_surface_prefilled())
                                })
                                .or_else(|| {
                                    dlss_framegen.as_ref().map(|fg| fg.ui_surface_prefilled())
                                })
                                .unwrap_or(false);
                            // DLSS frame generation also wants the UI on its own
                            // (`DLSSG.UI`), so the HUD pass runs twice: once over
                            // the presented frame and once into a transparent
                            // surface NGX recomposites onto generated frames.
                            let ui_only_view = dlss_framegen
                                .as_ref()
                                .and_then(|fg| fg.ui_only_view());
                            let final_view: &wgpu::TextureView = match fg_views.as_ref() {
                                Some((compose, _)) => compose,
                                None => surface_view
                                    .as_ref()
                                    .expect("a frame exists whenever the frame generation pipeline does not"),
                            };
                            let mut ui_visible = false;
                            // Composition target: the whole-frame gamma intermediate, else the
                            // present-encode intermediate, else the final target. This is
                            // always the full window resolution: UI and the final present chain
                            // stay sharp regardless of the 3D resolution scale.
                            let composed_view=if whole_frame_gamma {Some(display_gamma.as_ref().unwrap().view())} else if let Some(encode)=present_encode.as_ref() {Some(encode.view())} else {None};
                            let scene_view=composed_view.as_ref().unwrap_or(final_view);
                            let scene_format=if whole_frame_gamma {format} else if present_encode.is_some() {crate::present_encode::INTERMEDIATE} else {scene_view.texture().format()};
                            fsr_framegen_stage_diag(framegen.as_ref(), "frame render resources selected");
                            // The scaled render target is deliberately lazy. Allocate it
                            // only once a frame is actually being rendered, before either
                            // sRGB or raw views (and any later upscaler/Raywatcher texture)
                            // can access it. `resize` preserves None until this point.
                            render_scale.ensure_frame(&renderer.device);
                            // Draw the world into the scaled offscreen target, then bilinearly
                            // present it into `scene_view` before the UI pass loads that result.
                            let world_view = render_scale.view();
                            let world_raw_view = render_scale.raw_view();
                            // XeLL: the frame's render-submit phase opens before
                            // the first command list (world) is submitted.
                            if let Some(session) = latency.as_mut() {
                                session.render_submit_start();
                            }
                            if let Some(fsr) = fsr_upscaler.as_mut() {
                                fsr.next_jitter();
                            }
                            if let Some(xess) = xess_upscaler.as_mut() {
                                xess.next_jitter();
                            }
                            if let Some(dlss) = dlss_upscaler.as_mut() {
                                dlss.next_jitter();
                            }
                            let taa_active = settings.upscaling == crate::UpscaleMethod::Off
                                && matches!(
                                    settings.antialiasing,
                                    crate::view_settings::Antialiasing::Taa
                                        | crate::view_settings::Antialiasing::TaaU
                                        | crate::view_settings::Antialiasing::SmaaTaa
                                );
                            if !taa_active {
                                render_scale.release_taa_history();
                            }
                            let unjittered_vp = camera.matrix(config.width, config.height, camera.far);
                            let world_matrix = match fsr_upscaler.as_ref() {
                                Some(fsr) => fsr.jittered_matrix(unjittered_vp),
                                None => match xess_upscaler.as_ref() {
                                    Some(xess) => xess.jittered_matrix(unjittered_vp),
                                    None => match dlss_upscaler.as_ref() {
                                        Some(dlss) => dlss.jittered_matrix(unjittered_vp),
                                        None if taa_active => render_scale.taa_matrix(
                                            unjittered_vp,
                                            camera_jumped,
                                            settings.taa_history_scale,
                                            max_texture_dimension,
                                        ),
                                        None => unjittered_vp,
                                    },
                                },
                            };
                            let inverse_world_matrix = world_matrix.inverse();
                            // Milliseconds per rendered frame, as the vendors want
                            // it: NGX scales how much it denoises / anti-aliases by
                            // how far content moves per frame
                            // (`NVSDK_NGX_Parameter_FrameTimeDeltaInMsec`), and FFX
                            // frame generation takes the same value.
                            let frame_time_ms =
                                vendor_frame_time_delta_ms(rendered_frame_elapsed_seconds);
                            // The offset the world was actually rendered with this
                            // frame, from whichever upscaler is active. Every
                            // frame-generation prepare has to see this exact value:
                            // taking it from one specific provider meant FSR frame
                            // generation was handed (0, 0) while DLSS or XeSS
                            // jittered the world, so the interpolator corrected for
                            // a jitter that was not there (wobble on still edges).
                            let frame_jitter = fsr_upscaler
                                .as_ref()
                                .map(|fsr| fsr.jitter())
                                .or_else(|| xess_upscaler.as_ref().map(|xess| xess.jitter()))
                                .or_else(|| dlss_upscaler.as_ref().map(|dlss| dlss.jitter()))
                                .unwrap_or((0.0, 0.0));
                            // Raywatcher decides before the world pass which
                            // original effects to leave off, so a replaced
                            // effect never draws twice (or at all).
                            let raywatcher_plan_started = timing_enabled.then(Instant::now);
                            renderer
                                .modules
                                .raywatcher_mut()
                                .sync_sdk_dir(&settings.upscale_sdk_dir);
                            let ray_overrides = renderer
                                .raywatcher_plan(world_extent, camera_jumped);
                            renderer.raywatcher_overrides = ray_overrides;
                            let raywatcher_plan_cpu_ms = elapsed_ms(raywatcher_plan_started);
                            let gpu_timestamp_queries = gpu_frame_profiler
                                .as_ref()
                                .and_then(|profiler| profiler.query_set(gpu_timestamp_slot));
                            renderer.motion_consumers_active = fsr_upscaler.is_some()
                                || xess_upscaler.is_some()
                                || dlss_upscaler.is_some()
                                || taa_active
                                || framegen.is_some()
                                || dlss_framegen.is_some()
                                || xess_framegen.is_some()
                                || renderer.raywatcher_frame_plan.trace;
                            let scene_cpu_started = timing_enabled.then(Instant::now);
                            renderer.render(
                                &world_view,
                                &world_raw_view,
                                world_matrix,
                                inverse_world_matrix,
                                &camera,
                                world_extent.0,
                                world_extent.1,
                                gpu_timestamp_queries,
                                camera_jumped,
                            );
                            let scene_cpu_ms = elapsed_ms(scene_cpu_started);
                            fsr_framegen_stage_diag(framegen.as_ref(), "world renderer completed");
                            let raywatcher_cpu_started = timing_enabled.then(Instant::now);
                            if let Some(profiler) = gpu_frame_profiler.as_ref() {
                                profiler.mark(
                                    &renderer.device,
                                    &renderer.queue,
                                    gpu_timestamp_slot,
                                    GPU_QUERY_RAYWATCHER_START,
                                    "raywatcher GPU timestamp start",
                                );
                            }
                            // Raywatcher: the plan was decided before the world
                            // pass (so the effects it replaces never drew), and
                            // the trace runs now because it consumes the motion
                            // vectors and depth that pass just wrote. It records
                            // into its own encoder and submits it, which keeps
                            // the queue order wgpu already guarantees: world,
                            // rays, upscale, frame generation, present.
                            let rr_presented = if renderer.raywatcher_frame_plan.trace {
                                let mut ray_encoder = renderer.device.create_command_encoder(
                                    &wgpu::CommandEncoderDescriptor {
                                        label: Some("raywatcher"),
                                    },
                                );
                                let rr_presented = renderer.raywatcher_record(
                                    &camera,
                                    &mut ray_encoder,
                                    world_extent,
                                    world_matrix,
                                    inverse_world_matrix,
                                    unjittered_vp,
                                    frame_jitter,
                                    camera_jumped,
                                    Some(&map_space),
                                    render_scale.texture(),
                                    scene_view,
                                    scene_format,
                                    (config.width, config.height),
                                    gpu_timestamp_queries,
                                );
                                renderer.queue.submit(Some(ray_encoder.finish()));
                                rr_presented
                            } else {
                                false
                            };
                            if let Some(profiler) = gpu_frame_profiler.as_ref() {
                                profiler.mark_many(
                                    &renderer.device,
                                    &renderer.queue,
                                    gpu_timestamp_slot,
                                    &[GPU_QUERY_RAYWATCHER_END, GPU_QUERY_UPSCALER_START],
                                    "Raywatcher/upscaler GPU timestamp boundary",
                                );
                            }
                            let raywatcher_cpu_ms =
                                raywatcher_plan_cpu_ms + elapsed_ms(raywatcher_cpu_started);
                            fsr_framegen_stage_diag(framegen.as_ref(), "raywatcher phase completed");
                            let upscaler_cpu_started = timing_enabled.then(Instant::now);
                            if rr_presented {
                                // DLSS RR already reconstructed at display resolution
                                // into scene_view; the regular upscaler must not run.
                            } else if let Some(fsr) = fsr_upscaler.as_mut() {
                                match fsr.record(&renderer.device, &renderer.queue, render_scale.texture(), &renderer.depth, &renderer.object_mv_view, &renderer.object_coverage_view, &unjittered_vp, camera.lens(), settings.fsr3_sharpness) {
                                    Ok(()) => fsr.composite(&renderer.device, &renderer.queue, scene_view),
                                    Err(error) => {
                                        crate::fsr::diag(&format!("FSR failed, rendering at native resolution instead: {error}"));
                                        fsr_fail_reason = Some(error);
                                        fsr_upscaler = None;
                                        fsr_failed = true;
                                        render_scale.blit(&renderer.device, &renderer.queue, scene_view, settings.upscaling, settings.fsr1_sharpness, settings.antialiasing);
                                    }
                                }
                            } else if let Some(xess) = xess_upscaler.as_mut() {
                                match xess.record(&renderer.device, &renderer.queue, render_scale.texture(), &renderer.depth, &renderer.object_mv_view, &renderer.object_coverage_view, &unjittered_vp) {
                                    Ok(()) => xess.composite(&renderer.device, &renderer.queue, scene_view, settings.xess_sharpness),
                                    Err(error) => {
                                        crate::xess::diag(&format!("XeSS failed, rendering at native resolution instead: {error}"));
                                        xess_fail_reason = Some(error);
                                        xess_upscaler = None;
                                        xess_failed = true;
                                        render_scale.blit(&renderer.device, &renderer.queue, scene_view, settings.upscaling, settings.fsr1_sharpness, settings.antialiasing);
                                    }
                                }
                            } else if let Some(dlss) = dlss_upscaler.as_mut() {
                                match dlss.record(&renderer.device, &renderer.queue, render_scale.texture(), &renderer.depth, &renderer.object_mv_view, &renderer.object_coverage_view, &unjittered_vp) {
                                    Ok(()) => {
                                        // A frame that evaluated proves the feature
                                        // works, so the transient-failure budget is
                                        // replenished instead of staying spent for
                                        // the rest of the session.
                                        dlss_retries = 0;
                                        dlss.composite(&renderer.device, &renderer.queue, scene_view, settings.dlss_sharpness);
                                    }
                                    Err(error) => {
                                        crate::dlss::diag(&format!("DLSS failed, rendering at native resolution instead: {error}"));
                                        dlss_fail_reason = Some(error);
                                        dlss_upscaler = None;
                                        dlss_failed = true;
                                        render_scale.blit(&renderer.device, &renderer.queue, scene_view, settings.upscaling, settings.fsr1_sharpness, settings.antialiasing);
                                    }
                                }
                            } else if taa_active {
                                render_scale.taa_present(
                                    &renderer.device,
                                    &renderer.queue,
                                    scene_view,
                                    &renderer.depth,
                                    &renderer.object_mv_view,
                                    &renderer.object_coverage_view,
                                    world_matrix,
                                    camera_jumped,
                                    settings.antialiasing == crate::view_settings::Antialiasing::SmaaTaa,
                                    settings.taa_history_scale,
                                    settings.taa_history_clip,
                                    settings.taa_history_filter,
                                );
                            } else {
                                render_scale.blit(&renderer.device, &renderer.queue, scene_view, settings.upscaling, settings.fsr1_sharpness, settings.antialiasing);
                            }
                            let upscaler_cpu_ms = elapsed_ms(upscaler_cpu_started);
                            fsr_framegen_stage_diag(framegen.as_ref(), "upscaler phase completed");
                            // When frame generation separates the UI from the scene,
                            // finish any gamma ramp / UNORM encode into `final_view`
                            // (`fg.compose_view()`) *before* `fg.prepare` copies it to
                            // `ui_view()`, otherwise `compose` is still empty/stale.
                            if fg_views.is_some() && !xefg_ui_in_composition {
                                if let Some(encode) = present_encode.as_ref() {
                                    let ramp_target = encode.view();
                                    if let Some(gamma) = display_gamma.as_ref() {
                                        gamma.present(
                                            &renderer.device,
                                            &renderer.queue,
                                            &ramp_target,
                                            frame_gamma_setting,
                                        );
                                    }
                                    encode.present(&renderer.device, &renderer.queue, final_view);
                                } else if let Some(gamma) = display_gamma.as_ref() {
                                    gamma.present(
                                        &renderer.device,
                                        &renderer.queue,
                                        final_view,
                                        frame_gamma_setting,
                                    );
                                }
                            }
                            // The upscale phase ends exactly where FG preparation begins,
                            // so both timestamps can share one lightweight queue submission.
                            if let Some(profiler) = gpu_frame_profiler.as_ref() {
                                profiler.mark_many(
                                    &renderer.device,
                                    &renderer.queue,
                                    gpu_timestamp_slot,
                                    &[GPU_QUERY_UPSCALER_END, GPU_QUERY_FG_PREPARE_START],
                                    "upscaler/frame-generation GPU timestamp boundary",
                                );
                            }
                            // Frame generation prepare: raw depth + motion
                            // vectors and the FG PrepareV2 dispatch, before the
                            // UI and the present encode write anything.
                            let fg_prepare_started = timing_enabled.then(Instant::now);
                            if let Some(fg) = framegen.as_mut() {
                                let d = camera.direction();
                                let (yaw_s, yaw_c) = camera.yaw.sin_cos();
                                let jitter = frame_jitter;
                                let prepare_result = fg.configure_for_frame(true).and_then(|()| {
                                    fg.prepare(
                                        &renderer.device,
                                        &renderer.queue,
                                        &renderer.depth,
                                        &renderer.object_mv_view,
                                        &renderer.object_coverage_view,
                                        &unjittered_vp,
                                        frame_time_ms,
                                        camera_jumped,
                                        jitter,
                                        camera.lens(),
                                        camera.pos.to_array(),
                                        d.cross(glam::Vec3::new(-yaw_c, 0.0, -yaw_s)).normalize().to_array(),
                                        [-yaw_c, 0.0, -yaw_s],
                                        d.to_array(),
                                    )
                                });
                                if let Err(error) = prepare_result {
                                    crate::fsr::diag(&format!("FSR frame generation prepare failed, disabling it: {error}"));
                                    if let Some(fg) = framegen.as_mut() {
                                        fg.log_stop_reason(&format!("PrepareV2 failed: {error}"));
                                    }
                                    fg_fail_reason = Some(error);
                                    framegen = None;
                                    fg_failed = true;
                                    match recreate_surface(&instance, &window, &adapter, &renderer.device, &config) {
                                        Ok(s) => surface = Some(s),
                                        Err(error) => {
                                            crate::fsr::diag(&format!("Recreating the swapchain failed; presentation unavailable: {error}"));
                                        }
                                    }
                                }
                            }
                            if let Some(fg) = dlss_framegen.as_mut() {
                                let d = camera.direction();
                                let (yaw_s, yaw_c) = camera.yaw.sin_cos();
                                let prepare_result = fg.prepare(
                                    &renderer.device,
                                    &renderer.queue,
                                    &renderer.depth,
                                    &renderer.object_mv_view,
                                    &renderer.object_coverage_view,
                                    &unjittered_vp,
                                    camera_jumped,
                                    camera.lens(),
                                    camera.pos.to_array(),
                                    d.cross(glam::Vec3::new(-yaw_c, 0.0, -yaw_s)).normalize().to_array(),
                                    [-yaw_c, 0.0, -yaw_s],
                                    d.to_array(),
                                );
                                if let Err(error) = prepare_result {
                                    crate::dlss::diag(&format!("DLSS Frame Generation prepare failed, disabling it: {error}"));
                                    dlss_fg_fail_reason = Some(error);
                                    dlss_framegen = None;
                                    dlss_fg_failed = true;
                                    match recreate_surface(&instance, &window, &adapter, &renderer.device, &config) {
                                        Ok(s) => surface = Some(s),
                                        Err(error) => {
                                            crate::dlss::diag(&format!("Recreating the swapchain failed; presentation unavailable: {error}"));
                                        }
                                    }
                                }
                            }
                            if let Some(fg) = xess_framegen.as_mut() {
                                let view = camera.view_matrix();
                                let projection = camera.projection_matrix(config.width, config.height, camera.far);
                                let jitter = frame_jitter;
                                let prepare_result = fg.prepare(
                                    &renderer.device,
                                    &renderer.queue,
                                    &renderer.depth,
                                    &renderer.object_mv_view,
                                    &renderer.object_coverage_view,
                                    &view,
                                    &projection,
                                    &unjittered_vp,
                                    frame_time_ms,
                                    camera_jumped,
                                    jitter,
                                );
                                if let Err(error) = prepare_result {
                                    crate::xess::diag(&format!("XeSS frame generation prepare failed, disabling it: {error}"));
                                    xess_fg_fail_reason = Some(error);
                                    xess_framegen = None;
                                    xess_fg_failed = true;
                                    match recreate_surface(&instance, &window, &adapter, &renderer.device, &config) {
                                        Ok(s) => surface = Some(s),
                                        Err(error) => {
                                            crate::xess::diag(&format!("Recreating the swapchain failed; presentation unavailable: {error}"));
                                        }
                                    }
                                }
                            }
                            let fg_prepare_cpu_ms = elapsed_ms(fg_prepare_started);
                            if let Some(profiler) = gpu_frame_profiler.as_ref() {
                                profiler.mark(
                                    &renderer.device,
                                    &renderer.queue,
                                    gpu_timestamp_slot,
                                    GPU_QUERY_FG_PREPARE_END,
                                    "frame generation prepare GPU timestamp end",
                                );
                            }
                            // Refresh the top-down view on every presented frame. The old
                            // 350ms timer capped minimap motion to fewer than 3 FPS.
                            // The realistic minimap is a live top-down render; the
                            // original style draws client artwork instead, so the
                            // overhead pass is skipped rather than rendered and
                            // hidden.
                            if settings.show_minimap && settings.minimap_style==MapStyle::Realistic {
                              let minimap_key = MinimapKey::new(
                                  camera.pos.x,
                                  camera.pos.z,
                                  settings.minimap_range,
                                  renderer.world_done,
                                  renderer.world_pages.len(),
                              );
                              if last_minimap_key != Some(minimap_key) {
                                  renderer.render_minimap(&map_view,&map_depth,&camera,settings.minimap_range,false);
                                    last_minimap_key = Some(minimap_key);
                              }
                            }
                            if menu_page==MenuPage::WorldMap && settings.world_map_style==MapStyle::Realistic && map_refresh.elapsed()>=std::time::Duration::from_secs(2) {
                                let full_depth_tex = tracked_depth(&renderer.device, full_map_width, full_map_height);
                                let full_map_depth = full_depth_tex.create_view(&Default::default());
                                renderer.render_minimap(&full_map_view,&full_map_depth,&camera,0.,true);
                                map_refresh=Instant::now();
                            }
                            renderer.modules.prepare_librarian_preview(&renderer.device, &renderer.queue, &mut egui_renderer, format, menu_page==MenuPage::Modules);
                            // On-screen mark: the active upscaler / frame-generation
                            // path, so a player can see it is really on. Shown even
                            // with the menu closed (the egui pass runs for it too).
                            let fsr_badge = fsr_upscaler
                                .as_ref()
                                .map(|f| match f.selected_provider() {
                                    Some(id) => format!(
                                        "FSR {}.{}.{}",
                                        (id >> 22) & 0x3ff,
                                        (id >> 12) & 0xff,
                                        id & 0xfff
                                    ),
                                    None => format!("FSR (FFX major {})", f.version_major()),
                                })
                                .or_else(|| {
                                    (settings.upscaling == crate::UpscaleMethod::Fsr1)
                                        .then_some("FSR 1 (EASU + RCAS)".to_string())
                                });
                            // The mark carries the numbers, not just the name: a
                            // screen report ("DLSS looks blurry") is only
                            // actionable if it also says which extents the
                            // provider was given and what sharpness arrived.
                            let xess_badge = xess_upscaler.as_ref().map(|x| {
                                format!(
                                    "XeSS ({}) {}x{} -> {}x{} - sharp {:.2}",
                                    x.quality_name(),
                                    x.render_extent().0,
                                    x.render_extent().1,
                                    x.display_extent().0,
                                    x.display_extent().1,
                                    settings.xess_sharpness
                                )
                            });
                            let xess_failed_note = xess_failed && settings.upscaling == crate::UpscaleMethod::Xess;
                            let dlss_badge = dlss_upscaler.as_ref().map(|d| {
                                format!(
                                    "DLSS ({}) {}x{} -> {}x{} - sharp {:.2}",
                                    d.quality_name(),
                                    d.render_extent().0,
                                    d.render_extent().1,
                                    d.display_extent().0,
                                    d.display_extent().1,
                                    settings.dlss_sharpness
                                )
                            });
                            let dlss_failed_note = dlss_failed && settings.upscaling == crate::UpscaleMethod::Dlss;
                            let xess_fg_badge = xess_framegen.as_ref().map(|fg| {
                                format!(
                                    "XeSS FG {} - {} frames",
                                    effective_multiplier.short_label(),
                                    fg.frames_presented()
                                )
                            });
                            let dlss_fg_badge = dlss_framegen.as_ref().map(|fg| {
                                format!(
                                    "DLSS FG {} - {} frames",
                                    effective_multiplier.short_label(),
                                    fg.frames_presented()
                                )
                            });
                            let latency_badge = latency
                                .as_ref()
                                .map(|session| {
                                    format!(
                                        "XeLL {} - {} frames paced",
                                        session.version(),
                                        session.frames()
                                    )
                                })
                                .or_else(|| {
                                    // XeSS Frame Generation owns the context in this
                                    // combination; say so instead of claiming nothing
                                    // is running.
                                    (settings.latency == crate::LatencyMode::Xell
                                        && matches!(
                                            crate::latency_owner(
                                                settings.latency,
                                                settings.frame_generation
                                            ),
                                            crate::LatencyOwner::FrameGeneration
                                        ))
                                    .then_some("XeLL via XeSS FG (latency reduction)".to_string())
                                });
                            let latency_failed_note =
                                latency_failed && settings.latency == crate::LatencyMode::Xell;
                            let fsr_failed_note = fsr_failed && settings.upscaling.is_ffx_fsr();
                            // One session.log line per *change* of the live
                            // upscaling state. "Requested" and "running" look
                            // completely different on screen but identical in
                            // the settings file, so a "DLSS looks blurry"
                            // report needs this line to be actionable.
                            {
                                let (world_w, world_h) = render_scale.input_extent();
                                let state = if let Some(fsr) = fsr_upscaler.as_ref() {
                                    format!(
                                        "FSR {} running {}x{} -> {}x{} sharp {:.2}",
                                        fsr.selected_provider()
                                            .map(|id| format!(
                                                "{}.{}.{}",
                                                (id >> 22) & 0x3ff,
                                                (id >> 12) & 0xff,
                                                id & 0xfff
                                            ))
                                            .unwrap_or_else(|| {
                                                format!("(FFX major {})", fsr.version_major())
                                            }),
                                        fsr.render_extent().0,
                                        fsr.render_extent().1,
                                        fsr.display_extent().0,
                                        fsr.display_extent().1,
                                        settings.fsr3_sharpness
                                    )
                                } else if let Some(xess) = xess_upscaler.as_ref() {
                                    format!(
                                        "XeSS ({}) running {}x{} -> {}x{} sharp {:.2}",
                                        xess.quality_name(),
                                        xess.render_extent().0,
                                        xess.render_extent().1,
                                        xess.display_extent().0,
                                        xess.display_extent().1,
                                        settings.xess_sharpness
                                    )
                                } else if let Some(dlss) = dlss_upscaler.as_ref() {
                                    format!(
                                        "DLSS ({}) running {}x{} -> {}x{} sharp {:.2}",
                                        dlss.quality_name(),
                                        dlss.render_extent().0,
                                        dlss.render_extent().1,
                                        dlss.display_extent().0,
                                        dlss.display_extent().1,
                                        settings.dlss_sharpness
                                    )
                                } else {
                                    format!(
                                        "upscaling={} is NOT running, world rendered {}x{} (native)",
                                        settings.upscaling.label(),
                                        world_w,
                                        world_h
                                    )
                                };
                                if last_upscaler_state.as_deref() != Some(state.as_str()) {
                                    crate::fsr::diag(&format!("[upscaler] {state}"));
                                    last_upscaler_state = Some(state);
                                }
                            }
                            let fg_badge = framegen.as_ref().map(|fg| match fg.selected_provider() {
                                Some(id) => format!(
                                    "FG {}.{}.{} x2 - {} frames",
                                    (id >> 22) & 0x3ff,
                                    (id >> 12) & 0xff,
                                    id & 0xfff,
                                    fg.frames_presented()
                                ),
                                None => format!("FG x2 - {} frames", fg.frames_presented()),
                            });
                            let show_status_badge = fsr_badge.is_some()
                                || xess_badge.is_some()
                                || fsr_failed_note
                                || xess_failed_note
                                || fg_badge.is_some()
                                || xess_fg_badge.is_some()
                                || dlss_fg_badge.is_some()
                                || latency_badge.is_some()
                                || latency_failed_note
                                || fg_failed
                                || xess_fg_failed
                                || dlss_fg_failed;
                            if menu_page.is_open() || settings.show_minimap || renderer.modules.overlay_active() || show_status_badge || world_loading_active || world_change_error.is_some() || world_change_notice.is_some() || zone_banner.as_ref().is_some_and(|(_,t)|t.elapsed().as_secs_f32()<4.) {
                                // The interface font is installed here, on the
                                // first frame, and not next to
                                // `Context::default()`: `ctx.set_fonts` keys its
                                // font atlas by pixels-per-point, which is only
                                // known once a frame supplies it, and
                                // `ctx.fonts()` panics until then. Doing it at
                                // the first `run` is both valid and correctly
                                // scaled. The first frame receives the bundled
                                // Inter face with the existing CJK fallbacks.
                                if !ui_fonts_installed {
                                    crate::modules::install_client_cjk(&egui_ctx, &element_dir);
                                    crate::modules::install_interface_font(&egui_ctx);
                                    ui_fonts_installed = true;
                                }
                                let mut input = egui_state.take_egui_input(&window);
                                let mut frame_has_primary_press = false;
                                let mut frame_has_primary_release = false;
                                let mut last_event_pos = None;
                                for ev in &input.events {
                                    match ev {
                                        egui::Event::PointerMoved(pos) => {
                                            last_event_pos = Some(*pos);
                                        }
                                        egui::Event::PointerButton {
                                            pos,
                                            button: egui::PointerButton::Primary,
                                            pressed,
                                            ..
                                        } => {
                                            last_event_pos = Some(*pos);
                                            egui_primary_down = *pressed;
                                            if *pressed {
                                                frame_has_primary_press = true;
                                                egui_force_primary_release = false;
                                                egui_needs_release_flush = true;
                                            } else {
                                                frame_has_primary_release = true;
                                                egui_needs_release_flush = false;
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                                #[cfg(windows)]
                                let os_primary_released = !primary_mouse_button_held();
                                #[cfg(not(windows))]
                                let os_primary_released = false;
                                let ctx_primary_down = egui_ctx.input(|i| {
                                    i.pointer.button_down(egui::PointerButton::Primary)
                                });
                                let label_selection_active = egui_ctx
                                    .plugin_opt::<egui::text_selection::LabelSelectionState>()
                                    .is_some_and(|p| p.lock().has_selection());
                                let should_flush_release = egui_force_primary_release
                                    || (os_primary_released
                                        && !frame_has_primary_press
                                        && !frame_has_primary_release
                                        && (ctx_primary_down
                                            || egui_primary_down
                                            || egui_needs_release_flush
                                            || label_selection_active));
                                if should_flush_release {
                                    let (pos, modifiers) = egui_ctx.input(|i| {
                                        (
                                            last_event_pos
                                                .or_else(|| i.pointer.latest_pos())
                                                .unwrap_or(egui::Pos2::ZERO),
                                            i.modifiers,
                                        )
                                    });
                                    input.events.push(egui::Event::PointerButton {
                                        pos,
                                        button: egui::PointerButton::Primary,
                                        pressed: false,
                                        modifiers,
                                    });
                                    egui_primary_down = false;
                                    egui_needs_release_flush = false;
                                    egui_ctx.stop_dragging();
                                } else if os_primary_released
                                    && !frame_has_primary_press
                                    && egui_ctx.dragged_id().is_some()
                                {
                                    egui_ctx.stop_dragging();
                                }
                                egui_force_primary_release = false;
                                let mut skipped_world_loading = false;
                                let output = egui_ctx.run_ui(input, |ui| {
                                    let ctx = ui.ctx();
                                    // A replacement-process handoff leaves this
                                    // window alive but completely non-interactive.
                                    // Recovery events are polled by the event loop,
                                    // never by this overlay.
                                    if world_loading_active {
                                        // The same visual content as the embedded
                                        // startup loading child: the client's picture
                                        // filling the view, with DirectStorage readout,
                                        // throughput graph, totals, an indeterminate bar
                                        // and status line over a darkened strip.
                                        // `input` is the stable accessor across egui
                                        // versions; the viewport's rect is what the
                                        // picture has to cover.
                                        let screen = ctx.input(|i| i.viewport_rect());
                                        if let Some(overlay) = world_loading_overlay.as_mut() {
                                            egui::Area::new(egui::Id::new("world-handoff-loading"))
                                                .fixed_pos(screen.min)
                                                .order(egui::Order::Foreground)
                                                .interactable(false)
                                                .show(ctx, |ui| {
                                                    ui.set_clip_rect(screen);
                                                    if let Some(texture) = overlay.picture.as_ref() {
                                                        // The same `(id, size)` form the
                                                        // Librarian previews use, which is the
                                                        // pattern already proven in this viewer.
                                                        ui.image((texture.id(), screen.size()));
                                                    } else {
                                                        // No usable archive picture: the plain
                                                        // background still has to cover the
                                                        // old world's frame.
                                                        ui.painter().rect_filled(
                                                            screen,
                                                            0.0,
                                                            egui::Color32::from_rgb(12, 24, 30),
                                                        );
                                                    }
                                                });
                                            draw_world_loading_text(ctx, screen, overlay, &world_loading_status);
                                        } else {
                                            egui::Area::new(egui::Id::new("world-handoff-loading"))
                                                .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0., 0.))
                                                .interactable(false)
                                                .show(ctx, |ui| {
                                                    egui::Frame::NONE
                                                        .fill(egui::Color32::from_black_alpha(225))
                                                        .inner_margin(18.)
                                                        .corner_radius(8.)
                                                        .show(ui, |ui| {
                                                            ui.set_min_width(360.);
                                                            ui.heading("Changing world…");
                                                            ui.add_space(8.);
                                                            ui.label(&world_loading_status);
                                                        });
                                                });
                                        }
                                        skipped_world_loading = true;
                                        return;
                                    }
                                    // Clone the message before the window closure: the
                                    // Dismiss button needs a mutable borrow of the
                                    // Option while the label is displayed.
                                    if let Some(reason) = world_change_error.clone() {
                                        egui::Window::new("WORLD CHANGE FAILED")
                                            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0., 0.))
                                            .collapsible(false)
                                            .resizable(false)
                                            .show(ctx, |ui| {
                                                ui.colored_label(egui::Color32::LIGHT_RED, reason.as_str());
                                                ui.label("The viewer stayed on the current world and restored a safe saved setting.");
                                                if ui.button("Dismiss").clicked() {
                                                    world_change_error = None;
                                                }
                                            });
                                    }
                                    if let Some(reason) = world_change_notice.clone() {
                                        egui::Window::new("WORLD LOAD WARNING")
                                            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0., 0.))
                                            .collapsible(false)
                                            .resizable(false)
                                            .show(ctx, |ui| {
                                                ui.colored_label(egui::Color32::YELLOW, reason.as_str());
                                                ui.label("The viewer fell back to the main world.");
                                                if ui.button("Dismiss").clicked() {
                                                    world_change_notice = None;
                                                }
                                            });
                                    }
                                    if menu_page.is_open()
                                        && !ctx.egui_wants_keyboard_input()
                                        && ctx.input(|i| i.pointer.secondary_clicked())
                                    {
                                        menu_page = menu_page.escape();
                                        keys.clear();
                                    }
                                    if menu_page==MenuPage::Main {
                                        egui::Window::new("PERFECT WORLD EXPLORER  |  ESC MENU")
                                            .default_pos(egui::pos2(16.,16.)).default_size(egui::vec2(380.,330.)).min_size(egui::vec2(280.,260.)).collapsible(false).resizable(true).vscroll(true)
                                            .show(ctx,|ui|{
                                                ui.set_min_height(ui.available_height());
                                                ui.add_space(8.);ui.vertical_centered(|ui|{
                                                    ui.label(egui::RichText::new("WORLD EXPLORER").size(24.).strong());
                                                    ui.label(egui::RichText::new("EXPLORER  •  BUILD 2026.11").small().color(egui::Color32::LIGHT_BLUE));ui.add_space(14.);
                                                    let button_width=ui.available_width().min(320.);
                                                    if ui.add_sized([button_width,42.],egui::Button::new(egui::RichText::new("RESUME EXPLORING").size(17.))).clicked(){menu_page=MenuPage::Closed;}
                                                    ui.add_space(8.);
                                                    if ui.add_sized([button_width,52.],egui::Button::new(egui::RichText::new("SETTINGS").size(22.).strong()).fill(egui::Color32::from_rgb(38,83,116))).clicked(){settings_tab=0;menu_page=MenuPage::Settings;}
                                                    ui.add_space(8.);
                                                    if ui.add_sized([button_width,42.],egui::Button::new(egui::RichText::new("MODULES").size(18.).strong())).clicked(){menu_page=MenuPage::Modules;}
                                                    ui.add_space(8.);
                                                    if ui.add_sized([button_width,40.],egui::Button::new(egui::RichText::new("TELEPORT LIST").size(17.))).clicked(){menu_page=MenuPage::Teleports;}
                                                    ui.add_space(8.);
                                                    if ui.add_sized([button_width,40.],egui::Button::new(egui::RichText::new("WORLD MAP  [M]").size(17.))).clicked(){menu_page=MenuPage::WorldMap;map_refresh=Instant::now()-std::time::Duration::from_secs(10);}
                                                    ui.add_space(8.);
                                                    if ui.add_sized([button_width,36.],egui::Button::new("Exit Explorer")).clicked(){if let Err(e)=settings.save(){eprintln!("Settings save: {e}");}target.exit();}ui.add_space(6.);ui.label(egui::RichText::new("◀ ESC or Right-click to resume").small().weak());
                                                });
                                            });
                                    }
                                    if menu_page==MenuPage::Modules {
                                        if renderer.modules.menu_ui(ctx,camera.pos,camera.yaw){menu_page=MenuPage::Main;}
                                    }
                                    if menu_page==MenuPage::Settings {
                                        egui::Window::new("SETTINGS  |  ◀ ESC / Right-click to go back")
                                            .default_pos(egui::pos2(16.,16.)).collapsible(false).resizable(true)
                                            .default_size(egui::vec2(490.,460.)).min_size(egui::vec2(310.,250.)).max_height(config.height as f32 / window.scale_factor() as f32-35.).vscroll(true)
                                            .show(ctx,|ui| {
                                                ui.horizontal_wrapped(|ui|{
                                                    let tab_width=((ui.available_width()-30.)/5.).clamp(70.,140.);
                                                    for (idx,name) in ["GRAPHICS","WORLD","SOUND","INTERFACE","LOGGING"].iter().enumerate(){
                                                        if ui.add_sized([tab_width,36.],egui::Button::new(*name).selected(settings_tab==idx)).clicked(){settings_tab=idx;}
                                                    }
                                                });ui.separator();ui.add_space(4.);
                                                let defaults=ViewSettings::default();
                                                ui.label(egui::RichText::new("Gold tick and label show the default value").small().weak());
                                                match settings_tab {
0=>{ui.heading("Graphics");egui::ComboBox::from_label("Background activity").selected_text(settings.background_activity.label()).show_ui(ui,|ui|{for activity in BackgroundActivity::ALL {ui.selectable_value(&mut settings.background_activity,activity,activity.label());}});ui.label(egui::RichText::new("Controls rendering and update frequency while the window is unfocused. Full keeps normal display pacing; Reduced runs at 15 FPS; Minimal runs at 1 FPS. A minimized window never renders, but background worker checks follow this setting.").small().weak());use crate::view_settings::Antialiasing as Aa;
                                                     use crate::view_settings::TaaHistoryClip as Clip;
                                                     use crate::view_settings::TaaHistoryFilter as HistoryFilter;
                                                    let vendor_native_aa = settings.antialiasing.is_vendor_native();
                                                    egui::ComboBox::from_label("Antialiasing")
                                                        .selected_text(settings.antialiasing.label())
                                                        .show_ui(ui, |ui| {
                                                            ui.selectable_value(&mut settings.antialiasing, Aa::Off, "Off");
                                                            for (mode, label) in [
                                                                (Aa::Fxaa, "FXAA"),
                                                                (Aa::Mlaa, "MLAA"),
                                                                (Aa::Smaa, "SMAA 1x (reference)"),
                                                            ] {
                                                                ui.selectable_value(&mut settings.antialiasing, mode, label);
                                                            }
                                                            ui.selectable_value(
                                                                &mut settings.antialiasing,
                                                                Aa::SmaaTaa,
                                                                "SMAA + TAA (temporal hybrid)",
                                                            );
                                                            for (mode, provider, label) in [
                                                                (Aa::Dlaa, crate::UpscaleMethod::Dlss, "DLAA (NVIDIA RTX)"),
                                                                (Aa::Fsr3NativeAa, crate::UpscaleMethod::Fsr3, "FSR 3.1 Native AA"),
                                                                (Aa::Fsr4NativeAa, crate::UpscaleMethod::Fsr4, "FSR 4.1 Native AA"),
                                                                (Aa::XessNativeAa, crate::UpscaleMethod::Xess, "XeSS Native AA"),
                                                            ] {
                                                                let available = crate::support(provider, &gpu_facts, &sdk_report).is_available()
                                                                    && crate::quality_available(provider, crate::UpscaleQuality::NativeAa);
                                                                let response = ui.add_enabled(
                                                                    available,
                                                                    egui::Button::new(label).selected(settings.antialiasing == mode),
                                                                );
                                                                if response.clicked() {
                                                                    settings.antialiasing = mode;
                                                                }
                                                            }
                                                            for (mode, label) in [
                                                                (Aa::Taa, "TAA (stable temporal AA)"),
                                                                (Aa::TaaU, "TAAU (stable temporal upscaling)"),
                                                            ] {
                                                                ui.selectable_value(&mut settings.antialiasing, mode, label);
                                                            }
                                                            let ssaa = ui.selectable_value(
                                                                &mut settings.antialiasing,
                                                                Aa::Ssaa,
                                                                "SSAA (Lanczos 2)",
                                                            );
                                                            if ssaa.changed() {
                                                                settings.resolution_scale =
                                                                    settings.resolution_scale.clamp(100.0, 200.0);
                                                            }
                                                        });
                                                    if matches!(settings.antialiasing, Aa::Taa | Aa::TaaU | Aa::SmaaTaa) {
                                                        let history_2x_fits = config.width <= max_texture_dimension / 2
                                                            && config.height <= max_texture_dimension / 2;
                                                        if !history_2x_fits {
                                                            settings.taa_history_scale = 100;
                                                        }
                                                        egui::ComboBox::from_label("TAA history resolution")
                                                            .selected_text(if settings.taa_history_scale >= 200 {
                                                                "200% (2x per axis)"
                                                            } else {
                                                                "100% (native)"
                                                            })
                                                            .show_ui(ui, |ui| {
                                                                ui.selectable_value(
                                                                    &mut settings.taa_history_scale,
                                                                    100,
                                                                    "100% (native)",
                                                                );
                                                                let high = ui.add_enabled(
                                                                    history_2x_fits,
                                                                    egui::Button::new("200% (2x per axis, 4x pixels)",).selected(settings.taa_history_scale >= 200),
                                                                );
                                                                if high.clicked() {
                                                                    settings.taa_history_scale = 200;
                                                                }
                                                            });
                                                        let history_note = if history_2x_fits {
                                                            "200% stores temporal history at twice the output width and height, then uses a Mitchell-Netravali downsample. It reduces reprojection blur and preserves more subpixel detail, at roughly 4x history pixels and resolve work."
                                                        } else {
                                                            "200% history exceeds this device's texture-dimension limit at the current window size; native 100% history is used."
                                                        };
                                                        ui.label(egui::RichText::new(history_note).small().weak());
                                                        egui::ComboBox::from_label("TAA history clipping")
                                                            .selected_text(settings.taa_history_clip.label())
                                                            .show_ui(ui, |ui| {
                                                                ui.selectable_value(
                                                                    &mut settings.taa_history_clip,
                                                                    Clip::Aabb,
                                                                    Clip::Aabb.label(),
                                                                );
                                                                ui.selectable_value(
                                                                    &mut settings.taa_history_clip,
                                                                    Clip::Variance,
                                                                    Clip::Variance.label(),
                                                                );
                                                            });
                                                        ui.label(egui::RichText::new(
                                                            "Variance clipping computes the 3x3 YCoCg mean and standard deviation (1.25 sigma) to reject outlying history more tightly. It can reduce ghosting but may react more to local lighting or detail changes."
                                                        ).small().weak());
                                                        egui::ComboBox::from_label("TAA history filter")
                                                            .selected_text(settings.taa_history_filter.label())
                                                            .show_ui(ui, |ui| {
                                                                ui.selectable_value(
                                                                    &mut settings.taa_history_filter,
                                                                    HistoryFilter::Bilinear,
                                                                    HistoryFilter::Bilinear.label(),
                                                                );
                                                                ui.selectable_value(
                                                                    &mut settings.taa_history_filter,
                                                                    HistoryFilter::CatmullRom,
                                                                    HistoryFilter::CatmullRom.label(),
                                                                );
                                                            });
                                                        ui.label(egui::RichText::new(
                                                            "Catmull-Rom uses nine bilinear taps to reconstruct reprojected history more sharply than a single bilinear sample. It costs more GPU work and can ring around very sharp contrast edges."
                                                        ).small().weak());
                                                    }
                                                    // Leaving a vendor-native AA entry must discard its Native AA
                                                    // quality token. Off also releases the provider; choosing any
                                                    // other method lets the transition below select the right path.
                                                    if vendor_native_aa && !settings.antialiasing.is_vendor_native() {
                                                        settings.upscale_quality = crate::UpscaleQuality::Quality;
                                                        if settings.antialiasing == Aa::Off {
                                                            settings.upscaling = crate::UpscaleMethod::Off;
                                                        }
                                                    }
                                                    match settings.antialiasing {
                                                        Aa::Dlaa=>{settings.upscaling=crate::UpscaleMethod::Dlss;settings.upscale_quality=crate::UpscaleQuality::NativeAa;}
                                                        Aa::Fsr3NativeAa=>{settings.upscaling=crate::UpscaleMethod::Fsr3;settings.upscale_quality=crate::UpscaleQuality::NativeAa;}
                                                        Aa::Fsr4NativeAa=>{settings.upscaling=crate::UpscaleMethod::Fsr4;settings.upscale_quality=crate::UpscaleQuality::NativeAa;}
                                                        Aa::XessNativeAa=>{settings.upscaling=crate::UpscaleMethod::Xess;settings.upscale_quality=crate::UpscaleQuality::NativeAa;}
                                                        Aa::Taa|Aa::SmaaTaa|Aa::Ssaa=>{settings.upscaling=crate::UpscaleMethod::Off;if settings.antialiasing==Aa::Ssaa{settings.resolution_scale=settings.resolution_scale.clamp(100.0,200.0);}},
                                                        Aa::TaaU=>{settings.upscaling=crate::UpscaleMethod::Off;settings.resolution_scale=settings.resolution_scale.clamp(50.0,100.0);},
                                                        Aa::Fxaa|Aa::Mlaa|Aa::Smaa if settings.upscaling!=crate::UpscaleMethod::Off && settings.upscaling!=crate::UpscaleMethod::Fsr1=>settings.upscaling=crate::UpscaleMethod::Off,
                                                        _=>{}
                                                    }
                                                    ui.label(egui::RichText::new("SMAA 1x uses reference luma-edge detection, diagonal/corner searches and the reference area/search lookup textures; SMAA + TAA feeds that spatial resolve into the temporal reprojection pass at native resolution. It is a viewer hybrid, not a claim of reference SMAA T2x. FXAA is the faster single-pass option; MLAA is a simpler two-pass morphological filter. TAA uses stable-projection depth/object-motion reprojection, disocclusion rejection and neighborhood-clipped history; optional 200% history runs at twice the output dimensions per axis and resolves with Mitchell-Netravali filtering; choose AABB or variance clipping and bilinear or Catmull-Rom history sampling. TAAU reconstructs directly into display-resolution history from a 50%–100% render scale using clamped Catmull–Rom, YCoCg neighborhood clipping and motion-adaptive feedback. SSAA uses a continuous 100%–200% render-scale slider and a Lanczos-2 resolve. DLAA, FSR Native AA and XeSS Native AA use each vendor's temporal native-resolution reconstruction and require the matching SDK/GPU. TAA/TAAU/SSAA require Upscaling Off; FXAA/MLAA/SMAA can follow FSR 1. Switching away from DLAA, FSR Native AA or XeSS Native AA automatically releases its provider; choosing another Native AA entry switches directly to that provider.").small().weak());egui::ComboBox::from_label("Anisotropic filtering").selected_text(format!("{}x",settings.anisotropy)).show_ui(ui,|ui|{for level in [1u8,2,4,8,16]{ui.selectable_value(&mut settings.anisotropy,level,format!("{level}x"));}});ui.label(egui::RichText::new("Improves texture sharpness at grazing angles. Restart the viewer after changing this value.").small().weak());let upscaling_off=settings.upscaling==crate::UpscaleMethod::Off;
                                                    let is_ssaa=settings.antialiasing.is_supersampling();
                                                    let resolution_min=if settings.antialiasing==Aa::TaaU{50.0}else if is_ssaa{100.0}else{10.0};
                                                    let resolution_max=if settings.antialiasing==Aa::TaaU{100.0}else{200.0};
                                                    let resolution_label=if is_ssaa{"SSAA render scale"}else{"Resolution scale"};
                                                    marked_slider(ui,egui::Slider::new(&mut settings.resolution_scale,resolution_min..=resolution_max).integer().suffix("%"),resolution_label,defaults.resolution_scale,resolution_min,resolution_max,false,upscaling_off && !settings.antialiasing.is_fixed_scale());
                                                    ui.label(egui::RichText::new(if is_ssaa{"SSAA renders the 3D world at 100%–200% per axis, then downsamples with Lanczos-2. Higher values increase sample count and GPU cost. UI remains at native resolution."}else if settings.antialiasing==Aa::TaaU{"TAAU renders at 50%–100% and reconstructs into display-resolution temporal history. Projection jitter is disabled to keep the image stable."}else{"3D render resolution (10%–200%). UI and presentation stay at native resolution."}).small().weak());
                                                    egui::ComboBox::from_label("Upscaling").selected_text(settings.upscaling.label()).show_ui(ui,|ui|{for method in crate::UpscaleMethod::ALL {let available=crate::support(method,&gpu_facts,&sdk_report).is_available();let response=ui.add_enabled(available,egui::Button::new(method.label()).selected(settings.upscaling==method));if available && response.clicked() {settings.upscaling=method;if method!=crate::UpscaleMethod::Off&&(settings.antialiasing.is_fixed_scale()||settings.antialiasing.is_supersampling()||settings.antialiasing==crate::view_settings::Antialiasing::TaaU){settings.antialiasing=crate::view_settings::Antialiasing::Off;}if method!=crate::UpscaleMethod::Off&&method!=crate::UpscaleMethod::Fsr1&&matches!(settings.antialiasing,crate::view_settings::Antialiasing::Fxaa|crate::view_settings::Antialiasing::Mlaa|crate::view_settings::Antialiasing::Smaa){settings.antialiasing=crate::view_settings::Antialiasing::Off;}if !matches!((settings.antialiasing,method),(crate::view_settings::Antialiasing::Dlaa,crate::UpscaleMethod::Dlss)|(crate::view_settings::Antialiasing::Fsr3NativeAa,crate::UpscaleMethod::Fsr3)|(crate::view_settings::Antialiasing::Fsr4NativeAa,crate::UpscaleMethod::Fsr4)|(crate::view_settings::Antialiasing::XessNativeAa,crate::UpscaleMethod::Xess)) && matches!(settings.antialiasing,crate::view_settings::Antialiasing::Dlaa|crate::view_settings::Antialiasing::Fsr3NativeAa|crate::view_settings::Antialiasing::Fsr4NativeAa|crate::view_settings::Antialiasing::XessNativeAa){settings.antialiasing=crate::view_settings::Antialiasing::Off;}}}});ui.label(egui::RichText::new(sdk_report.summary()).small().weak());{let mut notes:Vec<String>=Vec::new();for method in [crate::UpscaleMethod::Dlss,crate::UpscaleMethod::Fsr1,crate::UpscaleMethod::Fsr2,crate::UpscaleMethod::Fsr3,crate::UpscaleMethod::Fsr4,crate::UpscaleMethod::Xess] {if let Some(reason)=crate::support(method,&gpu_facts,&sdk_report).reason() {notes.push(format!("{}: {reason}",method.label()));}}if !notes.is_empty() {ui.label(egui::RichText::new(notes.join("  ·  ")).small().weak());}}if settings.upscaling==crate::UpscaleMethod::Fsr1 {marked_slider(ui,egui::Slider::new(&mut settings.fsr1_sharpness,0.0..=2.0),"FSR 1 RCAS sharpness (stops; lower = sharper)",defaults.fsr1_sharpness,0.,2.,false,true);}if settings.upscaling==crate::UpscaleMethod::Fsr2||settings.upscaling==crate::UpscaleMethod::Fsr3||settings.upscaling==crate::UpscaleMethod::Fsr4 {marked_slider(ui,egui::Slider::new(&mut settings.fsr3_sharpness,0.0..=1.0),"FSR sharpening (RCAS; 0 = off, 1 = maximum)",defaults.fsr3_sharpness,0.,1.,false,true);ui.label(egui::RichText::new("Passed to the FSR upscale dispatch as ffxDispatchDescUpscale.sharpness; it applies to FSR 2, FSR 3.1 and FSR 4 (and to Native AA, which is the same dispatch at a 1.0x ratio).").small().weak());}if settings.upscaling==crate::UpscaleMethod::Dlss {marked_slider(ui,egui::Slider::new(&mut settings.dlss_sharpness,0.0..=1.0),"DLSS sharpening (0 = off, 1 = maximum)",defaults.dlss_sharpness,0.,1.,false,true);ui.label(egui::RichText::new("Handed to NGX as NVSDK_NGX_Parameter_Sharpness (\"Sharpness\"). DLSS applies no sharpening of its own at 0, and its reconstruction is deliberately softer than a spatial filter, so 0 is what made Quality look blurry next to FSR. The default is a mild 0.35; use 0 for the raw vendor look or 1 for maximum.").small().weak());}if settings.upscaling==crate::UpscaleMethod::Xess {marked_slider(ui,egui::Slider::new(&mut settings.xess_sharpness,0.0..=1.0),"XeSS sharpening (0 = off, 1 = maximum)",defaults.xess_sharpness,0.,1.,false,true);ui.label(egui::RichText::new("Applied by the viewer after xessExecute: Intel's SDK 3.0.2 exposes no sharpening control at all, so this runs as an RCAS-style pass while the XeSS result is copied into the composition. It is clamped to the local neighbourhood, so it cannot halo or ring even at 1.").small().weak());}if settings.upscaling==crate::UpscaleMethod::Dlss {if let Some(reason)=&dlss_fail_reason {ui.label(egui::RichText::new(format!("DLSS is NOT running - the world is rendered at native resolution instead (no upscaling). {reason}")).small().color(egui::Color32::LIGHT_RED));}}if settings.upscaling==crate::UpscaleMethod::Xess {if let Some(reason)=&xess_fail_reason {ui.label(egui::RichText::new(format!("XeSS is NOT running - the world is rendered at native resolution instead (no upscaling). {reason}")).small().color(egui::Color32::LIGHT_RED));}}if settings.upscaling==crate::UpscaleMethod::Fsr2||settings.upscaling==crate::UpscaleMethod::Fsr3||settings.upscaling==crate::UpscaleMethod::Fsr4 {if let Some(reason)=&fsr_fail_reason {ui.label(egui::RichText::new(format!("FSR is NOT running - the world is rendered at native resolution instead (no upscaling). {reason}")).small().color(egui::Color32::LIGHT_RED));}}if settings.upscaling!=crate::UpscaleMethod::Off {egui::ComboBox::from_label("Upscaling quality").selected_text(settings.upscale_quality.label_for(settings.upscaling)).show_ui(ui,|ui|{for quality in crate::UpscaleQuality::ALL {let available=crate::quality_available(settings.upscaling,quality);let response=ui.add_enabled(available,egui::Button::new(quality.label_for(settings.upscaling)).selected(settings.upscale_quality==quality));if available && response.clicked() {
                                                        settings.upscale_quality=quality;
                                                        if quality != crate::UpscaleQuality::NativeAa
                                                            && settings.antialiasing.is_vendor_native()
                                                        {
                                                            settings.antialiasing = crate::view_settings::Antialiasing::Off;
                                                        }
                                                    }if let Some(note)=quality.availability_note(settings.upscaling) {response.on_disabled_hover_text(note);}}});let(internal_width,internal_height)=crate::provider_extent(settings.upscaling,settings.upscale_quality,config.width,config.height,max_texture_dimension);ui.label(egui::RichText::new(format!("Renders the world at {internal_width}×{internal_height} ({}), presented at native window resolution; the UI always stays native.",settings.upscaling.label())).small().weak());}egui::ComboBox::from_label("Frame generation").selected_text(settings.frame_generation.label()).show_ui(ui,|ui|{for method in crate::FrameGenMethod::ALL {let available=crate::support_framegen(method,settings.upscaling,&gpu_facts,&sdk_report).is_available();let response=ui.add_enabled(available,egui::Button::new(method.label()).selected(settings.frame_generation==method));if available && response.clicked() {settings.frame_generation=method;}}});{let mut notes:Vec<String>=Vec::new();for method in [crate::FrameGenMethod::Dlss,crate::FrameGenMethod::Fsr,crate::FrameGenMethod::Xess] {if let Some(reason)=crate::support_framegen(method,settings.upscaling,&gpu_facts,&sdk_report).reason() {notes.push(format!("{}: {reason}",method.label()));}}if !notes.is_empty() {ui.label(egui::RichText::new(notes.join("  ·  ")).small().weak());}}egui::ComboBox::from_label("Frame multiplier").selected_text(settings.frame_multiplier.label()).show_ui(ui,|ui|{for multiplier in crate::FrameMultiplier::ALL {let available=crate::multiplier_support_for_refresh(settings.frame_generation,multiplier,&gpu_facts,&sdk_report,monitor_refresh_millihertz).is_available();let response=ui.add_enabled(available,egui::Button::new(multiplier.label()).selected(settings.frame_multiplier==multiplier));if available && response.clicked() {settings.frame_multiplier=multiplier;}}});if settings.frame_generation!=crate::FrameGenMethod::Off {let mut notes:Vec<String>=Vec::new();for multiplier in [crate::FrameMultiplier::X3,crate::FrameMultiplier::X4,crate::FrameMultiplier::X6] {if let Some(reason)=crate::multiplier_support(settings.frame_generation,multiplier,&gpu_facts,&sdk_report).reason() {notes.push(format!("{}: {reason}",multiplier.label()));}}if !notes.is_empty() {ui.label(egui::RichText::new(notes.join("  ·  ")).small().weak());}}ui.label(egui::RichText::new("Frame multiplier is how many frames are presented per rendered frame. DLSS Multi Frame Generation uses NGX MultiFrameCount and presents each real/generated frame at sync interval 1; its high multipliers can queue refresh intervals and increase latency. NVIDIA documents x4 as the safe VSync ceiling at 60 Hz and x5 at 75 Hz; because this UI has no x5 option, x6 is enabled only above 75 Hz (unknown refresh is treated conservatively as 60 Hz). XeSS 3 supports x2 on compatible non-Intel GPUs and Intel-only Multi Frame Generation up to x4; the SDK confirms its device maximum. FSR interpolates exactly one frame per present. Changing the multiplier rebuilds the frame generator.").small().weak());egui::ComboBox::from_label("Latency").selected_text(settings.latency.label()).show_ui(ui,|ui|{for mode in crate::LatencyMode::ALL {let support=crate::support_latency(mode,settings.frame_generation,&gpu_facts,&sdk_report);let vrr_window_ok=mode!=crate::LatencyMode::Vrr || (match settings.frame_generation {crate::FrameGenMethod::Fsr=>settings.fullscreen,crate::FrameGenMethod::Xess=>true,_=>false});let available=support.is_available() && vrr_window_ok;let response=ui.add_enabled(available,egui::Button::new(mode.label()).selected(settings.latency==mode));if available && response.clicked() {settings.latency=mode;}}});{let mut notes:Vec<String>=Vec::new();for mode in [crate::LatencyMode::Auto, crate::LatencyMode::Xell, crate::LatencyMode::Vrr] {let support=crate::support_latency(mode,settings.frame_generation,&gpu_facts,&sdk_report);let note=if (mode==crate::LatencyMode::Vrr || mode==crate::LatencyMode::Auto) && settings.frame_generation==crate::FrameGenMethod::Fsr && !settings.fullscreen {Some("FSR VRR requires borderless fullscreen; Auto will use fixed-refresh pacing")} else {support.note()};if let Some(note)=note {notes.push(format!("{}: {note}",mode.label()));}}if !notes.is_empty() {ui.label(egui::RichText::new(notes.join("  ·  ")).small().weak());}}ui.label(egui::RichText::new("Auto is the default. It queries the active monitor through NVIDIA NVAPI and enables the FSR/XeSS VRR proxy path only when the driver positively reports VRR enabled. If NVAPI is unavailable or the display reports VRR disabled, presentation stays on fixed-refresh FIFO pacing. AMD/Intel users can choose the explicit VRR override after enabling VRR for the display in their driver. VSync forces the fixed-refresh path. The former experimental Reflex option was removed: it was not NVIDIA Reflex/Streamline; it added a guessed 60 Hz CPU sleep after a VSync-paced present and could miss refreshes or conflict with frame-generation pacing. Old settings using the “reflex” token now migrate to VSync. XeLL (Intel Xe Low Latency, libxell.dll) keeps sync interval 1, as Intel requires, but lets the library decide when each frame may start: xellSleep holds the CPU until the GPU queue is nearly empty, and the simulation / render-submit / present markers are delivered every frame. Standalone XeLL is available on Intel Arc when Frame Generation is Off. Non-Intel devices use XeLL only through a supported XeSS Frame Generation context, which owns the mandatory low-latency instance. XeLL is deliberately disabled with FSR or DLSS Frame Generation because Intel requires other wait-based limiters to be disabled while XeLL is active. VRR is an explicit override for FSR/XeSS Frame Generation only: FSR requires borderless fullscreen, while XeSS supports windowed or borderless presentation. The proxy uses sync interval 0 plus DXGI_PRESENT_ALLOW_TEARING only when DXGI accepts the tearing-enabled swapchain, and retries FIFO if the tearing Present is rejected. DLSS remains on FIFO. Windows + DX12 only; runtime-unverified here.").small().weak());
if settings.upscaling!=crate::UpscaleMethod::Off || settings.frame_generation!=crate::FrameGenMethod::Off {ui.label(egui::RichText::new("FSR 1 is in-tree spatial EASU + RCAS (AMD, NVIDIA and Intel GPUs; no SDK). FSR 2/3.1/4.1 render through the FFX upscaler from the vendored AMD SDK (Windows+DX12; camera-motion only; runtime-unverified). XeSS renders through the XeSS SDK (libxess.dll, SM 6.4) the same way. DLSS renders through the NGX DLLs from the vendored NVIDIA SDK (nvngx_dlss.dll; Windows+DX12, RTX GPU). FSR, XeSS and DLSS frame generation are synthesised natively on Windows+DX12 through each vendor's frame-generation interface and work with any upscaler or Off (XeSS FG with XeSS or Off only; DLSS FG with Upscaling Off or any upscaler on an RTX 40 series or later GPU).").small().weak());}ui.checkbox(&mut settings.all_to_vram,"All to VRAM (maximum speed, uses more memory)").on_hover_text("Keep the whole world resident instead of paging it. Restores the pre-optimisation residency as an option: the complete terrain height/normal grid stays decoded in memory (no disk paging, no per-block decode), the decoded scenery/model texture caches stop evicting, and the whole-world, tree and model preloads keep every page they build. Load time, block-window rebuilds and revisiting areas are much faster; steady-state memory is much higher (the recovered whole-world texture corpus is about 5.4 GiB of sources before geometry, terrain and models). The terrain half is applied when the world loads, so a change takes effect after Load World; the in-viewer caches follow the checkbox live. Leave it off to keep the bounded paged caches, which is the default.");ui.checkbox(&mut settings.fullscreen,"Fullscreen (borderless)");ui.checkbox(&mut settings.bloom,"Bloom");ui.checkbox(&mut settings.sharpen,"Client fullscreen sharpen");ui.checkbox(&mut settings.auto_pbr,"Auto PBR (world materials)").on_hover_text("Automatically synthesizes physically based roughness, metallic separation, UV-space normal relief, Cook-Torrance GGX specular, region-matched sky reflections, shoreline wetness, microfiber sheen, and foliage translucency from existing textures.");if settings.auto_pbr {ui.indent("auto_pbr_opts",|ui|{let cur_preset=crate::auto_pbr::AutoPbrPreset::from_id(settings.auto_pbr_preset);egui::ComboBox::from_label("PBR preset").selected_text(cur_preset.label()).show_ui(ui,|ui|{for preset in crate::auto_pbr::AutoPbrPreset::ALL {if ui.selectable_value(&mut settings.auto_pbr_preset,preset.id(),preset.label()).clicked() {let (i,r,s,w)=preset.values();settings.auto_pbr_intensity=i;settings.auto_pbr_relief=r;settings.auto_pbr_specular=s;settings.auto_pbr_wetness=w;}}});marked_slider(ui,egui::Slider::new(&mut settings.auto_pbr_intensity,0.0..=1.5),"PBR intensity",defaults.auto_pbr_intensity,0.,1.5,false,true);marked_slider(ui,egui::Slider::new(&mut settings.auto_pbr_relief,0.0..=1.5),"Walls, stones & props relief",defaults.auto_pbr_relief,0.,1.5,false,true);marked_slider(ui,egui::Slider::new(&mut settings.auto_pbr_terrain_relief,0.0..=1.5),"Terrain & cliffs relief",defaults.auto_pbr_terrain_relief,0.,1.5,false,true);ui.checkbox(&mut settings.auto_pbr_contact_ao,"Standalone screen-space contact AO");marked_slider(ui,egui::Slider::new(&mut settings.auto_pbr_specular,0.0..=1.5),"Specular & reflections",defaults.auto_pbr_specular,0.,1.5,false,true);marked_slider(ui,egui::Slider::new(&mut settings.auto_pbr_wetness,0.0..=1.0),"Shoreline wetness",defaults.auto_pbr_wetness,0.,1.,false,true);let cur_dbg=crate::auto_pbr::AutoPbrDebugView::from_id(settings.auto_pbr_debug);egui::ComboBox::from_label("PBR debug view").selected_text(cur_dbg.label()).show_ui(ui,|ui|{for dv in crate::auto_pbr::AutoPbrDebugView::ALL {ui.selectable_value(&mut settings.auto_pbr_debug,dv.id(),dv.label());}});let _=renderer.auto_pbr_budget.scale();});}marked_slider(ui,egui::Slider::new(&mut settings.bloom_strength,0.0..=4.0),"Bloom strength",defaults.bloom_strength,0.,4.,false,settings.bloom);egui::ComboBox::from_label("Bloom mode").selected_text(match settings.bloom_mode {4=>"Client special 4 (mono)",5=>"Client special 5 (low glow)",_=>"Automatic"}).show_ui(ui,|ui| {ui.selectable_value(&mut settings.bloom_mode,0,"Automatic");ui.selectable_value(&mut settings.bloom_mode,4,"Client special 4 (mono)");ui.selectable_value(&mut settings.bloom_mode,5,"Client special 5 (low glow)");});ui.label("Client glow caller tint / opacity (preview)");let mut tint=[((settings.bloom_tint>>16)&255)as f32/255.,((settings.bloom_tint>>8)&255)as f32/255.,(settings.bloom_tint&255)as f32/255.,(settings.bloom_tint>>24)as f32/255.];if ui.color_edit_button_rgba_unmultiplied(&mut tint).changed() {let c=tint.map(|v|(v.clamp(0.,1.)*255.).round()as u32);settings.bloom_tint=(c[3]<<24)|(c[0]<<16)|(c[1]<<8)|c[2];}marked_slider(ui,egui::Slider::new(&mut settings.bloom_brightness_fade,0.0..=1.0),"Glow fade target (1s transition)",0.,0.,1.,false,settings.bloom);marked_slider(ui,egui::Slider::new(&mut settings.bloom_opacity_fade,0.0..=1.0),"Glow opacity fade (preview)",0.,0.,1.,false,settings.bloom);ui.checkbox(&mut settings.client_gamma,"Client gamma (fullscreen only)");marked_slider(ui,egui::Slider::new(&mut settings.gamma_setting,0.0..=100.0),"Gamma",defaults.gamma_setting,0.,100.,false,settings.client_gamma);}

                                                    1=>{ui.heading("World");ui.checkbox(&mut settings.detail.terrain_cutoff,"Original-game terrain cutoff (saves memory)").on_hover_text("Live, saved terrain and scenery cutoff. Keeps the block window below; releases distant terrain geometry and unused blend-mask atlas pages. Combine independently with Client atmospheric fog. Fog keeps the authored colour and caps its distance to the resident window (viewer adaptation). Distant scenery preload is paused; global lightmaps and shared tree assets still have memory costs; realistic maps show only resident terrain.");ui.label(renderer.terrain_gpu.residency_label());let (trees,bytes)=renderer.far_trees.residency_stats();ui.label(format!("Tree LOD instances: {trees}; instance buffer {:.1} KiB",bytes as f64/1024.));ui.add_enabled(!settings.detail.terrain_cutoff,egui::Checkbox::new(&mut settings.whole_world,"Render whole world (trees, rocks, buildings)")).on_hover_text("Paused and its pages released while native cutoff is enabled.");ui.label(&world_status);if renderer.models.is_none()&&renderer.models_init.is_some(){ui.label("Preparing world models and effects in the background...");}if let Some(models)=&renderer.models {let (ready,failed,total)=models.status();{let clocks=models.effect_clocks();if !clocks.is_empty(){let (mut low,mut high)=(f32::MAX,f32::MIN);for (_,clock,_,_) in &clocks{low=low.min(*clock);high=high.max(*clock);}ui.label(format!("World effect clocks: {:.0}..{:.0} ms across {} playing roots",low,high,clocks.len())).on_hover_text("The clock each playing root has reached, read out of the effect player itself after the fSpeed the map record puts on it (A3DGFXEx::SetPlaySpeed). A sheet that flows reads a clock that keeps rising; a root whose number stands still is frozen however many of its cards are on screen, and then the fault is the frame delta rather than the texture. The same numbers, with the change since the previous report, are what PWE_EFFECT_CENSUS=1 writes into effect-census.txt next to the executable.");}}ui.label(format!("Animated world models: {ready}/{total}; rejected {failed}"));let g=models.gfx_status();let alpha=models.alpha_status();{let fx_status=ui.label(format!("FX light producers: {} loaded, {} pending, {} elements, {} non-light roots, {} failed, {} unsupported binary roots; world effects: {} roots playing, {} quads, {} would not build, {} beyond the radius, {} outside the resident window, {} off by the day/night window; alpha meshes ordered {}/{} ({} drawable of {} slots, {} failed, {} without bounds)",g.live,g.pending,g.emitters,g.non_light_owners,g.failures,g.unsupported,g.players,models.effect_quad_count(),g.player_failures,models.activation_census()[0],models.activation_census()[1],models.activation_census()[2],alpha.ordered,alpha.alpha_meshes,alpha.drawable,alpha.slots,alpha.failed,alpha.without_bounds));if fx_status.hovered(){fx_status.on_hover_text(format!("Loader queue: {} frame(s) ticked, one pending root admitted per frame (native 0x5b1a00). Non-light roots loaded cleanly but contain no LightType element; their sprites/particles/trails are what the world-effects count draws, from the placements world.ecwld and the model events authored. Failed counts FX roots only; world-model and alpha-queue problems are listed below. Unsupported binary roots are valid assets in a container this reader cannot parse yet. World effects are built one root per frame and only while their owner is inside the activation radius, so the playing count grows for a moment after a move. The three counts after the would-not-build count say which gate left the rest out: the radius around the camera, the resident terrain window while the cutoff is on, and each record\'s own day/night window from its iValidTime byte.{}{}{}{}",g.frames,models.gfx_failures().iter().take(4).map(|e|format!("\nFailed: {e}")).collect::<String>(),models.gfx_unsupported().iter().take(2).map(|e|format!("\nUnsupported: {e}")).collect::<String>(),models.effect_failures().iter().take(3).map(|e|format!("\nEffect graph failed: {e}")).collect::<String>(),models.effect_warnings().iter().take(3).map(|e|format!("\nWorld effect notice: {e}")).collect::<String>()));}}}ui.checkbox(&mut settings.world_effects,"World effects (waterfalls, torch fire, glows)").on_hover_text("Draws the effect roots the map itself places: every world.ecwld effect record and every ECM model event, at the position, scale, play speed and day/night window the area authored. Nothing here follows the explorer or belongs to an add-on module. Off releases the animated graph and keeps the light producers those same roots carry, so a torch stops drawing its flame but still lights the wall. On rebuilds one root per frame."); marked_slider(ui,egui::Slider::new(&mut settings.effect_distance,0.0..=120.0).suffix(" m"),"Effect fade distance",defaults.effect_distance,0.,120.,false,settings.world_effects && !settings.show_all_effects).on_hover_text("The client's own distance cull, applied as a fade instead of a pop. A placed effect whose record sets bAttenuation (the default) fades to invisible once it is further from the player than SCNRES_EFFECT - 60 units in the near scheme, 120 in the far one (EC_SceneBlock.cpp:1109/:1133) - and back in when the player returns, over 3,000 ms each way (CECOrnamentMan::Update, EC_ManOrnament.cpp:279; FadeGFX, :961). The client measures from the character\'s ground position, so the explorer measures horizontally from the camera, X and Z only: a camera 500 units above a city is still standing on that city. 0 (the left end, and the default) turns the fade off and restores every root to the alpha the map authored, including roots an earlier distance had already dimmed; 60 reproduces a player standing among the effects. Roots that are not attenuating, and every ECM model event, ignore the radius.");ui.add_enabled(settings.world_effects,egui::Checkbox::new(&mut settings.show_all_effects,"Show all effects (ignore distance)")).on_hover_text("Renders every installed world effect in the world regardless of distance, activation radius, or terrain cutoff window. Disables the distance fade while enabled.");ui.label("RotFromView card axis:"); for m in crate::view_settings::EffectShaft::ALL { ui.selectable_value(&mut settings.effect_shaft,m,m.label()); } ui.label(egui::RichText::new(format!("decal channel will print shaft={}",settings.effect_shaft.token())).small().weak()).on_hover_text("A RotFromView card is an axial billboard: its height runs along one axis and only its width turns to the camera. The client builds that axis from the placement's own Z (A3DDecalEx.cpp:365, GetParentDir()*kp.m_vDir), which is the Client row and the faithful answer. Root direction drops the .gfx keypoint quaternion, World up always stands the shaft up, and Horizontal flattens the client axis into the world ground plane. The row is persisted as effect_shaft= and reprinted in the decal channel, so one report says which rule produced the picture.");marked_slider(ui,egui::Slider::new(&mut settings.far,2000.0..=24000.0),"View distance",defaults.far,2000.,24000.,false,true);marked_slider(ui,egui::Slider::new(&mut settings.detail.radius,2..=12),"Terrain block window (blocks)",defaults.detail.radius as f32,2.,12.,false,true);marked_slider(ui,egui::Slider::new(&mut settings.detail.tree_lod_scale,0.25..=4.0),"Tree LOD distance scale",defaults.detail.tree_lod_scale,0.25,4.,false,true);marked_slider(ui,egui::Slider::new(&mut settings.detail.scenery_quality,0..=5),"Scenery quality preset",defaults.detail.scenery_quality as f32,0.,5.,false,true);marked_slider(ui,egui::Slider::new(&mut settings.tree_wind_strength,0.0..=1.0),"Tree leaf rocking",defaults.tree_wind_strength,0.,1.,false,true);ui.checkbox(&mut settings.client_tree_wind_preview,"Client wind signal (preview)").on_hover_text("Modulates the existing 16-second sampled leaf loop with the recovered client wind signal. This is an approximation, not the original live leaf animation.");marked_slider(ui,egui::Slider::new(&mut settings.time_of_day,0.0..=24.0),"Time of day",defaults.time_of_day,0.,24.,false,true).on_hover_text("The sky clock the recovery put back: hour 0..24, stored in the settings file. Enabling the pass below makes the client's own clock run from here.");ui.checkbox(&mut settings.time_pass_enabled,"Enable time pass").on_hover_text("Runs the sky clock with wall-clock time instead of pinning it. The rate is the client's own: CECSunMoon::Tick (elementclient 0x4b5f10) adds elapsed_ms * ds:0x8db108 to the day fraction, and that constant is 1/14,400,000, so one authored day takes four real hours (one authored hour is ten real minutes) at speed 1.0. Sun and moon elevations, the dusk/night sky-set swap, the regional light blend, weather light and the zone music day/night choice all follow the same clock, so the world really does get dark. The slider below multiplies that rate.");marked_slider(ui,egui::Slider::new(&mut settings.time_pass_speed,0.1..=600.0).logarithmic(true).suffix("x"),"Time pass speed",defaults.time_pass_speed,0.1,600.,true,settings.time_pass_enabled).on_hover_text("Multiplier on the client's 4-real-hour day: 1x is the shipped speed, 2x is a day every two real hours, 60x is a day every four minutes, 600x is the fastest offered (one day per 14.4 real seconds). The label below shows the resulting length of one authored day.");ui.label(egui::RichText::new(format!("Client rate: 1 game day = {}",crate::sky_time::day_length_label(settings.time_pass_speed))).small().weak());egui::ComboBox::from_label("Sky set").selected_text(settings.sky_override.label()).show_ui(ui,|ui|{for o in crate::sky_transition::SkyOverride::ALL{ui.selectable_value(&mut settings.sky_override,o,o.label());}}).response.on_hover_text("Pins one sky.lst row (0 晴天 clear, 1 阴天01 overcast, 2 夕阳 sunset) instead of the client's day/night ladder (0x4203f4 -> autoscene sky_id_day/sky_id_night). Auto is the shipped behaviour; a pinned row never fades and the swap machine keeps running underneath, so returning to Auto resumes where the clock says. The night row is the overcast set, not a painted night panorama: the client darkens it with the regional light colour.");egui::ComboBox::from_label("Weather").selected_text(settings.weather_override.label()).show_ui(ui,|ui|{for o in crate::client_weather::WeatherOverride::ALL{ui.selectable_value(&mut settings.weather_override,o,o.label());}}).response.on_hover_text("Auto is the area's own EC-BSD flag word (world.ecbsd+0x04 bits 1 and 2, read at 0x421520): rain and snow are independent, and a zone may ask for both. The other rows force one effect anywhere. Rain and snow are falling particle quads, not a simulated weather system: the client owns the clock (33 ms object tick) and the textures (rain.tga, snow.bmp); the viewer now spawns them with the objects' own Speed 0.5 / Size 0.04 (rain, +-30 % size, +-50 % speed) and Size 0.3 (snow). The fall volume, the streak length and the flake descent scale are viewer values.");ui.checkbox(&mut settings.water_reflections,"Water reflections");ui.checkbox(&mut settings.celestial_discs,"Client sun and moon").on_hover_text("Native billboards: centre at direction*100 at the recovered template sizes (20-unit sun, 11.42 degrees; 40-unit moon, 22.62 degrees), gated on the recovered elevation curve and the 0.0003/ms visibility ramps. Sun adds its texture, moon alpha-blends it. The sun swells by 1+2n and adds its recovered 120x40 sunshine.bmp strip inside the recovered night-strength window; the moon carries no halo quad (retail takes every moon halo from the flare chain, and a centred quad landed off the painted disc because moon.tga's art is not centred in its texture). Both discs are submitted at half their object colour: 0x4b405f packs ([+0x48] & 0xfefefe | 0x01010100) >> 1, i.e. the recovered halving applied to the object's white default, so the texture is drawn at 127/255 instead of at full strength. Which record fills +0x48 is not recovered. The sun is tinted by the region's light colour (the object's only colour data is light data) and the sun also draws the client's whole flare chain: the fifteen quads `0x4b6270` pre-builds from `textures/nature/flares.bmp` (a 4x4 atlas, six vertices each, `add ebx,0xc0` per sprite and `cmp ebp,0x3c`), with the builder's own size, offset and UV tables. Sprite i sits `offset[i]` pixels from the sun along the line from the sun through the screen centre - the direction `0x450b30` computes - and its half extent is `metric * size[i]`, where the metric is the viewport height: `0x4360a0` hands `0x4b6270` a host block, the builder copies six dwords of it from `+0x14` and reads the fifth (`+0x24`) as an integer (`fild qword [esp+0x5c]`), which is the height of the viewport rectangle that block carries. The sprite colour is the disc's, so the chain shares the disc's half colour and the region light tint. The disc sizes and textures are the client's; the status line below says which part is which.");marked_slider(ui,egui::Slider::new(&mut settings.celestial_brightness,0.1..=1.0),"Star brightness",defaults.celestial_brightness,0.1,1.,false,settings.celestial_discs).on_hover_text("How strongly the sun and moon are drawn. 1.0 (the mark) is the texture itself. 0x4b405f packs each disc as ([+0x48] & 0xfefefe | 0x01010100) >> 1, half the object colour, but drawn that way both discs read as dim grey circles, so the recovered 0.498 is not the default; slide to it to compare. The region light is not multiplied into the discs for the same reason; it stays on the shine strip and the flare sprites, where 0x4b3e22 really does apply the +0x44 colour.");ui.checkbox(&mut settings.ignore_celestial_flags,"Ignore area sun/moon flags").on_hover_text("Every zone\'s EC-BSD record carries a flag word (record +4, read at 0x420992): bit 3 draws the sun, bit 4 the moon. A zone authored without bit 3 has no sun disc in the client either, which is what makes the sun vanish in some open areas while sky and lighting stay correct. This switch latches 0x18 instead of the zone word, so the disc always draws; the status line still prints the zone\'s own word, so flipping it tells the two causes apart.");ui.checkbox(&mut settings.cloud_detail,"Cloud detail (Client CloudDetail gate)").on_hover_text("Shows the native world.cld cloud surface. Point sizing and water-view parity remain approximate.");{let fog_before=settings.atmospheric_fog;ui.checkbox(&mut settings.atmospheric_fog,"Client atmospheric fog (limits distant visibility)");if settings.atmospheric_fog!=fog_before{settings.atmospheric_fog_explicit=true;}}ui.checkbox(&mut settings.terrain_lightmaps,"Client terrain lightmaps");ui.checkbox(&mut settings.area_grass_lightmaps,"Grass area-centered lightmaps").on_hover_text("Client area-center selection with clamped tile edges. Disable only to compare the legacy per-vertex selection.");ui.checkbox(&mut settings.regional_tree_lighting,"Experimental regional tree lighting");ui.checkbox(&mut settings.vegetation_authored_mips,"Authored vegetation mips (experimental, restart)").on_hover_text("P4.07 opt-in: preserve authored DDS mip chains for vegetation and use SpeedTree PWTREE08 per-LOD branch/frond alpha references plus the verified leaf reference 84. Default off keeps the approved legacy path. Applied at startup; restart after changing. Native sampler parity, grass anisotropy, and deeper-than-LOD-7 tails remain unresolved.");ui.checkbox(&mut settings.streamed_regions,"Streamed regional lighting/fog (experimental)").on_hover_text("Select environment regions from nearby world blocks using client-like priority. Changes atmospheric and underwater fog; affects trees only when experimental regional tree lighting is enabled. Asynchronous client load order is not yet reproduced.");ui.checkbox(&mut settings.grass_distance_fade,"Client grass distance fade");ui.checkbox(&mut settings.grass_wind_enabled,"Grass wind").on_hover_text("Native wind from the recovered logic clock. The client scales it with authored per-area data (+0x6c..+0x74), not a user setting, so this is an on/off switch.");marked_slider(ui,egui::Slider::new(&mut settings.grass_wind_amplitude,0.0..=2.0),"Grass wind sway",defaults.grass_wind_amplitude,0.,2.,false,settings.grass_wind_enabled).on_hover_text("Viewer-only multiplier on the wind history. The mark (1.0) is the recovered amplitude: the client's only wind inputs are the noise sample and the authored axis weights (+0x6c..+0x74 = 1.0, -0.5, 0.0), with no scale of its own, so there is no single retail number to show. The spring is critically damped at the recovered stiffness, which bounds the sway by that target instead of letting it resonate.");ui.checkbox(&mut settings.model_backface_culling,"Cull building back faces (experimental)");if camera.underwater_depth>0.{ui.label("Underwater effect active");}ui.label("Whole-world texture atlases are shared; geometry and unique source textures still require GPU memory.");}
                                                    2=>{ui.heading("Sound");ui.checkbox(&mut settings.music_enabled,"Play music from current zone");marked_slider(ui,egui::Slider::new(&mut settings.music_volume,0.0..=1.0),"Music volume",defaults.music_volume,0.,1.,false,true);ui.label(music.status());let audio_diagnostic=music.diagnostic();if !audio_diagnostic.is_empty(){ui.label(audio_diagnostic);}ui.checkbox(&mut settings.ambience_enabled,"Play zone ambience (experimental)");marked_slider(ui,egui::Slider::new(&mut settings.sound_volume,0.0..=1.0),"Ambience volume",defaults.sound_volume,0.,1.,false,true);ui.label(ambience.status());ui.checkbox(&mut settings.effects_enabled,"Play world effect sounds (experimental)");marked_slider(ui,egui::Slider::new(&mut settings.effects_volume,0.0..=1.0),"Effects volume",defaults.effects_volume,0.,1.,false,true);ui.label(world_audio.status());if let Some(error)=world_audio.diagnostic(){ui.label(error);}ui.label("Zone selection, world sound timing and spatialization are approximations. Gameplay, combat and weather effects are not implemented.");}
                                                    3=>{ui.heading("Interface");ui.checkbox(&mut settings.show_zone_entry,"Show entering zone notification");ui.checkbox(&mut settings.show_minimap,"Show minimap");marked_slider(ui,egui::Slider::new(&mut settings.minimap_range,100.0..=600.0),"Minimap half-width (world units)",defaults.minimap_range,100.,600.,false,settings.show_minimap);ui.separator();egui::ComboBox::from_label("Minimap style").selected_text(settings.minimap_style.label()).show_ui(ui,|ui|{ui.selectable_value(&mut settings.minimap_style,MapStyle::Realistic,"Realistic");ui.selectable_value(&mut settings.minimap_style,MapStyle::Original,"Original");});ui.label(egui::RichText::new("Realistic renders the world from above each frame; Original shows the client's own minimap tiles (surfaces/minimaps/world) at their native resolution.").small().weak());egui::ComboBox::from_label("Minimap shape").selected_text(settings.minimap_shape.label()).show_ui(ui,|ui|{ui.selectable_value(&mut settings.minimap_shape,MinimapShape::Square,"Square");ui.selectable_value(&mut settings.minimap_shape,MinimapShape::Circular,"Circular");});egui::ComboBox::from_label("World map style").selected_text(settings.world_map_style.label()).show_ui(ui,|ui|{ui.selectable_value(&mut settings.world_map_style,MapStyle::Realistic,"Realistic");ui.selectable_value(&mut settings.world_map_style,MapStyle::Original,"Original");});ui.label(egui::RichText::new("Realistic renders the whole world from above; Original shows the client's map tiles (surfaces/maps).").small().weak());ui.separator();ui.heading("Camera controls");marked_slider(ui,egui::Slider::new(&mut settings.camera_speed,10.0..=3000.0).logarithmic(true),"Flight speed",defaults.camera_speed,10.,3000.,true,true);marked_slider(ui,egui::Slider::new(&mut settings.boost,1.0..=10.0),"Shift multiplier",defaults.boost,1.,10.,false,true);marked_slider(ui,egui::Slider::new(&mut settings.sensitivity,0.0005..=0.01).logarithmic(true),"Mouse sensitivity",defaults.sensitivity,0.0005,0.01,true,true);}
                                                    _=>{ui.heading("Logging");ui.label(egui::RichText::new("Tick a channel, or click the capture for a report that is already filed, and the viewer writes the files below while you look at the artefact. F8 drops a marker with the camera pose into the log, so a report can name the spot instead of describing it.").small().weak());let mut mask=settings.logging_mask;let mut directory=settings.logging_dir.clone();let changed=crate::diagnostics::ui(ui,&mut mask,&mut directory);if mask!=settings.logging_mask{settings.logging_mask=mask;crate::diagnostics::set_mask(mask);}if directory!=settings.logging_dir{settings.logging_dir=directory;crate::diagnostics::apply_dir(&settings.logging_dir);}}
                                                }
                                                ui.separator();ui.horizontal(|ui|{if ui.add_sized([165.,32.],egui::Button::new("◀ Back to menu (RMB)")).clicked(){menu_page=MenuPage::Main;}if ui.button("Restore defaults").clicked(){settings=ViewSettings::default();}});
                                            });
                                    }
                                    if menu_page==MenuPage::Teleports {
                                        egui::Window::new("TELEPORT LIST  |  ◀ ESC / Right-click to go back").default_pos(egui::pos2(16.,16.)).default_size(egui::vec2(540.,570.)).min_size(egui::vec2(340.,280.)).max_height(config.height as f32/window.scale_factor() as f32-35.).collapsible(false).resizable(true).show(ctx,|ui|{
                                            ui.heading("Explore destinations");ui.label(egui::RichText::new("Locations and coordinates from the selected map").small().weak());ui.add_space(6.);
                                            ui.horizontal(|ui| {
                                                ui.label(egui::RichText::new("Current world").strong());
                                                ui.label(format!("{} [{}]", current_map.display_name, current_map.id));
                                            });
                                            let instance_ids = if current_map.instance_ids.is_empty() {
                                                "none".to_string()
                                            } else {
                                                current_map
                                                    .instance_ids
                                                    .iter()
                                                    .map(u32::to_string)
                                                    .collect::<Vec<_>>()
                                                    .join(", ")
                                            };
                                            ui.label(egui::RichText::new(format!(
                                                "Region grid {}x{}  •  Instance IDs {instance_ids}",
                                                current_map.cols, current_map.rows
                                            )).small().weak());
                                            if let Some(warning) = &catalog.warning {
                                                ui.colored_label(egui::Color32::YELLOW, warning);
                                            }
                                            egui::ComboBox::from_id_salt("selected-world")
                                                .selected_text(format!("{} [{}]", selected_map_label(&catalog, &selected_world_ui), selected_world_ui))
                                                .width(280.)
                                                .show_ui(ui, |ui| {
                                                    for map in &catalog.maps {
                                                        ui.selectable_value(
                                                            &mut selected_world_ui,
                                                            map.id.clone(),
                                                            format!("{} [{}]", map.display_name, map.id),
                                                        );
                                                    }
                                                });
                                            if !selected_world_ui.eq_ignore_ascii_case(&prefetch_selection) {
                                                prefetch_selection = selected_world_ui.clone();
                                                if !prefetch_selection.eq_ignore_ascii_case(&current_map.id) {
                                                    if let Err(error) = crate::request_terrain_prefetch(
                                                        client_root.clone(),
                                                        prefetch_selection.clone(),
                                                    ) {
                                                        eprintln!("[TerrainPrefetch] {error}");
                                                    }
                                                } else {
                                                    crate::cancel_terrain_prefetch();
                                                }
                                            }
                                            let change_requested = ui.button("Change world").clicked();
                                            if change_requested {
                                                if selected_world_ui.eq_ignore_ascii_case(&current_map.id) {
                                                    world_change_error = Some(format!("{} is already the active world.", current_map.display_name));
                                                } else {
                                                    match spawn_world_swap(
                                                        client_root.clone(),
                                                        selected_world_ui.clone(),
                                                        all_to_vram,
                                                        settings.detail,
                                                        vegetation_authored_mips,
                                                        std::sync::Arc::clone(&renderer.device),
                                                        std::sync::Arc::clone(&renderer.queue),
                                                        format,
                                                        config.width,
                                                        config.height,
                                                        std::sync::Arc::clone(&renderer.shared),
                                                    ) {
                                                        Ok(rx) => {
                                                            settings.selected_world = selected_world_ui.to_ascii_lowercase();
                                                            if let Err(error) = settings.save() {
                                                                eprintln!("Settings save before in-process world swap: {error}");
                                                            } else {
                                                                saved_settings = settings.clone();
                                                            }
                                                            world_swap_rx = Some(rx);
                                                            world_loading_active = true;
                                                            world_change_error = None;
                                                            world_change_notice = None;
                                                            world_loading_sampler = ThroughputSampler::new();
                                                            let destination = catalog
                                                                .maps
                                                                .iter()
                                                                .find(|map| map.id.eq_ignore_ascii_case(&selected_world_ui));
                                                            match destination {
                                                                Some(destination) => {
                                                                    let size = (
                                                                        window.inner_size().width,
                                                                        window.inner_size().height,
                                                                    );
                                                                    let (overlay, status) = build_world_loading_overlay(
                                                                        &egui_ctx,
                                                                        &destination.element,
                                                                        destination,
                                                                        size,
                                                                    );
                                                                    world_loading_overlay = Some(overlay);
                                                                    world_loading_status = status;
                                                                }
                                                                None => {
                                                                    world_loading_overlay = None;
                                                                    world_loading_status = format!("Loading {}...", selected_world_ui);
                                                                }
                                                            }
                                                            menu_page = MenuPage::Closed;
                                                            keys.clear();
                                                            if captured {
                                                                if let Err(error) = set_cursor_capture(&window, host_window, false) {
                                                                    eprintln!("[Input] releasing mouse capture failed: {error}");
                                                                }
                                                                captured = false;
                                                            }
                                                        }
                                                        Err(error) => {
                                                            settings.selected_world = current_map.id.clone();
                                                            if let Err(save_error) = settings.save() {
                                                                eprintln!("Settings save after world swap launch failure: {save_error}");
                                                            } else {
                                                                saved_settings = settings.clone();
                                                            }
                                                            selected_world_ui = current_map.id.clone();
                                                            world_change_error = Some(error);
                                                        }
                                                    }
                                                }
                                            }
                                            ui.separator();
                                            ui.add(egui::TextEdit::singleline(&mut teleport_query).hint_text("Search locations or ID...").desired_width(f32::INFINITY));
                                            match &destinations {Ok(list)=>{
                                                let q=teleport_query.trim().to_lowercase();let q_num=!q.is_empty() && q.bytes().all(|b|b.is_ascii_digit());let filtered=list.iter().filter(|p|q.is_empty() || p.name.to_lowercase().contains(&q) || (q_num && p.id.to_string().contains(&q))).collect::<Vec<_>>();
                                                ui.label(format!("{} of {} destinations",filtered.len(),list.len()));ui.separator();
                                                egui::ScrollArea::vertical().max_height((ui.available_height()-42.).max(100.)).show(ui,|ui|{for place in filtered {
                                                    ui.horizontal(|ui| {ui.vertical(|ui|{ui.label(egui::RichText::new(&place.name).strong());ui.label(egui::RichText::new(format!("ID {}  •  x {:.0}   y {:.0}   z {:.0}",place.id,place.position[0],place.position[1],place.position[2])).small().weak());});
                                                    if ui.button("Teleport").clicked(){camera.pos=Vec3::from_array(place.position)+Vec3::Y*3.;menu_page=MenuPage::Closed;keys.clear();}});ui.separator();
                                                }});
                                            },Err(e)=>{ui.colored_label(egui::Color32::LIGHT_RED,format!("Could not load destinations: {e}"));}}
                                            if ui.button("◀ Back to menu (RMB)").clicked(){menu_page=MenuPage::Main;}
                                        });
                                    }
                                    if menu_page==MenuPage::WorldMap {
                                        let scale=window.scale_factor() as f32;let screen_w=config.width as f32/scale;let screen_h=config.height as f32/scale;
                                        egui::Window::new("WORLD MAP  |  ◀ M / ESC / Right-click to close").default_pos(egui::pos2(16.,16.)).default_size(egui::vec2((screen_w-32.).min(760.),(screen_h-32.).min(900.))).min_size(egui::vec2(330.,300.)).max_height(screen_h-35.).collapsible(false).resizable(true).show(ctx,|ui|{
                                            ui.label(egui::RichText::new("North: up  |  East: right  |  Mouse wheel: zoom").small().strong());
                                            if settings.world_map_style==MapStyle::Realistic && !renderer.world_done {ui.horizontal_wrapped(|ui|{ui.label(egui::RichText::new("Distant scenery: ").small().weak());if settings.detail.terrain_cutoff {ui.label("Scenery follows the resident window");}else if settings.whole_world {ui.label(egui::RichText::new(&world_status).small().weak());}else if ui.button("Load whole world scenery").clicked(){settings.whole_world=true;}});}
                                            let remaining=(ui.available_height()-78.).max(100.);let visible_width=ui.available_width();let base_width=visible_width.min(remaining*map_aspect).max(120.);let image_size=egui::vec2(base_width*map_zoom,base_width*map_zoom/map_aspect);
                                            let texture=if settings.world_map_style==MapStyle::Original {original_map_id.as_ref().map(|t|t.id())} else {Some(full_map_id)};
                                            let mut zoom_anchor=None;
                                            let scroll=egui::ScrollArea::both().max_height(remaining).auto_shrink([false,false]).show(ui,|ui|{
                                                if let Some(id)=texture {let response=ui.add(egui::Image::new((id,image_size)).sense(egui::Sense::click()));let rect=response.rect;
                                                    if response.hovered() {let delta=ui.input(|i|i.smooth_scroll_delta.y);if delta!=0. {if let Some(pointer)=ui.input(|i|i.pointer.hover_pos()){let next=(map_zoom*(delta*0.005).exp()).clamp(1.,4.);zoom_anchor=Some((pointer,rect,next/map_zoom));map_zoom=next;}}ui.input_mut(|i|{i.smooth_scroll_delta=egui::Vec2::ZERO;i.smooth_scroll_delta=egui::Vec2::ZERO;});}
                                                    let uv=map_space.to_uv(camera.pos.x,camera.pos.z);if (0.0..=1.0).contains(&uv[0])&&(0.0..=1.0).contains(&uv[1]) {let p=rect.left_top()+egui::vec2(uv[0]*rect.width(),uv[1]*rect.height());ui.painter().circle_filled(p,5.,egui::Color32::from_rgb(255,210,60));ui.painter().circle_stroke(p,7.,egui::Stroke::new(2.0f32,egui::Color32::BLACK));}
                                                    if map_click_teleport && response.clicked(){if let Some(pos)=response.interact_pointer_pos(){let uv=(pos-rect.left_top())/rect.size();let [x,z]=map_space.from_uv(uv.x,uv.y);let surface=water_areas.iter().filter(|a|a.contains_xz(x,z)).fold(map_space.ground(x,z),|h,a|h.max(a.height));camera.pos=Vec3::new(x,surface+30.,z);menu_page=MenuPage::Closed;keys.clear();}}
                                                }else {if let Some(e)=&original_map_error{ui.colored_label(egui::Color32::LIGHT_RED,format!("Original map unavailable: {e}"));}else{ui.label("Loading original client map tiles...");}ui.allocate_space(egui::vec2(80.,80.));}
                                            });
                                            if let Some((pointer,rect,ratio))=zoom_anchor {let mut state=scroll.state;let local=pointer-rect.min;let _ = (pointer, rect, ratio);ctx.request_repaint();}
                                            ui.separator();ui.horizontal_wrapped(|ui|{if ui.button("◀ Back (RMB)").clicked(){menu_page=MenuPage::Closed;}ui.checkbox(&mut map_click_teleport,"Click to teleport");marked_slider(ui,egui::Slider::new(&mut map_zoom,1.0..=4.0),"Zoom",1.,1.,4.,false,true);ui.label(egui::RichText::new(format!("{} style — change in Settings ▸ Interface",settings.world_map_style.label())).small().weak());});
                                        });
                                    }
                                    if settings.show_minimap {egui::Area::new(egui::Id::new("minimap-hud")).anchor(egui::Align2::RIGHT_TOP,egui::vec2(-16.,16.)).interactable(false).show(ctx,|ui|{egui::Frame::NONE.fill(egui::Color32::from_black_alpha(175)).inner_margin(5.).corner_radius(match settings.minimap_shape { MinimapShape::Circular => 256.*0.5+5., MinimapShape::Square => 0.0 }).show(ui,|ui|{
                                        // Original: crop the client's own minimap around the camera.
                                        // The crop keeps a fixed scale and slides inside the image at the
                                        // world edge, so the artwork never stretches.
                                        // Circular clips the whole HUD to a disc; the client's own
                                        // minimap is a square tile crop inside a round frame, which
                                        // is the default here.
                                        let round = match settings.minimap_shape { MinimapShape::Circular => MINIMAP_HUD*0.5, MinimapShape::Square => 0.0 };
                                        let image = if settings.minimap_style==MapStyle::Original {
                                            match (&original_minimap_id,&original_minimap_error) {
                                                (Some(tex),_) => {let [w,h]=map_space.world_size();let uv=map_space.to_uv(camera.pos.x,camera.pos.z);let hu=(settings.minimap_range/w).clamp(0.001,0.5);let hv=(settings.minimap_range/h).clamp(0.001,0.5);let cu=uv[0].clamp(hu,1.-hu);let cv=uv[1].clamp(hv,1.-hv);let rect=egui::Rect::from_min_max(egui::pos2(cu-hu,cv-hv),egui::pos2(cu+hu,cv+hv));ui.add(egui::Image::new((tex.id(),egui::vec2(MINIMAP_HUD,MINIMAP_HUD))).uv(rect).corner_radius(round))}
                                                (None,Some(e)) => {ui.add_sized([MINIMAP_HUD,MINIMAP_HUD],egui::Label::new(egui::RichText::new(format!("Original minimap unavailable:\n{e}")).small().color(egui::Color32::LIGHT_RED)));return}
                                                (None,None) => {ui.add_sized([MINIMAP_HUD,MINIMAP_HUD],egui::Label::new(egui::RichText::new("Loading client minimap…").small()));return}
                                            }
                                        } else { ui.add(egui::Image::new((map_id,egui::vec2(MINIMAP_HUD,MINIMAP_HUD))).corner_radius(round)) };
                                        let center=image.rect.center();let dir=egui::vec2(camera.yaw.sin(),camera.yaw.cos());let side=egui::vec2(-dir.y,dir.x);let points=vec![center+dir*10.,center-dir*7.+side*5.,center-dir*7.-side*5.];ui.painter().add(egui::Shape::convex_polygon(points,egui::Color32::from_rgb(255,225,130),egui::Stroke::new(1.0f32,egui::Color32::BLACK)));ui.painter().text(image.rect.left_top()+egui::vec2(5.,5.),egui::Align2::LEFT_TOP,"N",egui::FontId::proportional(14.),egui::Color32::WHITE);});});}
                                    if show_status_badge {egui::Area::new(egui::Id::new("fsr-status-hud")).anchor(egui::Align2::LEFT_TOP,egui::vec2(16.,16.)).interactable(false).show(ctx,|ui|{egui::Frame::NONE.fill(egui::Color32::from_black_alpha(175)).inner_margin(5.0).show(ui,|ui|{if let Some(label)=&fsr_badge {ui.label(egui::RichText::new(label).small().color(egui::Color32::from_rgb(150,210,255)));}if let Some(label)=&xess_badge {ui.label(egui::RichText::new(label).small().color(egui::Color32::from_rgb(150,210,255)));}if let Some(label)=&dlss_badge {ui.label(egui::RichText::new(label).small().color(egui::Color32::from_rgb(150,255,150)));}if let Some(label)=&fg_badge {ui.label(egui::RichText::new(label).small().color(egui::Color32::from_rgb(150,255,170)));}if let Some(label)=&xess_fg_badge {ui.label(egui::RichText::new(label).small().color(egui::Color32::from_rgb(150,255,170)));}if let Some(label)=&dlss_fg_badge {ui.label(egui::RichText::new(label).small().color(egui::Color32::from_rgb(150,255,170)));}if let Some(label)=&latency_badge {ui.label(egui::RichText::new(label).small().color(egui::Color32::from_rgb(190,255,140)));}if latency_failed_note {ui.label(egui::RichText::new("XeLL failed -> VSync pacing").small().color(egui::Color32::LIGHT_RED));}if fsr_failed_note {ui.label(egui::RichText::new("FSR failed -> native render, no upscaling").small().color(egui::Color32::LIGHT_RED));}if xess_failed_note {ui.label(egui::RichText::new("XeSS failed -> native render, no upscaling").small().color(egui::Color32::LIGHT_RED));}if dlss_failed_note {ui.label(egui::RichText::new("DLSS failed -> native render, no upscaling").small().color(egui::Color32::LIGHT_RED));}if fsr_failed_note {if let Some(reason)=&fsr_fail_reason {let mut short=reason.clone();if short.chars().count()>140 {short=short.chars().take(140).collect::<String>()+"…";}ui.label(egui::RichText::new(short).small().color(egui::Color32::LIGHT_RED));}}if fg_failed {ui.label(egui::RichText::new("FG failed -> standard present").small().color(egui::Color32::LIGHT_RED));}if let Some(reason)=&fg_fail_reason {let mut short=reason.clone();if short.chars().count()>140 {short=short.chars().take(140).collect::<String>()+"…";}ui.label(egui::RichText::new(short).small().color(egui::Color32::LIGHT_RED));}if xess_fg_failed {ui.label(egui::RichText::new("XeSS FG failed -> standard present").small().color(egui::Color32::LIGHT_RED));}if dlss_fg_failed {ui.label(egui::RichText::new("DLSS FG failed -> standard present").small().color(egui::Color32::LIGHT_RED));}if let Some(reason)=&dlss_fg_fail_reason {let mut short=reason.clone();if short.chars().count()>140 {short=short.chars().take(140).collect::<String>()+"\u{2026}";}ui.label(egui::RichText::new(short).small().color(egui::Color32::LIGHT_RED));}if let Some(reason)=&xess_fg_fail_reason {let mut short=reason.clone();if short.chars().count()>140 {short=short.chars().take(140).collect::<String>()+"…";}ui.label(egui::RichText::new(short).small().color(egui::Color32::LIGHT_RED));}if xess_failed_note {if let Some(reason)=&xess_fail_reason {let mut short=reason.clone();if short.chars().count()>140 {short=short.chars().take(140).collect::<String>()+"…";}ui.label(egui::RichText::new(short).small().color(egui::Color32::LIGHT_RED));}}if dlss_failed_note {if let Some(reason)=&dlss_fail_reason {let mut short=reason.clone();if short.chars().count()>140 {short=short.chars().take(140).collect::<String>()+"…";}ui.label(egui::RichText::new(short).small().color(egui::Color32::LIGHT_RED));}}if let Some(reason)=&latency_fail_reason {let mut short=reason.clone();if short.chars().count()>140 {short=short.chars().take(140).collect::<String>()+"…";}ui.label(egui::RichText::new(short).small().color(egui::Color32::LIGHT_RED));}});});}
                                    if menu_page.is_open(){renderer.modules.settings_panel(ctx,config.width as f32/window.scale_factor() as f32);}
                                    if renderer.modules.overlay_active() {
                                        // Overhead names: the same view-projection the world
                                        // pass used, so a label sits exactly over its actor.
                                        let scale=window.scale_factor() as f32;
                                        renderer.modules.overlay_ui(
                                            ctx,
                                            camera.matrix(config.width, config.height, camera.far),
                                            egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(config.width as f32/scale, config.height as f32/scale)),
                                        );
                                    }
                                    if settings.show_zone_entry {if let Some((name,started))=&zone_banner {let elapsed=started.elapsed().as_secs_f32();if elapsed<4. {let alpha=(elapsed.min(4.-elapsed)*2.).clamp(0.,1.);egui::Area::new(egui::Id::new("zone-entry")).anchor(egui::Align2::CENTER_TOP,egui::vec2(0.,65.)).interactable(false).show(ctx,|ui|{ui.label(egui::RichText::new(format!("Entering {name}")).size(24.).color(egui::Color32::from_white_alpha((alpha*255.) as u8)));});}}}
                                });
                                if skipped_world_loading {
                                    return;
                                }
                                egui_state.handle_platform_output(&window,output.platform_output);
                                let jobs=egui_tessellation_cache.get_or_tessellate(&egui_ctx,output.shapes,output.pixels_per_point,[config.width,config.height],!output.textures_delta.set.is_empty() || !output.textures_delta.free.is_empty());
                                let screen=egui_wgpu::ScreenDescriptor{size_in_pixels:[config.width,config.height],pixels_per_point:output.pixels_per_point};
                                for (id,deltas) in &output.textures_delta.set { for delta in deltas { egui_renderer.update_texture(&renderer.device,&renderer.queue,*id,delta); } }
                                let mut encoder=renderer.device.create_command_encoder(&Default::default());
                                let cmd=egui_renderer.update_buffers(&renderer.device,&renderer.queue,&mut encoder,&jobs,&screen);
                                {
                                    // With UI composition enabled the UI is
                                    // rendered into its own transparent
                                    // surface and the swapchain composites it
                                    // onto real and generated frames. On the
                                    // default XeSS-FG path (and everywhere
                                    // else) it is drawn on top of the already
                                    // composed frame, so what is presented is
                                    // exactly what was rendered.
                                    let (egui_target, egui_load) = match fg_views.as_ref() {
                                        Some(_) if xefg_ui_in_composition => {
                                            (scene_view, wgpu::LoadOp::Load)
                                        }
                                        // The surface already holds the scene:
                                        // draw the UI on top, keep the rest.
                                        Some((_, Some(ui))) if ui_surface_prefilled => {
                                            (ui, wgpu::LoadOp::Load)
                                        }
                                        Some((_, Some(ui))) => {
                                            (ui, wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT))
                                        }
                                        // DLSS Frame Generation has no separate
                                        // UI surface: the UI is part of the
                                        // frame it interpolates.
                                        Some((_, None)) => (scene_view, wgpu::LoadOp::Load),
                                        None => (scene_view, wgpu::LoadOp::Load),
                                    };
                                    {
                                        let mut pass=encoder.begin_render_pass(&wgpu::RenderPassDescriptor{label:Some("settings menu"),color_attachments:&[Some(wgpu::RenderPassColorAttachment{view:egui_target,resolve_target:None,ops:wgpu::Operations{load:egui_load,store:wgpu::StoreOp::Store},
    depth_slice: None,})],depth_stencil_attachment:None,timestamp_writes:None,occlusion_query_set:None,
    multiview_mask: None,}).forget_lifetime();
                                        egui_renderer.render(&mut pass,&jobs,&screen);
                                    }
                                    if let Some(ui_only)=ui_only_view.as_ref(){
                                        // The same draw calls into a transparent
                                        // surface: that is `DLSSG.UI`, the copy
                                        // NGX recomposites onto generated frames.
                                        let mut ui_pass=encoder.begin_render_pass(&wgpu::RenderPassDescriptor{label:Some("frame generation ui only"),color_attachments:&[Some(wgpu::RenderPassColorAttachment{view:ui_only,resolve_target:None,ops:wgpu::Operations{load:wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),store:wgpu::StoreOp::Store},
    depth_slice: None,})],depth_stencil_attachment:None,timestamp_writes:None,occlusion_query_set:None,
    multiview_mask: None,}).forget_lifetime();
                                        egui_renderer.render(&mut ui_pass,&jobs,&screen);
                                    }
                                    ui_visible = true;
                                }
                                renderer.queue.submit(cmd.into_iter().chain(std::iter::once(encoder.finish())));
                                for id in &output.textures_delta.free {egui_renderer.free_texture(id);}
                            }
                            // XeSS frame generation consumes a UI texture every
                            // frame; when no UI was drawn, clear one to
                            // transparent and treat it as visible.
                            if xess_framegen.is_some()
                                && !xefg_ui_in_composition
                                && !ui_surface_prefilled
                                && !ui_visible
                            {
                                if let Some(fg) = xess_framegen.as_ref() {
                                    let ui_surface = fg.ui_view();
                                    let mut encoder = renderer.device.create_command_encoder(&Default::default());
                                    {
                                        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                            label: Some("xess frame generation clear ui"),
                                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                                view: &ui_surface,
                                                resolve_target: None,
                                                ops: wgpu::Operations {
                                                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                                    store: wgpu::StoreOp::Store,
                                                },
                                                depth_slice: None,
                                            })],
                                            depth_stencil_attachment: None,
                                            timestamp_writes: None,
                                            occlusion_query_set: None,
                                            multiview_mask: None,
                                        });
                                        drop(pass);
                                    }
                                    renderer.queue.submit(Some(encoder.finish()));
                                    ui_visible = true;
                                }
                            }
                            // All world + UI work has been submitted; close the
                            // render-submit phase for XeLL (whichever component
                            // owns the context this frame).
                            if let Some(fg) = xess_framegen.as_mut() {
                                fg.render_submit_end();
                            }
                            if let Some(session) = latency.as_mut() {
                                session.render_submit_end();
                            }
                            // Exactly one ramp stage, then exactly one output encode.
                            if fg_views.is_none() || xefg_ui_in_composition {
                                if let Some(encode) = present_encode.as_ref() {
                                // Ramp into the sRGB intermediate, then copy it once.
                                let ramp_target = encode.view();
                                if let Some(gamma) = display_gamma.as_ref() {
                                    gamma.present(
                                        &renderer.device,
                                        &renderer.queue,
                                        &ramp_target,
                                        frame_gamma_setting,
                                    );
                                }
                                encode.present(&renderer.device, &renderer.queue, final_view);
                            } else if let Some(gamma) = display_gamma.as_ref() {
                                gamma.present(
                                    &renderer.device,
                                    &renderer.queue,
                                    final_view,
                                    frame_gamma_setting,
                                );
                                }
                            }
                            // XeLL: present phase opens immediately before the
                            // present and closes immediately after it.
                            if let Some(profiler) = gpu_frame_profiler.as_ref() {
                                profiler.mark(
                                    &renderer.device,
                                    &renderer.queue,
                                    gpu_timestamp_slot,
                                    GPU_QUERY_UI_END,
                                    "UI and minimap GPU timestamp end",
                                );
                            }
                            let present_cpu_started = timing_enabled.then(Instant::now);
                            if let Some(session) = latency.as_mut() {
                                session.present_start();
                            }
                            if let Some(fg) = dlss_framegen.as_mut() {
                                // DLSS Frame Generation owns presentation: copy
                                // the composition into the current backbuffer,
                                // let NGX write the interpolated image into the
                                // next one, and present both.
                                match fg.finish(ui_visible, frame_jitter) {
                                    Ok(()) => {}
                                    Err(error) => {
                                        crate::dlss::diag(&format!("DLSS Frame Generation failed, restoring the standard present path: {error}"));
                                        dlss_fg_fail_reason = Some(error);
                                        dlss_framegen = None;
                                        dlss_fg_failed = true;
                                        match recreate_surface(&instance, &window, &adapter, &renderer.device, &config) {
                                            Ok(s) => surface = Some(s),
                                            Err(error) => {
                                                crate::dlss::diag(&format!("Recreating the swapchain failed; presentation unavailable: {error}"));
                                            }
                                        }
                                    }
                                }
                            } else if let Some(fg) = xess_framegen.as_mut() {
                                // XeSS frame generation owns presentation:
                                // copy the composition into the proxy
                                // backbuffer, present (the proxy paces real and
                                // generated frames).
                                match fg.finish(ui_visible) {
                                    Ok(()) => {}
                                    Err(error) => {
                                        crate::xess::diag(&format!("XeSS frame generation failed, restoring the standard present path: {error}"));
                                        xess_fg_fail_reason = Some(error);
                                        xess_framegen = None;
                                        xess_fg_failed = true;
                                        match recreate_surface(&instance, &window, &adapter, &renderer.device, &config) {
                                            Ok(s) => surface = Some(s),
                                            Err(error) => {
                                                crate::xess::diag(&format!("Recreating the swapchain failed; presentation unavailable: {error}"));
                                            }
                                        }
                                    }
                                }
                            } else if let Some(fg) = framegen.as_mut() {
                                // Frame generation owns presentation: copy the
                                // composition into the proxy backbuffer,
                                // dispatch the interpolation workload, and
                                // present (the proxy paces real and generated
                                // frames).
                                match fg.finish(ui_visible, camera_jumped) {
                                    Ok(()) => {}
                                    Err(error) => {
                                        crate::fsr::diag(&format!("FSR frame generation failed, restoring the standard present path: {error}"));
                                        if let Some(fg) = framegen.as_mut() {
                                            fg.log_stop_reason(&format!("proxy Present failed: {error}"));
                                        }
                                        fg_fail_reason = Some(error);
                                        framegen = None;
                                        fg_failed = true;
                                        match recreate_surface(&instance, &window, &adapter, &renderer.device, &config) {
                                            Ok(s) => surface = Some(s),
                                            Err(error) => {
                                                crate::fsr::diag(&format!("Recreating the swapchain failed; presentation unavailable: {error}"));
                                            }
                                        }
                                    }
                                }
                            } else if let Some(frame) = frame {
                                renderer.queue.present(frame);
                                // The window now has a presentation history, so
                                // frame generation may take the swapchain over.
                                presented_once = true;
                            }
                            if presented_once {
                                if !first_frame_timing_logged {
                                    eprintln!(
                                        "[LoadTiming][gpu] first presented frame: {:.3}s after gpu::run began",
                                        gpu_load_started.elapsed().as_secs_f64()
                                    );
                                    first_frame_timing_logged = true;
                                }
                                #[cfg(windows)]
                                {
                                    if let Ok(hwnd) = window_hwnd(&window) {
                                        crate::windows_setup::set_child_window_z_order(hwnd as usize, true);
                                    }
                                    // Once a complete frame is visible, stop the loading child
                                    // asynchronously. Its handle remains captured until the event
                                    // loop exits, so this callback never waits for another UI thread.
                                    if !loading_stop_requested {
                                        if let Some(loading) = loading.as_ref() {
                                            loading.request_stop();
                                        }
                                        loading_stop_requested = true;
                                    }
                                }
                                signal_handoff_first_frame(
                                    &mut handoff_ready_signaled,
                                    host_window,
                                );
                            }
                            if let Some(session) = latency.as_mut() {
                                session.present_end();
                            }
                            // The end marker follows the active present path, so
                            // the GPU queue span also includes frame-generation
                            // interpolation submissions. It may include idle time
                            // while a sync-interval Present waits for a refresh.
                            if let Some(profiler) = gpu_frame_profiler.as_mut() {
                                profiler.finish_frame(
                                    &renderer.device,
                                    &renderer.queue,
                                    gpu_timestamp_slot,
                                );
                            }
                            let present_cpu_ms = elapsed_ms(present_cpu_started);
                            frame_pacing.add(
                                frame_interval_ms,
                                pacing_wait_ms,
                                frame_cap_wait_ms,
                                world_upload_cpu_ms,
                                scene_cpu_ms,
                                raywatcher_cpu_ms,
                                upscaler_cpu_ms,
                                fg_prepare_cpu_ms,
                                surface_acquire_cpu_ms,
                                present_cpu_ms,
                                elapsed_ms(frame_started),
                                timing_enabled,
                            );
                            let active_frame_generation = if framegen.is_some() {
                                crate::FrameGenMethod::Fsr
                            } else if xess_framegen.is_some() {
                                crate::FrameGenMethod::Xess
                            } else if dlss_framegen.is_some() {
                                crate::FrameGenMethod::Dlss
                            } else {
                                crate::FrameGenMethod::Off
                            };
                            frame_pacing.report(active_frame_generation);
                            if let Some(profiler) = gpu_frame_profiler.as_mut() {
                                profiler.report();
                            }
                            if software_adapter {
                                if let Err(error) = renderer.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }) {
                                    eprintln!("[Renderer] software adapter poll failed: {error}");
                                }
                            }
                        } else if let Some(session) = latency.as_mut() {
                            session.abort_frame();
                        }
                }
                _ => {}
            }
            },
            Event::DeviceEvent {
                event: DeviceEvent::MouseMotion { delta },
                ..
            } if camera_motion_allowed(window_focused, captured, menu_page.is_open(), world_loading_active) => {
                if input_debug() {
                    eprintln!("Mouse motion: {:?}", delta);
                }
                camera.yaw -= delta.0 as f32 * settings.sensitivity;
                camera.pitch = (camera.pitch - delta.1 as f32 * settings.sensitivity).clamp(-1.5, 1.5);
            }
            Event::AboutToWait => {
                #[cfg(windows)]
                {
                    if !crate::windows_setup::host_window_exists(host_window) {
                        target.exit();
                        return;
                    }
                    let focused = crate::windows_setup::host_window_is_foreground(host_window);
                    if focused != window_focused {
                        window_focused = focused;
                        keys.clear();
                        if !focused {
                            if let Err(error) = set_cursor_capture(&window, host_window, false) {
                                eprintln!("[Input] releasing mouse capture after host deactivation failed: {error}");
                            }
                            captured = false;
                        }
                        if let Some(files) = &handoff_files {
                            files.set_focused(focused);
                        }
                    }
                }
                if crate::diagnostics::enabled(crate::diagnostics::Channel::TimingFrame) {
                    process_cpu_timing_was_enabled = true;
                    if last_process_cpu_sample.elapsed() >= std::time::Duration::from_secs(1) {
                        if let Some(cpu) = process_cpu_sampler.sample() {
                            crate::diag!(
                                TimingFrame,
                                "Process CPU: {:.2}% of available logical processors ({:.3} logical-core equivalents)",
                                cpu.system_percent,
                                cpu.core_equivalents,
                            );
                        }
                        last_process_cpu_sample = Instant::now();
                    }
                } else if process_cpu_timing_was_enabled {
                    process_cpu_sampler.reset();
                    process_cpu_timing_was_enabled = false;
                }
                if last_mem_sample.elapsed() >= std::time::Duration::from_secs(1) {
                    memory_monitor.sample();
                    memory_monitor.log("sample");
                    last_mem_sample = Instant::now();
                }
                if last_mem_report.elapsed() >= std::time::Duration::from_secs(5) {
                    crate::mem_stats::report("play");
                    memory_monitor.log("play");
                    crate::mem_stats::report_dynamic_reallocations();
                    last_mem_report = Instant::now();
                }
                // Publish the optional model/effect GPU state as soon as its
                // worker is ready. The first terrain frame does not wait for it.
                if renderer.poll_world_models() {
                    if let Some(models) = &mut renderer.models {
                        renderer
                            .modules
                            .set_effect_catalog(models.effect_catalog().clone());
                        let heights = map_space.clone();
                        models.set_terrain(move |x: f32, z: f32| Some(heights.ground(x, z)));
                    }
                }
                // A selected map is prepared off-thread, then its map-specific
                // renderer state is swapped into the existing window/device.
                // The old world remains drawable until the replacement mesh and
                // all required CPU assets are ready; a failed rebuild leaves it
                // untouched and reports the error in the current UI.
                if let Some(rx) = world_swap_rx.take() {
                    match rx.try_recv() {
                        Ok(Ok(prepared)) => {
                            let mut replacement = prepared.terrain;
                            let replacement_map = replacement.map.clone();
                            let replacement_dir = replacement.map_dir.clone();
                            let replacement_element = replacement.element.clone();
                            let replacement_startup_notice = replacement.startup_notice.clone();
                            // The replacement was fully constructed on the worker;
                            // this is the single atomic renderer hand-off on the
                            // event-loop thread.
                            renderer = prepared.renderer;
                            last_lod_check = None;
                            // The old renderer's TerrainGpu just returned its
                            // detached texture arrays to the device-scoped pool.
                            // Poll without waiting so completed backend references
                            // can retire before a later map asks to reuse them.
                            renderer.device.poll(wgpu::PollType::Poll);
                            {
                                    // Stop any whole-world object preload tied to
                                    // the old map before replacing its scene.
                                    if let Some(cancel) = world_cancel.take() {
                                        cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                                    }
                                    world_rx = None;
                                    world_enabled = false;
                                    world_started_at = None;
                                    world_status = String::from("Off");
                                    world_last_logged_pages = 0;
                                    world_last_log_at = Instant::now();

                                    current_map = replacement_map;
                                    map_dir = replacement_dir;
                                    catalog = crate::world_catalog::discover(&replacement_element);
                                    catalog.maps.retain(|map| crate::world_catalog::valid_world_id(&map.id));
                                    if crate::world_catalog::valid_world_id(&current_map.id)
                                        && !catalog.maps.iter().any(|map| map.id.eq_ignore_ascii_case(&current_map.id))
                                    {
                                        catalog.maps.push(current_map.clone());
                                    }
                                    width = replacement.width;
                                    height = replacement.height;
                                    spacing = replacement.grid_spacing;
                                    element_dir = replacement_element.clone();
                                    whole_element = replacement_element.clone();
                                    water_areas = replacement.water.clone();
                                    environments = replacement.environments.clone();
                                    map_space = crate::navigation::MapSpace {
                                        width,
                                        height,
                                        spacing,
                                        heights: replacement.heights.clone(),
                                    };
                                    whole_ornaments = replacement.objects.ornaments.clone();
                                    camera = Camera::new(&replacement);
                                    camera.underwater_fog = environments.underwater(
                                        camera.pos.to_array(),
                                        camera.time_of_day,
                                    );
                                    camera.air_fog = environments.atmosphere(
                                        camera.pos.to_array(),
                                        camera.time_of_day,
                                    );
                                    camera_cut_tracker = CameraCutTracker::new(
                                        camera.pos,
                                        camera.direction(),
                                    );
                                    fog_transition = crate::environment::FogTransition::new(
                                        &environments,
                                        camera.pos.to_array(),
                                    );
                                    regional_streaming = environments.streaming();
                                    streamed_transition = regional_streaming.as_mut().map(|active| {
                                        crate::environment::FogTransition::new_streamed(
                                            &environments,
                                            active,
                                            camera.pos.to_array(),
                                        )
                                    });

                                    zones_path = crate::world_catalog::named_file(&map_dir, "precinct.clt");
                                    ui_zones = crate::music::Zones::open(&zones_path).ok();
                                    music = crate::music::MusicPlayer::new_for_map(&whole_element, &zones_path);
                                    ambience = crate::music::AmbiencePlayer::new_for_map(&whole_element, &zones_path);
                                    world_audio = crate::world_audio::WorldAudio::new(
                                        &whole_element,
                                        &replacement.scene,
                                    );
                                    renderer.modules = crate::modules::Modules::new(
                                        whole_element.clone(),
                                        map_dir.clone(),
                                        map_space.clone(),
                                        water_areas.clone(),
                                        &replacement.scene,
                                        whole_ornaments.to_vec(),
                                    );
                                    renderer.modules.raywatcher_mut().sync_sdk_dir(&settings.upscale_sdk_dir);
                                    if let Some(models) = &mut renderer.models {
                                        renderer.modules.set_effect_catalog(models.effect_catalog().clone());
                                        let heights = map_space.clone();
                                        models.set_terrain(move |x: f32, z: f32| Some(heights.ground(x, z)));
                                    }

                                    let destinations_path = crate::world_catalog::named_file(&map_dir, "world_targets.txt");
                                    destinations = match crate::navigation::destinations_for_world(
                                        &destinations_path,
                                        &current_map.instance_ids,
                                    ) {
                                        Ok(mut list) => {
                                            if list.is_empty() {
                                                if let Some(zones) = &ui_zones {
                                                    let mut fallback_id = 90_000u32;
                                                    for zone in &zones.zones {
                                                        let name = zone.name.trim();
                                                        let Some(position) = zone.fallback_position() else {
                                                            continue;
                                                        };
                                                        if name.is_empty() {
                                                            continue;
                                                        }
                                                        list.push(crate::navigation::Destination {
                                                            id: fallback_id,
                                                            name: crate::world_place_names::english(name).to_string(),
                                                            position,
                                                        });
                                                        fallback_id += 1;
                                                    }
                                                }
                                            }
                                            if list.is_empty() {
                                                list.push(crate::navigation::Destination {
                                                    id: 0,
                                                    name: format!("{} centre", current_map.display_name),
                                                    position: [0., map_space.ground(0., 0.) + 3., 0.],
                                                });
                                            }
                                            Ok(list)
                                        }
                                        Err(error) => Err(error),
                                    };

                                    let catalog_aspect = (current_map.cols.max(1) as f32
                                        / current_map.rows.max(1) as f32).clamp(0.1, 10.);
                                    let terrain_aspect = (width as f32 / height.max(1) as f32).clamp(0.1, 10.);
                                    map_aspect = if catalog_aspect.is_finite() { catalog_aspect } else { terrain_aspect };
                                    let (new_map_width, new_map_height) = if map_aspect >= 1. {
                                        (1408u32, ((1408f32 / map_aspect).round() as u32).clamp(256, 1408))
                                    } else {
                                        (((1408f32 * map_aspect).round() as u32).clamp(256, 1408), 1408u32)
                                    };
                                    if full_map_id != egui::TextureId::Managed(0) {
                                        egui_renderer.free_texture(&full_map_id);
                                    }
                                    full_map_width = new_map_width;
                                    full_map_height = new_map_height;
                                    full_map_texture = crate::mem_stats::TrackedGpuTexture::estimated(
                                        renderer.device.create_texture(&wgpu::TextureDescriptor {
                                            label: Some("selected-world overhead map"),
                                            size: wgpu::Extent3d {
                                                width: full_map_width,
                                                height: full_map_height,
                                                depth_or_array_layers: 1,
                                            },
                                            mip_level_count: 1,
                                            sample_count: 1,
                                            dimension: wgpu::TextureDimension::D2,
                                            format,
                                            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                                            view_formats: &[],
                                        }),
                                        crate::mem_stats::Category::RenderTarget,
                                    );
                                    full_map_view = full_map_texture.create_view(&Default::default());
                                    full_map_id = egui_renderer.register_native_texture(
                                        &renderer.device,
                                        &full_map_view,
                                        wgpu::FilterMode::Linear,
                                    );

                                    original_map_id = None;
                                    original_map_error = None;
                                    original_map_rx = None;
                                    original_map_requested = false;
                                    original_minimap_id = None;
                                    original_minimap_error = None;
                                    original_minimap_rx = None;
                                    original_minimap_requested = false;
                                    map_refresh = Instant::now() - std::time::Duration::from_secs(10);
                                    last_minimap_key = None;
                                    map_zone = current_map.id.clone();
                                    last_zone = None;
                                    zone_initialized = false;
                                    zone_check = Instant::now() - std::time::Duration::from_secs(1);
                                    zone_banner = None;
                                    teleport_query.clear();
                                    selected_world_ui = current_map.id.clone();
                                    prefetch_selection = current_map.id.clone();
                                    world_change_notice = replacement_startup_notice.clone();
                                    world_change_error = None;
                                    // A failed selected map falls back to the main
                                    // world for this session, but keep the user's
                                    // requested selection persisted so it can be retried
                                    // on the next launch (same rule as startup fallback).
                                    if replacement_startup_notice.is_none() {
                                        settings.selected_world = current_map.id.to_ascii_lowercase();
                                    }
                                    if let Err(error) = settings.save() {
                                        eprintln!("Settings save after in-process world swap: {error}");
                                    } else {
                                        saved_settings = settings.clone();
                                    }
                                    let (new_request_tx, new_result_rx) =
                                        start_world_streamer(replacement, vegetation_authored_mips)
                                            .map_err(|error| {
                                                world_change_error = Some(error.clone());
                                                error
                                            })
                                            .unwrap_or_else(|error| {
                                                eprintln!("[WorldSwap] {error}");
                                                // The previous sender/receiver have already
                                                // been dropped; an inert channel keeps the
                                                // frame loop alive while the error is shown.
                                                let (tx, _rx) = std::sync::mpsc::channel::<StreamRequest>();
                                                let (_tx, rx) = std::sync::mpsc::sync_channel::<Result<MeshData, String>>(1);
                                                (tx, rx)
                                            });
                                    request_tx = new_request_tx;
                                    result_rx = new_result_rx;
                                    region_tick_ms = renderer.started.elapsed().as_millis() as u64;
                                    world_loading_active = false;
                                    world_loading_overlay = None;
                                    world_loading_status = format!("Loaded {}.", current_map.display_name);
                                    menu_page = MenuPage::Main;
                                    keys.clear();
                                    eprintln!("[WorldSwap] now displaying {} ({}) in the existing window and GPU device", current_map.display_name, current_map.id);
                                }
                            }
                        Ok(Err(error)) => {
                            settings.selected_world = current_map.id.clone();
                            if let Err(save_error) = settings.save() {
                                eprintln!("Settings save after world load failure: {save_error}");
                            } else {
                                saved_settings = settings.clone();
                            }
                            selected_world_ui = current_map.id.clone();
                            world_change_error = Some(error);
                            world_loading_active = false;
                            world_loading_overlay = None;
                            menu_page = MenuPage::Main;
                        }
                        Err(std::sync::mpsc::TryRecvError::Empty) => {
                            world_swap_rx = Some(rx);
                        }
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                            settings.selected_world = current_map.id.clone();
                            if let Err(save_error) = settings.save() {
                                eprintln!("Settings save after world loader disconnect: {save_error}");
                            } else {
                                saved_settings = settings.clone();
                            }
                            selected_world_ui = current_map.id.clone();
                            world_change_error = Some("The in-process world loader stopped without returning a result.".into());
                            world_loading_active = false;
                            world_loading_overlay = None;
                            menu_page = MenuPage::Main;
                        }
                    }
                }

                // Handoff/recovery messages are polled outside egui, so the
                // non-interactive loading overlay cannot swallow them.
                if let Some(rx) = handoff_rx.take() {
                    let mut keep_receiver = false;
                    loop {
                        match rx.try_recv() {
                            Ok(crate::world_handoff::Message::Progress(status)) => {
                                world_loading_status = status;
                            }
                            Ok(crate::world_handoff::Message::WindowShown) => {
                                // The replacement renderer is already attached
                                // to the same host HWND. Hiding this child hands
                                // the host's client area over without creating or
                                // activating another top-level window.
                                window.set_visible(false);
                            }
                            Ok(crate::world_handoff::Message::Ready { activated }) => {
                                // The replacement is visible and has presented
                                // a usable frame. Exit this old process without
                                // forcing focus if the user Alt-Tabbed away.
                                if !activated {
                                    eprintln!("Replacement world is ready; leaving it visible without forced activation.");
                                }
                                // The replacement owns persistence now: it may
                                // have fallen back to the main world after the
                                // old process selected an instance. Saving the
                                // old selection here would undo that recovery.
                                world_loading_active = false;
                                handoff_files = None;
                                keys.clear();
                                handoff_completed_signal.store(true, std::sync::atomic::Ordering::SeqCst);
                                close_old_window_after_handoff_ready(target, &window);
                                return;
                            }
                            Ok(crate::world_handoff::Message::Failed(reason)) => {
                                settings.selected_world = "world".into();
                                if let Err(error) = settings.save() {
                                    eprintln!("Settings save after world handoff failure: {error}");
                                } else {
                                    saved_settings = settings.clone();
                                }
                                selected_world_ui = current_map.id.clone();
                                world_change_error = Some(reason);
                                world_change_notice = None;
                                world_loading_active = false;
                                if let Some(files) = handoff_files.take() {
                                    files.cleanup();
                                }
                                // The child's own loading window may already
                                // have pushed this one off screen; the failure
                                // has to be readable, so bring it back.
                                restore_old_window(&window);
                                menu_page = MenuPage::Main;
                                keys.clear();
                                break;
                            }
                            Err(std::sync::mpsc::TryRecvError::Empty) => {
                                keep_receiver = true;
                                break;
                            }
                            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                                settings.selected_world = "world".into();
                                if let Err(error) = settings.save() {
                                    eprintln!("Settings save after world handoff failure: {error}");
                                } else {
                                    saved_settings = settings.clone();
                                }
                                selected_world_ui = current_map.id.clone();
                                world_change_error = Some(
                                    "The world handoff watcher stopped without a result.".into(),
                                );
                                world_change_notice = None;
                                world_loading_active = false;
                                if let Some(files) = handoff_files.take() {
                                    files.cleanup();
                                }
                                restore_old_window(&window);
                                menu_page = MenuPage::Main;
                                keys.clear();
                                break;
                            }
                        }
                    }
                    if keep_receiver {
                        handoff_rx = Some(rx);
                    }
                }
                // Animate the in-viewer loading UI. The picture is already a
                // texture, so only the bar phase and the DirectStorage lines
                // change; that keeps the overlay cheap while a replacement
                // world loads beside it.
                if world_loading_active {
                    if let Some(overlay) = world_loading_overlay.as_mut() {
                        overlay.phase = (overlay.phase + 0.10) % std::f32::consts::TAU;
                        overlay.direct_storage =
                            crate::direct_storage_readout::state_line(crate::direct_storage_readout::stats());
                        overlay.totals = world_loading_totals();
                        if let Some(graph) =
                            world_loading_sampler.poll(std::time::Duration::from_millis(500))
                        {
                            overlay.graph = graph;
                        }
                    }
                }
                let minimized = !should_render_window(window.is_minimized());
                if let Some(interval) = background_poll_interval(
                    window_focused,
                    minimized,
                    settings.background_activity,
                ) {
                    let now = Instant::now();
                    let deadline = next_background_tick.get_or_insert(now);
                    if now >= *deadline {
                        if !minimized {
                            window.request_redraw();
                        }
                        *deadline = now + interval;
                    }
                    target.set_control_flow(winit::event_loop::ControlFlow::WaitUntil(*deadline));
                } else {
                    next_background_tick = None;
                    target.set_control_flow(winit::event_loop::ControlFlow::Wait);
                    window.request_redraw();
                }
            }
            _ => {}
        })
        .map(|_| {
            if handoff_completed.load(std::sync::atomic::Ordering::SeqCst) {
                RunExit::HandoffComplete
            } else {
                RunExit::CloseHost
            }
        })
        .map_err(|e| e.to_string())
}
/// Render one frame without a window. Useful for validation on headless systems.
/// Read a rendered target back to CPU bytes, one `RGBA` word per pixel.
///
/// The preview path needs the pixels themselves to answer questions that a
/// screenshot cannot: whether a pass changed anything, and by how much.
fn read_target_pixels(
    renderer: &Renderer,
    target: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    let row = width * 4;
    let buffer = crate::mem_stats::TrackedGpuBuffer::new(
        renderer.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (row as u64) * (height as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        }),
        crate::mem_stats::Category::Other,
    );
    let mut e = renderer.device.create_command_encoder(&Default::default());
    e.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: target,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    renderer.queue.submit(Some(e.finish()));
    let (tx, rx) = std::sync::mpsc::channel();
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        if tx.send(r).is_err() {
            eprintln!("[GPU] readback result receiver disconnected before mapping completed");
        }
    });
    if let Err(error) = renderer.device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    }) {
        // Device loss during readback: return an error instead of panicking,
        // since the mapping below cannot succeed anyway.
        eprintln!("[GPU] readback poll failed: {error}");
        return Err("device lost during readback".to_string());
    }
    rx.recv()
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    let bytes = buffer
        .slice(..)
        .get_mapped_range()
        .expect("mapped buffer range")
        .to_vec();
    Ok(bytes)
}

pub fn preview(
    mut t: Terrain,
    path: &std::path::Path,
    camera: Option<[f32; 5]>,
) -> Result<(), String> {
    let mut instance = make_instance();
    let mut adapter_result = pollster::block_on(adapter(&instance, None));
    if let Err(error) = &adapter_result {
        if std::env::var_os("WGPU_BACKEND").is_none() {
            eprintln!(
                "Perfect World Explorer preview: no D3D12 adapter ({error}); falling back to all backends"
            );
            instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::all(),
                ..wgpu::InstanceDescriptor::new_without_display_handle()
            });
            adapter_result = pollster::block_on(adapter(&instance, None));
        }
    }
    let (_adapter, device, queue) = adapter_result?;
    let mut cam = if let Some([x, y, z, yaw, pitch]) = camera {
        if ![x, y, z, yaw, pitch].iter().all(|x| x.is_finite()) {
            return Err("non-finite camera".into());
        }
        Camera {
            pos: Vec3::new(x, y, z),
            yaw,
            pitch,
            far: 16000.,
            time_of_day: 12.,
            water_reflections: true,
            world_effects: true,
            effect_distance: 0.,
            show_all_effects: false,
            atmospheric_fog: false,
            celestial_discs: false,
            celestial_brightness: 1.,
            ignore_celestial_flags: false,
            weather_override: crate::client_weather::WeatherOverride::Auto,
            sky_override: crate::sky_transition::SkyOverride::Auto,
            cloud_detail: true,
            bloom: false,
            sharpen: false,
            auto_pbr: false,
            auto_pbr_intensity: 0.80,
            auto_pbr_relief: 0.72,
            auto_pbr_specular: 0.75,
            auto_pbr_wetness: 0.65,
            auto_pbr_terrain_relief: 1.0,
            auto_pbr_contact_ao: true,
            auto_pbr_debug: 0,
            bloom_strength: 1.,
            bloom_mode: 0,
            bloom_tint: 0xffffffff,
            bloom_brightness_fade: 0.,
            bloom_opacity_fade: 0.,
            client_gamma: false,
            gamma_setting: 41.,
            underwater_depth: 0.,
            underwater_fog: Default::default(),
            air_fog: Default::default(),
            terrain_lightmaps: true,
            terrain_day_night: 0.,
            model_backface_culling: true,
            tree_wind_strength: 0.2,
            client_tree_wind_preview: false,
            grass_wind_enabled: false,
            grass_wind_amplitude: 1.,
            regional_tree_lighting: false,
            grass_distance_fade: true,
            area_grass_lightmaps: true,
            regional_light: None,
            logic_delta_ms: 0,
        }
    } else {
        Camera::new(&t)
    };
    cam.underwater_depth = water_depth(&t.water, cam.pos);
    if std::env::var_os("PW_TEST_NO_LIGHTMAPS").is_some() {
        cam.terrain_lightmaps = false;
    }
    cam.bloom = std::env::var_os("PW_PREVIEW_BLOOM").is_some();
    cam.bloom_tint = std::env::var("PW_PREVIEW_BLOOM_TINT")
        .ok()
        .and_then(|s| u32::from_str_radix(s.trim_start_matches("0x"), 16).ok())
        .unwrap_or(0xffffffff);
    cam.bloom_brightness_fade = std::env::var("PW_PREVIEW_BLOOM_BRIGHTNESS_FADE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.);
    cam.bloom_opacity_fade = std::env::var("PW_PREVIEW_BLOOM_OPACITY_FADE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.);
    cam.bloom_mode = std::env::var("PW_PREVIEW_BLOOM_MODE")
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|m| matches!(m, 4 | 5))
        .unwrap_or(0);
    cam.bloom_strength = std::env::var("PW_PREVIEW_BLOOM_STRENGTH")
        .ok()
        .and_then(|x| x.parse::<f32>().ok())
        .unwrap_or(1.)
        .clamp(0., 4.);
    if std::env::var_os("PW_PREVIEW_NO_REFLECTION").is_some() {
        cam.water_reflections = false;
    }
    if let Ok(hour) = std::env::var("PW_PREVIEW_HOUR") {
        if let Ok(h) = hour.parse::<f32>() {
            cam.time_of_day = h.clamp(0., 24.);
        }
    }
    cam.underwater_fog = t
        .environments
        .underwater(cam.pos.to_array(), cam.time_of_day);
    let mut residency = crate::terrain_residency::Residency::default();
    let mesh = build(
        &mut t,
        cam.pos.x,
        cam.pos.z,
        DetailSettings::default(),
        &mut residency,
        false,
        0,
        // The preview renders one frame of the local window; it never runs the
        // whole-world preload, so the scenery half stays in the mesh.
        false,
        0,
        &[],
    )?;
    let (width, height) = (960u32, 720u32);
    let fmt = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = Renderer::new(
        std::sync::Arc::new(device),
        std::sync::Arc::new(queue),
        fmt,
        width,
        height,
        mesh,
        &mut t,
        false,
        None,
    )?;
    if std::env::var_os("PW_PREVIEW_WORLD_TEST").is_some() {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let root = t.element.clone();
        let ornaments = t.objects.ornaments.clone();
        std::thread::spawn(move || {
            crate::world_objects::build(
                root,
                ornaments,
                tx,
                Arc::new(std::sync::atomic::AtomicBool::new(false)),
            )
        });
        for msg in rx {
            match msg {
                crate::world_objects::Message::Page(page) => {
                    eprintln!(
                        "Preview uploaded world chunk: {} vertices",
                        page.vertices.len()
                    );
                    let uploaded = crate::world_objects::GpuPage::upload_world(
                        &renderer.device,
                        &renderer.queue,
                        &renderer.shared.layout,
                        &renderer.shared.sampler,
                        &renderer.uniform,
                        &renderer.reflected_uniform,
                        &renderer.world_pages,
                        page,
                    );
                    renderer.world_pages.push(uploaded);
                }
                crate::world_objects::Message::CacheInvalid => {
                    renderer.world_pages.clear();
                }
                crate::world_objects::Message::Done {
                    processed,
                    skipped,
                    stats,
                    world_draw_cmds,
                } => {
                    for page in &mut renderer.world_pages {
                        page.release_cpu_sources();
                    }
                    eprintln!(
                        "Preview world preload: {processed} objects, {skipped} fallback meshes, {} pages, peak residency {} MiB / {} MiB budget, {} evictions, {} unavailable scenery models{}",
                        stats.pages,
                        stats.residency.peak_resident_bytes >> 20,
                        stats.residency.budget_bytes >> 20,
                        stats.residency.evictions,
                        stats.unavailable_models.len(),
                        if stats.unavailable_examples.is_empty() {
                            String::new()
                        } else {
                            format!(": {}", stats.unavailable_examples.join("; "))
                        }
                    );
                    renderer.world_draw_cmds = world_draw_cmds;
                    for page in &mut renderer.world_pages {
                        page.release_cpu_ranges();
                    }
                    renderer.local_pages.clear();
                    renderer.local_pages.shrink_to_fit();
                    renderer.local_page_keys.clear();
                    renderer.world_done = true;
                    break;
                }
                crate::world_objects::Message::Error(e) => return Err(e),
            }
        }
    }
    let alternate_format = [fmt.remove_srgb_suffix()];
    let target = crate::mem_stats::TrackedGpuTexture::estimated(
        renderer.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("headless world image"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: fmt,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: if fmt.is_srgb() {
                &alternate_format
            } else {
                &[]
            },
        }),
        crate::mem_stats::Category::RenderTarget,
    );
    // An A/B of the world-effect pass, so "no effects" can be answered rather
    // than argued. The same camera and the same frame are rendered twice, the
    // only difference being the map's own effect roots, and the two images are
    // compared. If nothing differs, the pass is not reaching this target; if it
    // differs, the effects are on screen and any remaining "I do not see them"
    // is about what was authored where, not about the draw.
    if std::env::var_os("PW_PREVIEW_EFFECT_AB").is_some() {
        // Render the same camera twice, the only difference being the map's own
        // effect roots, and compare. If the images match, the pass is not
        // reaching this target at all; if they differ, the effects are on screen
        // and what remains is a question of what was authored where.
        cam.world_effects = true;
        let draw = |r: &mut Renderer, cam: &Camera| {
            let view = target.create_view(&Default::default());
            let raw = target.create_view(&wgpu::TextureViewDescriptor {
                format: Some(fmt.remove_srgb_suffix()),
                usage: None,
                ..Default::default()
            });
            let matrix = cam.matrix(width, height, cam.far);
            r.render(
                &view,
                &raw,
                matrix,
                matrix.inverse(),
                cam,
                width,
                height,
                None,
                false,
            );
        };
        // Drain the one-root-per-frame queue first: an effect still waiting for
        // its player must not be mistaken for one that never drew.
        for _ in 0..60 {
            draw(&mut renderer, &cam);
        }
        let report = renderer
            .models
            .as_ref()
            .map(|m| {
                let g = m.gfx_status();
                format!(
                    "{} roots playing, {} quads, {} loaded, {} pending, {} failed",
                    g.players,
                    m.effect_quad_count(),
                    g.live,
                    g.pending,
                    g.failures
                )
            })
            .unwrap_or_else(|| "no world".into());
        let on = read_target_pixels(&renderer, &target, width, height)
            .map_err(|error| format!("effect A/B enabled readback failed: {error}"))?;
        cam.world_effects = false;
        draw(&mut renderer, &cam);
        let off = read_target_pixels(&renderer, &target, width, height)
            .map_err(|error| format!("effect A/B disabled readback failed: {error}"))?;
        cam.world_effects = true;
        let differing = on
            .chunks_exact(4)
            .zip(off.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count();
        eprintln!(
            "Effect A/B: {differing} of {} pixels differ between effects on and off ({report})",
            on.len() / 4
        );
    }
    let matrix = cam.matrix(width, height, cam.far);
    renderer.render(
        &target.create_view(&Default::default()),
        &target.create_view(&wgpu::TextureViewDescriptor {
            format: Some(fmt.remove_srgb_suffix()),
            usage: None,
            ..Default::default()
        }),
        matrix,
        matrix.inverse(),
        &cam,
        width,
        height,
        None,
        false,
    );
    if std::env::var_os("PW_PREVIEW_MINIMAP").is_some() {
        let d = tracked_depth(&renderer.device, width, height);
        renderer.render_minimap(
            &target.create_view(&Default::default()),
            &d.create_view(&Default::default()),
            &cam,
            256.,
            false,
        );
    }
    let row = width * 4;
    let buffer = crate::mem_stats::TrackedGpuBuffer::new(
        renderer.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("image readback"),
            size: (row * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        }),
        crate::mem_stats::Category::Other,
    );
    let mut e = renderer.device.create_command_encoder(&Default::default());
    e.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &target,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    renderer.queue.submit(Some(e.finish()));
    let (tx, rx) = std::sync::mpsc::channel();
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        if tx.send(r).is_err() {
            eprintln!("[GPU] readback result receiver disconnected before mapping completed");
        }
    });
    if let Err(error) = renderer.device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    }) {
        // Device loss during readback: return an error instead of panicking,
        // since the mapping below cannot succeed anyway.
        eprintln!("[GPU] readback poll failed: {error}");
        return Err("device lost during readback".to_string());
    }
    rx.recv()
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    let bytes = buffer
        .slice(..)
        .get_mapped_range()
        .expect("mapped buffer range");
    let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut out = encoder.write_header().map_err(|e| e.to_string())?;
    out.write_image_data(&bytes).map_err(|e| e.to_string())?;
    out.finish().map_err(|e| e.to_string())?;
    drop(bytes);
    buffer.unmap();
    Ok(())
}

#[cfg(test)]
mod raywatcher_water_surface_selection_tests {
    use super::*;

    #[test]
    fn camera_containing_large_water_plane_survives_the_sixteen_plane_cap() {
        let camera = Vec3::new(0.0, -12.0, 0.0);
        let mut surfaces: Vec<crate::modules::raywatcher::harvest::WaterSurface> = (0..16)
            .map(|i| {
                let x = 10.0 + i as f32 * 3.0;
                crate::modules::raywatcher::harvest::WaterSurface {
                    bounds: [x, x + 1.0, -1.0, 1.0],
                    height: 0.0,
                }
            })
            .collect();
        // This lake contains the camera but has a distant rectangle centre.
        // Centre-distance sorting placed all 16 small patches ahead of it.
        let camera_lake = crate::modules::raywatcher::harvest::WaterSurface {
            bounds: [-2_000.0, 50.0, -50.0, 50.0],
            height: 0.0,
        };
        surfaces.push(camera_lake);

        prioritize_raywatcher_water_surfaces(&mut surfaces, camera);

        assert_eq!(surfaces.len(), 16);
        assert!(
            surfaces
                .iter()
                .any(|surface| surface.bounds == camera_lake.bounds),
            "the water plane under the camera must be available to the G-buffer classifier"
        );
    }
}

#[cfg(test)]
mod water_batch_tests {
    use super::*;
    fn batch(bounds: [f32; 4], height: f32) -> WaterBatch {
        WaterBatch {
            simple: false,
            start: 0,
            end: 6,
            height,
            bounds,
        }
    }
    #[test]
    fn viewer_input_requires_focus_and_no_blocking_ui() {
        assert!(normal_input_allowed(true, false, false));
        assert!(!normal_input_allowed(false, false, false));
        assert!(!normal_input_allowed(true, true, false));
        assert!(!normal_input_allowed(true, false, true));
        assert!(camera_motion_allowed(true, true, false, false));
        assert!(!camera_motion_allowed(false, true, false, false));
        assert!(!camera_motion_allowed(true, false, false, false));
        assert!(!camera_motion_allowed(true, true, true, false));
        assert!(!camera_motion_allowed(true, true, false, true));
    }

    #[test]
    fn escape_navigates_menu_pages() {
        assert_eq!(MenuPage::Closed.escape(), MenuPage::Main);
        assert_eq!(MenuPage::Settings.escape(), MenuPage::Main);
        assert_eq!(MenuPage::Main.escape(), MenuPage::Closed);
    }

    #[test]
    fn right_click_opens_main_menu_from_camera_capture_and_goes_back_in_menus() {
        assert_eq!(MenuPage::Closed.right_click(true), MenuPage::Main);
        assert_eq!(MenuPage::Settings.right_click(false), MenuPage::Main);
        assert_eq!(MenuPage::Teleports.right_click(false), MenuPage::Main);
        assert_eq!(MenuPage::Main.right_click(false), MenuPage::Closed);
        assert_eq!(MenuPage::Closed.right_click(false), MenuPage::Closed);
        assert_eq!(MenuPage::WorldMap.right_click(false), MenuPage::Closed);
    }

    #[test]
    fn raywatcher_failed_initialization_stays_suppressed_until_backend_changes() {
        assert!(raywatcher_gpu_retry_suppressed(true, true, true));
        assert!(raywatcher_gpu_retry_suppressed(true, false, false));
        assert!(!raywatcher_gpu_retry_suppressed(true, true, false));
        assert!(!raywatcher_gpu_retry_suppressed(false, true, true));
    }
    #[test]
    fn north_camera_east_is_right_and_turning_left_points_west() {
        // Real client targets: Raging Tide has greater X than Archosaur.
        let pos = Vec3::new(1470.490, 219.608, 1180.864);
        let yaw = std::f32::consts::PI;
        let direction = |yaw: f32| Vec3::new(yaw.sin(), 0., -yaw.cos());
        let matrix = |yaw: f32| {
            Mat4::from_scale(Vec3::new(-1., 1., 1.))
                * ::glam::camera::rh::proj::directx::perspective(70f32.to_radians(), 1., 32000., 1.)
                * ::glam::camera::rh::view::look_to_mat4(pos, direction(yaw), Vec3::Y)
        };
        let north = pos + Vec3::Z * 100.;
        let east = north + Vec3::X * 30.;
        assert!(matrix(yaw).project_point3(east).x > matrix(yaw).project_point3(north).x);
        let left = direction(yaw + 0.25);
        let right = direction(yaw - 0.25);
        assert!(left.x < 0. && right.x > 0.);
        let screen = |d: Vec3| egui::vec2(d.x, -d.z);
        assert!(screen(left).x < 0. && screen(right).x > 0.);
        let strafe = Vec3::new(-yaw.cos(), 0., -yaw.sin());
        assert!(strafe.x > 0.);
    }
    #[test]
    fn wheel_zoom_keeps_cursor_world_point_stationary() {
        let offset = egui::vec2(90., 210.);
        let cursor = egui::vec2(140., 110.);
        // local image point is the cursor position plus the current offset.
        let local = offset + cursor;
        let scale = 1.5;
        let new = anchored_zoom_offset(offset, local, scale);
        assert!(((local * scale - new) - cursor).length() < 1e-5);
        let restored = anchored_zoom_offset(new, local * scale, 1. / scale);
        assert!((restored - offset).length() < 1e-4);
    }
    #[test]
    fn minimap_directx_orthographic_preserves_depth_order() {
        // The minimap switched from glam's `orthographic_rh` (GL convention,
        // z in [-1, 1]) to `directx::orthographic` (z in [0, 1]) while every
        // pipeline that consumes it keeps `depth_compare: Greater`. Both
        // variants are passed the same reversed near/far pair (20000, 1), so
        // the only thing that must hold is that the two matrices order the
        // same view points identically: an affine remap z_new = a * z_old + b
        // with a > 0 preserves Greater, and Greater is what makes the reversed
        // projection pick the nearer surface.
        let range = 256.0;
        let eye = Vec3::new(120., 10000., -70.);
        let view = ::glam::camera::rh::view::look_to_mat4(eye, Vec3::NEG_Y, Vec3::Z);
        let legacy = ::glam::camera::rh::proj::opengl::orthographic(
            range, -range, -range, range, 20000., 1.,
        ) * view;
        let directx = ::glam::camera::rh::proj::directx::orthographic(
            range, -range, -range, range, 20000., 1.,
        ) * view;
        let sample = [
            Vec3::new(eye.x + 30., 20., eye.z + 10.),
            Vec3::new(eye.x - 30., 100., eye.z - 10.),
            Vec3::new(eye.x + 60., 60., eye.z + 50.),
            Vec3::new(eye.x, 150., eye.z),
        ];
        let ndc = |m: Mat4, p: Vec3| {
            let clip = m * Vec4::new(p.x, p.y, p.z, 1.0);
            (clip.x / clip.w, clip.y / clip.w, clip.z / clip.w)
        };
        for (a, b) in sample.iter().zip(sample.iter().skip(1)) {
            let za = ndc(legacy, *a).2;
            let zb = ndc(legacy, *b).2;
            let wa = ndc(directx, *a).2;
            let wb = ndc(directx, *b).2;
            // Same ordering under both conventions, and the DX variant stays
            // inside the [0, 1] clip window the Greater comparison expects.
            assert_eq!(
                za.total_cmp(&zb),
                wa.total_cmp(&wb),
                "minimap projection must not reorder depths under Greater"
            );
            assert!(
                wa >= 0. && wa <= 1. && wb >= 0. && wb <= 1.,
                "minimap clip window shifted out of [0, 1]"
            );
        }
    }

    #[test]
    fn projection_mirroring_preserves_reversed_depth() {
        let normal =
            ::glam::camera::rh::proj::directx::perspective(70f32.to_radians(), 1., 32000., 1.);
        let mirrored = Mat4::from_scale(Vec3::new(-1., 1., 1.)) * normal;
        for p in [Vec3::new(1., 2., -20.), Vec3::new(-3., 0., -1000.)] {
            let a = normal.project_point3(p);
            let b = mirrored.project_point3(p);
            assert!(
                (a.x + b.x).abs() < 1e-6 && (a.y - b.y).abs() < 1e-6 && (a.z - b.z).abs() < 1e-6
            );
        }
    }
    #[test]
    fn minimap_is_north_up_and_east_right() {
        let m = minimap_matrix(120., -70., 256.);
        let center = m.project_point3(Vec3::new(120., 0., -70.));
        let east = m.project_point3(Vec3::new(220., 0., -70.));
        let north = m.project_point3(Vec3::new(120., 0., 30.));
        assert!(center.x.abs() < 0.0001 && center.y.abs() < 0.0001);
        assert!(east.x > center.x && north.y > center.y);
    }
    #[test]
    fn full_map_projection_agrees_with_client_tile_coordinates() {
        let width = 8192.;
        let height = 11264.;
        let m = ::glam::camera::rh::proj::directx::orthographic(
            width * 0.5,
            -width * 0.5,
            -height * 0.5,
            height * 0.5,
            20000.,
            1.,
        ) * ::glam::camera::rh::view::look_to_mat4(
            Vec3::new(0., 10000., 0.),
            Vec3::NEG_Y,
            Vec3::Z,
        );
        let nav = crate::navigation::MapSpace {
            width: 4096,
            height: 5632,
            spacing: 2.,
            heights: vec![0.; 4].into(),
        };
        for (x, z) in [
            (-2825.774, 3092.210),
            (1470.490, 1180.864),
            (2681.930, -4268.359),
        ] {
            let clip = m.project_point3(Vec3::new(x, 0., z));
            let uv = nav.to_uv(x, z);
            assert!((clip.x * 0.5 + 0.5 - uv[0]).abs() < 0.00001);
            assert!((0.5 - clip.y * 0.5 - uv[1]).abs() < 0.00001);
        }
    }
    #[test]
    fn reversed_depth_keeps_far_surface_precision() {
        let projection =
            ::glam::camera::rh::proj::directx::perspective(70f32.to_radians(), 1., 32000., 1.);
        let depth = |z: f32| projection.project_point3(Vec3::new(0., 0., -z)).z;
        assert!((depth(1.) - 1.).abs() < 1e-6);
        assert!(depth(32000.).abs() < 1e-6);
        assert!(depth(5000.) > depth(5000.01));
        let forward =
            ::glam::camera::rh::proj::directx::perspective(70f32.to_radians(), 1., 1., 32000.);
        let d = |z: f32| forward.project_point3(Vec3::new(0., 0., -z)).z;
        assert!(
            (0..1000).any(|i| {
                let z = 5000. + i as f32 * 0.01;
                d(z) == d(z + 0.01) && depth(z) > depth(z + 0.01)
            }),
            "reversed depth should distinguish surfaces lost to forward depth precision"
        );
    }
    #[test]
    fn conservative_water_frustum() {
        let m = ::glam::camera::rh::proj::directx::perspective(70f32.to_radians(), 1., 1., 100.)
            * ::glam::camera::rh::view::look_to_mat4(
                Vec3::new(0., 10., 0.),
                Vec3::new(0., -0.3, -1.).normalize(),
                Vec3::Y,
            );
        assert!(batch([-3., 3., -30., -10.], 0.).visible(m));
        assert!(!batch([500., 510., -30., -10.], 0.).visible(m));
        assert!(!batch([-3., 3., 10., 20.], 0.).visible(m));
    }
    #[test]
    fn distance_to_nearest_surface_point() {
        assert_eq!(
            batch([-2., 2., -3., 3.], 4.).distance_squared(Vec3::new(5., 4., 0.)),
            9.
        );
    }
}

#[cfg(test)]
mod frame_snapshot_tests {
    use super::*;

    fn source() -> &'static str {
        include_str!("gpu.rs")
    }
    fn function(name: &str, src: &str) -> String {
        let start = src
            .find(&format!("fn {name}("))
            .unwrap_or_else(|| panic!("missing {name}"));
        let tail = &src[start..];
        // The next top-level `fn` at four-space indentation ends this method.
        let end = tail[4..]
            .find("\n    fn ")
            .map(|i| i + 4)
            .unwrap_or(tail.len());
        tail[..end].to_string()
    }

    #[test]
    fn fog_depth_probe_reports_camera_space_window_depth_and_fog_factor() {
        let eye = Vec3::new(0., 100., 0.);
        let matrix = Mat4::from_scale(Vec3::new(-1., 1., 1.))
            * ::glam::camera::rh::proj::directx::perspective(
                CAMERA_FOV_Y_RADIANS,
                16. / 9.,
                16000.,
                CAMERA_NEAR,
            )
            * ::glam::camera::rh::view::look_to_mat4(eye, Vec3::NEG_Z, Vec3::Y);
        let probe = fog_depth_probe(
            matrix,
            [-100., 100., -100., -500.],
            eye.to_array(),
            eye.y,
            [50., 100., 1., 0.],
        );
        assert!(probe.camera_xz_depth.abs() < 0.01);
        assert!((probe.window_center_depth - 300.).abs() < 0.1);
        assert!(probe.min_depth < probe.window_center_depth);
        assert!(probe.max_depth > probe.window_center_depth);
        assert_eq!(probe.min_factor, 0.);
        assert_eq!(probe.max_factor, 1.);
    }

    #[test]
    fn one_snapshot_is_computed_per_frame_and_secondary_views_reuse_it() {
        let src = source();
        let render = function("render", src);
        assert_eq!(
            render.matches("self.begin_frame(camera, w, h)").count(),
            1,
            "render must sample time and publish lights exactly once"
        );
        let minimap = function("render_minimap", src);
        assert!(minimap.contains("let frame = self.frame;"));
        assert!(minimap.contains("frame.uniform("));
        assert!(
            !minimap.contains("self.started.elapsed()"),
            "minimap must not resample wall time"
        );
        assert!(
            !minimap.contains("begin_frame("),
            "minimap must not advance the frame"
        );
        assert!(
            !minimap.contains("draw_models("),
            "minimap must not consume a second model/light publication"
        );
        assert!(src.contains("if !allows_class_with_context(view, ModelClass::EcModel, context)"));
        assert!(
            src.contains("page.draw_selected(&mut p, reflected, pass_kind)"),
            "local pages must use the data-driven pass gate"
        );
        assert!(
            src.contains("GpuPage::world_view_slot(pass_kind)"),
            "whole-world pages must pick their command list from the pass"
        );
    }

    #[test]
    fn every_secondary_view_gets_zero_logic_delta_and_the_same_elapsed() {
        let mut frame = FrameSnapshot::default();
        frame.elapsed = 12.5;
        frame.time_advances = 1;
        frame.light_publications = 1;
        for pass in Pass::ALL {
            let view = frame.secondary(pass);
            assert_eq!(view.elapsed, 12.5);
            assert_eq!(view.logic_delta_ms, 0);
            assert!(!view.advances_time);
            assert!(!view.consumes_light_publications);
        }
        assert_eq!(frame.time_advances, 1);
        assert_eq!(frame.light_publications, 1);
    }

    #[test]
    fn pass_kinds_are_submitted_from_production_call_sites() {
        let src = source();
        for needle in [
            "            main_pass,\n            ViewRuns::Main,\n",
            "                    Pass::Refraction,\n                    ViewRuns::Water,",
            "                Pass::Reflection,\n                ViewRuns::Reflected,",
            "                Pass::Minimap\n            },\n            view_runs,",
            "&normal, camera, Pass::Main, true);",
            "                        &above,\n                        camera,\n                        Pass::Refraction,",
            "                &reflected,\n                camera,\n                Pass::Reflection,",
        ] {
            assert!(src.contains(needle), "missing production wiring: {needle}");
        }
    }

    #[test]
    fn native_water_refraction_is_not_distance_gated() {
        let src = source();
        // A main-view copy is not a substitute for the plane-specific
        // above/below-water sky and fog setup. Keep this regression pinned to
        // the production loop so a distance shortcut cannot silently return.
        assert!(!src.contains(concat!("WATER_REFRACTION_", "NEAR_DISTANCE")));
        assert!(!src.contains(concat!("main_scene_", "refraction_ready")));
        assert_eq!(
            src.matches(concat!(
                "self.queue_water_main_runs(matrix, (w, h), ",
                "refraction_scissor, batch_idx, &mut re);"
            ))
            .count(),
            1
        );
        assert!(src.contains(concat!("if camera.pos.y ", "> plane {")));
    }

    /// The `.sdr.` water/lava curtains (kind 2.02/2.12, the downward-scroll
    /// scripts) draw in their own blended pass: `fs` drops their fragments,
    /// `fs_sdr` keeps only theirs and returns the client's surface alpha
    /// `texture.a * diffuse.a` (bmd_baked.rs: `0x7a9785` `ALPHAOP(4)` =
    /// `MODULATE`) through `SRCALPHA`/`INVSRCALPHA`. Before the split the
    /// shared alpha-test cutout drew the sheets opaque — the reported
    /// "waterfalls are a white plain texture with no transparency". The
    /// wiring is source-pinned because the second entry point and the blend
    /// state are what carry the law.
    #[test]
    fn sdr_water_curtains_draw_in_their_own_blended_pass() {
        assert!(SHADER.contains("fn sdr_blend_band(kind:f32)->bool"));
        assert!(SHADER.contains("@fragment fn fs_sdr("));
        // `fs` drops the band, `fs_sdr` keeps only it.
        assert!(SHADER.contains("if sdr_blend_band(i.kind) { discard; } return fs_body"));
        assert!(SHADER.contains("if !sdr_blend_band(i.kind) { discard; } return fs_body"));
        // The surface alpha: the texture's own alpha times the mesh-opacity
        // byte the vertex diffuse word carries (`mesh+0x2cc << 24`, `0xff`
        // unless a mesh declares opacity).
        assert!(SHADER.contains("select(1.,raw_tex.a*i.opacity,sdr_blend_band(i.kind))"));
        // The band must skip the alpha-test cutout that keeps the rest of the
        // baked world opaque.
        assert!(SHADER.contains("!sdr_blend_band(i.kind) && ((i.kind>1.5 && i.kind<2.5)"));
        let src = source();
        assert!(src.contains("entry_point: Some(\"fs_sdr\")"));
        assert!(src.contains("p.set_pipeline(&self.shared.sdr_blend_pipeline);"));
    }
}

#[cfg(test)]
mod slider_mark_tests {
    use super::*;

    #[test]
    fn a_logarithmic_default_sits_where_egui_puts_it() {
        // The time-pass speed slider: 0.1..=600x with a 1.0 default. A linear
        // fraction put the tick at 0.0015 of the track, which is the reported
        // "the default marker is set to 0.1".
        let t = slider_mark_fraction(1.0, 0.1, 600.0, true);
        assert!((t - 0.2647).abs() < 5e-3, "{t}");
        assert!(
            (0.2..0.35).contains(&t),
            "the mark belongs near the left third, not on the edge: {t}"
        );
        // The linear reading of the same numbers is the bug.
        assert!(slider_mark_fraction(1.0, 0.1, 600.0, false) < 0.01);
        // Flight speed: 10..=3000 with a 60 default.
        let flight = slider_mark_fraction(60., 10., 3000., true);
        assert!((flight - 0.3141).abs() < 5e-3, "{flight}");
    }

    #[test]
    fn the_ends_of_the_track_are_exact_in_both_mappings() {
        for logarithmic in [false, true] {
            assert_eq!(slider_mark_fraction(0.1, 0.1, 600.0, logarithmic), 0.);
            assert_eq!(slider_mark_fraction(600.0, 0.1, 600.0, logarithmic), 1.);
        }
    }

    #[test]
    fn a_degenerate_range_never_produces_a_nan_position() {
        for (default, min, max) in [
            (1.0, 1.0, 1.0),
            (1.0, 4.0, 4.0),
            (f32::NAN, 0.1, 600.0),
            (1.0, 0.1, f32::INFINITY),
            (0.0, 0.1, 600.0),
        ] {
            let t = slider_mark_fraction(default, min, max, true);
            assert!(t.is_finite() && (0.0..=1.0).contains(&t), "{t}");
        }
    }
}

#[cfg(test)]
mod world_stream_tests {
    use super::*;

    #[test]
    fn production_world_shader_with_pbr_atlas_validates() {
        let src = crate::auto_pbr::compose(SHADER);
        let module = naga::front::wgsl::parse_str(&src).expect("production world WGSL parses");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("production world WGSL validates");
    }

    fn page(used_height: usize, vertices: usize, indices: usize) -> crate::world_objects::Page {
        crate::world_objects::Page {
            shared_atlas: None,
            vertices: (0..vertices)
                .map(|i| Vertex {
                    pos: [i as f32, 0., 0.],
                    normal: [0., 1., 0.],
                    uv: [0.; 2],
                    color: [0.; 4],
                    kind: 2.,
                    diffuse: 0xffff_ffff,
                    night_diffuse: 0xffff_ffff,
                })
                .collect(),
            indices: (0..indices as u32).collect(),
            atlas: vec![0; crate::world_objects::SIDE * used_height * 4],
            pbr_atlas: Vec::new(),
            pbr_mips: Vec::new(),
            compressed_atlas: None,
            processed: 0,
            used_height,
            mips: Vec::new(),
            placements: Vec::new(),
            bounds: Vec::new(),
            page_min: [0.; 3],
            page_max: [1.; 3],
            page_has_sdr: false,
            rt_triangles: None,
            narrow_indices: None,
        }
    }

    #[test]
    fn unchanged_page_sources_skip_packing_on_the_next_window_update() {
        let first_sources = [0x11u64, 0x22, 0x33];
        let uploaded_gpu_keys = [(0x11, 0xa1), (0x22, 0xa2), (0x33, 0xa3)];
        let second_sources = [0x11u64, 0x22, 0x44];

        let matched = match_local_page_cache(&second_sources, &uploaded_gpu_keys);
        assert_eq!(matched, [Some(0xa1), Some(0xa2), None]);
        let packer_calls = matched.iter().filter(|entry| entry.is_none()).count();
        assert_eq!(packer_calls, 1);

        let unchanged = match_local_page_cache(&first_sources, &uploaded_gpu_keys);
        assert_eq!(unchanged, [Some(0xa1), Some(0xa2), Some(0xa3)]);
        let second_update_packer_calls = unchanged.iter().filter(|entry| entry.is_none()).count();
        assert_eq!(second_update_packer_calls, 0);
    }

    /// The renderer keeps a streamed scenery page only when its signature is
    /// unchanged, so the signature must move with the page's textures, its
    /// geometry size and its frozen submission metadata.
    #[test]
    fn a_page_signature_separates_layout_and_geometry() {
        let slot = crate::texture_atlas::Slot {
            x: 128,
            y: 0,
            w: 256,
            h: 256,
        };
        let mut layout = crate::texture_atlas::LayoutKey::new();
        layout.slot("textures/物件/石头.dds", slot);
        let textures = vec![("textures/物件/石头.dds".to_string(), layout.value())];
        let base = page(256, 4, 6);
        let key = local_page_key(&base, &textures);
        assert_eq!(key, local_page_key(&base, &textures), "stable for one page");

        // A rectangle that moved, a second texture, another page height.
        let moved = crate::texture_atlas::Slot { x: 0, ..slot };
        let mut other_layout = crate::texture_atlas::LayoutKey::new();
        other_layout.slot("textures/物件/石头.dds", moved);
        let other = vec![("textures/物件/石头.dds".to_string(), other_layout.value())];
        assert_ne!(key, local_page_key(&base, &other));
        assert_ne!(key, local_page_key(&base, &textures[..0]));
        assert_ne!(key, local_page_key(&page(512, 4, 6), &textures));
        assert_ne!(key, local_page_key(&page(256, 5, 6), &textures));
        assert_ne!(key, local_page_key(&page(256, 4, 7), &textures));

        // Two textures swapped in packing order are two different pages.
        let mut first = crate::texture_atlas::LayoutKey::new();
        first.slot("a", slot);
        let mut second = crate::texture_atlas::LayoutKey::new();
        second.slot("b", moved);
        let a = ("a".to_string(), first.value());
        let b = ("b".to_string(), second.value());
        let ab = vec![a.clone(), b.clone()];
        let ba = vec![b, a];
        assert_ne!(
            local_page_key(&base, &ab),
            local_page_key(&base, &ba),
            "the signature covers the sorted texture list, so a page cannot be reused"
        );
    }

    /// The geometry buffers are allocated to a power of two so a window that
    /// grows by a block does not force a reallocation, and never below the
    /// four-byte alignment `write_buffer` requires.
    #[test]
    fn world_buffers_are_sized_for_growth_and_alignment() {
        assert_eq!(world_buffer_capacity(0, 32), 4);
        assert_eq!(world_buffer_capacity(1, 32), 32);
        assert_eq!(world_buffer_capacity(1000, 32), 32_768);
        assert_eq!(world_buffer_capacity(32_769, 32), 2_097_152);
        assert_eq!(world_buffer_capacity(1, 4), 4);
    }
}

/// The per-second `TimingFrame` line is only worth having if the average it
/// prints is the average of the frames it saw and if a quiet second is dropped
/// from the next one. A budget that kept accumulating after a report would make
/// every later average drift upward, and one that divided by a stale frame count
/// would understate a hitch.
mod frame_budget_tests {
    use super::*;
    use std::time::Duration;

    fn sample(visibility: f64, main: f64) -> [f64; STAGE_COUNT] {
        let mut sample = [0.; STAGE_COUNT];
        sample[STAGE_VISIBILITY] = visibility;
        sample[STAGE_OPAQUE] = main;
        sample
    }

    #[test]
    fn a_second_of_frames_averages_per_stage_and_then_starts_over() {
        let mut budget = FrameBudget::default();
        budget.add(sample(1., 3.), 1, 0, 0.);
        budget.add(sample(1., 5.), 3, 2, 0.25);
        assert_eq!(budget.frames, 2);
        assert_eq!(budget.passes, 4);
        assert_eq!(budget.worst_ms, 6.);
        budget.since = Some(Instant::now() - Duration::from_secs(2));
        budget.report(0);
        assert_eq!(budget.frames, 0, "a reported second is not counted twice");
        assert_eq!(budget.stage_ms, [0.; STAGE_COUNT]);
        assert_eq!(budget.worst_ms, 0.);
        assert_eq!(budget.passes, 0, "the renders per frame start over too");
        assert_eq!(budget.scissored, 0);
        assert_eq!(budget.scissor_frames, 0);
    }

    /// The minimap's key is the whole reason a top-down pass runs at all, so it
    /// has to name exactly what the image depends on. The map matrix is built from
    /// the ground position and the range, so height must not be in the key (a
    /// climbing camera used to re-render the world once per frame for nothing) and
    /// the range must be (dragging the slider used to leave the old window on
    /// screen until the camera moved a whole unit).
    #[test]
    fn the_minimap_key_names_what_the_top_down_image_depends_on() {
        let base = MinimapKey::new(10., -20., 256., false, 7);
        // The key is built from a ground position, so a camera a kilometre up
        // makes the same key as one on the floor: height has no way in.
        assert_eq!(
            base,
            MinimapKey::new(10., -20., 256., false, 7),
            "the same ground position is the same map, whatever the height"
        );
        // A different ground position, a different range, a page that arrived or
        // the preload finishing are all new pixels.
        assert_ne!(base, MinimapKey::new(11., -20., 256., false, 7));
        assert_ne!(base, MinimapKey::new(10., -19., 256., false, 7));
        assert_ne!(base, MinimapKey::new(10., -20., 300., false, 7));
        assert_ne!(base, MinimapKey::new(10., -20., 256., true, 7));
        assert_ne!(base, MinimapKey::new(10., -20., 256., false, 8));
    }

    #[test]
    fn a_disabled_timing_capture_resets_the_previous_sampling_window() {
        let mut budget = FrameBudget::default();
        budget.add(sample(2.0, 5.0), 3, 1, 0.5);
        budget.reset();
        assert_eq!(budget.stage_ms, [0.0; STAGE_COUNT]);
        assert_eq!(budget.frames, 0);
        assert_eq!(budget.passes, 0);
        assert_eq!(budget.scissored, 0);
        assert_eq!(budget.scissor_cover, 0.0);
        assert_eq!(budget.scissor_frames, 0);
        assert!(budget.since.is_none());
    }

    #[test]
    fn a_stage_measured_outside_render_lands_in_its_own_column() {
        let mut budget = FrameBudget::default();
        budget.note(STAGE_MINIMAP, Instant::now() - Duration::from_millis(4));
        assert!(budget.stage_ms[STAGE_MINIMAP] >= 4.);
        assert_eq!(budget.stage_ms[STAGE_OPAQUE], 0.);
        assert_eq!(budget.frames, 0, "the minimap is a stage, not a frame");
    }
}

#[cfg(test)]
mod water_scissor_tests {
    use super::*;

    const W: u32 = 3440;
    const H: u32 = 1369;

    /// A camera at `eye` looking along `direction`, with the frame's aspect.
    fn camera(eye: Vec3, direction: Vec3) -> Mat4 {
        ::glam::camera::rh::proj::directx::perspective(
            60f32.to_radians(),
            W as f32 / H as f32,
            0.1,
            20000.,
        ) * ::glam::camera::rh::view::look_to_mat4(eye, direction, Vec3::Y)
    }

    /// The plane's four corners in pixels, without any margin.
    fn corners(matrix: Mat4, bounds: [f32; 4], height: f32) -> [[f32; 2]; 4] {
        let [x0, x1, z0, z1] = bounds;
        [(x0, z0), (x0, z1), (x1, z0), (x1, z1)].map(|(x, z)| {
            let p = matrix * Vec4::new(x, height, z, 1.);
            let ndc = [p.x / p.w, p.y / p.w];
            [
                (ndc[0] * 0.5 + 0.5) * W as f32,
                (0.5 - ndc[1] * 0.5) * H as f32,
            ]
        })
    }

    /// A pond ahead of and below the eye is scissored to its own rectangle, and
    /// that rectangle leaves the margin the surface's displaced sampling needs on
    /// every side.
    #[test]
    fn a_pond_ahead_keeps_the_margin_the_surface_samples_through() {
        let matrix = camera(Vec3::new(0., 30., 0.), Vec3::new(0., -0.5, -0.866));
        let bounds = [-40., 40., -160., -60.];
        let margin = 0.12;
        let rect = water_view_scissor(matrix, W, H, bounds, 0., margin)
            .expect("a small pond is scissored");
        let [x, y, w, h] = rect;
        assert!(
            (w * h) as f32 <= (W * H) as f32 * 0.5,
            "the pond is a third of the view, not most of it: {rect:?}"
        );
        assert!(
            x + w <= W && y + h <= H,
            "the rectangle stays inside the target"
        );

        let corners = corners(matrix, bounds, 0.);
        let min_x = corners.iter().map(|c| c[0]).fold(f32::INFINITY, f32::min);
        let max_x = corners
            .iter()
            .map(|c| c[0])
            .fold(f32::NEG_INFINITY, f32::max);
        let min_y = corners.iter().map(|c| c[1]).fold(f32::INFINITY, f32::min);
        let max_y = corners
            .iter()
            .map(|c| c[1])
            .fold(f32::NEG_INFINITY, f32::max);
        // Every side must reach the sampling margin past the pond, or be clamped
        // by the target's own edge.
        let margin_x = W as f32 * margin;
        let margin_y = H as f32 * margin;
        // A pixel of slack each way for the floor/ceil that turns the rectangle
        // outwards.
        let slack = 2.;
        assert!(
            x as f32 <= min_x - margin_x + slack || x == 0,
            "left margin short"
        );
        assert!(
            (x + w) as f32 >= max_x + margin_x - slack || x + w == W,
            "right margin short"
        );
        assert!(
            y as f32 <= min_y - margin_y + slack || y == 0,
            "top margin short"
        );
        assert!(
            (y + h) as f32 >= max_y + margin_y - slack || y + h == H,
            "bottom margin short"
        );
    }

    /// A plane that runs past the camera has a corner behind the eye, where the
    /// projection is meaningless, so the whole target is drawn as before.
    #[test]
    fn a_plane_running_past_the_eye_is_never_scissored() {
        let matrix = camera(Vec3::new(0., 30., 0.), Vec3::new(0., -0.5, -0.866));
        assert_eq!(
            water_view_scissor(matrix, W, H, [-400., 400., -400., 400.], 0., 0.12),
            None
        );
    }

    /// When the plane covers the view there is nothing to save, and answering
    /// `None` keeps the behaviour identical to drawing it all.
    #[test]
    fn a_plane_that_fills_the_view_is_left_alone() {
        let matrix = camera(Vec3::new(0., 400., 0.), Vec3::new(0., -1., -0.0001));
        assert_eq!(
            water_view_scissor(matrix, W, H, [-5000., 5000., -5000., 5000.], 0., 0.12),
            None
        );
    }

    /// The measured normal-map bound is what makes the scissor worth having: with
    /// the worst case a normal map could hold (a quarter of the target) the
    /// rectangle is little better than the whole screen, and with the shipped
    /// map's own bound it is most of the saving.
    #[test]
    fn the_measured_margin_is_what_buys_the_saving() {
        let matrix = camera(Vec3::new(0., 60., 0.), Vec3::new(0., -0.6, -0.8));
        let bounds = [-60., 60., -220., -80.];
        let target = (W * H) as f32;
        let cover = |margin: f32| {
            let [_, _, w, h] = water_view_scissor(matrix, W, H, bounds, 0., margin)
                .expect("the pond is scissored at either margin");
            (w * h) as f32 / target
        };
        assert!(
            cover(0.26) > cover(0.06) * 1.5,
            "a tight bound must buy a much smaller rectangle: {} vs {}",
            cover(0.26),
            cover(0.06)
        );
    }

    /// A plane that is off screen entirely is `WaterBatch::visible`'s decision,
    /// not this function's: it draws the whole target rather than nothing.
    #[test]
    fn a_plane_behind_the_camera_falls_back_to_the_whole_target() {
        let matrix = camera(Vec3::new(0., 30., 0.), Vec3::new(0., -0.5, -0.866));
        assert_eq!(
            water_view_scissor(matrix, W, H, [-40., 40., 60., 160.], 0., 0.12),
            None
        );
    }

    fn non_simple(bounds: [f32; 4], height: f32) -> WaterBatch {
        WaterBatch {
            simple: false,
            start: 0,
            end: 0,
            height,
            bounds,
        }
    }

    /// Two visible water planes share one reflection and one refraction target,
    /// so the frame's scissor must contain the rectangles of both: a per-plane
    /// scissor left the other plane's pixels sampling the clear colour.
    #[test]
    fn the_union_covers_every_visible_plane() {
        let matrix = camera(Vec3::new(0., 60., 0.), Vec3::new(0., -0.6, -0.8));
        let margin = 0.12;
        let a = [-60., 60., -220., -80.];
        let b = [-30., 30., -70., -20.];
        let ra = water_view_scissor(matrix, W, H, a, 0., margin).expect("first pond");
        let rb = water_view_scissor(matrix, W, H, b, 0., margin).expect("second pond");
        let union = water_view_scissor_union(
            matrix,
            W,
            H,
            &[non_simple(a, 0.), non_simple(b, 0.)],
            margin,
        )
        .expect("the union is still a scissor");
        for rect in [ra, rb] {
            assert!(union[0] <= rect[0] && union[1] <= rect[1]);
            assert!(union[0] + union[2] >= rect[0] + rect[2]);
            assert!(union[1] + union[3] >= rect[1] + rect[3]);
        }
    }

    /// One plane that cannot be scissored (it runs past the eye) keeps the whole
    /// target for the frame, so the shared texture stays valid for all planes.
    #[test]
    fn one_unscissorable_plane_keeps_the_whole_target() {
        let matrix = camera(Vec3::new(0., 30., 0.), Vec3::new(0., -0.5, -0.866));
        let batches = [
            non_simple([-40., 40., -160., -60.], 0.),
            non_simple([-400., 400., -400., 400.], 0.),
        ];
        assert_eq!(water_view_scissor_union(matrix, W, H, &batches, 0.12), None);
    }

    /// Simple water does not read the reflection/refraction targets, so it does
    /// not force a scissor or widen one.
    #[test]
    fn simple_water_does_not_force_a_scissor() {
        let matrix = camera(Vec3::new(0., 60., 0.), Vec3::new(0., -0.6, -0.8));
        let simple = WaterBatch {
            simple: true,
            start: 0,
            end: 0,
            height: 0.,
            bounds: [-60., 60., -220., -80.],
        };
        assert_eq!(
            water_view_scissor_union(matrix, W, H, &[simple], 0.12),
            None
        );
    }
}

#[cfg(test)]
mod handoff_exit_tests {
    use super::*;

    #[test]
    fn a_ready_handoff_never_leaves_the_old_window_waiting_to_close() {
        let plan = handoff_ready_exit_plan();
        assert!(plan.hide_old_window);
        assert!(plan.poll_before_exit);
        assert!(plan.exit_event_loop);

        // Source-pin the Winit 0.29 workaround: `AboutToWait` is dispatched
        // before a blocking GetMessageW, so exit() alone is not sufficient.
        let src = include_str!("gpu.rs");
        assert!(src.contains("window.set_visible(false);"));
        assert!(src.contains("target.set_control_flow(winit::event_loop::ControlFlow::Poll);"));
        assert!(src.contains("close_old_window_after_handoff_ready(target, &window);"));
    }

    /// Both loading windows must be fed by the same painting primitives.
    ///
    /// `launcher_ui::text` used to `DeleteObject` the font it had just taken
    /// from the process-wide `FONTS` cache. `text` runs about fifteen times per
    /// paint, so the first paint of the loading window destroyed every cached
    /// font and every later paint selected a dead handle: the artwork appeared
    /// but the status line, the DirectStorage readout and the bar label never
    /// did. A cached handle is borrowed, never owned, so nothing on the paint
    /// path may delete one.
    #[test]
    fn the_paint_path_never_deletes_a_cached_gdi_object() {
        let src = include_str!("launcher_ui.rs");
        // The extern declaration is the only allowed mention of the symbol.
        assert_eq!(
            src.matches("DeleteObject").count(),
            1,
            "only the `extern` declaration may name DeleteObject"
        );
        assert!(src.contains("fn DeleteObject(obj: Handle) -> i32;"));
    }

    /// The launcher, startup loading art and every renderer share one host HWND.
    ///
    /// World handoffs attach the replacement renderer as a sibling child of
    /// that host. It remains behind the outgoing renderer until it has presented
    /// a complete frame, at which point the shared host is published to the old
    /// process and the previous renderer can be hidden without a black flash.
    #[test]
    fn the_replacement_reuses_the_host_and_hands_off_after_its_first_frame() {
        let windows = include_str!("windows_setup.rs");
        let windows_code = &windows[..windows.find("#[cfg(test)]").unwrap_or(windows.len())];
        assert!(
            windows_code.contains("0x5000_0000"),
            "the loading artwork must be a WS_CHILD | WS_VISIBLE window"
        );
        assert!(
            windows_code.contains("host as Hwnd"),
            "the loading artwork must be parented to the persistent host"
        );
        assert!(
            !windows_code.contains("publish_window_handle("),
            "the loading child must not publish a second top-level window"
        );
        assert!(
            windows_code.contains("wide(\"PerfectWorldExplorerLoading\")")
                && windows_code.contains("wide(\"Window Class\")"),
            "host resizing must handle the loading and renderer children separately"
        );
        assert!(
            !windows_code.contains("centered_child_position"),
            "the native-size loading screen must never be centered during the transition"
        );
        assert!(
            windows_code.contains("const LOADING_CHILD_ORIGIN: (i32, i32) = (0, 0);"),
            "the loading artwork must stay anchored at the host origin"
        );
        assert!(
            windows_code.contains("const HOST_WINDOWED_STYLE: u32 = 0x00cf_0000;"),
            "the retained host must use the viewer's resizable overlapped-window style"
        );
        assert!(
            windows_code.contains("prepare_host_windowed_style(hwnd);"),
            "client selection must promote the same host to the viewer frame"
        );
        let loading_raise = windows_code
            .find("SetWindowPos(\n                hwnd,\n                std::ptr::null_mut(), // HWND_TOP")
            .expect("the loading child is raised above launcher controls");
        let loading_show = windows_code
            .find("ShowWindow(hwnd, 5); // SW_SHOW")
            .expect("the loading child is shown");
        assert!(
            loading_raise < loading_show,
            "the loading image must cover the retained launcher UI before display"
        );

        let gpu = include_str!("gpu.rs");
        assert!(
            gpu.contains("with_parent_window(Some(parent))"),
            "the wgpu renderer must be a child of the persistent host"
        );
        assert!(
            gpu.contains("with_decorations(false).with_resizable(false)"),
            "the renderer child must not create a second title bar or frame"
        );
        let present = gpu
            .find("renderer.queue.present(frame);")
            .expect("the first completed surface presentation");
        let handoff = gpu[present..]
            .find("signal_handoff_first_frame(")
            .map(|offset| present + offset)
            .expect("the replacement signals handoff after presentation");
        assert!(
            present < handoff,
            "the old renderer must not be hidden before the replacement presents"
        );
        let publish = gpu
            .find("crate::world_handoff::publish_window_handle(host_window);")
            .expect("the replacement publishes the existing host HWND");
        assert!(
            publish < handoff,
            "the host handle is published as part of first-frame readiness"
        );
    }

    #[test]
    fn destroying_the_loading_child_cannot_deadlock_the_first_frame() {
        let windows = include_str!("windows_setup.rs");
        let code = windows
            .split("#[cfg(test)]")
            .next()
            .expect("the Windows runtime source");
        let start = code
            .find("pub fn start_for(")
            .expect("the embedded loading window entry point");
        let create = code[start..]
            .find("let hwnd = CreateWindowExW(")
            .map(|offset| start + offset)
            .expect("the loading child creation");
        assert!(
            code[create..create + 160].contains("WS_EX_NOPARENTNOTIFY"),
            "the child must not synchronously notify the host while Drop joins its owner thread"
        );
        assert!(code.contains("const WS_EX_NOPARENTNOTIFY: u32 = 0x0000_0004;"));

        // The child is stopped asynchronously after the first frame. Its
        // JoinHandle stays captured by the event loop until that loop exits.
        let gpu = include_str!("gpu.rs")
            .split("fn destroying_the_loading_child_cannot_deadlock_the_first_frame")
            .next()
            .expect("the renderer runtime source");
        assert!(gpu.contains("loading.request_stop();"));
        assert!(!gpu.contains("drop(loading.take());"));
    }

    #[test]
    fn host_resize_uses_native_async_window_position_for_renderer_child() {
        let windows = include_str!("windows_setup.rs");
        let start = windows
            .find("fn resize_child_windows(parent: Hwnd)")
            .expect("the persistent host resize handler");
        let end = windows[start..]
            .find("fn paint_loading_art(")
            .map(|offset| start + offset)
            .expect("the end of the host resize handler");
        let block = &windows[start..end];
        assert!(block.contains("SetWindowPos("));
        assert!(
            !block.contains("PerfectWorldExplorerLoading"),
            "host resizes must not move or resize the native-size loading child"
        );
        assert!(
            block.contains("0x4000"),
            "renderer child resizing must use SWP_ASYNCWINDOWPOS across threads"
        );
        assert!(
            !block.contains("PostMessageW("),
            "resizing must use the native asynchronous window-position operation"
        );
        assert!(!windows.contains("WM_APP_LOADING_RESIZE"));
    }

    #[test]
    fn loading_art_stays_native_size_through_host_resize() {
        let windows = include_str!("windows_setup.rs");
        let runtime = windows
            .split("#[cfg(test)]")
            .next()
            .expect("the Windows loading runtime");
        assert!(runtime.contains("fn new(image: image::RgbaImage)"));
        assert!(
            !runtime.contains("loading_screen::fill"),
            "the loading artwork must never be scaled or cropped to a window"
        );
        assert!(!runtime.contains("loading-art-resize"));
        assert!(!runtime.contains("pending_resize"));
        assert!(!runtime.contains("resize_in_flight"));

        let start = runtime
            .find("fn resize_host_for_loading(")
            .expect("the host's loading-size transition");
        let end = runtime[start..]
            .find("/// Switch the host itself to borderless fullscreen")
            .map(|offset| start + offset)
            .expect("the end of the loading-size transition");
        let host_resize = &runtime[start..end];
        assert!(host_resize.contains("GetWindowRect(hwnd, &mut window_position)"));
        let host_resize_compact = host_resize.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(host_resize_compact.contains("window_position .left"));
        assert!(host_resize_compact.contains("window_position .top"));
        assert!(
            !host_resize.contains("((work.right - work.left - outer_width) / 2)"),
            "the image-sized host must preserve its position instead of centering on the monitor"
        );
        assert!(host_resize.contains("for _ in 0..4"));
        assert!(host_resize.contains("client_size(hwnd)"));
        assert!(host_resize.contains("actual != (target_width as u32, target_height as u32)"));
        assert!(host_resize.contains("0x0004_0000 | 0x0001_0000"));
        assert!(
            host_resize.contains("save_host_loading_placement(hwnd, handle);")
                && host_resize.contains("0x0010 | 0x0020"),
            "loading mode locks the frame after saving the original style for restoration"
        );

        let start = runtime
            .find("fn resize_child_windows(parent: Hwnd)")
            .expect("the persistent host resize handler");
        let end = runtime[start..]
            .find("fn paint_loading_art(")
            .map(|offset| start + offset)
            .expect("the end of the host resize handler");
        let resize = &runtime[start..end];
        assert!(
            !resize.contains("PerfectWorldExplorerLoading")
                && !resize.contains("centered_child_position"),
            "host resizing must leave the native-size loading child at its original position"
        );
        assert!(
            resize.contains("width as i32")
                && resize.contains("height as i32")
                && resize.contains("0x0004 | 0x0010 | 0x4000"),
            "only the renderer child should track host size asynchronously"
        );

        let start = runtime
            .find("fn paint_loading_art_band(")
            .expect("the native-size loading image paint path");
        let end = runtime[start..]
            .find("/// Draw the status overlay:")
            .map(|offset| start + offset)
            .expect("the end of the loading image paint path");
        let paint = &runtime[start..end];
        assert!(paint.contains("let draw_width = width.min(art.width);"));
        assert!(paint.contains("let draw_top = top.max(0).min(art.height as i32);"));
        let paint_compact = paint.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(
            paint_compact.contains("draw_width as i32, rows, 0, draw_top, draw_width as i32, rows"),
            "source and destination extents must match for a 1:1 bitmap copy"
        );
        assert!(
            !paint.contains("source_top")
                && !paint.contains("source_bottom")
                && !paint.contains("height as u64"),
            "painting must not remap the source image to a different client size"
        );

        let start = runtime
            .find("pub fn start_for(")
            .expect("the embedded loading window entry point");
        let end = runtime[start..]
            .find("impl Drop for LoadingWindow")
            .map(|offset| start + offset)
            .expect("the end of the loading window runtime");
        let loading = &runtime[start..end];
        assert!(loading.contains("let (width, height) = source_size;"));
        assert!(loading.contains("let (x, y) = LOADING_CHILD_ORIGIN;"));
        assert!(runtime.contains("restore_host_after_load: resize_host"));
    }

    #[test]
    fn loading_stays_at_picker_position_then_restores_render_placement() {
        let windows = include_str!("windows_setup.rs");
        let code = windows
            .split("#[cfg(test)]")
            .next()
            .expect("the Windows runtime source");
        assert!(code.contains("last_render_placement_path()"));
        assert!(code.contains("crate::app_paths::settings_file(\"viewer-window-placement.txt\")"));
        assert!(code.contains("save_last_render_placement(hwnd);"));
        assert!(
            code.contains("host_loading_placement_path(hwnd as usize).exists()"),
            "moving the temporary loading window must not overwrite remembered renderer size/style"
        );
        assert!(code.contains("0x0003 =>"));
        assert!(code.contains("FindWindowExW("));
        let resize = code
            .find("pub fn resize_host_for_loading(")
            .expect("loading-size transition");
        let resize_end = code[resize..]
            .find("/// Switch the host itself to borderless fullscreen")
            .map(|offset| resize + offset)
            .expect("end of loading-size transition");
        let resize_block = &code[resize..resize_end];
        assert!(
            !resize_block.contains("restore_last_render_placement(hwnd);"),
            "the client picker must not jump to the remembered renderer position before loading"
        );
        assert!(
            resize_block
                .find("save_host_loading_placement(hwnd, handle);")
                .unwrap()
                < resize_block.find("ShowWindow(hwnd, 9);").unwrap(),
            "capture the picker position before changing the host size"
        );
        let wm_size = code
            .find("resize_child_windows(hwnd);")
            .expect("host WM_SIZE handler");
        assert!(code[wm_size..wm_size + 120].contains("save_last_render_placement(hwnd);"));

        let prepare = code
            .find("pub fn prepare_host_window(")
            .expect("host display-mode restoration");
        let end = code[prepare..]
            .find("/// Set a renderer child")
            .map(|offset| prepare + offset)
            .expect("end of host display-mode restoration");
        let block = &code[prepare..end];
        assert!(
            block
                .find("let picker_origin = restore_host_loading_placement(handle);")
                .unwrap()
                < block
                    .find("restore_last_render_placement(handle as Hwnd, picker_origin);")
                    .unwrap()
                && block
                    .find("restore_last_render_placement(handle as Hwnd, picker_origin);")
                    .unwrap()
                    < block.find("set_host_fullscreen(handle, true);").unwrap(),
            "restore the picker snapshot first, then renderer size/mode while retaining the picker origin"
        );
        assert!(
            windows.contains("preserve_window_placement_origin(placement, keep_origin)"),
            "the saved renderer dimensions must not overwrite the picker position"
        );
        let loading_restore_start = windows
            .find("fn restore_host_loading_placement(")
            .expect("the loading host restoration function");
        let loading_restore_end = windows[loading_restore_start..]
            .find("#[cfg(test)]")
            .map(|offset| loading_restore_start + offset)
            .expect("the end of loading host restoration");
        let loading_restore = &windows[loading_restore_start..loading_restore_end];
        assert!(
            loading_restore
                .find("GetWindowPlacement(hwnd, &mut live_placement)")
                .unwrap()
                < loading_restore
                    .find("SetWindowPlacement(hwnd, &placement)")
                    .unwrap(),
            "capture the user's final dragged position before restoring the host"
        );
        assert!(
            loading_restore.contains("loading_restore_origin(live_origin, saved_origin)")
                && loading_restore.contains("live_placement.normal_position.left")
                && loading_restore.contains("live_placement.normal_position.top"),
            "prefer the live dragged WINDOWPLACEMENT over the pre-loading position"
        );
        assert!(
            block.contains("resize_child_windows(handle as Hwnd);"),
            "resize the renderer child immediately after restoring the host and before showing it"
        );
        assert!(
            !block.contains("ShowWindow(handle as Hwnd, 3)"),
            "restoration must not override a remembered non-maximized render size"
        );
    }

    #[test]
    fn initial_loading_keeps_native_screen_until_gpu_preparation_finishes() {
        let main = include_str!("main.rs");
        assert!(
            !main.contains("prepare_host_window(host_window, saved.fullscreen)"),
            "terrain completion alone must not restore the render-sized host"
        );

        let gpu = include_str!("gpu.rs");
        let run = gpu.find("pub fn run(").expect("GPU startup");
        let prepare = gpu[run..]
            .find("prepare_host_window(host_window, settings.fullscreen)")
            .map(|offset| run + offset)
            .expect("restore host after GPU preparation");
        let show = gpu[run..]
            .find("window.set_visible(true);")
            .map(|offset| run + offset)
            .expect("renderer visibility");
        assert!(
            prepare < show,
            "restore the host before showing the renderer"
        );
        assert!(gpu[run..prepare].contains("loading.restores_host_after_load()"));
    }

    /// A failed handoff must not leave the shared host with no renderer.
    ///
    /// The outgoing renderer is hidden only after the replacement has presented
    /// a frame, but a later watcher failure can still arrive after that point.
    /// Both failure paths must therefore restore the old renderer child.
    #[test]
    fn a_failed_handoff_brings_the_old_window_back() {
        // Only the code above the tests, or these assertions would match
        // themselves.
        let src = include_str!("gpu.rs");
        let code = src
            .split("#[cfg(test)]\nmod handoff_exit_tests")
            .next()
            .expect("the handoff test module");
        // One definition, used by both the `Failed` and `Disconnected` arms.
        assert_eq!(code.matches("fn restore_old_window(").count(), 1);
        assert_eq!(code.matches("restore_old_window(&window);").count(), 2);
    }
}

#[cfg(test)]
mod raywatcher_fog_preservation_tests {
    use super::*;

    #[test]
    fn raywatcher_shadow_replacement_preserves_the_native_fog_enable_bit() {
        let effects = crate::modules::raywatcher::plan::Effects {
            shadows: true,
            lighting: false,
            reflections: false,
            ambient_occlusion: false,
            global_illumination: false,
            contact_shadows: false,
            moonlit_night: false,
            twilight_sky: false,
        };
        let mut snapshot = FrameSnapshot::default();
        snapshot.overrides =
            crate::modules::raywatcher::frame::RasterOverrides::for_effects(effects, true);

        for fog_range in [[60., 400., 1., 0.], [60., 400., 0., 0.]] {
            let uniform = snapshot.uniform(
                Mat4::IDENTITY,
                [0.; 4],
                [0.; 4],
                fog_range,
                [0.2, 0.3, 0.4, 1.],
                [0.; 4],
            );
            assert_eq!(
                uniform.fog_range, fog_range,
                "Raywatcher may replace lighting, never the client's fog range or enable flag"
            );
        }
    }
}

#[cfg(test)]
mod raywatcher_camera_cut_tests {
    use super::*;

    #[test]
    fn boosted_continuous_flight_does_not_reset_temporal_history() {
        let moved = Vec3::splat(240.0 * 4.0 * 0.1);
        assert!(!camera_cut_detected(
            Vec3::ZERO,
            moved,
            Vec3::NEG_Z,
            Vec3::NEG_Z,
            0.1,
            240.0 * 4.0,
        ));
    }

    #[test]
    fn a_teleport_still_resets_temporal_history_during_fast_flight() {
        assert!(camera_cut_detected(
            Vec3::ZERO,
            Vec3::new(900.0, 0.0, 0.0),
            Vec3::NEG_Z,
            Vec3::NEG_Z,
            0.1,
            240.0 * 4.0,
        ));
    }

    #[test]
    fn ordinary_fast_look_motion_is_not_a_camera_cut() {
        let turned_45_degrees = Vec3::new(1.0, 0.0, -1.0).normalize();
        assert!(!camera_cut_detected(
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::NEG_Z,
            turned_45_degrees,
            1.0 / 60.0,
            240.0,
        ));
    }

    #[test]
    fn a_fast_120_degree_look_turn_does_not_reset_temporal_history() {
        let turned_120_degrees = Vec3::new(3.0_f32.sqrt() * 0.5, 0.0, 0.5);
        assert!(!camera_cut_detected(
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::NEG_Z,
            turned_120_degrees,
            1.0 / 60.0,
            240.0,
        ));
    }

    #[test]
    fn last_complete_ray_scene_remains_live_during_background_rebuild() {
        let source = include_str!("gpu.rs")
            .split("#[cfg(test)]\nmod raywatcher_camera_cut_tests")
            .next()
            .expect("renderer implementation before regression tests");
        assert!(source.contains("let harvested_scene = self.raywatcher_harvest.cached().cloned();"));
        assert!(!source.contains(
            "let harvested_scene = self.raywatcher_harvest.cached_if_unchanged_frustum("
        ));
        assert!(source.contains("if !scene_ready"));
    }

    #[test]
    fn temporal_history_reset_does_not_toggle_raster_replacement() {
        let source = include_str!("gpu.rs")
            .split("#[cfg(test)]\nmod raywatcher_camera_cut_tests")
            .next()
            .expect("renderer implementation before regression tests");
        assert!(source.contains("let rt_output_ready = self.raywatcher_gpu.as_ref()"));
        assert!(!source.contains("let rt_output_ready = !reset_history"));
    }

    #[test]
    fn a_full_reverse_view_is_still_a_camera_cut() {
        assert!(camera_cut_detected(
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::NEG_Z,
            Vec3::Z,
            1.0 / 60.0,
            240.0,
        ));
    }
}

#[cfg(test)]
mod framegen_base_rate_warning_tests {
    use super::*;

    #[test]
    fn xess_warns_below_the_minimum_and_recommended_input_rates() {
        assert!(
            framegen_base_rate_warning(crate::FrameGenMethod::Xess, 39.9)
                .unwrap()
                .contains("40 FPS minimum")
        );
        assert!(
            framegen_base_rate_warning(crate::FrameGenMethod::Xess, 59.9)
                .unwrap()
                .contains("60 FPS recommended")
        );
        assert_eq!(
            framegen_base_rate_warning(crate::FrameGenMethod::Xess, 60.0),
            None
        );
    }

    #[test]
    fn fsr_warns_below_the_recommended_60_fps_and_marks_sub_30_as_critical() {
        assert!(framegen_base_rate_warning(crate::FrameGenMethod::Fsr, 59.9)
            .unwrap()
            .contains("60 FPS recommended"));
        assert!(framegen_base_rate_warning(crate::FrameGenMethod::Fsr, 29.9)
            .unwrap()
            .contains("absolutely avoided"));
        assert_eq!(
            framegen_base_rate_warning(crate::FrameGenMethod::Fsr, 60.0),
            None
        );
    }

    #[test]
    fn dlss_warning_is_independent_of_amd_and_intel_guidance() {
        assert!(framegen_base_rate_warning(crate::FrameGenMethod::Dlss, 29.9).is_some());
        assert_eq!(
            framegen_base_rate_warning(crate::FrameGenMethod::Dlss, 30.0),
            None
        );
        assert_eq!(
            framegen_base_rate_warning(crate::FrameGenMethod::Off, 1.0),
            None
        );
    }
}

#[cfg(test)]
mod frame_pacing_budget_tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn frame_cap_wait_is_separate_from_vendor_queue_wait() {
        let mut budget = FramePacingBudget::default();
        budget.add(
            16.6, // rendered-frame interval
            4.5,  // total pacing waits (cap + DXGI/XeLL)
            2.5,  // automatic base-FPS cap only (a subset of all waits)
            1.0,  // world upload
            3.0,  // scene
            0.5,  // Raywatcher
            0.6,  // upscaler
            0.7,  // frame-generation prepare
            0.8,  // surface acquire
            1.2,  // present / finish
            15.0, // total redraw
            true,
        );
        assert_eq!(
            budget.totals_ms,
            [16.6, 4.5, 2.5, 1.0, 3.0, 0.5, 0.6, 0.7, 0.8, 1.2, 15.0]
        );
        assert_eq!(
            budget.phase_max_ms,
            [4.5, 2.5, 1.0, 3.0, 0.5, 0.6, 0.7, 0.8, 1.2]
        );
        assert_eq!(budget.frames, 1);
        assert_eq!(budget.valid_intervals, 1);
    }

    #[test]
    fn first_redraw_has_no_sampled_interval() {
        let mut budget = FramePacingBudget::default();
        let first_frame = Instant::now();
        assert_eq!(budget.begin_frame(first_frame), 0.0);
        budget.add(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 12.0, true);
        assert_eq!(
            budget.frames, 1,
            "the first rendered frame still counts for FPS"
        );
        assert_eq!(budget.valid_intervals, 0);
        assert!(budget.interval_samples.is_empty());
        assert_eq!(budget.totals_ms[0], 0.0);

        let second_frame = first_frame + Duration::from_millis(16);
        assert!((budget.begin_frame(second_frame) - 16.0).abs() < 0.01);
        budget.add(
            16.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 16.0, true,
        );
        assert_eq!(budget.frames, 2);
        assert_eq!(budget.valid_intervals, 1);
        assert_eq!(budget.interval_samples, vec![16.0]);
        assert_eq!(budget.totals_ms[0] / budget.valid_intervals as f64, 16.0);
    }

    #[test]
    fn optional_timing_instants_are_zero_cost_when_disabled() {
        assert_eq!(elapsed_ms(None), 0.0);
        assert!(elapsed_ms(Some(Instant::now())) >= 0.0);
    }

    #[test]
    fn diagnostics_disabled_skips_statistics_without_stopping_the_render_clock() {
        let mut budget = FramePacingBudget::default();
        let first_frame = Instant::now();
        assert_eq!(budget.begin_frame(first_frame), 0.0);
        budget.add(
            0.0, 1.0, 0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 36.0, false,
        );
        assert_eq!(budget.frames, 0);
        assert_eq!(budget.totals_ms, [0.0; 11]);

        let next_frame = first_frame + Duration::from_millis(16);
        let interval = budget.begin_frame(next_frame);
        assert!((interval - 16.0).abs() < 0.01);
        budget.add(
            interval, 1.0, 0.25, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 52.0, true,
        );
        assert_eq!(budget.frames, 1);
        assert_eq!(budget.valid_intervals, 1);
        assert_eq!(budget.totals_ms[0], 16.0);
    }

    #[test]
    fn whole_world_upload_budget_defaults_to_a_small_frame_slice() {
        assert_eq!(parse_world_upload_budget_ms(None), 4);
        assert_eq!(parse_world_upload_budget_ms(Some("8")), 8);
        assert_eq!(parse_world_upload_budget_ms(Some("0")), 1);
        assert_eq!(parse_world_upload_budget_ms(Some("999")), 250);
        assert_eq!(parse_world_upload_budget_ms(Some("invalid")), 4);
    }

    #[test]
    fn redraw_intervals_and_pipeline_phases_are_kept_separate() {
        let mut budget = FramePacingBudget::default();
        let start = Instant::now();
        assert_eq!(budget.begin_frame(start), 0.0);
        budget.add(
            0.0, 2.0, 0.5, 0.5, 4.0, 0.5, 3.0, 1.0, 0.25, 5.0, 16.25, true,
        );

        // A redraw that could not acquire a surface is not committed. The next
        // successful render therefore sees the full interval from the first.
        let skipped_redraw = start + Duration::from_millis(16);
        let second_frame = start + Duration::from_millis(32);
        assert!(skipped_redraw < second_frame);
        // No begin_frame call is made for the failed redraw.
        let interval = budget.begin_frame(second_frame);
        assert!((interval - 32.0).abs() < 0.01);
        budget.add(
            32.0, 2.0, 0.5, 0.5, 4.0, 0.5, 3.0, 1.0, 0.25, 5.0, 32.25, true,
        );
        assert_eq!(budget.frames, 2);
        assert_eq!(budget.valid_intervals, 1);
        assert_eq!(budget.interval_samples, vec![32.0]);
        assert_eq!(
            budget.totals_ms,
            [32.0, 4.0, 1.0, 1.0, 8.0, 1.0, 6.0, 2.0, 0.5, 10.0, 48.5]
        );
        assert_eq!(budget.worst_total_ms, 32.25);
        assert_eq!(budget.max_interval_ms, 32.0);
        assert_eq!(budget.max_wait_ms, 2.0);
        assert_eq!(
            budget.phase_max_ms,
            [2.0, 0.5, 0.5, 4.0, 0.5, 3.0, 1.0, 0.25, 5.0]
        );
    }

    #[test]
    fn redraw_interval_is_not_confused_with_frame_execution_time() {
        let mut budget = FramePacingBudget::default();
        let start = Instant::now();
        let first_frame = start;
        assert_eq!(budget.begin_frame(first_frame), 0.0);
        budget.add(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, true);
        let next_frame = start + Duration::from_millis(33);
        let interval = budget.begin_frame(next_frame);
        budget.add(
            interval, 20.0, 3.0, 3.0, 8.0, 0.5, 1.5, 1.0, 0.0, 2.0, 36.0, true,
        );
        assert_eq!(budget.totals_ms[0], 33.0);
        assert_eq!(budget.totals_ms[1], 20.0);
        assert_eq!(budget.totals_ms[2], 3.0);
        assert_eq!(budget.totals_ms[10], 36.0);
    }
}

/// Tracks camera discontinuities across simulation updates and rendered frames.
/// Surface acquisition can fail after simulation has moved the camera; in that
/// case a cut must remain pending until the next frame that can reset temporal
/// upscaler and frame-generation history.
#[derive(Clone, Copy, Debug)]
struct CameraCutTracker {
    previous_position: Vec3,
    previous_direction: Vec3,
    pending: bool,
}

impl CameraCutTracker {
    fn new(position: Vec3, direction: Vec3) -> Self {
        Self {
            previous_position: position,
            previous_direction: direction,
            pending: false,
        }
    }

    fn observe(&mut self, position: Vec3, direction: Vec3, frame_dt: f32, movement_speed: f32) {
        self.pending |= camera_cut_detected(
            self.previous_position,
            position,
            self.previous_direction,
            direction,
            frame_dt,
            movement_speed,
        );
        self.previous_position = position;
        self.previous_direction = direction;
    }

    fn take_pending(&mut self) -> bool {
        std::mem::take(&mut self.pending)
    }
}

#[cfg(test)]
mod camera_cut_tracker_tests {
    use super::*;

    #[test]
    fn a_cut_survives_skipped_surface_acquisitions_until_a_render_consumes_it() {
        let mut tracker = CameraCutTracker::new(Vec3::ZERO, Vec3::NEG_Z);

        // A teleport is observed during simulation, but imagine the next
        // surface acquisition failed: no call to take_pending() happens.
        tracker.observe(Vec3::new(100.0, 0.0, 0.0), Vec3::NEG_Z, 1.0 / 60.0, 100.0);
        assert!(tracker.pending);

        // Later simulation updates must not clear the reset request.
        tracker.observe(Vec3::new(101.0, 0.0, 0.0), Vec3::NEG_Z, 1.0 / 60.0, 100.0);
        assert!(tracker.take_pending());
        assert!(!tracker.take_pending());
    }

    #[test]
    fn ordinary_motion_does_not_request_a_temporal_history_reset() {
        let mut tracker = CameraCutTracker::new(Vec3::ZERO, Vec3::NEG_Z);
        tracker.observe(Vec3::new(1.0, 0.0, 0.0), Vec3::NEG_Z, 1.0 / 60.0, 100.0);
        assert!(!tracker.take_pending());
    }
}

#[cfg(test)]
mod frame_percentile_tests {
    use super::*;

    #[test]
    fn frame_percentiles_use_nearest_rank_and_handle_empty_samples() {
        assert_eq!(frame_percentile(&[], 0.95), 0.0);
        let samples = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        assert_eq!(frame_percentile(&samples, 0.50), 5.0);
        assert_eq!(frame_percentile(&samples, 0.95), 10.0);
        assert_eq!(frame_percentile(&samples, 0.99), 10.0);
    }
}

#[cfg(test)]
mod terrain_culling_schedule_tests {
    use super::*;

    #[test]
    fn small_or_one_sided_culls_do_not_spawn_per_frame_threads() {
        assert!(!parallelize_terrain_culling(0, 0));
        assert!(!parallelize_terrain_culling(512, 0));
        assert!(!parallelize_terrain_culling(0, 4096));
        assert!(!parallelize_terrain_culling(
            PARALLEL_TERRAIN_CULL_MIN_SPANS - 1,
            PARALLEL_TERRAIN_CULL_MIN_SPANS
        ));
    }

    #[test]
    fn large_near_and_far_culls_keep_the_parallel_path() {
        assert!(parallelize_terrain_culling(
            PARALLEL_TERRAIN_CULL_MIN_SPANS,
            PARALLEL_TERRAIN_CULL_MIN_SPANS
        ));
        assert!(parallelize_terrain_culling(
            PARALLEL_TERRAIN_CULL_MIN_SPANS * 4,
            PARALLEL_TERRAIN_CULL_MIN_SPANS * 2
        ));
    }
}

#[cfg(test)]
mod gpu_timestamp_tests {
    use super::*;

    #[test]
    fn stage_timestamps_decode_in_queue_order() {
        let timestamps = [
            10, 30, 50, 60, 90, 100, 130, 140, 180, 210, 250, 260, 280, 300, 330, 340, 360, 370,
            390, 400, 430, 440, 470, 480, 500, 510, 550,
        ];
        let sample = gpu_frame_durations(&timestamps, 1.0).expect("valid timestamp set");
        assert_eq!(sample.queue_span_ms, 0.00024);
        assert_eq!(sample.scene_ms, 0.00002);
        assert_eq!(sample.raywatcher_ms, 0.00003);
        assert_eq!(sample.upscaler_ms, 0.00003);
        assert_eq!(sample.fg_prepare_ms, 0.00004);
        assert_eq!(sample.ui_minimap_ms, 0.00003);
        assert_eq!(sample.fg_finish_ms, 0.00004);
        assert_eq!(sample.canopy_shaft_ms, Some(0.00002));
        assert_eq!(sample.canopy_fog_ms, Some(0.00003));
        assert_eq!(sample.godrays_ms, Some(0.00002));
        assert_eq!(sample.ray_gbuf_ms, Some(0.00002));
        assert_eq!(sample.ray_trace_ms, Some(0.00003));
        assert_eq!(sample.ray_denoise_ms, Some(0.00003));
        assert_eq!(sample.ray_temporal_ms, Some(0.00002));
        assert_eq!(sample.ray_atrous_ms, Some(0.00004));
    }

    #[test]
    fn invalid_stage_timestamp_invalidates_the_sample() {
        let mut timestamps = [10; GPU_FRAME_QUERY_COUNT as usize];
        timestamps[8] = 20_000_000_000;
        assert!(gpu_frame_durations(&timestamps, 1_000.0).is_none());
    }

    #[test]
    fn timestamp_delta_converts_ticks_and_handles_counter_wrap() {
        assert_eq!(gpu_timestamp_delta_ms(1_000, 4_000, 1.0), Some(0.003));
        assert_eq!(
            gpu_timestamp_delta_ms(u64::MAX - 1, 1, 1_000.0),
            Some(0.003)
        );
        assert_eq!(gpu_timestamp_delta_ms(1, 2, 0.0), None);
        assert_eq!(gpu_timestamp_delta_ms(1, 2, f64::NAN), None);
        assert_eq!(gpu_timestamp_delta_ms(0, 20_000_000_000, 1_000.0), None);
    }
}

#[cfg(test)]
mod vendor_frame_time_delta_tests {
    use super::*;

    #[test]
    fn vendor_delta_preserves_real_elapsed_time_beyond_simulation_cap() {
        assert!((vendor_frame_time_delta_ms(1.0 / 60.0) - 1000.0 / 60.0).abs() < 0.001);
        assert_eq!(vendor_frame_time_delta_ms(0.1), 100.0);
        assert_eq!(vendor_frame_time_delta_ms(0.25), 250.0);
        assert_eq!(vendor_frame_time_delta_ms(2.0), 1000.0);
    }

    #[test]
    fn vendor_delta_is_bounded_and_handles_invalid_values() {
        assert_eq!(vendor_frame_time_delta_ms(0.0), 0.1);
        assert_eq!(vendor_frame_time_delta_ms(-1.0), 0.1);
        assert_eq!(vendor_frame_time_delta_ms(f32::NAN), 0.1);
        assert_eq!(vendor_frame_time_delta_ms(f32::INFINITY), 0.1);
    }
}

#[cfg(test)]
mod raywatcher_canopy_lifecycle_tests {
    #[test]
    fn turning_the_whole_module_off_invalidates_retained_canopy_before_gpu_retention() {
        let source = include_str!("gpu.rs");
        let disabled = source
            .split("if !plan.trace {")
            .nth(1)
            .expect("Raywatcher disabled branch")
            .split("return RasterOverrides::NONE;")
            .next()
            .expect("disabled branch body");
        let invalidation = disabled
            .find("gpu.invalidate_canopy();")
            .expect("retained GPU Canopy state must be invalidated while Raywatcher is off");
        let retention_check = disabled
            .find("self.raywatcher_gpu = Some(gpu);")
            .expect("a completed initializer may be adopted while the GPU is retained");
        assert!(
            invalidation < retention_check,
            "Canopy must be invalidated before deciding whether GPU state can be dropped"
        );
    }
}

#[cfg(test)]
mod gpu_profiler_and_error_tests {
    use super::{supports_encoder_timestamps, UncapturedErrorDeduper};
    use std::time::{Duration, Instant};

    #[test]
    fn encoder_timestamps_require_both_timestamp_features() {
        assert!(!supports_encoder_timestamps(wgpu::Features::empty()));
        assert!(!supports_encoder_timestamps(
            wgpu::Features::TIMESTAMP_QUERY
        ));
        assert!(!supports_encoder_timestamps(
            wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
        ));
        assert!(supports_encoder_timestamps(
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
        ));
    }

    #[test]
    fn uncaptured_error_deduper_suppresses_repeats_and_reports_summary() {
        let mut deduper = UncapturedErrorDeduper::default();
        let start = Instant::now();
        let first = deduper.record("Validation Error A", start);
        assert!(first
            .as_deref()
            .unwrap_or("")
            .contains("Validation Error A"));

        for _ in 0..99 {
            assert!(deduper.record("Validation Error A", start).is_none());
        }
        let summary = deduper.record("Validation Error A", start);
        assert!(
            summary
                .as_deref()
                .unwrap_or("")
                .contains("suppressed 100 repeated occurrence(s)"),
            "expected summary after repeat threshold, got {summary:?}"
        );

        let distinct = deduper.record("Validation Error B", start);
        assert!(distinct
            .as_deref()
            .unwrap_or("")
            .contains("Validation Error B"));

        let after_interval = deduper.record("Validation Error A", start + Duration::from_secs(11));
        assert!(after_interval
            .as_deref()
            .unwrap_or("")
            .contains("suppressed 1 repeated occurrence(s)"));
    }
}

#[cfg(test)]
mod raywatcher_first_use_initialization_tests {
    #[test]
    fn first_use_target_and_dx12_wait_stages_are_bounded_and_logged() {
        let source = include_str!("gpu.rs");
        let start = source
            .find("let targets_started = std::time::Instant::now();")
            .expect("Raywatcher target-creation stage");
        let after_targets = &source[start..];
        let end = after_targets
            .find("[Raywatcher] First-use GPU setup took")
            .expect("Raywatcher first-use completion diagnostic");
        let init = &after_targets[..end];

        assert!(init.contains("Creating GPU targets for render {}x{} / grid {}x{}"));
        assert!(init.contains("GPU target and bind-group creation completed in {:.1}s"));
        let target_source = include_str!("modules/raywatcher/gpu.rs");
        for marker in [
            "Target stage: creating low-resolution grid targets",
            "Target stage: static maps created; allocating full-resolution targets",
            "Target stage: allocating motion vectors, coverage and depth planes",
            "Target stage: creating radiance cache and ReSTIR buffers",
            "Target stage: GPU buffers created; creating shader bind groups",
            "Target stage: all core bind groups created; prewarming volumetric pipelines",
            "Target stage: volumetric prewarm completed; all targets ready",
        ] {
            assert!(
                target_source.contains(marker),
                "missing target stage marker: {marker}"
            );
        }
        assert!(init.contains("GPU target setup did not become idle within 30s"));
        assert!(init.contains("WGSL fallback GPU setup did not become idle within 30s"));
        assert_eq!(
            init.matches("timeout: Some(std::time::Duration::from_secs(30))")
                .count(),
            2,
            "both first-use GPU idle waits must have finite timeouts"
        );
        assert!(!init.contains("timeout: None"));

        assert!(init.contains("Starting DXR pipeline and static scene BLAS/TLAS initialization"));
        assert!(init.contains("DXR initialization returned after {:.1}s (hardware_ready={})"));
    }
}
