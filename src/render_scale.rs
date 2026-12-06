//! Internal render-resolution scaling (Graphics tab → "Resolution scale").
//!
//! The 3D world is drawn into an offscreen target whose size is the window
//! extent multiplied by the chosen percentage (10–200%), then bilinearly
//! blitted into the full-resolution composition view (`scene_view`). The egui
//! UI, the display-gamma ramp and the UNORM present-encode pass stay at native
//! resolution, so menus, minimap and text remain sharp while the expensive
//! terrain/water/scenery/post passes scale with the setting.
//!
//! The offscreen target uses the renderer's sRGB `format` plus a linear (raw)
//! alternate view, exactly like the swapchain/composition intermediates. The
//! upscale samples the sRGB view (hardware decodes once), filters in linear
//! space, and writes to the sRGB composition view (hardware encodes once), so
//! the blit is colour-neutral and never double-encodes.
//!
//! `scaled_extent` is deliberately separate from GPU objects so its bounds are
//! unit-testable without an adapter.

use std::sync::atomic::{AtomicU32, Ordering};

/// Scale a window extent by a percentage and clamp to device limits.
///
/// `percent` is the persisted 10–200 value (100 = native). Out-of-range inputs
/// are clamped to 10–200 before use, and each dimension to
/// `[1, max_dimension]` — a 200% scale on a large window can otherwise exceed
/// `max_texture_dimension_2d`.
pub fn scaled_extent(w: u32, h: u32, percent: f32, max_dimension: u32) -> (u32, u32) {
    let raw = f64::from(percent) / 100.0;
    // `f64::clamp` propagates NaN, so a non-finite input falls back to native.
    let s = if raw.is_finite() {
        raw.clamp(0.1, 2.0)
    } else {
        1.0
    };
    let limit = u64::from(max_dimension.max(1));
    // Widen before rounding so a 200% scale of a large window cannot overflow
    // the intermediate float/int conversion; `as u64` saturates NaN to 0.
    let scale = |v: u32| ((f64::from(v.max(1)) * s).round() as u64).clamp(1, limit) as u32;
    (scale(w), scale(h))
}

fn halton(mut index: u64, base: u64) -> f32 {
    let mut fraction = 1.0f32 / base as f32;
    let mut value = 0.0f32;
    while index > 0 {
        value += (index % base) as f32 * fraction;
        index /= base;
        fraction /= base as f32;
    }
    value
}

fn taa_jitter_for_frame(frame_index: u64, enabled: bool) -> (f32, f32) {
    if !enabled {
        return (0.0, 0.0);
    }
    let sample = frame_index % 8 + 1;
    (halton(sample, 2) - 0.5, halton(sample, 3) - 0.5)
}

fn taa_jitter_mode_changed(previous_jitter: (f32, f32), enabled: bool) -> bool {
    (previous_jitter != (0.0, 0.0)) != enabled
}

/// LOD (mip) bias for the world pass, stored as `f32` bits (`0` = no bias).
///
/// The world atlases are mipmapped, so an upscaled frame would otherwise pick
/// the mips that belong to the *render* resolution and lose the detail the
/// display resolution implies. The figure is the programming guide's
/// `log2(render/display) - 1` while a temporal upscaler runs, and the plain
/// `log2(render/display)` for the resolution slider on its own.
static MIP_BIAS: AtomicU32 = AtomicU32::new(0);

/// Record the bias for the current render/display extent pair.
///
/// Supersampled render sizes use no bias at all, and neither does the slider on
/// its own at 100 %. A temporal upscaler keeps the guide's `- 1` even at a 1.0x
/// ratio, because that is what DLAA is. The result is clamped to `-3..=0` so a
/// degenerate extent can never push a world atlas past its last mip.
pub fn set_mip_bias(render: (u32, u32), display: (u32, u32), temporal: bool) {
    let bias = if render.0 == 0 || render.1 == 0 || display.0 == 0 || display.1 == 0 {
        0.
    } else if render.0 <= display.0 && render.1 <= display.1 {
        let ratio = (render.0 as f32 / display.0 as f32).log2();
        ratio - if temporal { 1. } else { 0. }
    } else {
        0.
    };
    MIP_BIAS.store(bias.clamp(-3., 0.).to_bits(), Ordering::Relaxed);
}

/// Current LOD bias in mip levels; negative biases towards the sharper mips.
pub fn mip_bias() -> f32 {
    f32::from_bits(MIP_BIAS.load(Ordering::Relaxed))
}

/// `exp2` of the bias: the factor that folds a mip bias into a texture gradient.
pub fn mip_gradient_scale() -> f32 {
    mip_bias().exp2()
}

const FXAA_SHADER: &str = r#"
@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) id: u32) -> VOut {
 var o: VOut; let x=f32((id<<1u)&2u); let y=f32(id&2u);
 o.pos=vec4<f32>(x*2.0-1.0,1.0-y*2.0,0.0,1.0); o.uv=vec2<f32>(x,y); return o;
}
fn luma(c:vec3<f32>)->f32{return dot(c,vec3<f32>(0.299,0.587,0.114));}
@fragment fn fs(i:VOut)->@location(0) vec4<f32>{
 let t=1.0/vec2<f32>(textureDimensions(frame));
 let m=textureSample(frame,samp,i.uv).rgb;
 let nw=textureSample(frame,samp,i.uv+vec2<f32>(-1.0,-1.0)*t).rgb;
 let ne=textureSample(frame,samp,i.uv+vec2<f32>(1.0,-1.0)*t).rgb;
 let sw=textureSample(frame,samp,i.uv+vec2<f32>(-1.0,1.0)*t).rgb;
 let se=textureSample(frame,samp,i.uv+vec2<f32>(1.0,1.0)*t).rgb;
 let lm=luma(m); let lnw=luma(nw); let lne=luma(ne); let lsw=luma(sw); let lse=luma(se);
 let lo=min(lm,min(min(lnw,lne),min(lsw,lse))); let hi=max(lm,max(max(lnw,lne),max(lsw,lse)));
 var d=vec2<f32>(-((lnw+lne)-(lsw+lse)),(lnw+lsw)-(lne+lse));
 let reduce=max((lnw+lne+lsw+lse)*0.03125,0.0078125);
 d=clamp(d/(min(abs(d.x),abs(d.y))+reduce),vec2<f32>(-8.0),vec2<f32>(8.0))*t;
 let a=0.5*(textureSample(frame,samp,i.uv+d*(1.0/3.0-0.5)).rgb+textureSample(frame,samp,i.uv+d*(2.0/3.0-0.5)).rgb);
 let b=a*0.5+0.25*(textureSample(frame,samp,i.uv+d*-0.5).rgb+textureSample(frame,samp,i.uv+d*0.5).rgb);
 let lb=luma(b); return vec4<f32>(select(b,a,lb<lo||lb>hi),1.0);
}
"#;

const LANCZOS_SHADER: &str = r#"
@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) id: u32) -> VOut {
    var o: VOut;
    let x = f32((id << 1u) & 2u);
    let y = f32(id & 2u);
    o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    o.uv = vec2<f32>(x, y);
    return o;
}
fn sinc(x: f32) -> f32 {
    if (abs(x) < 0.0001) { return 1.0; }
    let p = 3.141592653589793 * x;
    return sin(p) / p;
}
fn lanczos2(x: f32) -> f32 {
    let a = abs(x);
    if (a >= 2.0) { return 0.0; }
    return sinc(a) * sinc(a * 0.5);
}
@fragment fn fs(i: VOut) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(frame));
    let source = i.uv * vec2<f32>(size) - vec2<f32>(0.5);
    let base = vec2<i32>(floor(source));
    let frac = source - floor(source);
    // Widen the Lanczos support with the downsample footprint to suppress
    // frequencies above the output Nyquist limit instead of merely sharpening.
    let footprint = max(vec2<f32>(1.0), vec2<f32>(size) * abs(vec2<f32>(dpdx(i.uv).x, dpdy(i.uv).y)));
    var sum = vec4<f32>(0.0);
    var weight_sum = 0.0;
    for (var y = -4; y <= 4; y = y + 1) {
        let wy = lanczos2((f32(y) - frac.y) / footprint.y);
        for (var x = -4; x <= 4; x = x + 1) {
            let weight = lanczos2((f32(x) - frac.x) / footprint.x) * wy;
            let p = clamp(base + vec2<i32>(x, y), vec2<i32>(0), size - vec2<i32>(1));
            sum += textureLoad(frame, p, 0) * weight;
            weight_sum += weight;
        }
    }
    return sum / max(weight_sum, 0.0001);
}
"#;

const MITCHELL_SHADER: &str = r#"
@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) id: u32) -> VOut {
    var o: VOut;
    let x = f32((id << 1u) & 2u);
    let y = f32(id & 2u);
    o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    o.uv = vec2<f32>(x, y);
    return o;
}
fn mitchell_netravali(x: f32) -> f32 {
    let a = abs(x);
    let b = 1.0 / 3.0;
    let c = 1.0 / 3.0;
    if (a < 1.0) {
        return ((12.0 - 9.0 * b - 6.0 * c) * a * a * a
            + (-18.0 + 12.0 * b + 6.0 * c) * a * a
            + (6.0 - 2.0 * b)) / 6.0;
    }
    if (a < 2.0) {
        return ((-b - 6.0 * c) * a * a * a
            + (6.0 * b + 30.0 * c) * a * a
            + (-12.0 * b - 48.0 * c) * a
            + (8.0 * b + 24.0 * c)) / 6.0;
    }
    return 0.0;
}
@fragment fn fs(i: VOut) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(frame));
    let source = i.uv * vec2<f32>(size) - vec2<f32>(0.5);
    let base = vec2<i32>(floor(source));
    let frac = source - floor(source);
    // Widen the support by the source/output footprint when reducing a 2x
    // history to the native window extent.
    let footprint = max(
        vec2<f32>(1.0),
        vec2<f32>(size) * abs(vec2<f32>(dpdx(i.uv).x, dpdy(i.uv).y))
    );
    var sum = vec4<f32>(0.0);
    var weight_sum = 0.0;
    for (var y = -4; y <= 4; y = y + 1) {
        let wy = mitchell_netravali((f32(y) - frac.y) / footprint.y);
        for (var x = -4; x <= 4; x = x + 1) {
            let weight = mitchell_netravali((f32(x) - frac.x) / footprint.x) * wy;
            let p = clamp(base + vec2<i32>(x, y), vec2<i32>(0), size - vec2<i32>(1));
            sum += textureLoad(frame, p, 0) * weight;
            weight_sum += weight;
        }
    }
    return sum / max(weight_sum, 0.0001);
}
"#;

const MLAA_EDGE_SHADER: &str = r#"
@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) id: u32) -> VOut {
    var o: VOut;
    let x = f32((id << 1u) & 2u);
    let y = f32(id & 2u);
    o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    o.uv = vec2<f32>(x, y);
    return o;
}
fn luma(c: vec3<f32>) -> f32 { return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)); }
@fragment fn fs(i: VOut) -> @location(0) vec4<f32> {
    let texel = 1.0 / vec2<f32>(textureDimensions(frame));
    let center = luma(textureSampleLevel(frame, samp, i.uv, 0.0).rgb);
    let left = luma(textureSampleLevel(frame, samp, i.uv - vec2<f32>(texel.x, 0.0), 0.0).rgb);
    let right = luma(textureSampleLevel(frame, samp, i.uv + vec2<f32>(texel.x, 0.0), 0.0).rgb);
    let top = luma(textureSampleLevel(frame, samp, i.uv - vec2<f32>(0.0, texel.y), 0.0).rgb);
    let bottom = luma(textureSampleLevel(frame, samp, i.uv + vec2<f32>(0.0, texel.y), 0.0).rgb);
    let low = min(center, min(min(left, right), min(top, bottom)));
    let high = max(center, max(max(left, right), max(top, bottom)));
    let threshold = max(0.045, (high - low) * 0.12);
    let vertical_edge = max(abs(center - left), abs(center - right));
    let horizontal_edge = max(abs(center - top), abs(center - bottom));
    return vec4<f32>(
        smoothstep(threshold, threshold * 2.5, vertical_edge),
        smoothstep(threshold, threshold * 2.5, horizontal_edge),
        0.0,
        1.0
    );
}
"#;

const MLAA_BLEND_SHADER: &str = r#"
@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var edges: texture_2d<f32>;
struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) id: u32) -> VOut {
    var o: VOut;
    let x = f32((id << 1u) & 2u);
    let y = f32(id & 2u);
    o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    o.uv = vec2<f32>(x, y);
    return o;
}
fn clamp_pixel(p: vec2<i32>, size: vec2<i32>) -> vec2<i32> {
    return clamp(p, vec2<i32>(0), size - vec2<i32>(1));
}
fn catmull_rom_weights(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4<f32>(
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3
    );
}
@fragment fn fs(i: VOut) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(frame));
    let p = clamp_pixel(vec2<i32>(i.pos.xy), size);
    let center = textureLoad(frame, p, 0);
    let left_p = clamp_pixel(p + vec2<i32>(-1, 0), size);
    let right_p = clamp_pixel(p + vec2<i32>(1, 0), size);
    let top_p = clamp_pixel(p + vec2<i32>(0, -1), size);
    let bottom_p = clamp_pixel(p + vec2<i32>(0, 1), size);
    let left_edge = textureLoad(edges, left_p, 0).r;
    let right_edge = textureLoad(edges, p, 0).r;
    let top_edge = textureLoad(edges, top_p, 0).g;
    let bottom_edge = textureLoad(edges, p, 0).g;
    var wl = left_edge * 0.30 * (1.0 - max(top_edge, bottom_edge) * 0.35);
    var wr = right_edge * 0.30 * (1.0 - max(top_edge, bottom_edge) * 0.35);
    var wt = top_edge * 0.30 * (1.0 - max(left_edge, right_edge) * 0.35);
    var wb = bottom_edge * 0.30 * (1.0 - max(left_edge, right_edge) * 0.35);
    let total = wl + wr + wt + wb;
    let scale = min(1.0, 0.62 / max(total, 0.0001));
    wl *= scale; wr *= scale; wt *= scale; wb *= scale;
    let result = (center
        + textureLoad(frame, left_p, 0) * wl
        + textureLoad(frame, right_p, 0) * wr
        + textureLoad(frame, top_p, 0) * wt
        + textureLoad(frame, bottom_p, 0) * wb) / (1.0 + wl + wr + wt + wb);
    return vec4<f32>(result.rgb, center.a);
}
"#;

const TAA_SHADER: &str = r#"
struct TaaParams {
    inv_vp: mat4x4<f32>,
    prev_vp: mat4x4<f32>,
    render_size: vec2<f32>,
    output_size: vec2<f32>,
    history_valid: u32,
    clipping_mode: u32,
    jitter_delta: vec2<f32>,
    history_weight: f32,
    history_filter: u32,
    _pad3: vec2<u32>,
};
@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var scene_depth: texture_depth_2d;
@group(0) @binding(3) var object_mv: texture_2d<f32>;
@group(0) @binding(4) var object_coverage: texture_2d<f32>;
@group(0) @binding(5) var history_color: texture_2d<f32>;
@group(0) @binding(6) var history_depth: texture_2d<f32>;
@group(0) @binding(7) var<uniform> params: TaaParams;

struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) id: u32) -> VOut {
    var o: VOut;
    let x = f32((id << 1u) & 2u);
    let y = f32(id & 2u);
    o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    o.uv = vec2<f32>(x, y);
    return o;
}
struct TaaOut {
    @location(0) color: vec4<f32>,
    @location(1) depth: f32,
};
fn clamp_pixel(p: vec2<i32>, size: vec2<i32>) -> vec2<i32> {
    return clamp(p, vec2<i32>(0), size - vec2<i32>(1));
}
fn sample_history_catmull_rom(uv: vec2<f32>, half_texel: vec2<f32>, size: vec2<i32>) -> vec3<f32> {
    let dimensions = vec2<f32>(size);
    let texel_size = 1.0 / dimensions;
    let sample_pos = clamp(uv, half_texel, vec2<f32>(1.0) - half_texel) * dimensions;
    let tex_pos1 = floor(sample_pos - vec2<f32>(0.5)) + vec2<f32>(0.5);
    let f = sample_pos - tex_pos1;

    // Catmull-Rom weights for a four-texel footprint on each axis.
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = vec2<f32>(1.0) + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);

    // Combine the middle pair per axis so hardware bilinear filtering can
    // evaluate their weighted contribution in one fetch.
    let w12 = w1 + w2;
    let offset12 = w2 / max(w12, vec2<f32>(1e-5));
    let uv0 = clamp((tex_pos1 - vec2<f32>(1.0)) * texel_size, half_texel, vec2<f32>(1.0) - half_texel);
    let uv12 = clamp((tex_pos1 + offset12) * texel_size, half_texel, vec2<f32>(1.0) - half_texel);
    let uv3 = clamp((tex_pos1 + vec2<f32>(2.0)) * texel_size, half_texel, vec2<f32>(1.0) - half_texel);

    var result = vec3<f32>(0.0);
    result += textureSampleLevel(history_color, samp, vec2<f32>(uv0.x, uv0.y), 0.0).rgb * w0.x * w0.y;
    result += textureSampleLevel(history_color, samp, vec2<f32>(uv12.x, uv0.y), 0.0).rgb * w12.x * w0.y;
    result += textureSampleLevel(history_color, samp, vec2<f32>(uv3.x, uv0.y), 0.0).rgb * w3.x * w0.y;

    result += textureSampleLevel(history_color, samp, vec2<f32>(uv0.x, uv12.y), 0.0).rgb * w0.x * w12.y;
    result += textureSampleLevel(history_color, samp, vec2<f32>(uv12.x, uv12.y), 0.0).rgb * w12.x * w12.y;
    result += textureSampleLevel(history_color, samp, vec2<f32>(uv3.x, uv12.y), 0.0).rgb * w3.x * w12.y;

    result += textureSampleLevel(history_color, samp, vec2<f32>(uv0.x, uv3.y), 0.0).rgb * w0.x * w3.y;
    result += textureSampleLevel(history_color, samp, vec2<f32>(uv12.x, uv3.y), 0.0).rgb * w12.x * w3.y;
    result += textureSampleLevel(history_color, samp, vec2<f32>(uv3.x, uv3.y), 0.0).rgb * w3.x * w3.y;
    return result;
}

fn rgb_to_ycocg(rgb: vec3<f32>) -> vec3<f32> {
    let co = rgb.r - rgb.b;
    let t = rgb.b + co * 0.5;
    let cg = rgb.g - t;
    let y = t + cg * 0.5;
    return vec3<f32>(y, co, cg);
}
fn ycocg_to_rgb(value: vec3<f32>) -> vec3<f32> {
    let t = value.x - value.z * 0.5;
    let g = value.z + t;
    let b = t - value.y * 0.5;
    let r = b + value.y;
    return vec3<f32>(r, g, b);
}
fn catmull_rom_weights(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4<f32>(
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3
    );
}
@fragment fn fs(i: VOut) -> TaaOut {
    let size = vec2<i32>(textureDimensions(frame));
    let history_size = vec2<i32>(textureDimensions(history_color));
    let history_extent = vec2<f32>(history_size);
    let output_extent = params.output_size;
    let render_size = vec2<f32>(size);
    let output_pixel = clamp_pixel(vec2<i32>(i.pos.xy), history_size);
    let uv = (vec2<f32>(output_pixel) + vec2<f32>(0.5)) / history_extent;
    let render_position = uv * render_size - vec2<f32>(0.5);
    let base_pixel = vec2<i32>(floor(render_position));
    let fraction = fract(render_position);
    let weights_x = catmull_rom_weights(fraction.x);
    let weights_y = catmull_rom_weights(fraction.y);
    let p = clamp_pixel(vec2<i32>(round(render_position)), size);
    var reconstructed = vec3<f32>(0.0);
    var reconstruction_min = vec3<f32>(1e30);
    var reconstruction_max = vec3<f32>(-1e30);
    var weight_sum = 0.0;
    for (var oy = -1; oy <= 2; oy = oy + 1) {
        for (var ox = -1; ox <= 2; ox = ox + 1) {
            let sample_weight = weights_x[u32(ox + 1)] * weights_y[u32(oy + 1)];
            let sample_pixel = clamp_pixel(base_pixel + vec2<i32>(ox, oy), size);
            let sample_color = textureLoad(frame, sample_pixel, 0).rgb;
            reconstructed += sample_color * sample_weight;
            reconstruction_min = min(reconstruction_min, sample_color);
            reconstruction_max = max(reconstruction_max, sample_color);
            weight_sum += sample_weight;
        }
    }
    let current_alpha = textureSampleLevel(frame, samp, uv, 0.0).a;
    let current_rgb = clamp(reconstructed / max(weight_sum, 1e-5), reconstruction_min, reconstruction_max);
    let current = vec4<f32>(current_rgb, current_alpha);
    let depth = textureLoad(scene_depth, p, 0);
    let covered = textureLoad(object_coverage, p, 0).r;
    // Reprojection must start from the render-resolution sample that supplied
    // this depth/motion, not the output pixel center used for reconstruction.
    let render_uv = (vec2<f32>(p) + vec2<f32>(0.5)) / render_size;

    var previous_uv = uv;
    var expected_previous_depth = depth;
    var reprojection_valid = false;
    if params.history_valid != 0u {
        let ndc_xy = vec2<f32>(render_uv.x * 2.0 - 1.0, (1.0 - render_uv.y) * 2.0 - 1.0);
        var previous_clip: vec4<f32>;
        if depth <= 1e-6 {
            // Reproject sky at infinity using rotation only.
            let p_far = params.inv_vp * vec4<f32>(ndc_xy, 0.0, 1.0);
            let p_near = params.inv_vp * vec4<f32>(ndc_xy, 1.0, 1.0);
            let dir = p_far.xyz * (1.0 / max(abs(p_far.w), 1e-8)) * sign(p_far.w)
                    - p_near.xyz * (1.0 / max(abs(p_near.w), 1e-8)) * sign(p_near.w);
            previous_clip = params.prev_vp * vec4<f32>(dir, 0.0);
            expected_previous_depth = 0.0;
        } else {
            let world = params.inv_vp * vec4<f32>(ndc_xy, depth, 1.0);
            previous_clip = params.prev_vp * world;
        }
        if abs(previous_clip.w) > 1e-8 {
            let previous_ndc = previous_clip.xy / previous_clip.w;
            previous_uv = vec2<f32>(
                (previous_ndc.x + 1.0) * 0.5,
                (1.0 - previous_ndc.y) * 0.5
            ) + (uv - render_uv);
            if depth > 1e-6 {
                expected_previous_depth = previous_clip.z / previous_clip.w;
            }
            reprojection_valid = true;
        }
    }

    // Dynamic surfaces provide their own unjittered pixel-space motion.
    // Convert it to the actual jittered history coordinates.
    if covered > 0.5 {
        let object_motion = textureLoad(object_mv, p, 0).xy;
        previous_uv = uv
            + object_motion / render_size
            + params.jitter_delta / output_extent;
        reprojection_valid = true;
    }

    let half_texel = vec2<f32>(0.5) / history_extent;
    let inside = all(previous_uv >= half_texel) && all(previous_uv <= vec2<f32>(1.0) - half_texel);
    var history_weight = 0.0;
    if params.history_valid != 0u && reprojection_valid && inside {
        if covered > 0.5 {
            // The object motion attachment is authoritative; reduce feedback
            // as per-frame motion grows because it carries no previous depth.
            let object_motion = textureLoad(object_mv, p, 0).xy;
            let output_motion = object_motion * output_extent / render_size;
            let motion_confidence = clamp(1.0 - length(output_motion) * 0.06, 0.10, 1.0);
            history_weight = min(params.history_weight, 0.60) * motion_confidence;
        } else {
            let previous_pixel = clamp_pixel(vec2<i32>(previous_uv * history_extent), history_size);
            let stored_depth = textureLoad(history_depth, previous_pixel, 0).r;
            let depth_tolerance = max(0.001, abs(expected_previous_depth) * 0.025);
            if abs(stored_depth - expected_previous_depth) <= depth_tolerance {
                // Static geometry still moves in screen space when the camera turns.
                // Reduce stale feedback as the reprojection distance grows so fast
                // pans do not drag softened edges across several pixels.
                let camera_motion_pixels = length((previous_uv - uv) * history_extent);
                let camera_motion_confidence =
                    clamp(1.0 - camera_motion_pixels * 0.10, 0.20, 1.0);
                history_weight = params.history_weight * camera_motion_confidence;
            }
        }
    }

    // Neighborhood clipping prevents stale history from producing trails
    // outside the current frame's local color envelope.
    var neighborhood_min = rgb_to_ycocg(current.rgb);
    var neighborhood_max = neighborhood_min;
    var neighborhood_sum = vec3<f32>(0.0);
    var neighborhood_sum_sq = vec3<f32>(0.0);
    for (var oy = -1; oy <= 1; oy = oy + 1) {
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            let q = clamp_pixel(p + vec2<i32>(ox, oy), size);
            let sample_color = rgb_to_ycocg(textureLoad(frame, q, 0).rgb);
            neighborhood_min = min(neighborhood_min, sample_color);
            neighborhood_max = max(neighborhood_max, sample_color);
            neighborhood_sum += sample_color;
            neighborhood_sum_sq += sample_color * sample_color;
        }
    }
    var clip_min = neighborhood_min - vec3<f32>(0.02, 0.04, 0.04);
    var clip_max = neighborhood_max + vec3<f32>(0.02, 0.04, 0.04);
    if params.clipping_mode == 1u {
        // Variance clipping uses first and second moments of the current 3x3.
        // A small floor prevents near-uniform regions becoming a zero-width box.
        let mean = neighborhood_sum / 9.0;
        let variance = max(neighborhood_sum_sq / 9.0 - mean * mean, vec3<f32>(0.0));
        let sigma = sqrt(variance) * 1.25 + vec3<f32>(0.002, 0.004, 0.004);
        clip_min = mean - sigma;
        clip_max = mean + sigma;
    }
    var previous_color: vec3<f32>;
    if params.history_filter == 1u {
        previous_color = sample_history_catmull_rom(previous_uv, half_texel, history_size);
    } else {
        previous_color = textureSampleLevel(
            history_color,
            samp,
            clamp(previous_uv, half_texel, vec2<f32>(1.0) - half_texel),
            0.0
        ).rgb;
    }
    let previous_ycocg = rgb_to_ycocg(previous_color);
    let clipped_history = clamp(previous_ycocg, clip_min, clip_max);
    let resolved = mix(current.rgb, ycocg_to_rgb(clipped_history), history_weight);

    var out: TaaOut;
    out.color = vec4<f32>(resolved, current.a);
    out.depth = depth;
    return out;
}
"#;

const SHADER: &str = r#"
@group(0) @binding(0) var frame:texture_2d<f32>;
@group(0) @binding(1) var samp:sampler;
struct VOut { @builtin(position) pos:vec4<f32>, @location(0) uv:vec2<f32> };
@vertex fn vs(@builtin(vertex_index) id:u32)->VOut {
 var o:VOut;
 let x=f32((id<<1u)&2u);let y=f32(id&2u);
 o.pos=vec4<f32>(x*2.-1.,1.-y*2.,0.,1.);
 o.uv=vec2<f32>(x,y);
 return o;
}
@fragment fn fs(i:VOut)->@location(0) vec4<f32> {
 return vec4<f32>(textureSample(frame,samp,i.uv).rgb,1.);
}
"#;

fn edge_texture(device: &wgpu::Device, w: u32, h: u32) -> crate::mem_stats::TrackedGpuTexture {
    let format = wgpu::TextureFormat::Rgba8Unorm;
    crate::mem_stats::TrackedGpuTexture::new(
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("MLAA edge map"),
            size: wgpu::Extent3d {
                width: w.max(1),
                height: h.max(1),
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
        crate::mem_stats::texture_allocation_bytes(format, w, h, 1, 1, 1),
    )
}

fn taa_depth_texture(device: &wgpu::Device, w: u32, h: u32) -> crate::mem_stats::TrackedGpuTexture {
    let format = wgpu::TextureFormat::R32Float;
    crate::mem_stats::TrackedGpuTexture::new(
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("TAA history depth"),
            size: wgpu::Extent3d {
                width: w.max(1),
                height: h.max(1),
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
        crate::mem_stats::texture_allocation_bytes(format, w, h, 1, 1, 1),
    )
}

fn target_texture(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    w: u32,
    h: u32,
) -> crate::mem_stats::TrackedGpuTexture {
    let alternate = [format.remove_srgb_suffix()];
    crate::mem_stats::TrackedGpuTexture::new(
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("scaled world render target"),
            size: wgpu::Extent3d {
                width: w.max(1),
                height: h.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            // `COPY_DST` is what lets Raywatcher replace this target's contents with
            // its filtered ray image after the raster pass: the upscaler reads this
            // texture, so the ray image must land in it rather than in a second
            // target the upscaler would not know about.
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: if format.is_srgb() { &alternate } else { &[] },
        }),
        crate::mem_stats::Category::RenderTarget,
        crate::mem_stats::texture_allocation_bytes(format, w, h, 1, 1, 1),
    )
}

/// Keep ping-pong color and depth history below a conservative allocation budget.
/// The estimate reserves 24 bytes per texel (8-byte color plus 4-byte depth in
/// each of two history slots), deliberately overestimating common 8-bit targets.
const TAA_HISTORY_BUDGET_BYTES: u64 = 512 * 1024 * 1024;

fn taa_history_estimated_bytes(extent: (u32, u32)) -> u64 {
    u64::from(extent.0.max(1))
        .saturating_mul(u64::from(extent.1.max(1)))
        .saturating_mul(24)
}

/// Native or 2x-per-axis temporal history, bounded by texture and memory limits.
/// 200% uses four times as many history texels as the output; if even native
/// history exceeds the budget, reduce it proportionally rather than risking OOM.
fn taa_history_extent(
    output_extent: (u32, u32),
    history_scale: u8,
    max_dimension: u32,
) -> (u32, u32) {
    let (width, height) = (output_extent.0.max(1), output_extent.1.max(1));
    let native = (width, height);
    let limit = max_dimension.max(1);
    let doubled = (width.saturating_mul(2), height.saturating_mul(2));
    if history_scale >= 200
        && width <= limit / 2
        && height <= limit / 2
        && taa_history_estimated_bytes(doubled) <= TAA_HISTORY_BUDGET_BYTES
    {
        return doubled;
    }
    if taa_history_estimated_bytes(native) <= TAA_HISTORY_BUDGET_BYTES {
        return native;
    }

    let max_pixels = TAA_HISTORY_BUDGET_BYTES / 24;
    let scale = (max_pixels as f64 / (u64::from(width) * u64::from(height)) as f64).sqrt();
    let mut bounded = (
        (width as f64 * scale).floor().max(1.0) as u32,
        (height as f64 * scale).floor().max(1.0) as u32,
    );
    while u64::from(bounded.0) * u64::from(bounded.1) > max_pixels {
        if bounded.0 >= bounded.1 && bounded.0 > 1 {
            bounded.0 -= 1;
        } else if bounded.1 > 1 {
            bounded.1 -= 1;
        } else {
            break;
        }
    }
    bounded
}

/// Detect a discontinuous view-projection change even when the caller did not
/// explicitly flag a camera cut. A normal frame-to-frame pan is far below these
/// thresholds; a teleport or a large one-frame rotation discards stale history.
fn taa_camera_discontinuity(previous: glam::Mat4, current: glam::Mat4) -> bool {
    let previous = previous.to_cols_array();
    let current = current.to_cols_array();
    let mut max_delta = 0.0f32;
    let mut delta_squared = 0.0f32;
    for (before, after) in previous.into_iter().zip(current) {
        if !before.is_finite() || !after.is_finite() {
            return true;
        }
        let delta = (after - before).abs();
        max_delta = max_delta.max(delta);
        delta_squared += delta * delta;
    }
    max_delta > 2.0 || delta_squared > 3.0
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TaaParams {
    inv_vp: [[f32; 4]; 4],
    prev_vp: [[f32; 4]; 4],
    render_size: [f32; 2],
    output_size: [f32; 2],
    history_valid: u32,
    clipping_mode: u32,
    jitter_delta: [f32; 2],
    history_weight: f32,
    history_filter: u32,
    tail_pad: [u32; 2],
}

/// Offscreen world target plus the fullscreen bilinear upscale pipeline.
pub struct RenderScale {
    format: wgpu::TextureFormat,
    frame: Option<crate::mem_stats::TrackedGpuTexture>,
    sampler: wgpu::Sampler,
    pipeline: wgpu::RenderPipeline,
    fxaa_pipeline: wgpu::RenderPipeline,
    lanczos_pipeline: wgpu::RenderPipeline,
    mitchell_pipeline: wgpu::RenderPipeline,
    mlaa_edge_pipeline: wgpu::RenderPipeline,
    mlaa_blend_pipeline: wgpu::RenderPipeline,
    mlaa_blend_layout: wgpu::BindGroupLayout,
    aa_frame: Option<crate::mem_stats::TrackedGpuTexture>,
    mlaa_edges: Option<crate::mem_stats::TrackedGpuTexture>,
    aa_extent: (u32, u32),
    taa_layout: wgpu::BindGroupLayout,
    taa_pipeline: wgpu::RenderPipeline,
    taa_params: crate::mem_stats::TrackedGpuBuffer,
    taa_history_color: [Option<crate::mem_stats::TrackedGpuTexture>; 2],
    taa_history_depth: [Option<crate::mem_stats::TrackedGpuTexture>; 2],
    taa_extent: (u32, u32),
    taa_history_index: usize,
    taa_history_valid: bool,
    taa_previous_vp: Option<glam::Mat4>,
    taa_previous_jitter: (f32, f32),
    taa_current_jitter: (f32, f32),
    taa_frame_index: u64,
    layout: wgpu::BindGroupLayout,
    /// Lazily built FSR 1 spatial upscaler; only used while
    /// `upscaling == Fsr1` and both axes are inside EASU's supported range.
    fsr1: Option<crate::fsr1_gpu::Fsr1Gpu>,
    /// Lazily allocated reference SMAA pass chain and lookup textures.
    smaa: Option<crate::smaa_gpu::SmaaGpu>,
    smaa_failed: bool,
    /// Lazily built Intel CMAA2 compute passes and their bounded work lists.
    cmaa2: Option<crate::cmaa2_gpu::Cmaa2Gpu>,
    cmaa2_failed: bool,
    input_extent: (u32, u32),
    output_extent: (u32, u32),
}

impl RenderScale {
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        w: u32,
        h: u32,
        output_w: u32,
        output_h: u32,
    ) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("resolution scale layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("resolution scale WGSL"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("resolution scale pipeline layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("resolution scale blit"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs",
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs",
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
        });
        let fxaa_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("FXAA spatial antialiasing WGSL"),
            source: wgpu::ShaderSource::Wgsl(FXAA_SHADER.into()),
        });
        let fxaa_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("FXAA spatial antialiasing"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &fxaa_shader,
                entry_point: "vs",
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &fxaa_shader,
                entry_point: "fs",
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
        });
        let lanczos_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Lanczos-2 SSAA resolve WGSL"),
            source: wgpu::ShaderSource::Wgsl(LANCZOS_SHADER.into()),
        });
        let lanczos_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Lanczos-2 SSAA resolve"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &lanczos_shader,
                entry_point: "vs",
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &lanczos_shader,
                entry_point: "fs",
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
        });
        let mitchell_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Mitchell-Netravali temporal history resolve WGSL"),
            source: wgpu::ShaderSource::Wgsl(MITCHELL_SHADER.into()),
        });
        let mitchell_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Mitchell-Netravali temporal history resolve"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &mitchell_shader,
                entry_point: "vs",
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &mitchell_shader,
                entry_point: "fs",
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
        });
        let mlaa_edge_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("MLAA edge detection WGSL"),
            source: wgpu::ShaderSource::Wgsl(MLAA_EDGE_SHADER.into()),
        });
        let mlaa_edge_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("MLAA edge detection"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &mlaa_edge_shader,
                entry_point: "vs",
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &mlaa_edge_shader,
                entry_point: "fs",
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
        });
        let mlaa_blend_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("MLAA blend layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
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
        let mlaa_blend_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("MLAA blend pipeline layout"),
                bind_group_layouts: &[&mlaa_blend_layout],
                push_constant_ranges: &[],
            });
        let mlaa_blend_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("MLAA neighborhood blend WGSL"),
            source: wgpu::ShaderSource::Wgsl(MLAA_BLEND_SHADER.into()),
        });
        let mlaa_blend_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("MLAA neighborhood blend"),
            layout: Some(&mlaa_blend_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &mlaa_blend_shader,
                entry_point: "vs",
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &mlaa_blend_shader,
                entry_point: "fs",
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
        });
        let taa_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("TAA temporal resolve layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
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
            ],
        });
        let taa_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("TAA temporal resolve pipeline layout"),
            bind_group_layouts: &[&taa_layout],
            push_constant_ranges: &[],
        });
        let taa_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("TAA temporal resolve WGSL"),
            source: wgpu::ShaderSource::Wgsl(TAA_SHADER.into()),
        });
        let taa_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("TAA temporal resolve"),
            layout: Some(&taa_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &taa_shader,
                entry_point: "vs",
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &taa_shader,
                entry_point: "fs",
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::R32Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
        });
        let taa_params = crate::mem_stats::TrackedGpuBuffer::new(
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("TAA temporal resolve parameters"),
                size: std::mem::size_of::<TaaParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            crate::mem_stats::Category::Other,
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("resolution scale sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        Self {
            format,
            frame: None,
            sampler,
            pipeline,
            fxaa_pipeline,
            lanczos_pipeline,
            mitchell_pipeline,
            mlaa_edge_pipeline,
            mlaa_blend_pipeline,
            mlaa_blend_layout,
            aa_frame: None,
            mlaa_edges: None,
            aa_extent: (0, 0),
            taa_layout,
            taa_pipeline,
            taa_params,
            taa_history_color: [None, None],
            taa_history_depth: [None, None],
            taa_extent: (0, 0),
            taa_history_index: 0,
            taa_history_valid: false,
            taa_previous_vp: None,
            taa_previous_jitter: (0.0, 0.0),
            taa_current_jitter: (0.0, 0.0),
            taa_frame_index: 0,
            layout,
            fsr1: None,
            smaa: None,
            smaa_failed: false,
            cmaa2: None,
            cmaa2_failed: false,
            input_extent: (w, h),
            output_extent: (output_w, output_h),
        }
    }

    /// Ensure the offscreen render target is allocated at `self.input_extent`.
    pub fn ensure_frame(&mut self, device: &wgpu::Device) {
        if self.frame.is_none() {
            let (w, h) = self.input_extent;
            self.frame = Some(target_texture(device, self.format, w, h));
        }
    }

    /// Drop the offscreen render target (and any FSR 1 intermediate) when the
    /// frame loop renders directly into the native composition view.
    pub fn release_frame(&mut self) {
        self.frame = None;
        self.fsr1 = None;
        self.smaa = None;
        self.smaa_failed = false;
        self.cmaa2 = None;
        self.cmaa2_failed = false;
        self.aa_frame = None;
        self.mlaa_edges = None;
        self.aa_extent = (0, 0);
    }

    /// Invalidate accumulated frames after a camera cut, world switch, or
    /// disabling standalone TAA/TAAU. The next temporal frame starts without history.
    pub fn reset_taa_history(&mut self) {
        self.taa_history_valid = false;
        self.taa_previous_vp = None;
        self.taa_previous_jitter = (0.0, 0.0);
        self.taa_frame_index = 0;
    }

    /// Release the ping-pong images when neither TAA nor TAAU is selected. This avoids
    /// retaining two full-resolution color and depth histories after a toggle.
    pub fn release_taa_history(&mut self) {
        self.reset_taa_history();
        self.taa_history_color = [None, None];
        self.taa_history_depth = [None, None];
        self.taa_extent = (0, 0);
    }

    fn ensure_taa_targets(&mut self, device: &wgpu::Device, history_scale: u8) {
        let extent = taa_history_extent(
            self.output_extent,
            history_scale,
            device.limits().max_texture_dimension_2d,
        );
        if self.taa_extent != extent || self.taa_history_color[0].is_none() {
            let (w, h) = extent;
            self.taa_history_color = [
                Some(target_texture(device, self.format, w, h)),
                Some(target_texture(device, self.format, w, h)),
            ];
            self.taa_history_depth = [
                Some(taa_depth_texture(device, w, h)),
                Some(taa_depth_texture(device, w, h)),
            ];
            self.taa_extent = extent;
            self.taa_history_index = 0;
            self.taa_history_valid = false;
            self.taa_previous_vp = None;
            self.taa_frame_index = 0;
        }
    }

    /// Apply an 8-phase Halton jitter measured in display pixels. The history
    /// storage resolution does not change the projection's jitter amplitude.
    /// SMAA+TAA disables camera jitter because its final spatial edge resolve otherwise
    /// swims between samples; temporal history and motion reprojection remain enabled.
    /// The sequence advances only after the matching history resolve is submitted.
    pub fn taa_jittered_matrix(
        &mut self,
        matrix: glam::Mat4,
        reset: bool,
        history_scale: u8,
        max_dimension: u32,
        temporal_jitter: bool,
    ) -> glam::Mat4 {
        let history_extent = taa_history_extent(self.output_extent, history_scale, max_dimension);
        // A change between jittered TAA and stable TAAU/SMAA+TAA must not
        // reuse history sampled with the other projection offset.
        if reset
            || self.taa_extent != history_extent
            || taa_jitter_mode_changed(self.taa_previous_jitter, temporal_jitter)
        {
            self.reset_taa_history();
        }
        let jitter = taa_jitter_for_frame(self.taa_frame_index, temporal_jitter);
        self.taa_current_jitter = jitter;
        let mut shear = glam::Mat4::IDENTITY;
        shear.w_axis = glam::Vec4::new(
            2.0 * jitter.0 / self.output_extent.0.max(1) as f32,
            -2.0 * jitter.1 / self.output_extent.1.max(1) as f32,
            0.0,
            1.0,
        );
        shear * matrix
    }

    pub fn taa_jitter(&self) -> (f32, f32) {
        self.taa_current_jitter
    }

    /// Reproject and accumulate at the selected history resolution. When input
    /// and output extents differ this becomes temporal upscaling: current
    /// colour/depth and motion are sampled at render resolution.
    pub fn taa_present(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target: &wgpu::TextureView,
        depth: &wgpu::Texture,
        object_mv: &wgpu::TextureView,
        object_coverage: &wgpu::TextureView,
        current_vp: glam::Mat4,
        camera_cut: bool,
        apply_smaa: bool,
        history_scale: u8,
        history_clip: crate::view_settings::TaaHistoryClip,
        history_filter: crate::view_settings::TaaHistoryFilter,
    ) {
        self.ensure_taa_targets(device, history_scale);
        let automatic_camera_cut = self
            .taa_previous_vp
            .map(|previous| taa_camera_discontinuity(previous, current_vp))
            .unwrap_or(false);
        if camera_cut || automatic_camera_cut {
            self.taa_history_valid = false;
            self.taa_previous_vp = None;
            self.taa_previous_jitter = (0.0, 0.0);
        }

        let next_index = 1 - self.taa_history_index;
        let previous_vp = self.taa_previous_vp.unwrap_or(current_vp);
        let params = TaaParams {
            inv_vp: current_vp.inverse().to_cols_array_2d(),
            prev_vp: previous_vp.to_cols_array_2d(),
            render_size: [self.input_extent.0 as f32, self.input_extent.1 as f32],
            output_size: [self.output_extent.0 as f32, self.output_extent.1 as f32],
            history_valid: u32::from(self.taa_history_valid),
            clipping_mode: history_clip.shader_mode(),
            jitter_delta: [
                self.taa_previous_jitter.0 - self.taa_current_jitter.0,
                self.taa_previous_jitter.1 - self.taa_current_jitter.1,
            ],
            // The SMAA hybrid applies its spatial resolve after temporal accumulation;
            // a lower history weight helps it track camera motion without dragging edges.
            history_weight: if apply_smaa { 0.76 } else { 0.90 },
            history_filter: history_filter.shader_mode(),
            tail_pad: [0; 2],
        };
        queue.write_buffer(&self.taa_params, 0, bytemuck::bytes_of(&params));

        let source_view = self.view();
        // Temporal accumulation must see the unfiltered jittered samples. Applying
        // SMAA before history made every frame spatially softer and accumulated that
        // softness for the full history lifetime. Reserve a native output target and
        // apply one SMAA resolve after the TAA frame has been reconstructed.
        let smaa_output_view = if apply_smaa {
            self.ensure_aa_frame(device);
            if self.smaa.is_none() && !self.smaa_failed {
                match crate::smaa_gpu::SmaaGpu::new(device, queue, self.format, self.output_extent)
                {
                    Ok(smaa) => self.smaa = Some(smaa),
                    Err(error) => {
                        eprintln!(
                            "SMAA+TAA could not initialize SMAA; using temporal AA alone: {error}"
                        );
                        self.smaa_failed = true;
                    }
                }
            }
            self.smaa.as_ref().map(|_| {
                self.aa_frame
                    .as_ref()
                    .unwrap()
                    .create_view(&Default::default())
            })
        } else {
            None
        };
        let current_view = &source_view;
        let depth_view = depth.create_view(&wgpu::TextureViewDescriptor {
            aspect: wgpu::TextureAspect::All,
            ..Default::default()
        });
        let previous_color_view = self.taa_history_color[self.taa_history_index]
            .as_ref()
            .unwrap()
            .create_view(&Default::default());
        let previous_depth_view = self.taa_history_depth[self.taa_history_index]
            .as_ref()
            .unwrap()
            .create_view(&Default::default());
        let resolved_color_view = self.taa_history_color[next_index]
            .as_ref()
            .unwrap()
            .create_view(&Default::default());
        let resolved_depth_view = self.taa_history_depth[next_index]
            .as_ref()
            .unwrap()
            .create_view(&Default::default());

        let resolve_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("TAA temporal resolve bindings"),
            layout: &self.taa_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&current_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(object_mv),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(object_coverage),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&previous_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&previous_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: self.taa_params.as_entire_binding(),
                },
            ],
        });
        let present_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("TAA resolved frame presentation"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&resolved_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("TAA resolve and present"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("TAA temporal accumulation"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &resolved_color_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &resolved_depth_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.taa_pipeline);
            pass.set_bind_group(0, &resolve_group, &[]);
            pass.draw(0..3, 0..1);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("TAA resolved frame present"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: smaa_output_view.as_ref().unwrap_or(target),
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(if self.taa_extent == self.output_extent {
                &self.pipeline
            } else {
                &self.mitchell_pipeline
            });
            pass.set_bind_group(0, &present_group, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit(Some(encoder.finish()));

        if let (Some(smaa), Some(smaa_input)) = (self.smaa.as_ref(), smaa_output_view.as_ref()) {
            smaa.present(device, queue, smaa_input, target);
        }

        self.taa_history_index = next_index;
        self.taa_history_valid = true;
        self.taa_previous_vp = Some(current_vp);
        self.taa_previous_jitter = self.taa_current_jitter;
        self.taa_frame_index = self.taa_frame_index.wrapping_add(1);
        self.fsr1 = None;
    }

    fn ensure_aa_frame(&mut self, device: &wgpu::Device) {
        if self.aa_extent != self.output_extent || self.aa_frame.is_none() {
            let (w, h) = self.output_extent;
            self.aa_frame = Some(target_texture(device, self.format, w, h));
            self.mlaa_edges = None;
            self.aa_extent = self.output_extent;
        }
    }

    fn ensure_mlaa_targets(&mut self, device: &wgpu::Device) {
        self.ensure_aa_frame(device);
        if self.mlaa_edges.is_none() {
            let (w, h) = self.output_extent;
            self.mlaa_edges = Some(edge_texture(device, w, h));
        }
    }

    fn fxaa_present(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target: &wgpu::TextureView,
        source: &wgpu::TextureView,
    ) {
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("FXAA final pass source"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(source),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("FXAA final pass"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("FXAA final pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.fxaa_pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit(Some(encoder.finish()));
    }

    fn mlaa_present(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target: &wgpu::TextureView,
        source: &wgpu::TextureView,
    ) {
        let edge_view = self
            .mlaa_edges
            .as_ref()
            .unwrap()
            .create_view(&Default::default());
        let edge_source = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("MLAA edge source"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(source),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        let blend_source = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("MLAA neighborhood source"),
            layout: &self.mlaa_blend_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(source),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&edge_view),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("MLAA edge and neighborhood passes"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("MLAA edge detection"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &edge_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.mlaa_edge_pipeline);
            pass.set_bind_group(0, &edge_source, &[]);
            pass.draw(0..3, 0..1);
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("MLAA neighborhood blend"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.mlaa_blend_pipeline);
            pass.set_bind_group(0, &blend_source, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit(Some(encoder.finish()));
    }

    /// Reallocate the offscreen target when the window or the scale changes.
    /// The pipeline, layout and sampler are size-independent and are reused.
    pub fn resize(&mut self, device: &wgpu::Device, w: u32, h: u32, output_w: u32, output_h: u32) {
        if self.input_extent != (w, h) {
            self.reset_taa_history();
            self.input_extent = (w, h);
            if self.frame.is_some() {
                self.frame = Some(target_texture(device, self.format, w, h));
            }
        }
        if self.output_extent != (output_w, output_h) {
            self.output_extent = (output_w, output_h);
            if self.cmaa2.is_none() {
                self.cmaa2_failed = false;
            }
            if let Some(fsr1) = &mut self.fsr1 {
                fsr1.resize(device, self.output_extent);
            }
            if let Some(smaa) = &mut self.smaa {
                smaa.resize(device, self.output_extent);
            }
            let cmaa2_resize_error = self
                .cmaa2
                .as_mut()
                .and_then(|cmaa2| cmaa2.resize(device, self.output_extent).err());
            if let Some(error) = cmaa2_resize_error {
                eprintln!("CMAA2 could not resize; using the normal presentation filter: {error}");
                self.cmaa2 = None;
                self.cmaa2_failed = true;
            }
        }
    }

    /// The raw texture; used by the FSR path to copy the world frame into
    /// its native target.
    pub fn texture(&self) -> &wgpu::Texture {
        self.frame
            .as_ref()
            .expect("RenderScale::ensure_frame must be called before texture()")
    }

    /// Extent the world is currently rendered at. The frame loop compares this
    /// with the extent it wants (see the `upscaler_running` check in
    /// `src/gpu.rs`) so a provider that failed to initialise cannot leave the
    /// world at a reduced resolution.
    pub fn input_extent(&self) -> (u32, u32) {
        self.input_extent
    }

    /// sRGB view the world is rendered into.
    pub fn view(&self) -> wgpu::TextureView {
        self.texture().create_view(&Default::default())
    }

    /// Raw (encoded-space) view for legacy alpha-blended scenery passes; must
    /// alias the same texture as [`Self::view`].
    pub fn raw_view(&self) -> wgpu::TextureView {
        self.texture().create_view(&wgpu::TextureViewDescriptor {
            format: Some(self.format.remove_srgb_suffix()),
            ..Default::default()
        })
    }

    /// Present the scaled world into the full-resolution composition view.
    /// Runs after `Renderer::render` and before the UI pass, which loads this
    /// result with `LoadOp::Load`. FSR 1 replaces the bilinear blit while it
    /// is selected and both axes stay inside EASU's supported range; anything
    /// else (including a device-limit clamp) falls back to bilinear.
    pub fn blit(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target: &wgpu::TextureView,
        upscaling: crate::UpscaleMethod,
        sharpness_stops: f32,
        antialiasing: crate::view_settings::Antialiasing,
    ) {
        let source = self.view();
        if antialiasing.is_supersampling() {
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Lanczos SSAA resolve source"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&source),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Lanczos SSAA resolve"),
            });
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Lanczos SSAA resolve"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(&self.lanczos_pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.draw(0..3, 0..1);
            }
            queue.submit(Some(encoder.finish()));
            return;
        }
        if antialiasing == crate::view_settings::Antialiasing::Cmaa2 {
            let use_fsr1 = upscaling == crate::UpscaleMethod::Fsr1
                && crate::fsr1_eligible(self.input_extent, self.output_extent);
            let needs_scaled_input = use_fsr1 || self.input_extent != self.output_extent;
            let scaled_view = if needs_scaled_input {
                self.ensure_aa_frame(device);
                let view = self
                    .aa_frame
                    .as_ref()
                    .unwrap()
                    .create_view(&Default::default());
                if use_fsr1 {
                    let size = self.output_extent;
                    let format = self.format;
                    let fsr1 = self
                        .fsr1
                        .get_or_insert_with(|| crate::fsr1_gpu::Fsr1Gpu::new(device, format, size));
                    fsr1.present(
                        device,
                        queue,
                        &source,
                        &view,
                        self.input_extent,
                        sharpness_stops,
                    );
                } else {
                    self.fsr1 = None;
                    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("CMAA2 scaled source"),
                        layout: &self.layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(&source),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::Sampler(&self.sampler),
                            },
                        ],
                    });
                    let mut encoder =
                        device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("CMAA2 input scaling"),
                        });
                    {
                        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("CMAA2 input scaling"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &view,
                                resolve_target: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            timestamp_writes: None,
                            occlusion_query_set: None,
                        });
                        let scaling_pipeline = if self.input_extent.0 > self.output_extent.0
                            || self.input_extent.1 > self.output_extent.1
                        {
                            &self.lanczos_pipeline
                        } else {
                            &self.pipeline
                        };
                        pass.set_pipeline(scaling_pipeline);
                        pass.set_bind_group(0, &group, &[]);
                        pass.draw(0..3, 0..1);
                    }
                    queue.submit(Some(encoder.finish()));
                }
                Some(view)
            } else {
                self.fsr1 = None;
                None
            };
            let cmaa_source = scaled_view.as_ref().unwrap_or(&source);
            if self.cmaa2.is_none() && !self.cmaa2_failed {
                match crate::cmaa2_gpu::Cmaa2Gpu::new(device, self.format, self.output_extent) {
                    Ok(cmaa2) => self.cmaa2 = Some(cmaa2),
                    Err(error) => {
                        eprintln!(
                            "CMAA2 could not initialize; using the normal presentation filter: \
                             {error}"
                        );
                        self.cmaa2_failed = true;
                    }
                }
            }
            if let Some(cmaa2) = &self.cmaa2 {
                cmaa2.present(device, queue, cmaa_source, target);
            } else {
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("CMAA2 initialization fallback"),
                    layout: &self.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(cmaa_source),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                    ],
                });
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("CMAA2 fallback presentation"),
                });
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("CMAA2 fallback presentation"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: target,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    // CMAA2 could not safely run on this target/device. Keep a
                    // spatial antialiasing pass active instead of silently dropping to bilinear.
                    pass.set_pipeline(&self.fxaa_pipeline);
                    pass.set_bind_group(0, &group, &[]);
                    pass.draw(0..3, 0..1);
                }
                queue.submit(Some(encoder.finish()));
            }
            return;
        }
        if antialiasing == crate::view_settings::Antialiasing::Smaa {
            self.ensure_aa_frame(device);
            let scaled_view = self
                .aa_frame
                .as_ref()
                .unwrap()
                .create_view(&Default::default());
            if upscaling == crate::UpscaleMethod::Fsr1
                && crate::fsr1_eligible(self.input_extent, self.output_extent)
            {
                let size = self.output_extent;
                let format = self.format;
                let fsr1 = self
                    .fsr1
                    .get_or_insert_with(|| crate::fsr1_gpu::Fsr1Gpu::new(device, format, size));
                fsr1.present(
                    device,
                    queue,
                    &source,
                    &scaled_view,
                    self.input_extent,
                    sharpness_stops,
                );
            } else {
                self.fsr1 = None;
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("SMAA scaled source"),
                    layout: &self.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&source),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                    ],
                });
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("SMAA input scaling"),
                });
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("SMAA input scaling"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &scaled_view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    pass.set_pipeline(&self.pipeline);
                    pass.set_bind_group(0, &group, &[]);
                    pass.draw(0..3, 0..1);
                }
                queue.submit(Some(encoder.finish()));
            }
            if self.smaa.is_none() && !self.smaa_failed {
                match crate::smaa_gpu::SmaaGpu::new(device, queue, self.format, self.output_extent)
                {
                    Ok(smaa) => self.smaa = Some(smaa),
                    Err(error) => {
                        eprintln!("SMAA could not initialize; using the normal presentation filter: {error}");
                        self.smaa_failed = true;
                    }
                }
            }
            if let Some(smaa) = &self.smaa {
                smaa.present(device, queue, &scaled_view, target);
            } else {
                let fallback = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("SMAA initialization fallback"),
                    layout: &self.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&scaled_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                    ],
                });
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("SMAA fallback presentation"),
                });
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("SMAA fallback presentation"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: target,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    pass.set_pipeline(&self.pipeline);
                    pass.set_bind_group(0, &fallback, &[]);
                    pass.draw(0..3, 0..1);
                }
                queue.submit(Some(encoder.finish()));
            }
            return;
        }
        if antialiasing == crate::view_settings::Antialiasing::Mlaa {
            self.ensure_mlaa_targets(device);
            let mlaa_view = self
                .aa_frame
                .as_ref()
                .unwrap()
                .create_view(&Default::default());
            if upscaling == crate::UpscaleMethod::Fsr1
                && crate::fsr1_eligible(self.input_extent, self.output_extent)
            {
                let size = self.output_extent;
                let format = self.format;
                let fsr1 = self
                    .fsr1
                    .get_or_insert_with(|| crate::fsr1_gpu::Fsr1Gpu::new(device, format, size));
                fsr1.present(
                    device,
                    queue,
                    &source,
                    &mlaa_view,
                    self.input_extent,
                    sharpness_stops,
                );
            } else {
                self.fsr1 = None;
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("MLAA scaled source"),
                    layout: &self.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&source),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                    ],
                });
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("MLAA input scaling"),
                });
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("MLAA input scaling"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &mlaa_view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    pass.set_pipeline(&self.pipeline);
                    pass.set_bind_group(0, &group, &[]);
                    pass.draw(0..3, 0..1);
                }
                queue.submit(Some(encoder.finish()));
            }
            let scaled_view = self
                .aa_frame
                .as_ref()
                .unwrap()
                .create_view(&Default::default());
            self.mlaa_present(device, queue, target, &scaled_view);
            return;
        }
        if upscaling == crate::UpscaleMethod::Fsr1
            && crate::fsr1_eligible(self.input_extent, self.output_extent)
        {
            let size = self.output_extent;
            let format = self.format;
            let fxaa_view = if antialiasing == crate::view_settings::Antialiasing::Fxaa {
                self.ensure_aa_frame(device);
                Some(
                    self.aa_frame
                        .as_ref()
                        .unwrap()
                        .create_view(&Default::default()),
                )
            } else {
                None
            };
            {
                let fsr1 = self
                    .fsr1
                    .get_or_insert_with(|| crate::fsr1_gpu::Fsr1Gpu::new(device, format, size));
                fsr1.present(
                    device,
                    queue,
                    &source,
                    fxaa_view.as_ref().unwrap_or(target),
                    self.input_extent,
                    sharpness_stops,
                );
            }
            if let Some(aa_view) = fxaa_view {
                self.fxaa_present(device, queue, target, &aa_view);
            }
            return;
        }
        self.fsr1 = None;
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("resolution scale source"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("resolution scale upscale"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(
                if antialiasing == crate::view_settings::Antialiasing::Fxaa {
                    &self.fxaa_pipeline
                } else {
                    &self.pipeline
                },
            );
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit(Some(encoder.finish()));
    }
}

#[cfg(test)]
mod tests {
    use super::{
        halton, mip_bias, mip_gradient_scale, scaled_extent, set_mip_bias,
        taa_camera_discontinuity, taa_history_estimated_bytes, taa_history_extent,
        taa_jitter_for_frame, taa_jitter_mode_changed, TaaParams, LANCZOS_SHADER,
        MITCHELL_SHADER, MLAA_BLEND_SHADER,
        MLAA_EDGE_SHADER, TAA_HISTORY_BUDGET_BYTES, TAA_SHADER,
    };

    #[test]
    fn lanczos_ssaa_shader_parses_and_validates() {
        let module = naga::front::wgsl::parse_str(LANCZOS_SHADER).unwrap_or_else(|error| {
            panic!(
                "invalid Lanczos WGSL: {}",
                error.emit_to_string(LANCZOS_SHADER)
            )
        });
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("Lanczos WGSL validation");
    }

    #[test]
    fn mlaa_shaders_parse_and_validate() {
        for shader in [MLAA_EDGE_SHADER, MLAA_BLEND_SHADER] {
            let module = naga::front::wgsl::parse_str(shader)
                .unwrap_or_else(|error| panic!("invalid MLAA WGSL: {error}"));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .expect("MLAA WGSL validation");
        }
    }

    #[test]
    fn mitchell_history_resolve_shader_parses_and_validates() {
        let module = naga::front::wgsl::parse_str(MITCHELL_SHADER)
            .unwrap_or_else(|error| panic!("invalid Mitchell-Netravali WGSL: {error}"));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("Mitchell-Netravali WGSL validation");
    }

    #[test]
    fn taa_shader_parses_and_validates() {
        let module = naga::front::wgsl::parse_str(TAA_SHADER)
            .unwrap_or_else(|error| panic!("invalid TAA WGSL: {error}"));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("TAA WGSL validation");
    }

    #[test]
    fn taa_uniform_layout_and_halton_jitter_are_stable() {
        assert_eq!(std::mem::size_of::<TaaParams>(), 176);
        assert_eq!(std::mem::offset_of!(TaaParams, render_size), 128);
        assert_eq!(std::mem::offset_of!(TaaParams, output_size), 136);
        assert_eq!(std::mem::offset_of!(TaaParams, history_valid), 144);
        assert_eq!(std::mem::offset_of!(TaaParams, clipping_mode), 148);
        assert_eq!(std::mem::offset_of!(TaaParams, jitter_delta), 152);
        assert_eq!(std::mem::offset_of!(TaaParams, history_weight), 160);
        assert_eq!(std::mem::offset_of!(TaaParams, history_filter), 164);
        assert_eq!(std::mem::offset_of!(TaaParams, tail_pad), 168);
        for sample in 1..=8 {
            let x = halton(sample, 2);
            let y = halton(sample, 3);
            assert!((0.0..1.0).contains(&x));
            assert!((0.0..1.0).contains(&y));
        }
        assert_ne!(halton(1, 2), halton(2, 2));
    }

    #[test]
    fn smaa_taa_keeps_camera_samples_stable_while_taa_keeps_its_sequence() {
        assert_eq!(taa_jitter_for_frame(0, false), (0.0, 0.0));
        assert_eq!(taa_jitter_for_frame(7, false), (0.0, 0.0));
        assert!(taa_jitter_mode_changed((0.0, 0.0), true));
        assert!(taa_jitter_mode_changed((0.25, -0.125), false));
        assert!(!taa_jitter_mode_changed((0.25, -0.125), true));
        assert!(!taa_jitter_mode_changed((0.0, 0.0), false));
        let samples: Vec<_> = (0..8)
            .map(|frame| taa_jitter_for_frame(frame, true))
            .collect();
        assert_eq!(samples.len(), 8);
        assert!(samples.iter().all(|(x, y)| x.abs() < 0.5 && y.abs() < 0.5));
        assert_ne!(samples[0], samples[1]);
    }

    #[test]
    fn temporal_history_extent_respects_a_memory_budget_as_well_as_texture_limits() {
        assert_eq!(taa_history_extent((1920, 1080), 200, 8192), (3840, 2160));
        assert_eq!(taa_history_extent((3440, 1440), 200, 8192), (6880, 2880));
        assert_eq!(taa_history_extent((3840, 2160), 200, 8192), (3840, 2160));
        assert_eq!(taa_history_extent((4096, 2160), 200, 8192), (4096, 2160));
        assert!(taa_history_estimated_bytes((3840, 2160)) <= TAA_HISTORY_BUDGET_BYTES);
        assert!(taa_history_estimated_bytes((7680, 4320)) > TAA_HISTORY_BUDGET_BYTES);

        let eight_k = taa_history_extent((7680, 4320), 100, 8192);
        assert!(eight_k.0 < 7680 && eight_k.1 < 4320);
        assert!(taa_history_estimated_bytes(eight_k) <= TAA_HISTORY_BUDGET_BYTES);
        assert_eq!(taa_history_extent((7680, 4320), 200, 8192), eight_k);
    }

    #[test]
    fn temporal_camera_cut_detection_ignores_small_motion_and_rejects_jumps() {
        let identity = glam::Mat4::IDENTITY;
        let small_pan = glam::Mat4::from_translation(glam::Vec3::new(0.1, 0.0, 0.0));
        let teleport = glam::Mat4::from_translation(glam::Vec3::new(3.0, 0.0, 0.0));
        let hard_turn = glam::Mat4::from_rotation_y(std::f32::consts::FRAC_PI_2);
        assert!(!taa_camera_discontinuity(identity, small_pan));
        assert!(taa_camera_discontinuity(identity, teleport));
        assert!(taa_camera_discontinuity(identity, hard_turn));
    }

    #[test]
    fn temporal_history_extent_is_bounded_and_four_times_the_texels() {
        assert_eq!(taa_history_extent((1920, 1080), 100, 8192), (1920, 1080));
        assert_eq!(taa_history_extent((1920, 1080), 200, 8192), (3840, 2160));
        assert_eq!(taa_history_extent((1920, 1080), 200, 3000), (1920, 1080));
        assert_eq!(taa_history_extent((4096, 2160), 200, 8192), (4096, 2160));
        assert_eq!(taa_history_extent((4097, 2160), 200, 8192), (4097, 2160));
    }

    #[test]
    fn native_scale_is_identity() {
        assert_eq!(scaled_extent(1920, 1080, 100., 8192), (1920, 1080));
        assert_eq!(scaled_extent(1, 1, 100., 8192), (1, 1));
    }

    #[test]
    fn ten_to_two_hundred_percent_maps_the_range() {
        assert_eq!(scaled_extent(1920, 1080, 10., 8192), (192, 108));
        assert_eq!(scaled_extent(1920, 1080, 50., 8192), (960, 540));
        assert_eq!(scaled_extent(1920, 1080, 200., 8192), (3840, 2160));
    }

    #[test]
    fn out_of_range_percent_is_clamped_to_ten_to_two_hundred() {
        assert_eq!(scaled_extent(1000, 1000, 0., 8192), (100, 100));
        assert_eq!(scaled_extent(1000, 1000, -50., 8192), (100, 100));
        assert_eq!(scaled_extent(1000, 1000, 500., 8192), (2000, 2000));
        assert_eq!(scaled_extent(1000, 1000, f32::NAN, 8192), (1000, 1000));
        assert_eq!(scaled_extent(1000, 1000, f32::INFINITY, 8192), (1000, 1000));
    }

    /// One test, not two: the bias lives in a process-wide atomic, and separate
    /// tests would race each other's stores.
    #[test]
    fn mip_bias_follows_the_guide_formula_and_stays_bounded() {
        // 3440x1440 display from a 2293x960 DLSS render extent.
        set_mip_bias((2293, 960), (3440, 1440), true);
        assert!((mip_bias() + 1.585).abs() < 0.01, "{}", mip_bias());
        assert!((mip_gradient_scale() - 1. / 3.).abs() < 0.01);
        // The resolution slider on its own only carries the ratio.
        set_mip_bias((1720, 720), (3440, 1440), false);
        assert!((mip_bias() + 1.).abs() < 1e-6, "{}", mip_bias());
        // Native AA is the same feature at a 1.0x ratio (DLAA), so the guide's
        // -1 still applies; the slider alone at 100 % takes none.
        set_mip_bias((3440, 1440), (3440, 1440), true);
        assert_eq!(mip_bias(), -1.);
        set_mip_bias((3440, 1440), (3440, 1440), false);
        assert_eq!(mip_bias(), 0.);
        // Supersampling is never biased, with or without an upscaler.
        set_mip_bias((6880, 2880), (3440, 1440), false);
        assert_eq!(mip_bias(), 0.);
        set_mip_bias((6880, 2880), (3440, 1440), true);
        assert_eq!(mip_bias(), 0.);
        assert_eq!(mip_gradient_scale(), 1.);
        // 1x1 from a full-size display would be log2(1/8192) - 1 = -14.
        set_mip_bias((1, 1), (8192, 8192), true);
        assert_eq!(mip_bias(), -3.);
        set_mip_bias((0, 0), (0, 0), true);
        assert_eq!(mip_bias(), 0.);
    }

    #[test]
    fn dimensions_are_clamped_to_device_limit_and_at_least_one() {
        assert_eq!(scaled_extent(4000, 3000, 200., 4096), (4096, 4096));
        assert_eq!(scaled_extent(4, 6, 10., 8192), (1, 1));
        assert_eq!(scaled_extent(0, 0, 100., 8192), (1, 1));
        assert_eq!(scaled_extent(1000, 1000, 100., 0), (1, 1));
    }
}
