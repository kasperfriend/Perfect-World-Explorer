// Compute shader to bake derived PBR material maps (3x3 Sobel normal XY,
// perceptual roughness, and metallic/AO) from a diffuse albedo texture.
// Output RGBA8:
//   R = tangent-space normal.x * 0.5 + 0.5
//   G = tangent-space normal.y * 0.5 + 0.5
//   B = roughness (0..1)
//   A = packed metallic/AO cue (metallic * 0.5 + micro_ao * 0.5)

struct BakeParams {
    size: vec2<u32>,
    normal_strength: f32,
    mode: f32,
};

@group(0) @binding(0) var src_albedo: texture_2d<f32>;
@group(0) @binding(1) var dst_material: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: BakeParams;

fn bake_luma(c: vec3<f32>) -> f32 {
    return dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn bake_sample(px: vec2<i32>) -> f32 {
    let hi = vec2<i32>(params.size) - vec2<i32>(1, 1);
    let c = clamp(px, vec2<i32>(0, 0), hi);
    return bake_luma(textureLoad(src_albedo, c, 0).rgb);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.size.x || gid.y >= params.size.y {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let c_rgb = textureLoad(src_albedo, p, 0).rgb;
    let c_luma = bake_luma(c_rgb);

    // 3x3 Scharr height gradient (stronger rotational symmetry than Sobel)
    let tl = bake_sample(p + vec2<i32>(-1, -1));
    let tc = bake_sample(p + vec2<i32>( 0, -1));
    let tr = bake_sample(p + vec2<i32>( 1, -1));
    let ml = bake_sample(p + vec2<i32>(-1,  0));
    let mr = bake_sample(p + vec2<i32>( 1,  0));
    let bl = bake_sample(p + vec2<i32>(-1,  1));
    let bc = bake_sample(p + vec2<i32>( 0,  1));
    let br = bake_sample(p + vec2<i32>( 1,  1));

    let gx1 = ((3.0 * tr + 10.0 * mr + 3.0 * br) - (3.0 * tl + 10.0 * ml + 3.0 * bl)) * 0.25;
    let gy1 = ((3.0 * bl + 10.0 * bc + 3.0 * br) - (3.0 * tl + 10.0 * tc + 3.0 * tr)) * 0.25;
    // 2px macro Scharr gradient for softened dual-scale bevels
    let ml2 = bake_sample(p + vec2<i32>(-2,  0));
    let mr2 = bake_sample(p + vec2<i32>( 2,  0));
    let tc2 = bake_sample(p + vec2<i32>( 0, -2));
    let bc2 = bake_sample(p + vec2<i32>( 0,  2));
    let gx2 = (mr2 - ml2) * 0.5;
    let gy2 = (bc2 - tc2) * 0.5;
    let gx = gx1 * 0.68 + gx2 * 0.32;
    let gy = gy1 * 0.68 + gy2 * 0.32;
    let n = normalize(vec3<f32>(-gx * params.normal_strength, -gy * params.normal_strength, 1.0));

    // De-lighted local height residual: suppresses baked directional paint shadows
    // so dark brush strokes aren't mistaken for deep physical pits.
    let avg = (tl + tc + tr + ml + mr + bl + bc + br) * 0.125;
    let delight_bias = clamp((c_luma - avg) * 0.35, -0.18, 0.18);
    let var_l = (abs(tl - c_luma) + abs(tr - c_luma) + abs(bl - c_luma) + abs(br - c_luma)) * 0.25;
    let smooth_cue = clamp(1.0 - smoothstep(0.015, 0.11, var_l), 0.25, 1.0);

    let max_c = max(c_rgb.r, max(c_rgb.g, c_rgb.b));
    let min_c = min(c_rgb.r, min(c_rgb.g, c_rgb.b));
    let sat = (max_c - min_c) / max(max_c, 0.001);

    let is_gold = c_rgb.r > c_rgb.g * 0.86 && c_rgb.g > c_rgb.b * 1.15 && sat > 0.24 && c_luma > 0.07;
    let gold_m = select(0.0, smoothstep(0.24, 0.58, sat) * smooth_cue * 0.85, is_gold);
    let steel_m = (1.0 - smoothstep(0.08, 0.22, sat)) * smoothstep(0.28, 0.68, c_luma) * smooth_cue * 0.58;
    let metallic = select(clamp(max(gold_m, steel_m), 0.0, 0.90), 0.0, params.mode > 0.5 && params.mode < 1.5);

    let base_r = mix(0.86, 0.54, smoothstep(0.05, 0.45, c_luma));
    // Bake-time Toksvig roughness variance from dual-scale slope magnitude
    let n_var = clamp(gx1 * gx1 + gy1 * gy1, 0.0, 0.35);
    let r_toksvig = sqrt(clamp(base_r * base_r + n_var * 0.18, 0.04, 0.94));
    let roughness = clamp(mix(r_toksvig, 0.22, metallic), 0.16, 0.94);

    // Multi-scale crevice AO comparing center luminance to local neighborhood
    let micro_ao = clamp(0.84 + (c_luma - avg + delight_bias) * 0.92 + 0.16 * smoothstep(0.02, 0.35, c_luma), 0.52, 1.0);

    // Relaxed cone-step ratio pre-bake (when params.mode > 1.5):
    // sweeps 8 radial directions x 4 step distances to store the conservative
    // empty-space cone slope in the alpha channel for fast POM raymarching.
    var alpha_out = clamp(metallic * 0.5 + micro_ao * 0.5, 0.0, 1.0);
    if params.mode > 1.5 {
        var cone_ratio = 1.0;
        let inv_max = 1.0 / max(f32(max(params.size.x, params.size.y)), 1.0);
        let dirs = array<vec2<i32>, 8>(
            vec2<i32>( 1,  0), vec2<i32>(-1,  0), vec2<i32>( 0,  1), vec2<i32>( 0, -1),
            vec2<i32>( 1,  1), vec2<i32>(-1,  1), vec2<i32>( 1, -1), vec2<i32>(-1, -1),
        );
        for (var di = 0u; di < 8u; di = di + 1u) {
            let dvec = dirs[di];
            let dlen = length(vec2<f32>(dvec));
            for (var step_i = 1; step_i <= 4; step_i = step_i + 1) {
                let rad = step_i * 2;
                let sh = bake_sample(p + dvec * rad);
                let dh = sh - c_luma;
                if dh > 0.01 {
                    let dist_uv = dlen * f32(rad) * inv_max;
                    cone_ratio = min(cone_ratio, clamp(dist_uv / dh, 0.05, 1.0));
                }
            }
        }
        alpha_out = cone_ratio;
    }

    textureStore(
        dst_material,
        p,
        vec4<f32>(n.x * 0.5 + 0.5, n.y * 0.5 + 0.5, roughness, alpha_out),
    );
}
