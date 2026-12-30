// Automatic Physically Based Rendering (Auto PBR) helper library.
// Synthesizes micro-normal relief, roughness, metallic response, Cook-Torrance
// GGX specular, procedural sky/ground hemisphere IBL, and foliage translucency
// directly from existing diffuse albedo textures with zero extra VRAM cost.

fn apbr_luma(c: vec3<f32>) -> f32 {
    return dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn apbr_safe_norm(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len_sq = dot(v, v);
    if len_sq > 1e-10 {
        return v * inverseSqrt(len_sq);
    }
    return fallback;
}

// Cotangent-free screen-space derivative bump mapping (Schuler / Mikkelsen).
// Perturbs geometric normal using fine albedo luminance gradients, faded with
// camera distance so distant surfaces never shimmer or alias.
fn apbr_bump_normal(
    base_n: vec3<f32>,
    world_pos: vec3<f32>,
    luma: f32,
    strength: f32,
    dist: f32,
) -> vec3<f32> {
    let n = apbr_safe_norm(base_n, vec3<f32>(0.0, 1.0, 0.0));
    let dpos_dx = dpdx(world_pos);
    let dpos_dy = dpdy(world_pos);
    let dl_dx = clamp(dpdx(luma), -0.18, 0.18);
    let dl_dy = clamp(dpdy(luma), -0.18, 0.18);
    let r1 = cross(dpos_dy, n);
    let r2 = cross(n, dpos_dx);
    let det = dot(dpos_dx, r1);
    if abs(det) < 1e-7 {
        return n;
    }
    let fade = 1.0 - smoothstep(28.0, 220.0, dist);
    if fade <= 0.001 {
        return n;
    }
    let grad = sign(det) * (dl_dx * r1 + dl_dy * r2);
    let scaled = grad * (strength * fade / max(abs(det), 1e-5));
    let clamped_len = length(scaled);
    let limited = select(scaled, scaled * (0.48 / max(clamped_len, 1e-5)), clamped_len > 0.48);
    return apbr_safe_norm(n - limited, n);
}

// Returns vec3(roughness, metallic, micro_ao) inferred from linear albedo.
// Modes:
//   0 = world architecture / BMD scenery / props
//   1 = terrain
//   2 = dynamic models / armor / weapons / fashion
//   3 = tree bark / trunks
//   4 = foliage / leaves / fronds
//   5 = skin / face / dedicated native face shaders
fn apbr_classify_material(albedo: vec3<f32>, mode: f32) -> vec3<f32> {
    let c = clamp(albedo, vec3<f32>(0.0), vec3<f32>(1.0));
    let luma = apbr_luma(c);
    let max_c = max(c.r, max(c.g, c.b));
    let min_c = min(c.r, min(c.g, c.b));
    let sat = (max_c - min_c) / max(max_c, 0.001);
    let micro_ao = mix(0.84, 1.04, smoothstep(0.02, 0.36, luma));

    // Skin / face shaders: keep smooth, soft, strictly non-metallic.
    if mode > 4.5 {
        return vec3<f32>(0.54, 0.0, mix(0.94, 1.02, smoothstep(0.05, 0.35, luma)));
    }
    // Foliage / leaves / fronds: matte organic cuticle.
    if mode > 3.5 {
        return vec3<f32>(0.78, 0.0, mix(0.86, 1.04, smoothstep(0.04, 0.30, luma)));
    }
    // Tree bark / trunks: rough organic wood.
    if mode > 2.5 {
        return vec3<f32>(0.88, 0.0, micro_ao);
    }

    // Terrain: strictly dielectric; green grass stays matte, stone/cobble gets subtle sheen.
    if mode > 0.5 && mode < 1.5 {
        let green_dom = smoothstep(0.01, 0.14, c.g - max(c.r, c.b) * 0.92);
        let stone_rough = mix(0.90, 0.62, smoothstep(0.06, 0.42, luma));
        let rough = mix(stone_rough, 0.88, green_dom);
        return vec3<f32>(rough, 0.0, micro_ao);
    }

    // Architecture / BMD (mode 0) and dynamic models / armor / weapons (mode 2).
    let is_model = mode > 1.5 && mode < 2.5;
    let is_gold_hue = c.r > c.g * 0.86 && c.g > c.b * 1.15 && sat > 0.24 && luma > 0.07;
    let gold_w = select(0.0, smoothstep(0.24, 0.58, sat) * smoothstep(0.07, 0.28, luma), is_gold_hue);
    let metal_max = select(0.80, 0.88, is_model);
    let gold_metal = gold_w * metal_max;

    // Bright neutral surfaces: silver, steel, blades, pale marble trims.
    let neutral_w = (1.0 - smoothstep(0.08, 0.22, sat)) * smoothstep(0.28, 0.68, luma);
    let steel_max = select(0.48, 0.68, is_model);
    let steel_metal = neutral_w * steel_max;

    let metallic = clamp(max(gold_metal, steel_metal), 0.0, 0.90);

    // Glazed ceramic / jade / lacquered roofs keep dielectric F0 with tighter polish.
    let glaze_w = smoothstep(0.28, 0.66, sat) * smoothstep(0.03, 0.22, luma) * (1.0 - gold_w);
    let base_rough = mix(0.84, 0.56, smoothstep(0.05, 0.46, luma));
    let glazed_rough = mix(base_rough, 0.30, glaze_w * select(0.75, 0.85, is_model));
    let metal_rough = mix(0.42, 0.21, metallic);
    let roughness = clamp(mix(glazed_rough, metal_rough, smoothstep(0.15, 0.70, metallic)), 0.18, 0.94);

    return vec3<f32>(roughness, metallic, micro_ao);
}

fn apbr_d_ggx(ndh: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = max(a * a, 0.0004);
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / max(3.14159265 * denom * denom, 1e-5);
}

fn apbr_g_schlick(ndv: f32, ndl: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) * 0.125;
    let gv = ndv / max(ndv * (1.0 - k) + k, 1e-5);
    let gl = ndl / max(ndl * (1.0 - k) + k, 1e-5);
    return gv * gl;
}

fn apbr_f_schlick(vdh: f32, f0: vec3<f32>) -> vec3<f32> {
    let x = clamp(1.0 - vdh, 0.0, 1.0);
    let x2 = x * x;
    return f0 + (vec3<f32>(1.0) - f0) * (x2 * x2 * x);
}

fn apbr_f_roughness(ndv: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let x = clamp(1.0 - ndv, 0.0, 1.0);
    let x2 = x * x;
    let max_f = max(vec3<f32>(1.0 - roughness), f0);
    return f0 + (max_f - f0) * (x2 * x2 * x);
}

// Procedural hemisphere environment reflection matching Perfect World's
// warm golden-hour skies, cerulean zenith, and cool moonlit nights.
fn apbr_env_specular(
    refl_dir: vec3<f32>,
    roughness: f32,
    sun_dir: vec3<f32>,
    daylight: f32,
) -> vec3<f32> {
    let d = clamp(daylight, 0.0, 1.0);
    let up = clamp(refl_dir.y, -1.0, 1.0);
    let sun_el = clamp(sun_dir.y, -0.2, 1.0);
    let sunset = clamp(1.0 - abs(sun_el - 0.14) * 3.2, 0.0, 1.0) * d;

    let day_zenith = vec3<f32>(0.34, 0.56, 0.94);
    let day_horizon = mix(vec3<f32>(0.76, 0.80, 0.86), vec3<f32>(1.05, 0.72, 0.44), sunset * 0.65);
    let day_ground = vec3<f32>(0.16, 0.14, 0.11);

    let night_zenith = vec3<f32>(0.04, 0.07, 0.15);
    let night_horizon = vec3<f32>(0.10, 0.13, 0.21);
    let night_ground = vec3<f32>(0.02, 0.025, 0.035);

    let zenith = mix(night_zenith, day_zenith, d);
    let horizon = mix(night_horizon, day_horizon, d);
    let ground = mix(night_ground, day_ground, d);

    let sky = mix(horizon, zenith, smoothstep(0.0, 0.65, max(up, 0.0)));
    let env_raw = mix(ground, sky, smoothstep(-0.25, 0.05, up));
    let sun_glow = pow(max(dot(refl_dir, sun_dir), 0.0), mix(48.0, 4.0, roughness)) * d * (0.45 + 0.55 * sunset);
    let sun_tint = mix(vec3<f32>(1.0, 0.95, 0.86), vec3<f32>(1.0, 0.74, 0.46), sunset);
    let blurred = mix(env_raw, (horizon + zenith * 0.35 + ground * 0.25) * 0.62, roughness * roughness);
    return blurred + sun_tint * sun_glow * (1.0 - roughness * 0.7);
}

// Soft highlight shoulder to prevent harsh whiteout on bright specular peaks.
fn apbr_soft_shoulder(c: vec3<f32>) -> vec3<f32> {
    let x = max(c, vec3<f32>(0.0));
    return x / (vec3<f32>(1.0) + max(x - vec3<f32>(0.88), vec3<f32>(0.0)) * 0.42);
}

// Main automatic PBR lighting evaluator.
// Preserves the caller's already-lit `base_lit` (so Perfect World's baked
// lightmaps, night blending, and vertex colors stay completely faithful) while
// adding micro-normal diffuse relief, micro-AO, Cook-Torrance GGX specular,
// procedural hemisphere IBL reflections, and optional foliage translucency.
fn apbr_shade(
    base_lit: vec3<f32>,
    albedo: vec3<f32>,
    base_n: vec3<f32>,
    world_pos: vec3<f32>,
    eye_pos: vec3<f32>,
    sun_dir_raw: vec3<f32>,
    sun_color: vec3<f32>,
    daylight: f32,
    mode: f32,
    bump_strength: f32,
    spec_strength: f32,
    translucency_strength: f32,
) -> vec3<f32> {
    let view_vec = eye_pos - world_pos;
    let dist = length(view_vec);
    let v = apbr_safe_norm(view_vec, vec3<f32>(0.0, 0.0, 1.0));
    let l = apbr_safe_norm(sun_dir_raw, vec3<f32>(0.35, 0.85, 0.25));
    let n_geo = apbr_safe_norm(base_n, vec3<f32>(0.0, 1.0, 0.0));
    let n = apbr_bump_normal(n_geo, world_pos, apbr_luma(albedo), bump_strength, dist);

    let mat = apbr_classify_material(albedo, mode);
    let roughness = mat.x;
    let metallic = mat.y;
    let micro_ao = mat.z;

    let ndl_geo = max(dot(n_geo, l), 0.0);
    let ndl = max(dot(n, l), 0.0);
    let ndv = max(dot(n, v), 0.001);
    let h = apbr_safe_norm(l + v, n);
    let ndh = max(dot(n, h), 0.0);
    let vdh = max(dot(v, h), 0.0);

    // Subtle micro-normal diffuse relief around the existing lit color.
    let relief_delta = clamp((ndl - ndl_geo) * 0.55, -0.22, 0.22);
    let diffuse_scale = (1.0 + relief_delta * mix(0.65, 1.0, daylight)) * micro_ao;
    // Slight metallic diffuse darkening so gold/steel read crisply rather than chalky.
    let diffuse_base = base_lit * diffuse_scale * mix(1.0, 0.72, metallic);

    // Direct Cook-Torrance GGX sun specular.
    let f0 = mix(vec3<f32>(0.04), clamp(albedo, vec3<f32>(0.04), vec3<f32>(1.0)), metallic);
    let d_term = apbr_d_ggx(ndh, roughness);
    let g_term = apbr_g_schlick(ndv, ndl, roughness);
    let f_term = apbr_f_schlick(vdh, f0);
    let direct_spec = (d_term * g_term * f_term / max(4.0 * ndv * ndl, 0.001)) * ndl * sun_color * spec_strength;

    // Indirect procedural hemisphere IBL reflection.
    let refl = reflect(-v, n);
    let env = apbr_env_specular(refl, roughness, l, daylight);
    let f_env = apbr_f_roughness(ndv, f0, roughness);
    let gloss_w = (1.0 - roughness) * (1.0 - roughness);
    let ibl_spec = env * f_env * (0.28 + 0.72 * gloss_w) * mix(0.32, 0.92, metallic) * spec_strength;

    // Gentle backlit subsurface translucency for sunlit foliage.
    var sss = vec3<f32>(0.0);
    if translucency_strength > 0.001 {
        let back = pow(clamp(dot(v, -l), 0.0, 1.0), 2.8);
        let wrap = clamp(0.25 + 0.75 * dot(-n_geo, l), 0.0, 1.0);
        sss = albedo * sun_color * (back * 0.65 + wrap * 0.15) * translucency_strength * max(daylight, 0.1);
    }

    return clamp(apbr_soft_shoulder(diffuse_base + direct_spec + ibl_spec + sss), vec3<f32>(0.0), vec3<f32>(1.0));
}
