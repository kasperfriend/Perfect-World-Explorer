// Automatic Physically Based Rendering (Auto PBR) v2 helper library.
// Faithful to Perfect World's authored lighting, lightmaps, fog, and mood:
// - Pre-hoisted derivatives (strict WGSL uniformity, zero dpdx/dpdy in branches)
// - UV-space 4-tap luminance normal/variance/edge synthesis (no 2x2 quad blockiness)
// - Region/horizon-matched sky IBL using authored ambient, diffuse, and fog color
// - Variance/frequency-gated material classification (gold, steel, glaze, silk, stone, foliage, skin)
// - Per-layer terrain relief & slope-aware cliff sculpture
// - Automatic waterline wetness darkening & specular polish near water planes
// - Lagarde specular occlusion + geometric contact/under-eave AO
// - Charlie microfiber sheen (silk/cloth/wings) + anisotropic highlights (blades/hair)
// - Dynamic point/effect light GGX specular response
// - Exact lossless 4x6-bit integer-float parameter packing (zero struct layout changes)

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

// Decodes 4x6-bit packed exact integer f32 into:
//   x = intensity (0.0..=1.5)
//   y = relief    (0.0..=1.5)
//   z = specular  (0.0..=1.5)
//   w = wetness   (0.0..=1.0)
// Values <= 0.5 indicate Auto PBR is disabled.
fn apbr_unpack(packed: f32) -> vec4<f32> {
    let p = u32(max(packed, 0.0) + 0.5);
    let q_i = f32((p >> 18u) & 63u) / 63.0;
    let q_r = f32((p >> 12u) & 63u) / 63.0;
    let q_s = f32((p >> 6u) & 63u) / 63.0;
    let q_w = f32(p & 63u) / 63.0;
    return vec4<f32>(q_i * 1.5, q_r * 1.5, q_s * 1.5, q_w);
}

// Cotangent-free normal perturbation from PRE-HOISTED screen-space derivatives
// (safe under strict WGSL uniformity rules after discard/non-uniform branches).
fn apbr_bump_from_derivs(
    base_n: vec3<f32>,
    dpos_dx: vec3<f32>,
    dpos_dy: vec3<f32>,
    dl_dx_raw: f32,
    dl_dy_raw: f32,
    strength: f32,
    dist: f32,
) -> vec3<f32> {
    let n = apbr_safe_norm(base_n, vec3<f32>(0.0, 1.0, 0.0));
    let dl_dx = clamp(dl_dx_raw, -0.22, 0.22);
    let dl_dy = clamp(dl_dy_raw, -0.22, 0.22);
    let r1 = cross(dpos_dy, n);
    let r2 = cross(n, dpos_dx);
    let det = dot(dpos_dx, r1);
    if abs(det) < 1e-7 {
        return n;
    }
    let fade = 1.0 - smoothstep(32.0, 240.0, dist);
    if fade <= 0.001 || strength <= 0.001 {
        return n;
    }
    let grad = sign(det) * (dl_dx * r1 + dl_dy * r2);
    let scaled = grad * (strength * fade / max(abs(det), 1e-5));
    let clamped_len = length(scaled);
    let limited = select(scaled, scaled * (0.50 / max(clamped_len, 1e-5)), clamped_len > 0.50);
    return apbr_safe_norm(n - limited, n);
}

// Converts UV-space luminance gradients (du, dv) from 4-tap finite differences
// into screen-space gradients via chain rule: eliminates 2x2 pixel-quad blockiness.
fn apbr_uv_bump_normal(
    base_n: vec3<f32>,
    dpos_dx: vec3<f32>,
    dpos_dy: vec3<f32>,
    uv_dx: vec2<f32>,
    uv_dy: vec2<f32>,
    uv_grad: vec2<f32>,
    strength: f32,
    dist: f32,
) -> vec3<f32> {
    let dl_dx = dot(uv_grad, uv_dx);
    let dl_dy = dot(uv_grad, uv_dy);
    return apbr_bump_from_derivs(base_n, dpos_dx, dpos_dy, dl_dx, dl_dy, strength, dist);
}

// Returns vec4(roughness, metallic, micro_ao, sheen_weight) inferred from linear
// albedo + local texture luminance variance & edge contrast.
// Modes:
//   0 = world architecture / BMD scenery / props
//   1 = terrain
//   2 = dynamic models / armor / weapons / fashion
//   3 = tree bark / trunks
//   4 = foliage / leaves / fronds
//   5 = skin / face / dedicated native face shaders
fn apbr_classify_v2(
    albedo: vec3<f32>,
    mode: f32,
    local_var: f32,
    edge_strength: f32,
) -> vec4<f32> {
    let c = clamp(albedo, vec3<f32>(0.0), vec3<f32>(1.0));
    let luma = apbr_luma(c);
    let max_c = max(c.r, max(c.g, c.b));
    let min_c = min(c.r, min(c.g, c.b));
    let sat = (max_c - min_c) / max(max_c, 0.001);
    let micro_ao = mix(0.84, 1.03, smoothstep(0.02, 0.38, luma));

    // Skin / face shaders: smooth, soft, strictly dielectric.
    if mode > 4.5 {
        return vec4<f32>(0.54, 0.0, mix(0.95, 1.02, smoothstep(0.05, 0.35, luma)), 0.08);
    }
    // Foliage / leaves / fronds: matte organic cuticle.
    if mode > 3.5 {
        return vec4<f32>(0.78, 0.0, mix(0.86, 1.04, smoothstep(0.04, 0.30, luma)), 0.0);
    }
    // Tree bark / trunks: rough organic wood.
    if mode > 2.5 {
        return vec4<f32>(0.88, 0.0, micro_ao, 0.0);
    }

    // Terrain: strictly dielectric; grass stays velvet-matte, stone/cobble crisp.
    if mode > 0.5 && mode < 1.5 {
        let green_dom = smoothstep(0.01, 0.14, c.g - max(c.r, c.b) * 0.92);
        let stone_rough = mix(0.90, 0.60, smoothstep(0.06, 0.42, luma));
        let rough = mix(stone_rough, 0.88, green_dom);
        return vec4<f32>(rough, 0.0, micro_ao, green_dom * 0.12);
    }

    // Smoothness cue from texture frequency/variance:
    // High uniform micro-noise suppresses false-positive metals on painted wood/plaster.
    let smooth_cue = clamp(1.0 - smoothstep(0.015, 0.11, local_var), 0.25, 1.0);
    let sharp_edge = smoothstep(0.015, 0.12, edge_strength);

    let is_model = mode > 1.5 && mode < 2.5;
    // Gold / bronze / brass roofs, ornaments, armor trim.
    let is_gold_hue = c.r > c.g * 0.86 && c.g > c.b * 1.15 && sat > 0.24 && luma > 0.07;
    let gold_w = select(
        0.0,
        smoothstep(0.24, 0.58, sat) * smoothstep(0.07, 0.28, luma) * smooth_cue,
        is_gold_hue,
    );
    let gold_metal = gold_w * select(0.78, 0.88, is_model);

    // Steel / silver / blades / polished bright trim (rejects noisy white plaster).
    let neutral_w = (1.0 - smoothstep(0.08, 0.22, sat))
        * smoothstep(0.28, 0.68, luma)
        * mix(smooth_cue, 1.0, sharp_edge * 0.55);
    let steel_metal = neutral_w * select(0.46, 0.68, is_model);

    let metallic = clamp(max(gold_metal, steel_metal), 0.0, 0.90);

    // Glazed ceramic / jade / lacquered roofs keep dielectric F0 with crisp polish.
    let glaze_w = smoothstep(0.28, 0.66, sat)
        * smoothstep(0.03, 0.22, luma)
        * (1.0 - gold_w)
        * smooth_cue;
    let base_rough = mix(0.84, 0.56, smoothstep(0.05, 0.46, luma));
    let glazed_rough = mix(base_rough, 0.29, glaze_w * select(0.72, 0.82, is_model));
    let metal_rough = mix(0.42, 0.20, metallic);
    let roughness = clamp(
        mix(glazed_rough, metal_rough, smoothstep(0.15, 0.70, metallic)),
        0.16,
        0.94,
    );

    // Silk / velvet / embroidered cloth microfiber sheen on saturated dielectric models.
    let sheen = select(0.0, (1.0 - metallic) * smoothstep(0.18, 0.62, sat) * 0.52, is_model);
    return vec4<f32>(roughness, metallic, micro_ao, sheen);
}

// Lagarde physically based specular occlusion.
fn apbr_spec_occlusion(ndv: f32, ao: f32, roughness: f32) -> f32 {
    return clamp(pow(max(ndv + ao, 0.001), exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.0, 1.0);
}

// Geometric contact / under-eave occlusion from normal orientation.
fn apbr_contact_ao(n_geo: vec3<f32>, mode: f32) -> f32 {
    let up_w = smoothstep(-0.55, 0.30, n_geo.y);
    let strength = select(0.16, 0.06, mode > 3.5);
    return mix(1.0 - strength, 1.0, up_w);
}

// Automatic waterline wetness factor [0..1] near the active water plane.
fn apbr_wetness_factor(world_y: f32, water_y: f32, n_up: f32, wet_strength: f32, mode: f32) -> f32 {
    if wet_strength <= 0.001 || mode > 2.5 {
        return 0.0;
    }
    let h = world_y - water_y;
    let above = 1.0 - smoothstep(-0.08, 1.65, h);
    let submerged = smoothstep(-4.5, -0.05, h);
    let bank_mask = smoothstep(-0.15, 0.35, n_up);
    return clamp(above * submerged * bank_mask * wet_strength, 0.0, 1.0);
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

// Charlie microfiber sheen NDF (Estevez & Kulla) for silk, robes, velvet, wings.
fn apbr_charlie_sheen(ndh: f32, ndv: f32, ndl: f32, roughness: f32) -> f32 {
    let r = clamp(roughness, 0.18, 0.85);
    let inv_r = 1.0 / r;
    let cos2h = clamp(ndh * ndh, 0.0, 1.0);
    let sin2h = max(1.0 - cos2h, 0.0001);
    let d = (2.0 + inv_r) * pow(sin2h, inv_r * 0.5) / (2.0 * 3.14159265);
    let v = 1.0 / max(4.0 * (ndl + ndv - ndl * ndv), 0.001);
    return clamp(d * v * ndl, 0.0, 1.25);
}

// Subtle anisotropic highlight lobe for brushed blades, metallic trim, and hair.
fn apbr_aniso_lobe(n: vec3<f32>, h: vec3<f32>, world_pos: vec3<f32>, roughness: f32) -> f32 {
    let t = apbr_safe_norm(cross(vec3<f32>(0.0, 1.0, 0.0), n), vec3<f32>(1.0, 0.0, 0.0));
    let th = dot(t, h);
    let streak = pow(max(1.0 - th * th, 0.0), mix(18.0, 4.0, roughness));
    let hint = 0.5 + 0.5 * sin(world_pos.y * 6.0);
    return clamp(streak * (0.35 + 0.15 * hint), 0.0, 1.0);
}

// Region-matched sky/horizon/ground hemisphere IBL using the viewer's authored
// region ambient, region diffuse, and fog horizon color so reflections match
// Perfect World's actual zone mood, weather, and time of day.
fn apbr_env_region(
    refl_dir: vec3<f32>,
    roughness: f32,
    sun_dir: vec3<f32>,
    daylight: f32,
    horizon_hint: vec3<f32>,
    ambient_hint: vec3<f32>,
) -> vec3<f32> {
    let d = clamp(daylight, 0.0, 1.0);
    let up = clamp(refl_dir.y, -1.0, 1.0);
    let sun_el = clamp(sun_dir.y, -0.2, 1.0);
    let sunset = clamp(1.0 - abs(sun_el - 0.14) * 3.2, 0.0, 1.0) * d;

    let day_zenith = mix(vec3<f32>(0.34, 0.56, 0.94), max(ambient_hint * 1.45, vec3<f32>(0.18, 0.28, 0.48)), 0.35);
    let base_horizon = mix(vec3<f32>(0.74, 0.79, 0.85), max(horizon_hint, vec3<f32>(0.15)), 0.55);
    let day_horizon = mix(base_horizon, vec3<f32>(1.04, 0.72, 0.44), sunset * 0.55);
    let day_ground = max(ambient_hint * 0.42, vec3<f32>(0.12, 0.11, 0.09));

    let night_zenith = max(ambient_hint * 0.85, vec3<f32>(0.04, 0.07, 0.15));
    let night_horizon = max(horizon_hint * 0.85, vec3<f32>(0.09, 0.12, 0.20));
    let night_ground = vec3<f32>(0.02, 0.025, 0.035);

    let zenith = mix(night_zenith, day_zenith, d);
    let horizon = mix(night_horizon, day_horizon, d);
    let ground = mix(night_ground, day_ground, d);

    let sky = mix(horizon, zenith, smoothstep(0.0, 0.65, max(up, 0.0)));
    let env_raw = mix(ground, sky, smoothstep(-0.25, 0.05, up));
    let sun_glow = pow(max(dot(refl_dir, sun_dir), 0.0), mix(52.0, 4.0, roughness))
        * d
        * (0.42 + 0.58 * sunset);
    let sun_tint = mix(vec3<f32>(1.0, 0.95, 0.86), vec3<f32>(1.0, 0.74, 0.46), sunset);
    let blurred = mix(env_raw, (horizon + zenith * 0.35 + ground * 0.25) * 0.62, roughness * roughness);
    return blurred + sun_tint * sun_glow * (1.0 - roughness * 0.72);
}

fn apbr_soft_shoulder(c: vec3<f32>) -> vec3<f32> {
    let x = max(c, vec3<f32>(0.0));
    return x / (vec3<f32>(1.0) + max(x - vec3<f32>(0.88), vec3<f32>(0.0)) * 0.42);
}

// Unified Auto PBR v2 evaluator.
// Preserves the caller's authored `base_lit` while blending physical enhancements
// scaled cleanly by `params` = (intensity, relief, specular, wetness).
fn apbr_shade_v2(
    base_lit: vec3<f32>,
    albedo: vec3<f32>,
    base_n: vec3<f32>,
    perturbed_n: vec3<f32>,
    world_pos: vec3<f32>,
    eye_pos: vec3<f32>,
    sun_dir_raw: vec3<f32>,
    sun_color: vec3<f32>,
    daylight: f32,
    horizon_hint: vec3<f32>,
    ambient_hint: vec3<f32>,
    point_irradiance: vec3<f32>,
    mode: f32,
    local_var: f32,
    edge_strength: f32,
    params: vec4<f32>,
    water_y: f32,
    water_active: f32,
    roughness_override: f32,
    spec_scale: f32,
    translucency_strength: f32,
) -> vec3<f32> {
    let intensity = clamp(params.x, 0.0, 1.5);
    if intensity <= 0.001 {
        return base_lit;
    }
    let spec_mul = params.z * spec_scale;
    let view_vec = eye_pos - world_pos;
    let v = apbr_safe_norm(view_vec, vec3<f32>(0.0, 0.0, 1.0));
    let l = apbr_safe_norm(sun_dir_raw, vec3<f32>(0.35, 0.85, 0.25));
    let n_geo = apbr_safe_norm(base_n, vec3<f32>(0.0, 1.0, 0.0));
    let n = apbr_safe_norm(perturbed_n, n_geo);

    let mat = apbr_classify_v2(albedo, mode, local_var, edge_strength);
    var roughness = select(mat.x, clamp(roughness_override, 0.16, 0.94), roughness_override > 0.0);
    let metallic = mat.y;
    let ao = clamp(mat.z * apbr_contact_ao(n_geo, mode), 0.70, 1.04);
    let sheen_w = mat.w;

    // Automatic waterline wetness darkening & glossy sheen near water planes.
    var wet_mask = 0.0;
    if water_active > 0.5 {
        wet_mask = apbr_wetness_factor(world_pos.y, water_y, n_geo.y, params.w, mode);
    }
    roughness = mix(roughness, 0.11, wet_mask * 0.85);
    let wet_darken = mix(1.0, 0.78, wet_mask);

    let ndl_geo = max(dot(n_geo, l), 0.0);
    let ndl = max(dot(n, l), 0.0);
    let ndv = max(dot(n, v), 0.001);
    let h = apbr_safe_norm(l + v, n);
    let ndh = max(dot(n, h), 0.0);
    let vdh = max(dot(v, h), 0.0);

    // Subtle micro-normal diffuse relief around authored lighting.
    let relief_delta = clamp((ndl - ndl_geo) * 0.55 * params.y, -0.24, 0.24);
    let diffuse_scale = (1.0 + relief_delta * mix(0.65, 1.0, daylight)) * ao * wet_darken;
    let diffuse_base = base_lit * diffuse_scale * mix(1.0, 0.74, metallic);

    // Cook-Torrance GGX direct sun specular.
    let f0 = mix(
        vec3<f32>(mix(0.04, 0.025, wet_mask)),
        clamp(albedo, vec3<f32>(0.04), vec3<f32>(1.0)),
        metallic,
    );
    let d_term = apbr_d_ggx(ndh, roughness);
    let g_term = apbr_g_schlick(ndv, ndl, roughness);
    let f_term = apbr_f_schlick(vdh, f0);
    let spec_occ = apbr_spec_occlusion(ndv, ao, roughness);
    let direct_spec = (d_term * g_term * f_term / max(4.0 * ndv * ndl, 0.001))
        * ndl
        * sun_color
        * spec_mul
        * spec_occ;

    // Anisotropic highlight accent for blades/metallic armor/hair.
    var aniso_spec = vec3<f32>(0.0);
    if metallic > 0.22 && mode > 1.5 && mode < 2.5 {
        aniso_spec = f_term * apbr_aniso_lobe(n, h, world_pos, roughness) * sun_color * (0.16 * spec_mul);
    }

    // Dynamic point / effect light specular sheen (torches, lanterns, skills).
    let point_luma = apbr_luma(point_irradiance);
    var point_spec = vec3<f32>(0.0);
    if point_luma > 0.005 {
        let p_gloss = (1.0 - roughness) * (1.0 - roughness);
        point_spec = point_irradiance * f_term * (0.18 + 0.55 * p_gloss) * spec_mul * spec_occ;
    }

    // Region-matched sky/ground hemisphere IBL reflection.
    let refl = reflect(-v, n);
    let env = apbr_env_region(refl, roughness, l, daylight, horizon_hint, ambient_hint);
    let f_env = apbr_f_roughness(ndv, f0, roughness);
    let gloss_w = (1.0 - roughness) * (1.0 - roughness);
    let ibl_spec = env
        * f_env
        * (0.28 + 0.72 * gloss_w)
        * mix(0.32, 0.90, metallic)
        * (1.0 + wet_mask * 0.65)
        * spec_mul
        * spec_occ;

    // Charlie microfiber sheen for silk, robes, fashion, and Winged Elf wings.
    var sheen = vec3<f32>(0.0);
    if sheen_w > 0.005 {
        let sheen_tint = mix(vec3<f32>(1.0), clamp(albedo * 1.35, vec3<f32>(0.0), vec3<f32>(1.0)), 0.55);
        sheen = sheen_tint * sun_color * apbr_charlie_sheen(ndh, ndv, ndl, roughness) * sheen_w * 0.35 * spec_mul;
    }

    // Backlit subsurface translucency for sunlit foliage.
    var sss = vec3<f32>(0.0);
    if translucency_strength > 0.001 {
        let back = pow(clamp(dot(v, -l), 0.0, 1.0), 2.8);
        let wrap = clamp(0.25 + 0.75 * dot(-n_geo, l), 0.0, 1.0);
        sss = albedo * sun_color * (back * 0.65 + wrap * 0.15) * translucency_strength * max(daylight, 0.10);
    }

    let pbr_out = apbr_soft_shoulder(diffuse_base + direct_spec + aniso_spec + point_spec + ibl_spec + sheen + sss);
    return clamp(mix(base_lit, pbr_out, clamp(intensity, 0.0, 1.0)), vec3<f32>(0.0), vec3<f32>(1.0));
}
