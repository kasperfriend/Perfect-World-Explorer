// Automatic Physically Based Rendering (Auto PBR) v4 — Sculptural Relief Edition.
// Focused on tactile, chunky, real-feeling stones, bricks, walls, roads, cliffs,
// terrain, buildings, and bark while keeping reflectiveness calm and faithful to
// Perfect World's original art direction:
// - Pre-hoisted derivatives (strict WGSL uniformity, zero dpdx/dpdy in branches)
// - Multi-scale UV-space heightfield normal synthesis (fine grain + macro bevels)
// - Real crevice / mortar / fracture cavity ambient occlusion & bevel lip highlight
// - Directional UV-space heightfield self-shadowing aligned to the sun vector
// - Strictly dielectric stone, brick, plaster, cliffs, roads & terrain (no false metal)
// - Slope-aware cliff rock stratification & deepened bark furrow relief
// - Subtle waterline wetness darkening near water planes
// - Restrained specular, Lagarde specular occlusion, Charlie sheen & foliage SSS
// - Exact lossless 4x6-bit integer-float parameter packing (zero struct layout changes)

fn apbr_luma(c: vec3<f32>) -> f32 {
    return dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
}

// S-curve height transform: drops mortar/grout/cracks sharply and plateaus stone faces.
fn apbr_height_curve(l: f32) -> f32 {
    let x = clamp(l, 0.0, 1.0);
    return smoothstep(0.06, 0.88, x);
}

// Material-specific heightfield shaping profile:
// - mode 0 (stone/brick/walls/roads): sharp mortar drop + flat stone top
// - mode 1 (terrain/rock/soil): softer pitted/stratified transition
// - mode 3 (bark): deep furrow contrast for vertical grain
// - mode 4 (foliage): gentle organic curve without blocky embossing
fn apbr_height_profile(l: f32, mode: f32) -> f32 {
    let x = clamp(l, 0.0, 1.0);
    if mode > 3.5 {
        return smoothstep(0.10, 0.94, x);
    }
    if mode > 2.5 {
        return pow(max(smoothstep(0.04, 0.86, x), 1e-5), 1.35);
    }
    if mode > 0.5 && mode < 1.5 {
        return smoothstep(0.08, 0.92, x);
    }
    // Brick / stone / mortar: crisp grout channel
    let s = smoothstep(0.05, 0.82, x);
    return s * s * (3.0 - 2.0 * s);
}

// Low-frequency rotated world-space macro variation for anti-tiling on large walls,
// plazas, roads, and terrain. Returns vec2(roughness_delta, ao_delta).
fn apbr_macro_variation(world_pos: vec3<f32>) -> vec2<f32> {
    let p = world_pos.xz * 0.065;
    let rp = vec2<f32>(p.x * 0.80 - p.y * 0.60, p.x * 0.60 + p.y * 0.80);
    let w1 = sin(rp.x * 1.13 + sin(rp.y * 0.79) * 1.4);
    let w2 = cos(rp.y * 1.71 - cos(rp.x * 1.07) * 1.1);
    let h = sin(world_pos.y * 0.19 + rp.x * 0.43);
    let v = (w1 * 0.45 + w2 * 0.35 + h * 0.20);
    return vec2<f32>(v * 0.075, v * 0.055);
}

// Toksvig-inspired normal-variance anti-aliasing: widens roughness with local
// edge variance and camera distance so far cobbles/roofs don't sparkle in motion.
fn apbr_toksvig_roughness(base_rough: f32, edge_strength: f32, dist: f32) -> f32 {
    let dist_w = smoothstep(16.0, 140.0, dist);
    let v = clamp(edge_strength * (0.28 + 0.72 * dist_w), 0.0, 0.85);
    let r2 = base_rough * base_rough;
    let var_r = clamp(r2 + v * v * 0.22, 0.04, 0.94);
    return clamp(sqrt(var_r), 0.20, 0.97);
}

// Lightweight geometric contact micro-shadowing for corners, wall bases, and
// recessed seams without requiring an extra full-screen depth pass.
fn apbr_contact_ao(n_geo: vec3<f32>, local_var: f32, mode: f32, dist: f32) -> f32 {
    let fade = 1.0 - smoothstep(24.0, 150.0, dist);
    if fade <= 0.001 {
        return 1.0;
    }
    let eave = 1.0 - smoothstep(-0.35, 0.28, n_geo.y);
    let crevice = clamp(local_var * 1.65, 0.0, 0.40);
    let mask = select(1.0, 0.30, mode > 3.5);
    return clamp(1.0 - (eave * 0.14 + crevice * 0.26) * mask * fade, 0.68, 1.0);
}


// High-frequency procedural micro-grain (< 12m) so low-res stone, rock, and dirt
// textures retain tactile crispness right against the camera.
fn apbr_micro_grain(world_pos: vec3<f32>, dist: f32, mode: f32) -> f32 {
    if mode > 2.5 {
        return 0.0;
    }
    let fade = 1.0 - smoothstep(2.5, 12.5, dist);
    if fade <= 0.001 {
        return 0.0;
    }
    let p = world_pos * 13.7;
    let n = sin(p.x * 1.3 + cos(p.z * 1.7 + p.y * 0.9)) * cos(p.z * 1.1 - sin(p.x * 1.9));
    return n * 0.085 * fade;
}

// Anisotropic relief sharpening: boosts perpendicular ridge contrast for roof tiles,
// wooden planks, stone steps, and bamboo while keeping isotropic surfaces smooth.
fn apbr_aniso_relief_grad(uv_grad: vec2<f32>) -> vec2<f32> {
    let ax = abs(uv_grad.x);
    let ay = abs(uv_grad.y);
    let dom = abs(ax - ay) / max(ax + ay, 1e-4);
    let aniso = smoothstep(0.28, 0.78, dom);
    let sx = select(1.0, 1.28, ax > ay);
    let sy = select(1.0, 1.28, ay > ax);
    return vec2<f32>(uv_grad.x * mix(1.0, sx, aniso), uv_grad.y * mix(1.0, sy, aniso));
}

// Softly attenuates POM displacement near atlas tile borders so brick corners and
// narrow pillars do not pinch or smear at oblique viewing angles.
fn apbr_pom_margin_fade(uv: vec2<f32>, uv_min: vec2<f32>, uv_max: vec2<f32>, scale: vec2<f32>) -> f32 {
    let edge = min(uv - uv_min, uv_max - uv);
    let margin = max(scale * 0.08, vec2<f32>(0.002));
    let f = smoothstep(vec2<f32>(0.0), margin, edge);
    return clamp(f.x * f.y, 0.0, 1.0);
}

// Height-weighted terrain layer blend: lets higher rock/cobble poke above grass/dirt
// instead of softly ghosting layers together.
fn apbr_height_blend(base_h: f32, layer_h: f32, alpha: f32) -> f32 {
    let a = clamp(alpha, 0.0, 1.0);
    if a <= 0.001 || a >= 0.999 {
        return a;
    }
    let bh = base_h + (1.0 - a);
    let lh = layer_h + a;
    let m = max(bh, lh) - 0.22;
    let wb = max(bh - m, 0.0);
    let wl = max(lh - m, 0.0);
    return clamp(wl / max(wb + wl, 1e-4), 0.0, 1.0);
}

// Normalized cliff triplanar projection weights from world normal.
fn apbr_triplanar_weights(n: vec3<f32>) -> vec3<f32> {
    let a = abs(apbr_safe_norm(n, vec3<f32>(0.0, 1.0, 0.0)));
    let w = a * a * a * a;
    return w / max(w.x + w.y + w.z, 1e-4);
}

fn apbr_safe_norm(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len_sq = dot(v, v);
    if len_sq > 1e-10 {
        return v * inverseSqrt(len_sq);
    }
    return fallback;
}

// Active debug view channel decoded by apbr_unpack (0=final, 1=normals, 2=cavity, 3=roughness, 4=self-shadow, 5=split).
var<private> apbr_debug_view: u32 = 0u;
// Optional screen-space X coordinate (pixels) for locked vertical split-screen wipe.
var<private> apbr_frag_x: f32 = -1.0;

// Close-range procedural detail normal perturbation for horizontal stone roads and paving
// so low-res 2005 flagstones retain tactile grit right next to the camera.
fn apbr_paving_detail_normal(n: vec3<f32>, n_geo: vec3<f32>, world_pos: vec3<f32>, dist: f32, strength: f32) -> vec3<f32> {
    if n_geo.y < 0.82 || dist > 18.0 || strength <= 0.001 {
        return n;
    }
    let fade = (1.0 - smoothstep(4.0, 18.0, dist)) * smoothstep(0.82, 0.94, n_geo.y);
    let p = world_pos.xz * 7.5;
    let dx = cos(p.x * 1.31 + sin(p.y * 0.97)) * 0.5 + cos(p.x * 3.17 - p.y * 2.13) * 0.5;
    let dz = sin(p.y * 1.29 - cos(p.x * 1.07)) * 0.5 + sin(p.y * 2.91 + p.x * 2.41) * 0.5;
    let perturb = vec3<f32>(dx, 0.0, dz) * (0.095 * strength * fade);
    return apbr_safe_norm(n + perturb, n);
}

// Continuous distance LOD cross-fade weights:
//   x = vertex displacement weight (0..28m)
//   y = multi-step POM weight      (14..64m)
//   z = normal bump relief weight  (50..420m)
fn apbr_relief_lod(dist: f32) -> vec3<f32> {
    let disp_w = 1.0 - smoothstep(8.0, 28.0, dist);
    let pom_w = 1.0 - smoothstep(14.0, 64.0, dist);
    let bump_w = 1.0 - smoothstep(50.0, 420.0, dist);
    return vec3<f32>(disp_w, pom_w, bump_w);
}

// Quadratic curved-surface silhouette clamp: attenuates POM ray depth at grazing angles so
// columns, boulders, and arches don't swim or show stepped silhouettes.
fn apbr_pom_horizon_clamp(n_geo: vec3<f32>, view_dir: vec3<f32>) -> f32 {
    let n = apbr_safe_norm(n_geo, vec3<f32>(0.0, 1.0, 0.0));
    let v = apbr_safe_norm(view_dir, n);
    let ndv = abs(dot(n, v));
    let s = smoothstep(0.14, 0.48, ndv);
    return s * s;
}

// Jimenez multi-bounce ambient occlusion: replaces flat black crevice darkening with
// warm/rich bounce-tinted occlusion derived from the underlying albedo.
fn apbr_multibounce_ao(ao: f32, albedo: vec3<f32>) -> vec3<f32> {
    let a = clamp(ao, 0.0, 1.0);
    let alb = clamp(albedo, vec3<f32>(0.02), vec3<f32>(1.0));
    let x = vec3<f32>(a);
    let term_a = 2.0404 * alb - vec3<f32>(0.3324);
    let term_b = -4.7951 * alb + vec3<f32>(0.6417);
    let term_c = 2.7552 * alb + vec3<f32>(0.6903);
    return clamp(max(x, ((x * term_a + term_b) * x + term_c) * x), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Macro slope & elevation geological stratification for mountains and tall cliffs.
// Returns vec2(roughness_delta, ao_delta).
fn apbr_elevation_strata(world_pos: vec3<f32>, n_geo: vec3<f32>) -> vec2<f32> {
    let steep = smoothstep(0.22, 0.62, 1.0 - abs(n_geo.y));
    if steep <= 0.001 {
        return vec2<f32>(0.0);
    }
    let band = sin(world_pos.y * 0.42 + sin(world_pos.x * 0.07 + world_pos.z * 0.06) * 1.8) * 0.5
        + cos(world_pos.y * 1.15 - world_pos.x * 0.04) * 0.35;
    return vec2<f32>(band * 0.08 * steep, band * 0.065 * steep);
}

// Subtle plaza/courtyard macro wear & far-distance cliff boldness factor.
fn apbr_plaza_wear(world_pos: vec3<f32>, n_geo: vec3<f32>) -> f32 {
    if n_geo.y < 0.85 {
        return 0.0;
    }
    let p = world_pos.xz * 0.045;
    let w = sin(p.x * 0.91 + cos(p.y * 0.77)) * cos(p.y * 0.83 - sin(p.x * 0.69));
    return smoothstep(0.15, 0.75, w) * 0.085;
}

// Eave overhang & building foundation contact gradient (geometry-driven, no weather).
fn apbr_vertical_patina(n_geo: vec3<f32>, local_var: f32, mode: f32) -> f32 {
    if mode > 2.5 {
        return 1.0;
    }
    let under_eave = (1.0 - smoothstep(-0.45, 0.15, n_geo.y)) * (0.14 + local_var * 0.25);
    return clamp(1.0 - under_eave, 0.78, 1.0);
}

// Kaplanyan-Hill geometric specular AA floor to prevent shimmering metal trims in motion.
fn apbr_specular_aa_roughness(base_rough: f32, n_perturbed: vec3<f32>, n_geo: vec3<f32>) -> f32 {
    let diff = n_perturbed - n_geo;
    let kappa = clamp(dot(diff, diff) * 0.35, 0.0, 0.22);
    return clamp(sqrt(base_rough * base_rough + kappa), 0.20, 0.97);
}

// Curved roof-tile ridge self-occlusion & stair-lip emphasis using edge strength + orientation.
fn apbr_arch_micro_occ(n_geo: vec3<f32>, edge_strength: f32, cavity: f32, mode: f32, relief: f32) -> f32 {
    if mode > 1.5 {
        return 1.0;
    }
    let roof_slope = smoothstep(0.32, 0.78, abs(n_geo.y)) * (1.0 - smoothstep(0.88, 0.98, abs(n_geo.y)));
    let rib = clamp(-cavity * 1.4, 0.0, 0.30) * roof_slope;
    let stair_lip = smoothstep(0.68, 0.95, n_geo.y) * smoothstep(0.12, 0.42, edge_strength) * 0.08;
    return clamp(1.0 - rib * relief + stair_lip * relief, 0.74, 1.08);
}

// Distance-stable far cliff relief boost so mountain ridges retain dramatic form past 150m.
fn apbr_far_cliff_boost(n: vec3<f32>, n_geo: vec3<f32>, dist: f32) -> vec3<f32> {
    let steep = smoothstep(0.28, 0.65, 1.0 - abs(n_geo.y));
    let far_w = smoothstep(120.0, 280.0, dist) * (1.0 - smoothstep(420.0, 720.0, dist));
    let w = steep * far_w;
    if w <= 0.001 {
        return n;
    }
    return apbr_safe_norm(mix(n, n + (n - n_geo) * 0.45, w * 0.65), n_geo);
}

// Two-octave rotated world-space macro normal undulation for large cliffs, roads, and walls.
fn apbr_macro_normal(n_geo: vec3<f32>, world_pos: vec3<f32>, dist: f32, strength: f32) -> vec3<f32> {
    let n = apbr_safe_norm(n_geo, vec3<f32>(0.0, 1.0, 0.0));
    let fade = 1.0 - smoothstep(90.0, 380.0, dist);
    if fade <= 0.001 || strength <= 0.001 {
        return n;
    }
    let p1 = world_pos * 0.21;
    let p2 = vec3<f32>(
        world_pos.x * 0.080 - world_pos.z * 0.060,
        world_pos.y * 0.095,
        world_pos.x * 0.060 + world_pos.z * 0.080,
    );
    let d1 = vec3<f32>(
        cos(p1.x * 1.13 + sin(p1.z * 0.89)),
        sin(p1.y * 0.77 + cos(p1.x * 0.61)),
        sin(p1.z * 1.07 - cos(p1.y * 0.83)),
    );
    let d2 = vec3<f32>(
        sin(p2.x * 1.37 + cos(p2.z * 1.19)),
        cos(p2.y * 1.03 + sin(p2.x * 0.71)),
        cos(p2.z * 1.29 - sin(p2.y * 0.91)),
    );
    let delta = (d1 * 0.55 + d2 * 0.45) * (0.14 * strength * fade);
    // Project onto tangent plane of n_geo so normals never invert.
    let tangent_delta = delta - n * dot(delta, n);
    return apbr_safe_norm(n + tangent_delta, n);
}

// Geometry-driven crevice grime/soot and subtle upward-facing joint moss/dust tint
// derived purely from normals, local variance, and cavity (no weather state).
fn apbr_crevice_patina(albedo: vec3<f32>, n_geo: vec3<f32>, cavity: f32, local_var: f32, mode: f32) -> vec3<f32> {
    if mode > 2.5 {
        return albedo;
    }
    let recess = clamp(-cavity * 2.1 + local_var * 0.65, 0.0, 1.0);
    let up_joint = smoothstep(0.45, 0.92, n_geo.y) * recess;
    let under_soot = (1.0 - smoothstep(-0.35, 0.25, n_geo.y)) * recess;
    let moss_tint = vec3<f32>(0.24, 0.28, 0.19);
    let grime_tint = albedo * 0.72;
    var out = mix(albedo, grime_tint, under_soot * 0.35);
    out = mix(out, mix(albedo, moss_tint, 0.32), up_joint * 0.28);
    return out;
}

// Silhouette-aware edge bevel / chamfer smoothing: gently rolls off harsh normal
// breaks on sharp stone ledges, steps, and timber beams.
fn apbr_bevel_rolloff(n: vec3<f32>, n_geo: vec3<f32>, cavity: f32, edge_strength: f32, mode: f32) -> vec3<f32> {
    if mode > 2.5 {
        return n;
    }
    let sharp = smoothstep(0.18, 0.55, edge_strength);
    let raised = smoothstep(0.02, 0.24, cavity);
    let soften = sharp * raised * 0.22;
    return apbr_safe_norm(mix(n, n_geo, soften), n_geo);
}

// Silhouette-preserving POM step budget scaled by viewing angle, distance, and relief budget.
fn apbr_pom_step_count(ndv: f32, dist: f32, max_steps: f32, relief_budget: f32) -> u32 {
    let base = mix(max_steps, 4.0, clamp(ndv, 0.0, 1.0));
    let d_scale = mix(1.0, 0.55, smoothstep(14.0, 58.0, dist));
    let b_scale = clamp(relief_budget, 0.5, 1.25);
    return u32(clamp(round(base * d_scale * b_scale), 4.0, max_steps));
}

// World-space triplanar macro relief normal for vertical cliffs and city walls so steep faces
// keep crisp rock stratification without UV stretching.
fn apbr_triplanar_macro_normal(n_geo: vec3<f32>, world_pos: vec3<f32>, dist: f32, strength: f32) -> vec3<f32> {
    let n = apbr_safe_norm(n_geo, vec3<f32>(0.0, 1.0, 0.0));
    let steep = smoothstep(0.25, 0.65, 1.0 - abs(n.y));
    let fade = 1.0 - smoothstep(70.0, 320.0, dist);
    let w = steep * fade * strength;
    if w <= 0.001 {
        return n;
    }
    let tw = apbr_triplanar_weights(n);
    let gx = sin(world_pos.y * 1.45 + cos(world_pos.z * 0.62)) * 0.22;
    let gz = sin(world_pos.y * 1.38 + sin(world_pos.x * 0.58)) * 0.22;
    let shift = vec3<f32>(0.0, gx * tw.x + gz * tw.z, (gz - gx) * 0.35) * w;
    let t_shift = shift - n * dot(shift, n);
    return apbr_safe_norm(n + t_shift, n);
}

// Per-material dry-brush edge wear: subtly brightens and desaturates raised stone lips
// while keeping mortar recessed and matte.
fn apbr_edge_wear(albedo: vec3<f32>, cavity: f32, mode: f32) -> vec3<f32> {
    if mode > 2.5 {
        return albedo;
    }
    let lip = smoothstep(0.08, 0.32, cavity);
    let l = apbr_luma(albedo);
    let desaturated = mix(albedo, vec3<f32>(l), 0.38);
    let worn = clamp(desaturated * 1.14 + vec3<f32>(0.02), vec3<f32>(0.0), vec3<f32>(1.0));
    return mix(albedo, worn, lip * 0.34);
}

// Applies the selected Graphics -> Auto PBR debug visualization mode.
fn apbr_apply_debug_view(
    debug_mode: u32,
    base_lit: vec3<f32>,
    final_col: vec3<f32>,
    n: vec3<f32>,
    ao: f32,
    roughness: f32,
    dir_shadow: f32,
    world_pos: vec3<f32>,
) -> vec3<f32> {
    if debug_mode == 1u {
        return clamp(n * 0.5 + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    if debug_mode == 2u {
        let v = clamp(ao, 0.0, 1.0);
        return vec3<f32>(v);
    }
    if debug_mode == 3u {
        let r = clamp(roughness, 0.0, 1.0);
        return vec3<f32>(r);
    }
    if debug_mode == 4u {
        let s = clamp(dir_shadow, 0.0, 1.0);
        return vec3<f32>(s);
    }
    if debug_mode == 5u {
        // Locked screen-space vertical split-screen wipe (Original | Auto PBR) when frag_x is set.
        if apbr_frag_x >= 0.0 {
            return select(base_lit, final_col, apbr_frag_x > 640.0);
        }
        let side = fract((world_pos.x + world_pos.z) * 0.04);
        return select(base_lit, final_col, side > 0.5);
    }
    return final_col;
}

// Decodes 5-5-5-5-3 bit packed exact integer f32 into:
//   x = intensity (0.0..=1.5)
//   y = relief    (0.0..=1.5)
//   z = specular  (0.0..=1.5)
//   w = wetness   (0.0..=1.0)
// Also updates module-scope `apbr_debug_view` (0..=4).
// Values <= 0.5 indicate Auto PBR is disabled.
fn apbr_unpack(packed: f32) -> vec4<f32> {
    let p = u32(max(packed, 0.0) + 0.5);
    apbr_debug_view = (p >> 20u) & 7u;
    let q_i = f32((p >> 15u) & 31u) / 31.0;
    let q_r = f32((p >> 10u) & 31u) / 31.0;
    let q_s = f32((p >> 5u) & 31u) / 31.0;
    let q_w = f32(p & 31u) / 31.0;
    return vec4<f32>(q_i * 1.5, q_r * 1.5, q_s * 1.5, q_w);
}

// Cotangent-free normal perturbation from PRE-HOISTED screen-space derivatives.
// Wide tilt limit (up to ~51 deg) and extended vista fade so stones, walls, cliffs,
// and roads keep sculptural depth up close and across the mid-ground.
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
    let dl_dx = clamp(dl_dx_raw, -0.55, 0.55);
    let dl_dy = clamp(dl_dy_raw, -0.55, 0.55);
    let r1 = cross(dpos_dy, n);
    let r2 = cross(n, dpos_dx);
    let det = dot(dpos_dx, r1);
    if abs(det) < 1e-7 {
        return n;
    }
    let fade = 1.0 - smoothstep(65.0, 420.0, dist);
    if fade <= 0.001 || strength <= 0.001 {
        return n;
    }
    let grad = sign(det) * (dl_dx * r1 + dl_dy * r2);
    let scaled = grad * (strength * fade / max(abs(det), 1e-5));
    let clamped_len = length(scaled);
    let limited = select(scaled, scaled * (1.25 / max(clamped_len, 1e-5)), clamped_len > 1.25);
    return apbr_safe_norm(n - limited, n);
}

// Converts UV-space height gradients (du, dv) from multi-scale finite differences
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

// Directional micro-shadow: darkens mortar/cracks sitting downwind of a sun-facing
// stone lip or raised brick bevel using pre-hoisted derivatives.
fn apbr_dir_self_shadow(
    uv_grad: vec2<f32>,
    dpos_dx: vec3<f32>,
    dpos_dy: vec3<f32>,
    uv_dx: vec2<f32>,
    uv_dy: vec2<f32>,
    sun_dir: vec3<f32>,
    dist: f32,
    relief: f32,
) -> f32 {
    let fade = 1.0 - smoothstep(18.0, 120.0, dist);
    if fade <= 0.001 || relief <= 0.001 {
        return 1.0;
    }
    let dl_dx = dot(uv_grad, uv_dx);
    let dl_dy = dot(uv_grad, uv_dy);
    let sx = dot(dpos_dx, sun_dir);
    let sy = dot(dpos_dy, sun_dir);
    let len_s = max(length(vec2<f32>(sx, sy)), 1e-4);
    let toward_sun = (dl_dx * sx + dl_dy * sy) / len_s;
    // Negative gradient facing sun => pixel sits in a groove shadowed by an adjacent ridge.
    let occ = clamp(-toward_sun * 2.2 * relief * fade, 0.0, 0.34);
    return 1.0 - occ;
}

// Multi-scale crevice/mortar AO + raised bevel rim lift.
// Negative cavity (recessed joints, cracks, seams) darkens sharply;
// positive cavity (raised stone edges, carved ribs) catches subtle lift.
fn apbr_cavity_ao(cavity: f32, mode: f32, relief: f32) -> f32 {
    let r = clamp(relief, 0.0, 1.5);
    let mask = select(1.0, 0.35, mode > 3.5);
    let neg = clamp(-cavity * 2.45 * r * mask, 0.0, 0.42);
    let pos = clamp(cavity * 0.55 * r * mask, 0.0, 0.12);
    return clamp(1.0 - neg + pos, 0.56, 1.12);
}


// Exact screen-space derivative tangent projection for multi-step Parallax Occlusion Mapping (POM).
// Returns the full UV parallax ray vector (pointing from raised surface into recessed depth)
// scaled by `depth_scale` and clamped relative to `max_uv_step` so atlas tiles never tear.
fn apbr_pom_step_uv(
    base_n: vec3<f32>,
    dpos_dx: vec3<f32>,
    dpos_dy: vec3<f32>,
    uv_dx: vec2<f32>,
    uv_dy: vec2<f32>,
    view_dir: vec3<f32>,
    depth_scale: f32,
    max_uv_step: vec2<f32>,
) -> vec2<f32> {
    let n = apbr_safe_norm(base_n, vec3<f32>(0.0, 1.0, 0.0));
    let v = apbr_safe_norm(view_dir, n);
    let r1 = cross(dpos_dy, n);
    let r2 = cross(n, dpos_dx);
    let det = dot(dpos_dx, r1);
    if abs(det) < 1e-6 || depth_scale <= 0.0001 {
        return vec2<f32>(0.0);
    }
    let sx = dot(r1, v) / det;
    let sy = dot(r2, v) / det;
    let ndv = max(abs(dot(n, v)), 0.30);
    let raw = -(sx * uv_dx + sy * uv_dy) * (depth_scale / ndv);
    let lim = max(max_uv_step, vec2<f32>(0.0001));
    return clamp(raw, -lim, lim);
}

// Lightweight close-range parallax micro-shadow / height relief boost for
// cobblestones, flagstones, brick walls, and carved temple stone.
fn apbr_pom_shadow(
    uv_grad: vec2<f32>,
    n_geo: vec3<f32>,
    l: vec3<f32>,
    v: vec3<f32>,
    dist: f32,
    relief: f32,
) -> f32 {
    let fade = 1.0 - smoothstep(10.0, 56.0, dist);
    if fade <= 0.001 || relief <= 0.001 {
        return 1.0;
    }
    let graze = 1.0 - clamp(dot(n_geo, v), 0.0, 1.0);
    let slope_dot = clamp(abs(uv_grad.x) + abs(uv_grad.y), 0.0, 0.55);
    let self_occ = slope_dot * (0.45 + 0.55 * graze) * (1.0 - max(dot(n_geo, l), 0.0) * 0.35);
    return clamp(1.0 - self_occ * 0.92 * relief * fade, 0.62, 1.0);
}

// Returns vec4(roughness, metallic, micro_ao, sheen_weight) inferred from linear
// albedo + local texture luminance variance & edge contrast.
// Stone, brick, plaster, cliffs, dirt, roads & wood stay strictly dielectric (no
// accidental metallic sheen on grey walls or bright limestone).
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
    let micro_ao = mix(0.76, 1.05, smoothstep(0.02, 0.42, luma));

    // Skin / face shaders: smooth, soft, strictly dielectric.
    if mode > 4.5 {
        return vec4<f32>(0.58, 0.0, mix(0.94, 1.02, smoothstep(0.05, 0.35, luma)), 0.05);
    }
    // Foliage / leaves / fronds / grass: matte organic cuticle.
    if mode > 3.5 {
        return vec4<f32>(0.84, 0.0, mix(0.84, 1.04, smoothstep(0.04, 0.30, luma)), 0.0);
    }
    // Tree bark / trunks: deeply furrowed rough matte wood.
    if mode > 2.5 {
        return vec4<f32>(0.93, 0.0, micro_ao, 0.0);
    }
    // Terrain: strictly dielectric matte soil, rock, cliffs, roads, and grass.
    if mode > 0.5 && mode < 1.5 {
        let green_dom = smoothstep(0.01, 0.14, c.g - max(c.r, c.b) * 0.92);
        let stone_rough = mix(0.95, 0.74, smoothstep(0.06, 0.45, luma));
        let rough = mix(stone_rough, 0.92, green_dom);
        return vec4<f32>(rough, 0.0, micro_ao, green_dom * 0.06);
    }

    let smooth_cue = clamp(1.0 - smoothstep(0.015, 0.11, local_var), 0.25, 1.0);
    let sharp_edge = smoothstep(0.015, 0.12, edge_strength);

    let is_model = mode > 1.5 && mode < 2.5;
    // Gold / bronze / brass ornaments and armor trim only (high saturation + smooth).
    let is_gold_hue = c.r > c.g * 0.88 && c.g > c.b * 1.18 && sat > 0.30 && luma > 0.09;
    let gold_w = select(
        0.0,
        smoothstep(0.30, 0.62, sat) * smoothstep(0.09, 0.30, luma) * smooth_cue,
        is_gold_hue,
    );
    let gold_metal = gold_w * select(0.55, 0.82, is_model);

    // Steel / blades: ONLY on dynamic models (mode == 2), NEVER on grey stone walls!
    let neutral_w = (1.0 - smoothstep(0.08, 0.20, sat))
        * smoothstep(0.32, 0.72, luma)
        * mix(smooth_cue, 1.0, sharp_edge * 0.55);
    let steel_metal = select(0.0, neutral_w * 0.58, is_model);

    let metallic = clamp(max(gold_metal, steel_metal), 0.0, 0.86);

    // World architecture (mode == 0): rugged matte stone, brick, plaster, timber, roofs.
    let world_rough = clamp(
        mix(0.95, 0.74, smoothstep(0.06, 0.52, luma)) + local_var * 0.35,
        0.66,
        0.97,
    );
    // Glazed ceramic / jade / lacquered accents stay restrained when reflectiveness is low.
    let glaze_w = smoothstep(0.38, 0.72, sat)
        * smoothstep(0.05, 0.26, luma)
        * (1.0 - gold_w)
        * smooth_cue;
    let base_rough = select(world_rough, mix(0.84, 0.58, smoothstep(0.05, 0.46, luma)), is_model);
    let glazed_rough = mix(base_rough, select(0.52, 0.34, is_model), glaze_w * 0.55);
    let metal_rough = mix(0.46, 0.24, metallic);
    let roughness = clamp(
        mix(glazed_rough, metal_rough, smoothstep(0.18, 0.72, metallic)),
        0.22,
        0.97,
    );

    let sheen = select(0.0, (1.0 - metallic) * smoothstep(0.22, 0.65, sat) * 0.36, is_model);
    return vec4<f32>(roughness, metallic, micro_ao, sheen);
}

// Clearcoat mask kept calm on dry stone/walls; active mainly on wet stone and lacquered accents.
fn apbr_clearcoat_weight(albedo: vec3<f32>, mode: f32, metallic: f32, wet_mask: f32) -> f32 {
    if mode > 2.5 {
        return 0.0;
    }
    let max_c = max(albedo.r, max(albedo.g, albedo.b));
    let min_c = min(albedo.r, min(albedo.g, albedo.b));
    let sat = (max_c - min_c) / max(max_c, 0.001);
    let luma = apbr_luma(albedo);
    let glaze = smoothstep(0.40, 0.75, sat) * smoothstep(0.06, 0.28, luma) * (1.0 - metallic);
    return clamp(max(glaze * select(0.16, 0.32, mode > 1.5), wet_mask * 0.60), 0.0, 0.65);
}

// Lagarde physically based specular occlusion.
fn apbr_spec_occlusion(ndv: f32, ao: f32, roughness: f32) -> f32 {
    return clamp(pow(max(ndv + ao, 0.001), exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.0, 1.0);
}

// Multi-factor horizon / cavity / under-eave ambient occlusion.
fn apbr_horizon_ao(n_geo: vec3<f32>, micro_ao: f32, local_var: f32, mode: f32) -> f32 {
    let up_w = smoothstep(-0.55, 0.30, n_geo.y);
    let eave_str = select(0.24, 0.07, mode > 3.5);
    let eave_ao = mix(1.0 - eave_str, 1.0, up_w);
    let cavity = clamp(1.0 - local_var * 0.65, 0.78, 1.0);
    return clamp(micro_ao * eave_ao * cavity, 0.58, 1.05);
}

// Automatic waterline wetness factor [0..1] near the active water plane.
fn apbr_wetness_factor(world_y: f32, water_y: f32, n_up: f32, wet_strength: f32, mode: f32) -> f32 {
    if wet_strength <= 0.001 || mode > 2.5 {
        return 0.0;
    }
    let h = world_y - water_y;
    let above = 1.0 - smoothstep(-0.08, 1.55, h);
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

fn apbr_energy_comp(f0: vec3<f32>, ndv: f32, roughness: f32) -> vec3<f32> {
    let r = clamp(roughness, 0.05, 0.97);
    let e_ss = 1.0 - r * r * (0.42 + 0.25 * (1.0 - ndv));
    let inv_e = max((1.0 - e_ss) / max(e_ss, 0.20), 0.0);
    return vec3<f32>(1.0) + f0 * (inv_e * 0.72);
}

fn apbr_clearcoat(
    ndh: f32,
    ndv: f32,
    ndl: f32,
    vdh: f32,
    sun_color: vec3<f32>,
    coat_weight: f32,
    coat_rough: f32,
    spec_occ: f32,
) -> vec3<f32> {
    if coat_weight <= 0.005 {
        return vec3<f32>(0.0);
    }
    let dc = apbr_d_ggx(ndh, coat_rough);
    let gc = apbr_g_schlick(ndv, ndl, coat_rough);
    let fc = apbr_f_schlick(vdh, vec3<f32>(0.04));
    return (dc * gc * fc / max(4.0 * ndv * ndl, 0.001)) * ndl * sun_color * coat_weight * spec_occ;
}

fn apbr_charlie_sheen(ndh: f32, ndv: f32, ndl: f32, roughness: f32) -> f32 {
    let r = clamp(roughness, 0.18, 0.85);
    let inv_r = 1.0 / r;
    let cos2h = clamp(ndh * ndh, 0.0, 1.0);
    let sin2h = max(1.0 - cos2h, 0.0001);
    let d = (2.0 + inv_r) * pow(sin2h, inv_r * 0.5) / (2.0 * 3.14159265);
    let v = 1.0 / max(4.0 * (ndl + ndv - ndl * ndv), 0.001);
    return clamp(d * v * ndl, 0.0, 1.25);
}

fn apbr_dual_hair_lobe(
    n: vec3<f32>,
    h: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    sun_color: vec3<f32>,
) -> vec3<f32> {
    let t = apbr_safe_norm(cross(vec3<f32>(0.0, 1.0, 0.0), n), vec3<f32>(1.0, 0.0, 0.0));
    let th1 = dot(apbr_safe_norm(t + n * 0.08, t), h);
    let th2 = dot(apbr_safe_norm(t - n * 0.11, t), h);
    let primary = pow(max(1.0 - th1 * th1, 0.0), mix(34.0, 6.0, roughness));
    let secondary = pow(max(1.0 - th2 * th2, 0.0), mix(18.0, 3.5, roughness));
    let tint = mix(vec3<f32>(1.0), clamp(albedo * 1.45, vec3<f32>(0.0), vec3<f32>(1.0)), 0.72);
    return (vec3<f32>(primary * 0.42) + tint * secondary * 0.34) * sun_color;
}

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
    let cloud_uv = refl_dir.xz / max(up + 0.22, 0.15);
    let cloud_band = (sin(cloud_uv.x * 1.7 + sin(cloud_uv.y * 1.3)) * 0.5 + 0.5)
        * smoothstep(0.04, 0.32, up)
        * (1.0 - roughness * 0.82);
    let cloud_tint = mix(night_horizon * 1.25, mix(vec3<f32>(0.96, 0.97, 1.0), vec3<f32>(1.05, 0.82, 0.62), sunset), d);
    let sky_clouds = mix(sky, cloud_tint, cloud_band * 0.22);

    let env_raw = mix(ground, sky_clouds, smoothstep(-0.25, 0.05, up));
    let sun_glow = pow(max(dot(refl_dir, sun_dir), 0.0), mix(56.0, 4.0, roughness))
        * d
        * (0.45 + 0.55 * sunset);
    let sun_tint = mix(vec3<f32>(1.0, 0.95, 0.86), vec3<f32>(1.0, 0.74, 0.46), sunset);
    let blurred = mix(env_raw, (horizon + zenith * 0.35 + ground * 0.25) * 0.62, roughness * roughness);
    return blurred + sun_tint * sun_glow * (1.0 - roughness * 0.72);
}

fn apbr_soft_shoulder(c: vec3<f32>) -> vec3<f32> {
    let x = max(c, vec3<f32>(0.0));
    return x / (vec3<f32>(1.0) + max(x - vec3<f32>(0.88), vec3<f32>(0.0)) * 0.42);
}

// Primary sculptural Auto PBR v4 evaluator with multi-scale cavity AO and
// directional heightfield self-shadowing.
// Optional module-private nearest dynamic point light (pos.xyz, radius.w) and color (rgb, intensity.w).
var<private> apbr_pt_pos: vec4<f32> = vec4<f32>(0.0);
var<private> apbr_pt_col: vec4<f32> = vec4<f32>(0.0);

// Hash for stochastic hex/triangle-lattice UV tiling breakup.
fn apbr_hex_hash22(p: vec2<f32>) -> vec2<f32> {
    let q = vec2<f32>(
        dot(p, vec2<f32>(127.1, 311.7)),
        dot(p, vec2<f32>(269.5, 183.3)),
    );
    return fract(sin(q) * 43758.5453);
}

// Returns a seam-safe stochastic UV offset per skewed hex/triangle cell to break up
// visible repetition on large terrain/cliff/paving surfaces without rotating gradients.
fn apbr_hex_cell_offset(uv: vec2<f32>, amount: f32) -> vec2<f32> {
    let skew = vec2<f32>(uv.x + uv.y * 0.57735, uv.y * 1.1547);
    let cell = floor(skew);
    let f = fract(skew);
    let h0 = apbr_hex_hash22(cell);
    let h1 = apbr_hex_hash22(cell + vec2<f32>(1.0, 0.0));
    let h2 = apbr_hex_hash22(cell + vec2<f32>(0.0, 1.0));
    let h3 = apbr_hex_hash22(cell + vec2<f32>(1.0, 1.0));
    let s = f * f * (3.0 - 2.0 * f);
    let jitter = mix(mix(h0, h1, s.x), mix(h2, h3, s.x), s.y) - vec2<f32>(0.5);
    return jitter * amount;
}

// Conservative relaxed cone-step ray advance for pre-baked cone ratios (0.05..1.0).
fn apbr_cone_step_advance(cur_d: f32, cur_h: f32, cone_ratio: f32, max_step: f32) -> f32 {
    let gap = max(cur_h - cur_d, 0.0);
    let safe_r = clamp(cone_ratio, 0.05, 1.0);
    return clamp(gap * safe_r, 0.0, max(max_step, 0.001));
}

// Silhouette-preserving grazing height bias (pseudo-displacement cue without HW tessellation).
fn apbr_silhouette_relief_bias(ndv: f32, height: f32, strength: f32) -> f32 {
    let graze = pow(1.0 - clamp(ndv, 0.0, 1.0), 2.5);
    return clamp((height - 0.5) * graze * strength * 0.45, -0.22, 0.22);
}

// Dynamic point-light relief contrast + GGX-like specular lobe for local lamps/torches/skills.
fn apbr_point_light_relief(
    world_pos: vec3<f32>,
    n_geo: vec3<f32>,
    n_perturbed: vec3<f32>,
    v: vec3<f32>,
    light_pos_rad: vec4<f32>,
    light_col_int: vec4<f32>,
    roughness: f32,
    spec_mul: f32,
) -> vec3<f32> {
    if light_pos_rad.w <= 0.001 || light_col_int.w <= 0.001 {
        return vec3<f32>(0.0);
    }
    let to_l = light_pos_rad.xyz - world_pos;
    let d2 = dot(to_l, to_l);
    let r2 = light_pos_rad.w * light_pos_rad.w;
    if d2 >= r2 {
        return vec3<f32>(0.0);
    }
    let d = sqrt(max(d2, 1e-4));
    let pl = to_l / d;
    let win = clamp(1.0 - d2 / r2, 0.0, 1.0);
    let atten = (win * win) / max(1.0 + d2 * 0.08, 1.0) * light_col_int.w;
    let p_ndl = max(dot(n_perturbed, pl), 0.0);
    let p_ndl_g = max(dot(n_geo, pl), 0.0);
    let relief_boost = clamp((p_ndl - p_ndl_g) * 1.1, -0.30, 0.35);
    let ph = apbr_safe_norm(pl + v, n_perturbed);
    let p_ndh = max(dot(n_perturbed, ph), 0.0);
    let p_spec = pow(max(p_ndh, 1e-4), mix(24.0, 4.0, clamp(roughness, 0.04, 1.0))) * p_ndl * spec_mul * 0.35;
    return light_col_int.rgb * atten * (max(p_ndl + relief_boost, 0.0) * 0.25 + p_spec);
}

fn apbr_shade_sculpt(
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
    cavity: f32,
    dir_shadow: f32,
) -> vec3<f32> {
    let intensity = clamp(params.x, 0.0, 1.5);
    if intensity <= 0.001 {
        return base_lit;
    }
    let spec_mul = params.z * spec_scale;
    let view_vec = eye_pos - world_pos;
    let dist = length(view_vec);
    let v = apbr_safe_norm(view_vec, vec3<f32>(0.0, 0.0, 1.0));
    let l = apbr_safe_norm(sun_dir_raw, vec3<f32>(0.35, 0.85, 0.25));
    let n_geo = apbr_safe_norm(base_n, vec3<f32>(0.0, 1.0, 0.0));
    let n_bevel = apbr_bevel_rolloff(apbr_safe_norm(perturbed_n, n_geo), n_geo, cavity, edge_strength, mode);
    let n_macro = select(n_bevel, apbr_macro_normal(n_bevel, world_pos, dist, params.y * 0.85), mode < 1.5);
    let n_pave = select(n_macro, apbr_paving_detail_normal(n_macro, n_geo, world_pos, dist, params.y), mode < 1.5);
    let n = select(n_pave, apbr_far_cliff_boost(n_pave, n_geo, dist), mode < 1.5);

    let micro_g = apbr_micro_grain(world_pos, dist, mode);
    let strata = select(vec2<f32>(0.0), apbr_elevation_strata(world_pos, n_geo), mode < 1.5);
    let plaza_w = select(0.0, apbr_plaza_wear(world_pos, n_geo), mode < 1.5);
    let patina_albedo = apbr_edge_wear(apbr_crevice_patina(albedo, n_geo, cavity, local_var, mode), cavity, mode);
    let mat = apbr_classify_v2(patina_albedo, mode, local_var, edge_strength);
    let macro_v = apbr_macro_variation(world_pos);
    let base_rough_raw = select(mat.x, clamp(roughness_override, 0.22, 0.97), roughness_override > 0.0);
    let macro_mask = select(1.0, 0.25, mode > 1.5);
    var roughness = apbr_toksvig_roughness(
        clamp(base_rough_raw + macro_v.x * macro_mask + strata.x - plaza_w * 0.35 + micro_g * 0.45, 0.20, 0.97),
        edge_strength,
        dist,
    );
    roughness = apbr_specular_aa_roughness(roughness, n, n_geo);
    let metallic = mat.y;
    let base_ao = apbr_horizon_ao(n_geo, mat.z, local_var, mode);
    let cav_ao = apbr_cavity_ao(cavity + micro_g, mode, params.y);
    let contact_ao = apbr_contact_ao(n_geo, local_var, mode, dist);
    let v_patina = apbr_vertical_patina(n_geo, local_var, mode);
    let arch_occ = apbr_arch_micro_occ(n_geo, edge_strength, cavity, mode, params.y);
    let macro_ao = clamp(1.0 + macro_v.y * macro_mask + strata.y, 0.88, 1.10);
    let ao = clamp(base_ao * cav_ao * contact_ao * v_patina * arch_occ * macro_ao, 0.40, 1.12);
    let sheen_w = mat.w;

    var wet_mask = 0.0;
    if water_active > 0.5 {
        wet_mask = apbr_wetness_factor(world_pos.y, water_y, n_geo.y, params.w, mode);
    }
    roughness = mix(roughness, 0.16, wet_mask * 0.72);
    let wet_darken = mix(1.0, 0.80, wet_mask);

    let ndl_geo = max(dot(n_geo, l), 0.0);
    let ndl = max(dot(n, l), 0.0);
    let ndv = max(dot(n, v), 0.001);
    let h = apbr_safe_norm(l + v, n);
    let ndh = max(dot(n, h), 0.0);
    let vdh = max(dot(v, h), 0.0);

    // Strong, sculptural directional relief on stone, brick, walls, cliffs & terrain.
    let pom_occ = select(1.0, apbr_pom_shadow(vec2<f32>(edge_strength, local_var), n_geo, l, v, dist, params.y), mode < 1.5);
    let relief_delta = clamp((ndl - ndl_geo) * 1.15 * params.y, -0.42, 0.42);
    let r_mod = 1.0 + relief_delta * mix(0.72, 1.0, daylight);
    // Warm sunlit bevel lift on raised edges facing the sun.
    let bevel_lift = max(ndl - ndl_geo, 0.0) * 0.16 * params.y * max(daylight, 0.15) * clamp(1.0 - dist / 260.0, 0.0, 1.0);
    // Multi-bounce AO coloration + AO-aware directional sun wrapping + subtle warm bounce on eaves.
    let ao_clamped = clamp(ao, 0.0, 1.0);
    let mb_ao = apbr_multibounce_ao(mix(ao_clamped, 1.0, ndl_geo * 0.42), patina_albedo);
    let eave_bounce = (1.0 - smoothstep(-0.35, 0.30, n_geo.y)) * max(daylight, 0.08) * 0.055 * (1.0 - metallic);
    let diffuse_scale = r_mod * wet_darken * pom_occ * clamp(dir_shadow, 0.58, 1.0);
    let diffuse_base = base_lit * mb_ao * diffuse_scale * mix(1.0, 0.78, metallic)
        + sun_color * albedo * bevel_lift
        + horizon_hint * patina_albedo * eave_bounce;

    // Restrained Cook-Torrance GGX specular (matte stone/walls stay calm & natural).
    let f0 = mix(
        vec3<f32>(mix(0.038, 0.025, wet_mask)),
        clamp(albedo, vec3<f32>(0.04), vec3<f32>(1.0)),
        metallic,
    );
    let energy_comp = apbr_energy_comp(f0, ndv, roughness);
    let d_term = apbr_d_ggx(ndh, roughness);
    let g_term = apbr_g_schlick(ndv, ndl, roughness);
    let f_term = apbr_f_schlick(vdh, f0);
    let spec_occ = apbr_spec_occlusion(ndv, ao_clamped, roughness);
    let direct_spec = (d_term * g_term * f_term / max(4.0 * ndv * ndl, 0.001))
        * ndl
        * sun_color
        * spec_mul
        * spec_occ
        * energy_comp;

    let coat_w = apbr_clearcoat_weight(albedo, mode, metallic, wet_mask);
    let coat_r = mix(0.26, 0.11, wet_mask);
    let coat_spec = apbr_clearcoat(ndh, ndv, ndl, vdh, sun_color, coat_w, coat_r, spec_occ) * spec_mul;

    var dual_lobe = vec3<f32>(0.0);
    if metallic > 0.25 && mode > 1.5 && mode < 2.5 {
        dual_lobe = apbr_dual_hair_lobe(n, h, albedo, roughness, sun_color) * (0.20 * spec_mul * spec_occ);
    }

    let point_luma = apbr_luma(point_irradiance);
    var point_spec = vec3<f32>(0.0);
    if point_luma > 0.005 {
        let p_gloss = (1.0 - roughness) * (1.0 - roughness);
        point_spec = point_irradiance * f_term * (0.14 + 0.45 * p_gloss) * spec_mul * spec_occ * energy_comp;
    }

    let refl = reflect(-v, n);
    let env = apbr_env_region(refl, roughness, l, daylight, horizon_hint, ambient_hint);
    let f_env = apbr_f_roughness(ndv, f0, roughness);
    let gloss_w = (1.0 - roughness) * (1.0 - roughness);
    let ibl_spec = env
        * f_env
        * (0.20 + 0.65 * gloss_w)
        * mix(0.22, 0.72, metallic)
        * (1.0 + wet_mask * 0.45)
        * spec_mul
        * spec_occ
        * energy_comp;

    var sheen = vec3<f32>(0.0);
    if sheen_w > 0.005 {
        let sheen_tint = mix(vec3<f32>(1.0), clamp(albedo * 1.35, vec3<f32>(0.0), vec3<f32>(1.0)), 0.55);
        sheen = sheen_tint * sun_color * apbr_charlie_sheen(ndh, ndv, ndl, roughness) * sheen_w * 0.28 * spec_mul;
    }

    var sss = vec3<f32>(0.0);
    if translucency_strength > 0.001 {
        let back = pow(clamp(dot(v, -l), 0.0, 1.0), 2.4);
        let wrap_back = clamp(0.32 + 0.68 * dot(-n_geo, l), 0.0, 1.0);
        let blade_glint = pow(max(ndh, 0.0), 12.0) * 0.14 * smoothstep(3.5, 4.5, mode + 0.6);
        sss = albedo * sun_color * (back * 0.80 + wrap_back * 0.22 + blade_glint) * translucency_strength * max(daylight, 0.12);
    } else if mode < 1.5 || mode > 4.5 {
        // Gentle wrap-diffuse fill on carved jade/marble statues, stone ornaments & skin in shadow.
        let luma_a = apbr_luma(albedo);
        let jade_cue = smoothstep(0.32, 0.68, luma_a) * (1.0 - metallic) * select(1.0, 0.45, mode > 4.5);
        let wrap_fill = clamp((dot(n_geo, l) + 0.38) / 1.38, 0.0, 1.0) * (1.0 - ndl_geo) * mix(0.06, 0.13, jade_cue);
        sss = albedo * sun_color * wrap_fill * max(daylight, 0.10);
    }

    let dyn_pt_relief = apbr_point_light_relief(world_pos, n_geo, n, v, apbr_pt_pos, apbr_pt_col, roughness, spec_mul);
    let patina_tint = mix(vec3<f32>(1.0), patina_albedo / max(albedo, vec3<f32>(0.04)), 0.35);
    let pbr_out = apbr_soft_shoulder((diffuse_base * patina_tint) + direct_spec + coat_spec + dual_lobe + point_spec + dyn_pt_relief + ibl_spec + sheen + sss);
    let final_col = clamp(mix(base_lit, pbr_out, clamp(intensity, 0.0, 1.0)), vec3<f32>(0.0), vec3<f32>(1.0));
    return apbr_apply_debug_view(apbr_debug_view, base_lit, final_col, n, ao, roughness, dir_shadow, world_pos);
}

// Backwards-compatible wrapper for callers without explicit cavity/self-shadow inputs.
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
    return apbr_shade_sculpt(
        base_lit, albedo, base_n, perturbed_n, world_pos, eye_pos,
        sun_dir_raw, sun_color, daylight, horizon_hint, ambient_hint,
        point_irradiance, mode, local_var, edge_strength, params,
        water_y, water_active, roughness_override, spec_scale,
        translucency_strength, 0.0, 1.0,
    );
}
