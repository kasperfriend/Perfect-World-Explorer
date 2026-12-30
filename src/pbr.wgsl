
// Shared conservative PBR helpers for legacy Perfect World diffuse assets.
// Authored geometry normals and original colours remain authoritative.
const PBR_PI: f32 = 3.14159265359;

fn pbr_luminance(c: vec3<f32>) -> f32 {
    return dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Material classes: 0 ground, 1 foliage, 2 ordinary architecture/scenery.
fn pbr_auto_roughness(albedo: vec3<f32>, material_class: f32) -> f32 {
    var base = 0.88;
    if material_class < 0.5 {
        base = 0.94;
    } else if material_class < 1.5 {
        base = 0.975;
    }
    let hi = max(albedo.r, max(albedo.g, albedo.b));
    let lo = min(albedo.r, min(albedo.g, albedo.b));
    let saturation = clamp((hi - lo) / max(hi, 0.05), 0.0, 1.0);
    return clamp(base + saturation * 0.025, 0.78, 0.99);
}

// Diffuse colour is not proof of metal. Only a narrow yellow/brass hue
// can raise F0 slightly; grey stone and silver paint stay dielectric.
fn pbr_auto_metalness(albedo: vec3<f32>) -> f32 {
    let gold = smoothstep(0.16, 0.38, albedo.r - albedo.g)
        * smoothstep(0.07, 0.25, albedo.g - albedo.b)
        * smoothstep(0.22, 0.52, albedo.g);
    return clamp(gold * 0.22, 0.0, 0.22);
}

fn pbr_roughness_from_power(power: f32) -> f32 {
    return clamp(pow(2.0 / (max(power, 0.0) + 2.0), 0.25), 0.28, 0.95);
}

fn pbr_distribution_ggx(ndoth: f32, roughness: f32) -> f32 {
    let alpha = max(roughness * roughness, 0.002);
    let alpha2 = alpha * alpha;
    let d = ndoth * ndoth * (alpha2 - 1.0) + 1.0;
    return alpha2 / max(PBR_PI * d * d, 0.00001);
}

fn pbr_geometry_schlick_ggx(ndotv: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) * 0.125;
    return ndotv / max(ndotv * (1.0 - k) + k, 0.00001);
}

fn pbr_fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let f = pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
    return f0 + (vec3<f32>(1.0) - f0) * f;
}

fn pbr_specular(
    normal: vec3<f32>,
    view: vec3<f32>,
    light: vec3<f32>,
    roughness: f32,
    f0: vec3<f32>,
) -> vec3<f32> {
    let n = normalize(normal);
    let v = normalize(view);
    let l = normalize(light);
    let ndotv = max(dot(n, v), 0.001);
    let ndotl = max(dot(n, l), 0.0);
    if ndotl <= 0.0 {
        return vec3<f32>(0.0);
    }
    let h = normalize(v + l);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);
    let r = clamp(roughness, 0.045, 0.99);
    let d = pbr_distribution_ggx(ndoth, r);
    let g = pbr_geometry_schlick_ggx(ndotv, r)
        * pbr_geometry_schlick_ggx(ndotl, r);
    let f = pbr_fresnel_schlick(vdoth, clamp(f0, vec3<f32>(0.02), vec3<f32>(0.95)));
    return (d * g * f / max(4.0 * ndotv * ndotl, 0.001)) * ndotl;
}

// Very low-strength diffuse-luminance relief in the local UV tangent frame.
// Derivatives avoid storing or generating a second full-world texture atlas.
fn pbr_micro_normal(
    normal: vec3<f32>,
    world: vec3<f32>,
    uv: vec2<f32>,
    albedo: vec3<f32>,
    strength: f32,
) -> vec3<f32> {
    let n = normalize(normal);
    let uv_dx = dpdx(uv);
    let uv_dy = dpdy(uv);
    let determinant = uv_dx.x * uv_dy.y - uv_dx.y * uv_dy.x;
    if abs(determinant) < 0.000001 {
        return n;
    }
    let world_dx = dpdx(world);
    let world_dy = dpdy(world);
    let tangent_raw = (world_dx * uv_dy.y - world_dy * uv_dx.y) / determinant;
    let bitangent_raw = (world_dy * uv_dx.x - world_dx * uv_dy.x) / determinant;
    let tangent = normalize(tangent_raw);
    let bitangent = normalize(bitangent_raw);
    let h_dx = dpdx(pbr_luminance(albedo));
    let h_dy = dpdy(pbr_luminance(albedo));
    let h_u = clamp((h_dx * uv_dy.y - h_dy * uv_dx.y) / determinant, -1.5, 1.5);
    let h_v = clamp((h_dy * uv_dx.x - h_dx * uv_dy.x) / determinant, -1.5, 1.5);
    return normalize(n - (tangent * h_u + bitangent * h_v) * clamp(strength, 0.0, 0.06));
}
