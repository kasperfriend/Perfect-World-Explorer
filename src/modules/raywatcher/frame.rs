//! Per-frame inputs, and the replacement contract with the raster renderer.
//!
//! Two things live here.
//!
//! **The frame contract.** When Raywatcher replaces an effect, the raster
//! renderer must stop drawing that effect. That is expressed as
//! [`RasterOverrides`]: a list of switches the renderer applies to its own
//! drawers (`camera.light`, the sky's ambient term, the water reflection pass,
//! the fog/occlusion terms) derived from the ray plan, never from the settings
//! directly. A switch that is on here means "the ray pass owns this, the raster
//! path must not draw it" — so the two can never double up.
//!
//! **The frame parameters.** [`FrameParams`] is the GPU-side description of one
//! ray pass: camera basis, the sun's own position and colour, the ambient
//! record, and the pixel jitter the temporal accumulator expects. The CPU
//! reference path and the compute shader read the same struct, which is how the
//! tests can verify the lighting maths the shader performs.

use glam::{Mat4, Vec3, Vec4};

/// What the raster renderer must skip this frame because the ray pass owns it.
///
/// Every field is a *removal*: `true` means the original effect is off. The
/// renderer consults this instead of the module's settings so a mid-frame
/// settings edit cannot leave an effect drawn twice.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct RasterOverrides {
    /// Stop adding the inline vertex/sun term in the mesh shaders.
    pub directional_light: bool,
    /// Stop the sky's ambient contribution to the raster scene (the ray pass
    /// reconstructs it from its own hemisphere samples).
    pub ambient: bool,
    /// Skip native water mirror submissions once RT reflections are ready; the renderer gates readiness.
    pub reflection_pass: bool,
    /// Skip the screen-space ambient-occlusion-style darkening (the fog
    /// occlusion term the raster path applies to the sky and terrain).
    pub occlusion: bool,
    /// Phase 5 (single shadow source): suppress baked terrain & grass lightmap
    /// shadows when RT sun visibility is active so each building/tree shadow
    /// darkens the surface once instead of stacking baked + RT shadows.
    pub suppress_baked_shadows: bool,
}

impl RasterOverrides {
    /// Nothing is replaced; the raster renderer behaves exactly as before the
    /// module existed.
    pub const NONE: RasterOverrides = RasterOverrides {
        directional_light: false,
        ambient: false,
        reflection_pass: false,
        occlusion: false,
        suppress_baked_shadows: false,
    };

    /// Apply plan overrides only after a complete RT frame is available.
    /// The host makes this decision before the raster pass, whereas RT output
    /// is produced afterwards. Without this guard a transient scene/AS rebuild
    /// can remove raster terms before their replacement image exists.
    pub fn for_plan_when_ready(
        plan: &crate::modules::raywatcher::plan::Plan,
        rt_output_ready: bool,
    ) -> Self {
        if rt_output_ready
            && plan.debug_view != crate::modules::raywatcher::plan::DebugView::RasterOnly
        {
            Self::for_plan(plan)
        } else {
            Self::NONE
        }
    }

    /// The overrides a plan implies. The viewer draws three light terms
    /// inline: the mesh shaders' sun term, the sky's ambient term, and the fog
    /// occlusion term. Each ray switch removes the term it replaces:
    ///
    /// * `shadows` and `lighting` both own the sun term, because a raster sun
    ///   term with no shadow ray is exactly what the ray pass replaces;
    /// * `lighting`, `ambient_occlusion` and `global_illumination` all own the
    ///   ambient term, because the ray pass always produces ambient (bounced
    ///   light *is* ambient transport), so leaving the raster ambient on would
    ///   double it;
    /// * `reflections` owns the reflection submissions and `ambient_occlusion`
    ///   the fog occlusion term;
    /// * `refraction` is water-only and has no raster equivalent to remove.
    /// Raster overrides for a planned frame.
    ///
    /// By default (`plan.replace_raster == false`) Raywatcher layers ray-traced
    /// effects over the raster world. Water is the deliberate exception: when
    /// reflections are enabled, the native mirror is marked for replacement;
    /// the renderer keeps it active until the RT reflection is ready. Other
    /// raster terms are only removed when the user opts into `replace_raster`.
    pub fn for_plan(plan: &crate::modules::raywatcher::plan::Plan) -> Self {
        if !plan.trace {
            return Self::NONE;
        }
        if !plan.replace_raster {
            return Self {
                reflection_pass: plan.effects.reflections
                    && plan.debug_view == crate::modules::raywatcher::plan::DebugView::None,
                suppress_baked_shadows: plan.effects.shadows,
                ..Self::NONE
            };
        }
        let mut overrides = Self::for_effects(plan.effects, true);
        overrides.reflection_pass &=
            plan.debug_view == crate::modules::raywatcher::plan::DebugView::None;
        overrides
    }

    /// The overrides implied when explicit raster replacement is enabled.
    pub fn for_effects(effects: crate::modules::raywatcher::plan::Effects, trace: bool) -> Self {
        if !trace {
            return Self::NONE;
        }
        Self {
            directional_light: effects.lighting || effects.shadows,
            ambient: effects.lighting || effects.ambient_occlusion || effects.global_illumination,
            reflection_pass: effects.reflections,
            occlusion: effects.ambient_occlusion,
            suppress_baked_shadows: effects.shadows,
        }
    }

    pub fn any(self) -> bool {
        self.directional_light
            || self.ambient
            || self.reflection_pass
            || self.occlusion
            || self.suppress_baked_shadows
    }

    /// One-line summary for the module's status line: the effects the raster
    /// path has handed over.
    pub fn summary(self) -> String {
        let mut parts = Vec::new();
        if self.directional_light {
            parts.push("direct light");
        }
        if self.ambient {
            parts.push("ambient");
        }
        if self.reflection_pass {
            parts.push("reflections");
        }
        if self.occlusion {
            parts.push("occlusion");
        }
        if self.suppress_baked_shadows {
            parts.push("baked shadows");
        }
        if parts.is_empty() {
            "raster effects untouched".to_string()
        } else {
            format!("ray tracing replaces {}", parts.join(", "))
        }
    }
}

/// World-space direction of the ray through an NDC point, for a reversed-Z
/// projection with near at `z = 1` and far at `z = 0` (the client's own
/// convention, see `Camera::projection_matrix`).
///
/// Un-projecting the near and far points and subtracting them is the standard
/// construction and it is direction-stable even when the camera is very far
/// from the origin, which a single far-plane point is not.
pub fn ray_through_ndc(inv_view_projection: Mat4, ndc: [f32; 2]) -> Vec3 {
    let near = inv_view_projection * Vec4::new(ndc[0], ndc[1], 1., 1.);
    let far = inv_view_projection * Vec4::new(ndc[0], ndc[1], 0., 1.);
    let near = near.truncate() / near.w;
    let far = far.truncate() / far.w;
    (far - near).normalize_or_zero()
}

/// Unproject a screen NDC coordinate and reversed-Z hardware depth (`1` near,
/// `0` far) back into world space.
pub fn unproject_depth(inv_view_projection: Mat4, ndc: [f32; 2], depth: f32) -> Vec3 {
    let clip = inv_view_projection * Vec4::new(ndc[0], ndc[1], depth, 1.0);
    clip.truncate() / clip.w
}

/// Phase 0 reference check: project `world_pos` through `view_projection` to
/// NDC + reversed-Z depth, unproject back via `inv_view_projection`, and
/// return the Euclidean reconstruction error in world units.
pub fn depth_unprojection_error(
    view_projection: Mat4,
    inv_view_projection: Mat4,
    world_pos: Vec3,
) -> f32 {
    let clip = view_projection * world_pos.extend(1.0);
    if clip.w.abs() < 1e-6 {
        return f32::INFINITY;
    }
    let ndc = clip.truncate() / clip.w;
    let reconstructed = unproject_depth(inv_view_projection, [ndc.x, ndc.y], ndc.z);
    (reconstructed - world_pos).length()
}

/// Phase 1 distance-scaled ray origin bias: prevents self-shadowing acne on
/// distant terrain and meshes while keeping contact shadows tight near the eye.
pub fn distance_scaled_bias(base_bias: f32, distance: f32) -> f32 {
    base_bias.max((distance * 0.0025).max(0.08))
}

/// Volumetric source shape for a local light. All variants share a bounded
/// influence sphere for BVH culling; shape-specific data is evaluated in the fog
/// shader. This does not change the game's raster/material lighting.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(u32)]
pub enum VolumetricLightShape {
    #[default]
    Point = 0,
    Spot = 1,
    Area = 2,
    Emissive = 3,
    Particle = 4,
}

/// One local volumetric source supplied by the scene/effect collector. Point is
/// the backward-compatible default; spot/area/emissive/particle sources can be
/// authored by effect and world-light systems without changing surface shading.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PointLight {
    pub position: Vec3,
    pub radius: f32,
    pub colour: Vec3,
    pub intensity: f32,
    pub casts_shadow: bool,
    pub shape: VolumetricLightShape,
    /// Unit direction from a spot source into the scene.
    pub direction: Vec3,
    /// Physical emitter radius for area, emissive and particle sources.
    pub source_radius: f32,
    /// Cosines of the inner and outer spot cone angles.
    pub inner_cone_cos: f32,
    pub outer_cone_cos: f32,
}

impl PointLight {
    pub fn point(position: Vec3, radius: f32, colour: Vec3, intensity: f32) -> Self {
        Self {
            position,
            radius,
            colour,
            intensity,
            casts_shadow: true,
            shape: VolumetricLightShape::Point,
            direction: Vec3::NEG_Y,
            source_radius: 0.0,
            inner_cone_cos: 1.0,
            outer_cone_cos: -1.0,
        }
    }

    pub fn spot(
        position: Vec3,
        direction: Vec3,
        radius: f32,
        colour: Vec3,
        intensity: f32,
        inner_cone_cos: f32,
        outer_cone_cos: f32,
    ) -> Self {
        let inner = inner_cone_cos.clamp(-1.0, 1.0);
        let outer = outer_cone_cos.clamp(-1.0, 1.0);
        let axis = direction.normalize_or_zero();
        Self {
            position,
            shape: VolumetricLightShape::Spot,
            direction: if axis.length_squared() > 1e-6 {
                axis
            } else {
                Vec3::NEG_Y
            },
            radius,
            colour,
            intensity,
            casts_shadow: true,
            source_radius: 0.0,
            // Inner cone must be narrower (larger cosine) than outer cone.
            inner_cone_cos: inner.max(outer),
            outer_cone_cos: inner.min(outer),
        }
    }

    pub fn area(
        position: Vec3,
        direction: Vec3,
        radius: f32,
        source_radius: f32,
        colour: Vec3,
        intensity: f32,
    ) -> Self {
        let axis = direction.normalize_or_zero();
        Self {
            position,
            shape: VolumetricLightShape::Area,
            direction: if axis.length_squared() > 1e-6 {
                axis
            } else {
                Vec3::NEG_Y
            },
            source_radius: source_radius.max(0.0),
            radius,
            colour,
            intensity,
            casts_shadow: true,
            inner_cone_cos: 1.0,
            outer_cone_cos: -1.0,
        }
    }

    pub fn emissive(
        position: Vec3,
        radius: f32,
        source_radius: f32,
        colour: Vec3,
        intensity: f32,
    ) -> Self {
        Self {
            shape: VolumetricLightShape::Emissive,
            position,
            radius,
            colour,
            intensity,
            casts_shadow: false,
            direction: Vec3::NEG_Y,
            source_radius: source_radius.max(0.0),
            inner_cone_cos: 1.0,
            outer_cone_cos: -1.0,
        }
    }

    pub fn particle(
        position: Vec3,
        radius: f32,
        source_radius: f32,
        colour: Vec3,
        intensity: f32,
    ) -> Self {
        Self {
            shape: VolumetricLightShape::Particle,
            position,
            radius,
            colour,
            intensity,
            casts_shadow: false,
            direction: Vec3::NEG_Y,
            source_radius: source_radius.max(0.0),
            inner_cone_cos: 1.0,
            outer_cone_cos: -1.0,
        }
    }
}

/// Phase 7 smooth windowed inverse-square falloff for local point lights:
/// returns `0.0` at `distance >= radius`, decays smoothly with distance, and
/// avoids singularities near `distance = 0`.
/// Phase 1 point-light shadow visibility modulation: returns a multiplier in
/// `(0, 1]` that reduces brightness only where a game `SceneLight` illuminates
/// the pixel (`light_weight > 0`) and is occluded (`point_vis < 1`). Never
/// increases brightness above `1.0` (no double-counting over raster).
pub fn point_light_shadow_modulation(point_vis: f32, light_weight: f32) -> f32 {
    if light_weight <= 1e-4 {
        return 1.0;
    }
    let vis = point_vis.clamp(0.0, 1.0);
    let influence = light_weight.clamp(0.0, 0.5);
    1.0 - influence * (1.0 - vis)
}

pub fn point_light_falloff(distance: f32, radius: f32) -> f32 {
    if radius <= 1e-4 || distance >= radius {
        return 0.0;
    }
    let ratio = (distance / radius).clamp(0.0, 1.0);
    let r2 = ratio * ratio;
    let window = (1.0 - r2 * r2).max(0.0);
    (window * window) / (1.0 + distance * distance * 0.08)
}

/// Normalise an authored RGB absorption tint to unit luminance. The tint changes
/// the spectrum of absorption, not the total extinction energy. This keeps
/// neutral tint exactly neutral and prevents saturated tints from increasing
/// average optical depth.
pub fn normalise_absorption_tint(tint: Vec3) -> Vec3 {
    let safe = Vec3::new(
        if tint.x.is_finite() {
            tint.x.max(1e-4)
        } else {
            1.0
        },
        if tint.y.is_finite() {
            tint.y.max(1e-4)
        } else {
            1.0
        },
        if tint.z.is_finite() {
            tint.z.max(1e-4)
        } else {
            1.0
        },
    );
    let luminance = safe.dot(Vec3::new(0.2126, 0.7152, 0.0722)).max(1e-4);
    safe / luminance
}

/// Physical RGB extinction coefficients for a scalar density field and a
/// wavelength-independent scattering albedo. RGB tint only redistributes the
/// absorption spectrum; its luminance stays one, so luminance(sigma_t_rgb)
/// remains the original scalar extinction.
pub fn volumetric_extinction_coefficients(
    sigma_t: f32,
    scattering_albedo: f32,
    absorption_tint: Vec3,
) -> (f32, Vec3) {
    let extinction = if sigma_t.is_finite() {
        sigma_t.max(0.0)
    } else {
        0.0
    };
    let albedo = if scattering_albedo.is_finite() {
        scattering_albedo.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let sigma_s = extinction * albedo;
    let sigma_a = normalise_absorption_tint(absorption_tint) * (extinction * (1.0 - albedo));
    (sigma_s, Vec3::splat(sigma_s) + sigma_a)
}

/// Bounded second-and-higher-order scattering return. optical_depth is
/// estimated over a 96-unit characteristic path; the geometric denominator
/// models repeated isotropic returns, while the 0.85 ceiling prevents the
/// approximation from creating more returned radiance than the incident field.
pub fn volumetric_multiple_scattering_gain(
    sigma_t: f32,
    scattering_albedo: f32,
    strength: f32,
) -> f32 {
    let extinction = if sigma_t.is_finite() {
        sigma_t.max(0.0)
    } else {
        0.0
    };
    let albedo = if scattering_albedo.is_finite() {
        scattering_albedo.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let control = if strength.is_finite() {
        strength.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let optical_depth = extinction * 96.0;
    let interaction_probability = 1.0 - (-optical_depth).exp();
    let loop_gain = (albedo * interaction_probability).clamp(0.0, 0.85);
    (control * loop_gain * loop_gain / (1.0 - loop_gain).max(0.15)).clamp(0.0, 0.85)
}

/// Phase 2 sun/ambient energy split: decomposes the raster surface's lighting
/// into `(sun_fraction, ambient_fraction)` using the exact sun vs ambient
/// luminance ratio (`sun_lum * N·L` vs `ambient_lum * ambient_strength`) so RT
/// sun visibility modulates ONLY the sun contribution and RT AO modulates ONLY
/// the ambient contribution (no invasive MRT changes across all 12 raster
/// pipelines, while matching `camera.light.x + camera.light.y * N·L` exactly).
/// Phase 4 atmospheric sky colour evaluated when a reflection ray misses all
/// geometry and its direction projects outside the on-screen raster sky.
/// Blends smoothly from the game's horizon `fog_colour` to an overhead zenith
/// tint derived from `ambient` + `fog_colour`, plus a soft sun-glint lobe.
/// Whether a surface with `roughness` qualifies for reflection tracing under
/// `reflection_roughness_cutoff` (default `0.4`). Rough ground (`0.85..=0.92`)
/// is excluded while smooth water (`0.06`) passes.
pub fn surface_qualifies_for_reflection(roughness: f32, cutoff: f32) -> bool {
    roughness.is_finite() && cutoff.is_finite() && roughness <= cutoff
}

pub fn sky_reflection_colour(
    dir: Vec3,
    sun_dir: Vec3,
    sun_colour: Vec3,
    ambient: Vec3,
    fog_colour: Vec3,
) -> Vec3 {
    let up_t = dir.y.clamp(0.0, 1.0).powf(0.55);
    let zenith = (ambient * 1.15).max(Vec3::new(
        fog_colour.x * 0.70,
        fog_colour.y * 0.85,
        fog_colour.z * 1.15,
    ));
    let base = fog_colour.lerp(zenith, up_t);
    let sun_dot = dir
        .normalize_or_zero()
        .dot(sun_dir.normalize_or_zero())
        .clamp(0.0, 1.0);
    let sun_lobe = sun_colour * (sun_dot.powf(96.0) * 1.5);
    (base + sun_lobe).max(Vec3::ZERO)
}

pub fn sun_ambient_split(
    sun_colour: Vec3,
    ambient: Vec3,
    ambient_strength: f32,
    n_dot_l: f32,
) -> (f32, f32) {
    let luma = |c: Vec3| c.dot(Vec3::new(0.2126, 0.7152, 0.0722)).max(0.0);
    let sun_e = luma(sun_colour) * n_dot_l.max(0.0);
    let amb_e = (luma(ambient) * ambient_strength.max(0.0)).max(0.05);
    let total = (sun_e + amb_e).max(1e-4);
    let sun_f = (sun_e / total).clamp(0.0, 1.0);
    (sun_f, 1.0 - sun_f)
}

/// Depth-aware and normal-aware joint bilateral upsample weight matching
/// `COMPOSITE_SHADER` (Phase 6). Returns `0.0` across sky boundaries or depth
/// discontinuities (`rel_dz > 0.05`) so shadows/AO never bleed onto foreground
/// or background silhouettes.
pub fn bilateral_upsample_weight(
    z_center: f32,
    z_sample: f32,
    n_center: Vec3,
    n_sample: Vec3,
    dist_sq: f32,
) -> f32 {
    if z_center <= 0.0 || z_sample <= 0.0 {
        return 0.0;
    }
    let rel_dz = (z_center - z_sample).abs() / z_center.max(1e-4);
    if rel_dz > 0.05 {
        return 0.0;
    }
    let depth_scale = (0.02 * z_center.max(1e-4)).max(1e-5);
    let w_depth = (-(z_center - z_sample).abs() / depth_scale).exp();
    let ndot = n_center
        .normalize_or_zero()
        .dot(n_sample.normalize_or_zero())
        .max(0.0);
    let w_norm = ndot.powf(16.0);
    let w_spatial = (-0.5 * dist_sq).exp();
    w_spatial * w_depth * w_norm
}

/// Evaluate a joint bilateral upsample over `(value, depth, normal, dist_sq)`
/// taps, falling back to `fallback` if no tap passes the depth/normal gate.
pub fn joint_bilateral_upsample(
    z_center: f32,
    n_center: Vec3,
    taps: &[(f32, f32, Vec3, f32)],
    fallback: f32,
) -> f32 {
    let mut sum = 0.0;
    let mut w_sum = 0.0;
    for &(val, z_tap, n_tap, dist_sq) in taps {
        let w = bilateral_upsample_weight(z_center, z_tap, n_center, n_tap, dist_sq);
        if w > 1e-5 {
            sum += val * w;
            w_sum += w;
        }
    }
    if w_sum > 1e-5 {
        sum / w_sum
    } else {
        fallback
    }
}

/// Phase 2 layered composite reference formula: separates the raster colour into
/// `raster_sun` and `raster_ambient` via [`sun_ambient_split`] so `V_sun`
/// multiplies only the sun contribution and `AO` multiplies only the ambient
/// contribution:
/// `final = raster_amb * AO + raster_sun * V_sun + GI + reflection`
/// (attenuated smoothly into fog). When `sun_vis = 1`, `ao = 1`, `gi = 0`,
/// `point = 0`, `refl = 0`, the output equals `raster` identically.
#[allow(clippy::too_many_arguments)]
pub fn composite_layered(
    raster: Vec3,
    sun_vis: f32,
    ao: f32,
    gi: Vec3,
    point_lights: Vec3,
    reflection: Vec3,
    fog_t: f32,
    shadows_on: bool,
    ao_on: bool,
    n_dot_l: f32,
) -> Vec3 {
    let (sun_f, amb_f) = sun_ambient_split(Vec3::splat(0.85), Vec3::splat(0.35), 1.0, n_dot_l);
    let v_sun = if shadows_on {
        sun_vis.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let v_ao = if ao_on { ao.clamp(0.0, 1.0) } else { 1.0 };
    let fog = fog_t.clamp(0.0, 1.0);
    let light_factor = (amb_f * v_ao + sun_f * v_sun) * (1.0 - fog) + fog;
    (raster * light_factor + gi + point_lights + reflection).max(Vec3::ZERO)
}

/// Adaptive per-pixel sample budget shared with the shader's G-buffer complexity heuristic.
/// Edges, close receivers and glossy surfaces receive more rays; flat distant surfaces
/// stay at the configured minimum.
pub fn adaptive_ray_samples(
    base: u32,
    max_samples: u32,
    distance: f32,
    normal_edge: f32,
    depth_edge: f32,
    colour_edge: f32,
    roughness: f32,
) -> u32 {
    let base = base.clamp(1, 8);
    let max_samples = max_samples.clamp(base, 8);
    if max_samples == base {
        return base;
    }
    let mut complexity = (normal_edge.max(0.0) * 2.0)
        .max(depth_edge.max(0.0) * 5.0)
        .max(colour_edge.max(0.0) * 2.0);
    complexity = complexity.max((1.0 - distance.max(0.0) / 320.0).clamp(0.0, 1.0) * 0.20);
    complexity = complexity.max(((0.36 - roughness) / 0.36).clamp(0.0, 1.0) * 0.20);
    let extra = (complexity.clamp(0.0, 1.0) * (max_samples - base) as f32).ceil() as u32;
    (base + extra).clamp(base, max_samples)
}

/// The sun, as the ray pass needs it: a *position* far away (for the shadow
/// ray's angular size) and a radiance.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Sun {
    pub direction: Vec3,
    pub colour: Vec3,
    /// Angular radius in radians, from the settings' degrees.
    pub angular_radius: f32,
    /// `0` at night, `1` at noon; the mesh shader's `camera.sun.w` logic.
    pub intensity: f32,
}

impl Default for Sun {
    fn default() -> Self {
        Self {
            direction: Vec3::Y,
            colour: Vec3::splat(1.),
            angular_radius: 0.6f32.to_radians(),
            intensity: 1.,
        }
    }
}

impl Sun {
    /// Recover the sun from the renderer's own values, so the ray-traced world
    /// agrees with the raster one where they touch.
    ///
    /// The raster shader computes `light = ambient + diffuse * max(dot(n, sun),
    /// 0)` with `sun` from `camera.sun.xyz` (daylight-dependent) and the
    /// regional record's direction when one is present. This mirrors that
    /// exactly: the shaft direction is the same vector, the colour is the same
    /// diffuse lane, and only the radius is new (the raster path has no
    /// penumbra at all, which is one of the things the ray pass adds).
    pub fn from_lighting(lighting: &LightingRecord) -> Self {
        Self {
            direction: lighting.direction,
            colour: lighting.diffuse,
            angular_radius: 0.6f32.to_radians(),
            intensity: lighting.daylight,
        }
    }
}

/// The lighting record the renderer derives each frame. Kept separate from the
/// GPU uniform so the CPU reference tracer and the tests can use it without a
/// device, and so the shader's numbers have exactly one author.
/// Convert the camera's active fog gate into the range consumed by RT
/// transport. A disabled range is represented by equal endpoints, matching
/// the RT shader's `end <= start` disable rule.
pub fn effective_fog_range(enabled: bool, start: f32, end: f32) -> (f32, f32) {
    if enabled && start.is_finite() && end.is_finite() && end > start {
        (start, end)
    } else {
        (0.0, 0.0)
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct LightingRecord {
    /// Direction *towards* the sun (unit length).
    pub direction: Vec3,
    /// Ambient colour the raster path would add (the `camera.light.x` lane,
    /// expanded to the sky's own tint).
    pub ambient: Vec3,
    /// Diffuse colour the raster path would multiply by `max(dot(n,sun),0)`.
    pub diffuse: Vec3,
    /// Day/night factor, 0 at night.
    pub daylight: f32,
    /// Direction toward the currently visible sun or moon, for aerial scattering.
    pub celestial_direction: Vec3,
    /// Active celestial radiance, including its elevation/intensity factor.
    pub celestial_radiance: Vec3,
    /// True when the active celestial source is the moon.
    pub celestial_is_moon: bool,
    /// Fog colour, used as the infinite-distance radiance so a missed ray and
    /// the raster horizon agree.
    pub fog_colour: Vec3,
    /// Fog range `(start, end)` in world units; `end <= start` disables it.
    pub fog_range: (f32, f32),
}

impl Default for LightingRecord {
    fn default() -> Self {
        // The viewer's own defaults: noon, sky-blue ambient, warm sun.
        let direction = Vec3::new(0.46, 0.8, 0.36).normalize();
        let diffuse = Vec3::new(1., 0.96, 0.9);
        Self {
            direction,
            ambient: Vec3::new(0.45, 0.55, 0.7),
            diffuse,
            daylight: 1.,
            celestial_direction: direction,
            celestial_radiance: diffuse,
            celestial_is_moon: false,
            fog_colour: Vec3::new(0.62, 0.72, 0.86),
            fog_range: (0., 0.),
        }
    }
}

/// Keep the raster/material directional light separate from the animated
/// celestial source used by volumetric scattering.
fn material_lighting(
    hour: f32,
    daylight: f32,
    region: Option<&crate::environment::RegionalLight>,
) -> (Vec3, Vec3, Vec3) {
    let angle = (hour - 6.0) * std::f32::consts::PI / 12.0;
    let sun = Vec3::new(angle.cos() * 0.8, angle.sin().max(0.05), 0.46);
    let ambient_level = 0.17 + 0.38 * daylight;
    let diffuse_level = 0.07 + 0.38 * daylight;
    let (direction, diffuse) = match region {
        Some(light) if region_direction(light).is_some() => {
            let d = region_direction(light).expect("checked");
            (
                d,
                Vec3::new(
                    light.diffuse[0] * diffuse_level * 2.6,
                    light.diffuse[1] * diffuse_level * 2.6,
                    light.diffuse[2] * diffuse_level * 2.6,
                ),
            )
        }
        _ => (sun.normalize_or_zero(), {
            let tint = Vec3::new(sun.x.abs().max(0.35), 0.9, 0.72);
            tint * diffuse_level * 2.6
        }),
    };
    let ambient = Vec3::new(
        ambient_level * 0.9,
        ambient_level * 0.98,
        ambient_level * 1.1,
    );
    (direction, diffuse, ambient)
}

impl LightingRecord {
    /// The renderer's `begin_frame` lighting maths, transcribed so the two
    /// cannot drift:
    ///
    /// ```text
    /// angle   = (hour - 6) * PI / 12
    /// sun     = (cos(angle)*0.8, max(sin(angle), 0.05), 0.46)
    /// light.x = 0.17 + 0.38 * daylight
    /// light.y = 0.07 + 0.38 * daylight
    /// ```
    ///
    /// The regional record, when the map has one, replaces the direction and
    /// the diffuse lane exactly as `region_uniform` does.
    pub fn derive(
        hour: f32,
        daylight: f32,
        region: Option<&crate::environment::RegionalLight>,
        fog_colour: Vec3,
        fog_range: (f32, f32),
    ) -> Self {
        let (direction, diffuse, ambient) = material_lighting(hour, daylight, region);
        // Keep surface/material lighting authored, but follow the visible
        // celestial disc for volumetric scattering and its shadow rays.
        let authored =
            region
                .map(|light| light.toward_sun)
                .unwrap_or([direction.x, direction.y, direction.z]);
        let (celestial_direction, celestial_colour, celestial_intensity, celestial_is_moon) =
            tracked_celestial_light(hour, authored, region);
        Self {
            direction,
            ambient,
            diffuse,
            daylight,
            celestial_direction,
            celestial_radiance: celestial_colour * celestial_intensity,
            celestial_is_moon,
            fog_colour,
            fog_range,
        }
    }

    /// The environment radiance a ray sees when it escapes the world: the
    /// authored fog horizon when fog is enabled, otherwise the unfogged sky
    /// ambient. Fog colours are stored in the client's encoded sRGB space.
    pub fn environment(self) -> Vec3 {
        if self.fog_range.1 > self.fog_range.0 {
            srgb_to_linear(self.fog_colour).max(self.ambient * 0.85)
        } else {
            self.ambient * 0.85
        }
    }
}

fn srgb_to_linear(encoded: Vec3) -> Vec3 {
    let convert = |v: f32| {
        let v = v.max(0.0);
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    Vec3::new(convert(encoded.x), convert(encoded.y), convert(encoded.z))
}

fn region_direction(light: &crate::environment::RegionalLight) -> Option<Vec3> {
    let a = light.toward_sun;
    let d = Vec3::new(a[0], a[1], a[2]).normalize_or_zero();
    (d.length_squared() > 0.5).then_some(d)
}

/// Resolve the active directional shadow-caster from the client's tracked
/// sky clock (`sky_time::evaluate` + `sky_celestial::direction`):
/// - During the day (`sun_elevation > 0.03`), tracks the visible **Sun** disc.
/// - During the night (`moon_elevation > 0.03`), tracks the visible **Moon** disc
///   with soft cool moonlight so the moon casts real shadows while keeping GI dark.
/// Returns `(direction_toward_light, colour, intensity, is_moon)`.
pub fn tracked_celestial_light(
    hour: f32,
    authored: [f32; 3],
    region: Option<&crate::environment::RegionalLight>,
) -> (Vec3, Vec3, f32, bool) {
    let daylight = crate::environment::daylight(hour);
    // Do not call LightingRecord::derive here: derive asks for this celestial
    // source. The material fallback is computed independently to avoid a cycle.
    let (fallback_direction, fallback_diffuse, _) = material_lighting(hour, daylight, region);
    let Some(state) = crate::sky_time::evaluate(hour, authored) else {
        return (fallback_direction, fallback_diffuse, daylight, false);
    };
    if state.sun_elevation > 0.03 {
        let raw = crate::sky_celestial::direction(state.sun_elevation, state.azimuth);
        let dir = Vec3::from_array(raw).normalize_or_zero();
        let elev_fade = ((state.sun_elevation - 0.03) / 0.14).clamp(0.0, 1.0);
        let elev_norm = ((state.sun_elevation - 0.03) / 0.85).clamp(0.0, 1.0);
        let noon_t = (elev_norm / 0.55).clamp(0.0, 1.0);
        let smooth_noon = noon_t * noon_t * (3.0 - 2.0 * noon_t);
        // Dramatic physically-inspired solar colour & strength curve across the day:
        // warm golden low sun at dawn/sunset -> crisp bright white-gold at high noon.
        let low_sun = Vec3::new(1.22, 0.58, 0.24);
        let high_sun = Vec3::new(1.12, 1.06, 0.96);
        let base_tint = low_sun.lerp(high_sun, smooth_noon);
        let energy = (0.32 + 1.08 * elev_norm.powf(0.62)) * elev_fade;
        let sun_col = base_tint * energy;
        let intensity = ((0.28 + 0.72 * elev_norm.powf(0.55)) * elev_fade).clamp(0.0, 1.0);
        if dir.length_squared() > 0.5 {
            return (dir, sun_col, intensity, false);
        }
    } else if state.moon_elevation > 0.03 {
        let raw = crate::sky_celestial::direction(state.moon_elevation, state.azimuth);
        let dir = Vec3::from_array(raw).normalize_or_zero();
        let elev_fade = ((state.moon_elevation - 0.03) / 0.14).clamp(0.0, 1.0);
        // Cool silvery moonlight: casts real directional moon shadows while
        // shadowed/unlit regions stay pitch black (and daytime GI stays off).
        let moon_col = Vec3::new(0.28, 0.38, 0.62) * (0.42 * elev_fade);
        if dir.length_squared() > 0.5 {
            return (dir, moon_col, elev_fade * 0.45, true);
        }
    }
    // Moonless astronomical night: pitch black with minimal starlight.
    (
        fallback_direction,
        Vec3::new(0.01, 0.015, 0.025),
        0.02,
        true,
    )
}

/// Maximum number of independently authored local fog spheres carried to the GPU.
pub const MAX_LOCAL_FOG_VOLUMES: usize = 8;

/// A finite, independently authored spherical fog region. Density is additive to
/// the procedural atmosphere and fades smoothly over the outer edge.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct LocalFogVolume {
    pub center: Vec3,
    pub radius: f32,
    pub density: f32,
    /// Fraction of radius occupied by the soft boundary (0.02..=1.0).
    pub edge_softness: f32,
}

impl Default for LocalFogVolume {
    fn default() -> Self {
        Self {
            center: Vec3::ZERO,
            radius: 0.0,
            density: 0.0,
            edge_softness: 0.25,
        }
    }
}

impl LocalFogVolume {
    pub fn new(center: Vec3, radius: f32, density: f32, edge_softness: f32) -> Self {
        let mut volume = Self {
            center,
            radius,
            density,
            edge_softness,
        };
        volume.sanitise();
        volume
    }

    pub fn sanitise(&mut self) {
        if !self.center.is_finite() {
            self.center = Vec3::ZERO;
        }
        self.radius = if self.radius.is_finite() {
            self.radius.clamp(0.0, 4096.0)
        } else {
            0.0
        };
        self.density = if self.density.is_finite() {
            self.density.clamp(0.0, 4.0)
        } else {
            0.0
        };
        self.edge_softness = if self.edge_softness.is_finite() {
            self.edge_softness.clamp(0.02, 1.0)
        } else {
            0.25
        };
        if self.radius <= 0.0 {
            self.density = 0.0;
        }
    }
}

/// Everything one ray pass needs that is not in LightingRecord.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct FrameParams {
    /// Camera position, in world units.
    pub eye: Vec3,
    /// Inverse of the *unjittered* view-projection: the ray pass builds primary
    /// rays from it and applies its own sample jitter per pixel, so the raster
    /// camera's upscaler jitter is not double-counted.
    pub inv_view_projection: Mat4,
    /// Conjugate of the transposed `(view-projection)` whose top-left 3x3 is
    /// used to derive ray differentials for the denoiser's covariance.
    pub view_projection: Mat4,
    /// Render extent the image is reconstructed into.
    pub extent: (u32, u32),
    /// Ray grid extent.
    pub grid: (u32, u32),
    /// Near plane, world units.
    pub near: f32,
    /// Far plane / maximum ray distance.
    pub far: f32,
    /// Pixel jitter of *this* frame, in the ray grid's pixel units. Applied per
    /// sample inside the pass.
    pub jitter: (f32, f32),
    /// Frame index, used to seed the sample sequence and detect a history reset.
    pub frame: u32,
    /// `1` when the temporal history is valid, `0` after a camera jump or a
    /// resize.
    pub history_valid: u32,
    pub sun: Sun,
    pub lighting: LightingRecord,
    /// Reflection ray budget per pixel.
    pub bounces: u32,
    pub samples: u32,
    /// Monotonic render time and delta in seconds; fog advection must not depend on FPS.
    pub elapsed_seconds: f32,
    pub delta_seconds: f32,
    /// Fixed-size GPU upload of the independently authored fog regions.
    pub fog_volumes: [LocalFogVolume; MAX_LOCAL_FOG_VOLUMES],
    pub fog_volume_count: u32,
}

impl FrameParams {
    /// Build the primary ray for a ray-grid pixel with a sub-pixel offset.
    ///
    /// The result is a *world-space* direction and origin. `offset` is in grid
    /// pixels relative to the pixel centre; the caller supplies one per sample.
    pub fn primary_ray(&self, pixel: (u32, u32), offset: (f32, f32)) -> (Vec3, Vec3) {
        let w = self.grid.0.max(1) as f32;
        let h = self.grid.1.max(1) as f32;
        // `(x + 0.5) / w` maps pixel centres to [0, 1]. The projection is
        // reversed-Z with the client's reversed X, so the same inverse the
        // raster path uses gives the correct world direction here.
        let x = (pixel.0 as f32 + 0.5 + offset.0) / w;
        let y = (pixel.1 as f32 + 0.5 + offset.1) / h;
        let ndc = [x * 2. - 1., 1. - y * 2.];
        (self.eye, ray_through_ndc(self.inv_view_projection, ndc))
    }

    /// Apply the frame's jitter plus the sample index to a pixel.
    pub fn sample_offset(&self, sample: u32) -> (f32, f32) {
        let n = self.samples.max(1);
        // Stratify inside the pixel: one sample sits at the centre, two or more
        // spread along a rotated ramp. The frame jitter then rotates the whole
        // pattern across frames, which is what the temporal accumulator needs.
        let (phase, radius) = match n {
            1 => (0., 0.),
            2 => (0.5, 0.28),
            3 => (sample as f32 / 3., 0.33),
            _ => (sample as f32 / n as f32, 0.4),
        };
        let angle = phase * std::f32::consts::TAU;
        (
            self.jitter.0 + angle.cos() * radius,
            self.jitter.1 + angle.sin() * radius,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lighting() -> LightingRecord {
        LightingRecord::default()
    }

    #[test]
    fn adaptive_ray_budget_spends_more_samples_on_complex_nearby_surfaces() {
        let flat = adaptive_ray_samples(1, 4, 800.0, 0.0, 0.0, 0.0, 0.9);
        let edge = adaptive_ray_samples(1, 4, 12.0, 0.8, 0.6, 0.7, 0.9);
        let glossy = adaptive_ray_samples(1, 4, 20.0, 0.0, 0.0, 0.0, 0.04);
        assert_eq!(flat, 1);
        assert!(edge > flat && edge <= 4);
        assert!(glossy > flat && glossy <= 4);
        assert_eq!(adaptive_ray_samples(3, 2, 1.0, 1.0, 1.0, 1.0, 0.0), 3);
        assert_eq!(adaptive_ray_samples(1, 4, 1.0, 1.0, 1.0, 1.0, 0.0), 4);
    }

    #[test]
    fn single_shadow_source_suppresses_baked_lightmaps_only_when_rt_shadows_active() {
        use super::super::plan::{Plan, RayTracingMode, Settings};
        let off_plan = Plan::decide(&Settings::default(), (1920, 1080), true, |_| false);
        let off_ov = RasterOverrides::for_plan(&off_plan);
        assert_eq!(off_ov, RasterOverrides::NONE);

        let mut s = Settings::default();
        s.mode = RayTracingMode::Hardware;
        s.effects.shadows = true;
        let on_plan = Plan::decide(&s, (1920, 1080), true, |_| false);
        let on_ov = RasterOverrides::for_plan(&on_plan);
        assert!(on_ov.suppress_baked_shadows);
        assert!(!on_ov.directional_light);
        assert!(!on_ov.ambient);
        assert!(
            on_ov.reflection_pass,
            "RT reflections own the native water mirror"
        );

        s.effects.shadows = false;
        let no_sh_plan = Plan::decide(&s, (1920, 1080), true, |_| false);
        let no_sh_ov = RasterOverrides::for_plan(&no_sh_plan);
        assert!(!no_sh_ov.suppress_baked_shadows);
    }

    #[test]
    fn raster_effects_stay_enabled_until_a_complete_rt_frame_exists() {
        use super::super::plan::{Plan, RayTracingMode, Settings};
        let mut settings = Settings::default();
        settings.mode = RayTracingMode::Software;
        settings.replace_raster = true;
        settings.effects.lighting = true;
        settings.effects.ambient_occlusion = true;
        settings.effects.global_illumination = true;
        settings.effects.shadows = true;
        settings.effects.reflections = true;
        let plan = Plan::decide(&settings, (1920, 1080), true, |_| true);
        assert!(plan.trace);
        assert_eq!(
            RasterOverrides::for_plan_when_ready(&plan, false),
            RasterOverrides::NONE
        );
        assert_eq!(
            RasterOverrides::for_plan_when_ready(&plan, true),
            RasterOverrides::for_plan(&plan),
        );
        let mut raster_only = plan;
        raster_only.debug_view = super::super::plan::DebugView::RasterOnly;
        assert_eq!(
            RasterOverrides::for_plan_when_ready(&raster_only, true),
            RasterOverrides::NONE,
        );
    }

    #[test]
    fn layered_rt_reflections_replace_the_native_water_mirror_only_when_enabled() {
        use super::super::plan::{Plan, RayTracingMode, Settings};
        let mut settings = Settings::default();
        settings.mode = RayTracingMode::Hardware;
        settings.effects.reflections = true;
        let plan = Plan::decide(&settings, (1920, 1080), true, |_| false);
        assert!(RasterOverrides::for_plan(&plan).reflection_pass);
        settings.effects.reflections = false;
        let plan = Plan::decide(&settings, (1920, 1080), true, |_| false);
        assert!(!RasterOverrides::for_plan(&plan).reflection_pass);
    }

    #[test]
    fn a_disabled_plan_touches_no_raster_effect() {
        use crate::modules::raywatcher::plan::Effects;
        assert_eq!(
            RasterOverrides::for_effects(Effects::default(), false),
            RasterOverrides::NONE
        );
        assert!(!RasterOverrides::NONE.any());
        assert_eq!(RasterOverrides::NONE.summary(), "raster effects untouched");
    }

    #[test]
    fn each_ray_effect_removes_its_raster_counterpart() {
        use crate::modules::raywatcher::plan::Effects;
        let only = |f: fn(&mut Effects)| {
            let mut e = Effects {
                shadows: false,
                lighting: false,
                reflections: false,
                ambient_occlusion: false,
                global_illumination: false,
                contact_shadows: false,
                moonlit_night: false,
                twilight_sky: false,
            };
            f(&mut e);
            RasterOverrides::for_effects(e, true)
        };
        // Shadows and lighting both remove the inline sun term, because that
        // term *is* the raster shadowed lighting.
        assert!(only(|e| e.shadows = true).directional_light);
        assert!(only(|e| e.lighting = true).directional_light);
        // RT reflections own the native mirror submission instead of stacking with it.
        let r = only(|e| e.reflections = true);
        assert!(r.reflection_pass);
        assert!(!r.directional_light && !r.occlusion);
        // ...and ambient occlusion removes the fog occlusion term.
        let o = only(|e| e.ambient_occlusion = true);
        assert!(o.occlusion);
        assert!(!o.reflection_pass);
        // Global illumination produces transported ambient, so it removes the
        // raster ambient term and nothing else.
        let g = only(|e| e.global_illumination = true);
        assert!(g.ambient);
        assert!(!g.directional_light && !g.reflection_pass && !g.occlusion);
    }

    #[test]
    fn the_shipped_lighting_record_matches_the_renderer_formula() {
        // These are the renderer's own numbers for noon: daylight = 1.
        let record = LightingRecord::derive(12., 1., None, Vec3::ZERO, (0., 0.));
        assert!(
            (record.ambient.x - 0.495).abs() < 1e-5,
            "{:?}",
            record.ambient
        );
        assert!((record.ambient.y - 0.539).abs() < 1e-5);
        assert!((record.ambient.z - 0.605).abs() < 1e-5);
        // Midnight: daylight = 0, so ambient is only the floor.
        let night = LightingRecord::derive(0., 0., None, Vec3::ZERO, (0., 0.));
        assert!((night.ambient.x - 0.153).abs() < 1e-5);
        // The sun's direction is a unit vector at every hour, including below
        // the horizon where `max(sin, 0.05)` keeps it just above.
        for hour in [0., 3., 6., 12., 18., 21., 24.] {
            let r = LightingRecord::derive(hour, 1., None, Vec3::ZERO, (0., 0.));
            assert!((r.direction.length() - 1.).abs() < 1e-4, "hour {hour}");
            assert!(r.direction.y >= 0., "hour {hour} is not below the world");
        }
    }

    #[test]
    fn a_region_with_light_replaces_the_default_sun_direction() {
        let region = crate::environment::RegionalLight {
            ambient: [0.1, 0.2, 0.3],
            diffuse: [0.9, 0.8, 0.7],
            specular: [1., 1., 1.],
            toward_sun: [0.6, -0.4, 0.8],
            celestial_flags: 0x18,
        };
        let with = LightingRecord::derive(12., 1., Some(&region), Vec3::ZERO, (0., 0.));
        let without = LightingRecord::derive(12., 1., None, Vec3::ZERO, (0., 0.));
        assert!((with.direction - without.direction).length() > 0.1);
        // The authored direction points where the client's does, normalised.
        let want = Vec3::new(0.6, -0.4, 0.8).normalize();
        assert!((with.direction - want).length() < 1e-4);
        // A degenerate direction falls back to the sky-derived one.
        let broken = crate::environment::RegionalLight {
            toward_sun: [0., 0., 0.],
            ..region
        };
        let fallback = LightingRecord::derive(12., 1., Some(&broken), Vec3::ZERO, (0., 0.));
        assert!((fallback.direction - without.direction).length() < 1e-4);
    }

    #[test]
    fn the_environment_radiance_never_goes_black() {
        let mut record = lighting();
        record.ambient = Vec3::ZERO;
        record.fog_colour = Vec3::ZERO;
        record.fog_range = (0.0, 0.0);
        assert_eq!(record.environment(), Vec3::ZERO);
        record.fog_colour = Vec3::new(0.6, 0.7, 0.9);
        assert_eq!(
            record.environment(),
            Vec3::ZERO,
            "disabled fog must not tint sky misses"
        );
        record.fog_range = (0.0, 400.0);
        assert!(
            record.environment().z > 0.5,
            "enabled fog supplies the horizon radiance"
        );
    }

    #[test]
    fn a_primary_ray_points_through_its_pixel() {
        // A *finite* reversed-Z projection. The far-plane point of an infinite
        // projection has w = 0, which is exactly why the ray helper subtracts a
        // near point from a far point scaled by a real near plane instead of
        // reading the far point directly.
        let aspect = 16. / 9.;
        let half = 70f32.to_radians() * 0.5;
        let f = 1. / half.tan();
        let (near, far) = (0.5, 5000.);
        // Reversed-Z, right-handed, negated X. Column-major: the third column
        // is the z row, the fourth is the perspective divide.
        let proj = Mat4::from_cols_array(&[
            -f / aspect,
            0.,
            0.,
            0.,
            0.,
            f,
            0.,
            0.,
            0.,
            0.,
            near / (far - near),
            1.,
            0.,
            0.,
            -(near * far) / (far - near),
            0.,
        ]);
        let mut params = FrameParams {
            eye: Vec3::ZERO,
            inv_view_projection: proj.inverse(),
            view_projection: proj,
            extent: (1920, 1080),
            grid: (1920, 1080),
            near,
            far,
            jitter: (0., 0.),
            frame: 0,
            history_valid: 1,
            sun: Sun::from_lighting(&lighting()),
            lighting: lighting(),
            bounces: 1,
            samples: 1,
            elapsed_seconds: 0.0,
            delta_seconds: 0.0,
            fog_volumes: [LocalFogVolume::default(); MAX_LOCAL_FOG_VOLUMES],
            fog_volume_count: 0,
        };
        // The helper itself: the top-left NDC corner is up and to the reversed-X
        // left of the axis (positive `dir.x`).
        let up_left = ray_through_ndc(params.inv_view_projection, [-1., 1.]);
        let down_right = ray_through_ndc(params.inv_view_projection, [1., -1.]);
        assert!(up_left.x > 0. && up_left.y > 0., "{up_left:?}");
        assert!(down_right.x < 0. && down_right.y < 0., "{down_right:?}");
        assert!((up_left.length() - 1.).abs() < 1e-4);
        // Pixel (959, 539) sits just left of the optical axis and pixel
        // (960, 540) just right and below it.
        let (_, left) = params.primary_ray((959, 539), (0., 0.));
        let (_, right) = params.primary_ray((960, 540), (0., 0.));
        assert!(left.x > 0., "left pixel reads {left:?}");
        assert!(right.x < 0., "right pixel reads {right:?}");
        assert!(left.y > 0., "left pixel sits above the axis: {left:?}");
        assert!(right.y < 0., "right pixel sits below it: {right:?}");
        assert!((left.z - 1.).abs() < 1e-3 && (right.z - 1.).abs() < 1e-3);
        // Rays are unit length and all point forward.
        for pixel in [(0, 0), (0, 1079), (1919, 0), (1919, 1079), (700, 300)] {
            let (_, dir) = params.primary_ray(pixel, (0., 0.));
            assert!((dir.length() - 1.).abs() < 1e-4, "{pixel:?} -> {dir:?}");
            assert!(dir.z > 0.);
        }
        // The exact centre of the image is the optical axis.
        let (_, centre) = params.primary_ray((959, 539), (0.5, 0.5));
        assert!(centre.x.abs() < 0.01 && centre.y.abs() < 0.01, "{centre:?}");
        // The eye is always the origin of the ray, even when the camera is far
        // from the world origin.
        params.eye = Vec3::new(1200., 340., -8000.);
        let (origin, _) = params.primary_ray((100, 100), (0., 0.));
        assert_eq!(origin, params.eye);
    }

    #[test]
    fn sample_offsets_stay_inside_the_pixel_and_differ_between_samples() {
        let mut params = FrameParams {
            eye: Vec3::ZERO,
            inv_view_projection: Mat4::IDENTITY,
            view_projection: Mat4::IDENTITY,
            extent: (640, 360),
            grid: (640, 360),
            near: 1.,
            far: 1000.,
            jitter: (0.1, -0.1),
            frame: 7,
            history_valid: 1,
            sun: Sun::from_lighting(&lighting()),
            lighting: lighting(),
            bounces: 0,
            samples: 1,
            elapsed_seconds: 0.0,
            delta_seconds: 0.0,
            fog_volumes: [LocalFogVolume::default(); MAX_LOCAL_FOG_VOLUMES],
            fog_volume_count: 0,
        };
        let single = params.sample_offset(0);
        assert_eq!(single, (0.1, -0.1), "one sample sits on the frame jitter");
        params.samples = 4;
        let offsets: Vec<_> = (0..4).map(|s| params.sample_offset(s)).collect();
        for o in &offsets {
            assert!((o.0 - 0.1).abs() <= 0.45 && (o.1 + 0.1).abs() <= 0.45);
        }
        for i in 0..4 {
            for j in (i + 1)..4 {
                let d = (offsets[i].0 - offsets[j].0).hypot(offsets[i].1 - offsets[j].1);
                assert!(d > 1e-3, "samples {i} and {j} coincide");
            }
        }
        // A zero sample count cannot panic or produce NaN.
        params.samples = 0;
        assert!(params.sample_offset(0).0.is_finite());
    }

    #[test]
    fn the_sun_radius_is_the_only_new_lighting_input() {
        let l = lighting();
        let sun = Sun::from_lighting(&l);
        assert_eq!(sun.direction, l.direction);
        assert_eq!(sun.colour, l.diffuse);
        assert!((sun.angular_radius - 0.6f32.to_radians()).abs() < 1e-6);
        assert!((sun.intensity - l.daylight).abs() < 1e-6);
    }

    #[test]
    fn ray_generation_and_unprojection_match_raster_depth() {
        let eye = Vec3::new(120.0, 45.0, -310.0);
        let target = eye + Vec3::new(0.4, -0.15, 0.9).normalize() * 50.0;
        // Match the viewer's reversed-Z right-handed projection (z=1 near, z=0 far).
        let view = Mat4::look_at_rh(eye, target, Vec3::Y);
        let proj = Mat4::perspective_rh(60.0_f32.to_radians(), 16.0 / 9.0, 2000.0, 0.5);
        let vp = proj * view;
        let inv_vp = vp.inverse();

        for &dist in &[5.0_f32, 25.0, 180.0, 750.0] {
            let probe = eye + (target - eye).normalize() * dist + Vec3::new(1.5, -0.7, 0.4);
            let err = depth_unprojection_error(vp, inv_vp, probe);
            assert!(
                err < 0.01,
                "unprojection error at dist {dist} was {err} (>= 0.01)"
            );
            let clip = vp * probe.extend(1.0);
            let ndc = [clip.x / clip.w, clip.y / clip.w];
            let ray_dir = ray_through_ndc(inv_vp, ndc);
            let expected_dir = (probe - eye).normalize();
            assert!(
                ray_dir.dot(expected_dir) > 0.9999,
                "ray direction mismatch at dist {dist}: {ray_dir:?} vs {expected_dir:?}"
            );
        }
    }

    #[test]
    fn layered_composite_preserves_raster_colour_when_rt_signals_are_neutral() {
        let raster = Vec3::new(0.42, 0.61, 0.28);
        let identity = composite_layered(
            raster,
            1.0,
            1.0,
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::ZERO,
            0.0,
            true,
            true,
            0.8,
        );
        assert!(
            (identity - raster).length() < 1e-6,
            "neutral RT signals must preserve raster 1:1: {identity:?} vs {raster:?}"
        );

        let shadowed = composite_layered(
            raster,
            0.0,
            1.0,
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::ZERO,
            0.0,
            true,
            true,
            0.8,
        );
        assert!(shadowed.x < raster.x && shadowed.x > 0.0);

        let with_additives = composite_layered(
            raster,
            1.0,
            1.0,
            Vec3::new(0.05, 0.04, 0.02),
            Vec3::new(0.20, 0.12, 0.05),
            Vec3::new(0.08, 0.10, 0.14),
            0.0,
            true,
            true,
            0.8,
        );
        assert!(with_additives.x > raster.x);
        assert!(with_additives.z > raster.z);
    }

    #[test]
    fn bilateral_upsample_does_not_cross_depth_discontinuity() {
        let z_fg = 0.80_f32; // foreground reversed-Z depth (near)
        let z_bg = 0.10_f32; // background reversed-Z depth (far)
        let n_up = Vec3::Y;
        assert_eq!(
            bilateral_upsample_weight(z_fg, z_bg, n_up, n_up, 0.25),
            0.0,
            "bilateral weight must reject samples across a depth discontinuity"
        );
        let taps = [
            (1.0, z_fg, n_up, 0.0),
            (0.0, z_bg, n_up, 1.0),
            (0.0, z_bg, n_up, 1.0),
            (0.0, z_bg, n_up, 2.0),
        ];
        let upsampled = joint_bilateral_upsample(z_fg, n_up, &taps, 1.0);
        assert!(
            (upsampled - 1.0).abs() < 1e-5,
            "foreground pixel must not bleed background shadow across depth edge, got {upsampled}"
        );
        assert!(
            bilateral_upsample_weight(z_fg, z_fg, Vec3::Y, Vec3::X, 0.0) < 1e-5,
            "normal discontinuity must reject orthogonal surface tap"
        );
    }

    #[test]
    fn sky_miss_path_uses_real_sky_env_target_not_analytic_gradient() {
        let wgsl = super::super::gpu::RAY_SHADER;
        let hlsl = include_str!("dxr_trace.hlsl");
        for (name, src) in [("WGSL", wgsl), ("HLSL", hlsl)] {
            let fn_pos = src
                .find("sample_sky_reflection(")
                .expect("sample_sky_reflection must exist");
            let body = &src[fn_pos..src.len().min(fn_pos + 320)];
            assert!(
                body.contains("sample_sky_env("),
                "{name} sample_sky_reflection must sample the real sky_env target"
            );
            assert!(
                !body.contains("fog_colour"),
                "{name} sample_sky_reflection must not fall back to an analytic fog gradient"
            );
        }
    }

    #[test]
    fn sky_reflection_on_miss_returns_non_zero_sky_gradient() {
        let sun_dir = Vec3::new(0.0, 0.7, 0.7).normalize();
        let sun_col = Vec3::new(1.0, 0.95, 0.85);
        let amb = Vec3::new(0.32, 0.42, 0.58);
        let fog = Vec3::new(0.60, 0.70, 0.82);

        let horizon = sky_reflection_colour(Vec3::Z, sun_dir, sun_col, amb, fog);
        let zenith = sky_reflection_colour(Vec3::Y, sun_dir, sun_col, amb, fog);
        let toward_sun = sky_reflection_colour(sun_dir, sun_dir, sun_col, amb, fog);

        assert!(
            horizon.length() > 0.1,
            "horizon sky reflection must be non-zero"
        );
        assert!(
            zenith.length() > 0.1,
            "zenith sky reflection must be non-zero"
        );
        assert!(
            (horizon - fog).length() < 1e-4,
            "horizon reflection matches raster fog/horizon colour"
        );
        assert!(
            toward_sun.length() > zenith.length(),
            "reflected sun direction includes solar highlight"
        );
    }

    #[test]
    fn sun_shadow_changes_only_sun_term_and_leaves_ambient_intact() {
        let raster = Vec3::new(0.8, 0.7, 0.6);
        let (sun_f, amb_f) = sun_ambient_split(Vec3::splat(0.85), Vec3::splat(0.35), 1.0, 0.8);
        assert!((sun_f + amb_f - 1.0).abs() < 1e-6);
        assert!(sun_f > 0.5 && amb_f > 0.2);

        // Full shadow (V_sun = 0, AO = 1) must preserve the exact ambient fraction.
        let in_shadow = composite_layered(
            raster,
            0.0,
            1.0,
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::ZERO,
            0.0,
            true,
            true,
            0.8,
        );
        assert!((in_shadow - raster * amb_f).length() < 1e-5);

        // Half AO (V_sun = 1, AO = 0.5) must only halve the ambient fraction, leaving sun untouched.
        let half_ao = composite_layered(
            raster,
            1.0,
            0.5,
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::ZERO,
            0.0,
            true,
            true,
            0.8,
        );
        assert!((half_ao - raster * (sun_f + amb_f * 0.5)).length() < 1e-5);

        // Back-facing surface (N.L = 0) has zero sun fraction: sun shadow does not darken it.
        let back_lit = composite_layered(
            raster,
            1.0,
            1.0,
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::ZERO,
            0.0,
            true,
            true,
            0.0,
        );
        let back_shd = composite_layered(
            raster,
            0.0,
            1.0,
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::ZERO,
            0.0,
            true,
            true,
            0.0,
        );
        assert!((back_lit - back_shd).length() < 1e-6);
    }

    #[test]
    fn point_light_shadows_modulate_without_adding_light() {
        let base = Vec3::new(0.6, 0.5, 0.4);
        let lit_mod = point_light_shadow_modulation(1.0, 0.8);
        assert!((lit_mod - 1.0).abs() < 1e-6);
        assert!((base * lit_mod).x <= base.x + 1e-6);
        let occluded_mod = point_light_shadow_modulation(0.0, 0.6);
        assert!(occluded_mod < 1.0 && occluded_mod >= 0.5);
        assert!((base * occluded_mod).x < base.x);
        assert_eq!(point_light_shadow_modulation(0.0, 0.0), 1.0);
    }

    #[test]
    fn volumetric_light_shapes_have_safe_axes_and_spot_cones() {
        let colour = Vec3::ONE;
        let spot = PointLight::spot(Vec3::ZERO, Vec3::ZERO, 24.0, colour, 3.0, 0.55, 0.82);
        assert_eq!(spot.shape, VolumetricLightShape::Spot);
        assert!(spot.direction.length_squared() > 0.99);
        assert!(spot.inner_cone_cos >= spot.outer_cone_cos);

        let area = PointLight::area(Vec3::ZERO, Vec3::Y, 18.0, 1.25, colour, 2.0);
        assert_eq!(area.shape, VolumetricLightShape::Area);
        assert!((area.direction.length() - 1.0).abs() < 1e-5);
        assert!((area.source_radius - 1.25).abs() < 1e-6);

        let emissive = PointLight::emissive(Vec3::ZERO, 12.0, 0.4, colour, 1.5);
        let particle = PointLight::particle(Vec3::ZERO, 8.0, 0.2, colour, 2.5);
        assert_eq!(emissive.shape, VolumetricLightShape::Emissive);
        assert_eq!(particle.shape, VolumetricLightShape::Particle);
        assert!(!emissive.casts_shadow && !particle.casts_shadow);
    }

    #[test]
    fn absorption_tint_redistributes_spectrum_without_changing_mean_extinction() {
        let neutral = normalise_absorption_tint(Vec3::ONE);
        assert!((neutral - Vec3::ONE).length() < 1e-6);
        let tint = normalise_absorption_tint(Vec3::new(0.25, 1.0, 2.5));
        let y = tint.dot(Vec3::new(0.2126, 0.7152, 0.0722));
        assert!((y - 1.0).abs() < 1e-5);
        assert!(tint.x < tint.y && tint.y < tint.z);
        let (sigma_s, sigma_t_rgb) =
            volumetric_extinction_coefficients(0.2, 0.7, Vec3::new(0.25, 1.0, 2.5));
        let mean = sigma_t_rgb.dot(Vec3::new(0.2126, 0.7152, 0.0722));
        assert!((sigma_s - 0.14).abs() < 1e-6);
        assert!((mean - 0.2).abs() < 1e-5);
        assert!(sigma_t_rgb.min_element() >= sigma_s - 1e-6);
        let (zero_scatter, absorbing) = volumetric_extinction_coefficients(0.2, 0.0, Vec3::ONE);
        assert_eq!(zero_scatter, 0.0);
        assert!((absorbing - Vec3::splat(0.2)).length() < 1e-6);
        let (all_scatter, no_absorption) =
            volumetric_extinction_coefficients(0.2, 1.0, Vec3::new(4.0, 0.1, 0.3));
        assert!((all_scatter - 0.2).abs() < 1e-6);
        assert!((no_absorption - Vec3::splat(0.2)).length() < 1e-6);
    }

    #[test]
    fn multiple_scattering_uses_density_and_albedo_with_a_bounded_energy_return() {
        assert_eq!(volumetric_multiple_scattering_gain(0.0, 1.0, 1.0), 0.0);
        assert_eq!(volumetric_multiple_scattering_gain(1.0, 0.0, 1.0), 0.0);
        assert_eq!(volumetric_multiple_scattering_gain(1.0, 1.0, 0.0), 0.0);
        let thin = volumetric_multiple_scattering_gain(0.0005, 0.8, 1.0);
        let dense = volumetric_multiple_scattering_gain(0.02, 0.8, 1.0);
        let low_albedo = volumetric_multiple_scattering_gain(0.02, 0.25, 1.0);
        assert!(dense > thin && dense > low_albedo);
        assert!(volumetric_multiple_scattering_gain(100.0, 1.0, 1.0) <= 0.85);
        assert!(volumetric_multiple_scattering_gain(f32::NAN, 1.0, 1.0).is_finite());
    }

    #[test]
    fn point_light_falloff_decays_smoothly_and_reaches_zero_at_radius() {
        let r = 20.0;
        let f_near = point_light_falloff(1.0, r);
        let f_mid = point_light_falloff(10.0, r);
        let f_edge = point_light_falloff(19.0, r);
        let f_at = point_light_falloff(r, r);
        let f_out = point_light_falloff(25.0, r);
        assert!(f_near > f_mid && f_mid > f_edge && f_edge > 0.0);
        assert_eq!(f_at, 0.0);
        assert_eq!(f_out, 0.0);
        assert_eq!(point_light_falloff(1.0, 0.0), 0.0);
    }

    #[test]
    fn distance_scaled_bias_grows_with_distance_and_respects_floor() {
        let near_b = distance_scaled_bias(0.05, 2.0);
        let far_b = distance_scaled_bias(0.05, 500.0);
        assert!(near_b >= 0.05);
        assert!(far_b > near_b * 5.0);
    }

    #[test]
    fn debug_view_tokens_round_trip() {
        use super::super::plan::DebugView;
        for (idx, view) in DebugView::ALL.iter().copied().enumerate() {
            assert_eq!(view.as_u32(), idx as u32);
            assert_eq!(DebugView::parse(view.token()), Some(view));
        }
    }

    #[test]
    fn reflection_roughness_cutoff_excludes_rough_ground() {
        let cutoff = crate::modules::raywatcher::shade::TransportConfig::default()
            .reflection_roughness_cutoff;
        assert!(
            cutoff <= 0.45,
            "default reflection roughness cutoff should stay conservative ({cutoff})"
        );
        assert!(
            !surface_qualifies_for_reflection(0.92, cutoff),
            "matte terrain (0.92) must never trace reflections"
        );
        assert!(
            !surface_qualifies_for_reflection(0.85, cutoff),
            "rough sand/ground (0.85) must never trace reflections"
        );
        assert!(
            surface_qualifies_for_reflection(0.06, cutoff),
            "the roughness classifier remains unchanged; the RT shader now bypasses water entirely"
        );
    }

    #[test]
    fn tracked_celestial_light_follows_sun_at_noon_and_moon_at_midnight() {
        let authored = [0.6, -0.4, 0.8];
        let (sun_dir, sun_col, sun_int, sun_is_moon) =
            tracked_celestial_light(12.0, authored, None);
        assert!(!sun_is_moon, "noon should track the sun");
        assert!(
            sun_dir.y > 0.3,
            "noon sun should be high in the sky: {sun_dir:?}"
        );
        assert!(sun_int > 0.5 && sun_col.length() > 0.5);

        let (moon_dir, moon_col, moon_int, moon_is_moon) =
            tracked_celestial_light(0.0, authored, None);
        assert!(moon_is_moon, "midnight should track the moon");
        assert!(
            moon_dir.y > 0.1,
            "midnight moon should be above horizon: {moon_dir:?}"
        );
        assert!(
            moon_int > 0.0 && moon_col.z > moon_col.x,
            "moonlight should be cool-tinted"
        );
        let night_record = LightingRecord::derive(0.0, 0.0, None, Vec3::ZERO, (0.0, 0.0));
        assert!(night_record.celestial_is_moon);
        assert!(night_record.celestial_direction.y > 0.1);
        assert!(
            night_record.celestial_radiance.z > night_record.celestial_radiance.x,
            "the frame payload must carry the cool moon radiance into Raywatcher"
        );
    }

    #[test]
    fn ray_fog_range_respects_the_original_enable_gate() {
        assert_eq!(effective_fog_range(false, 0.0, 400.0), (0.0, 0.0));
        assert_eq!(effective_fog_range(true, 0.0, 400.0), (0.0, 400.0));
        assert_eq!(effective_fog_range(true, 12.0, 64.0), (12.0, 64.0));
        assert_eq!(effective_fog_range(true, 20.0, 20.0), (0.0, 0.0));
        assert_eq!(effective_fog_range(true, f32::NAN, 64.0), (0.0, 0.0));
    }
}
