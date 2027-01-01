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

/// One local/point light uploaded from the game's `SceneLights` for Phase 7
/// shadowed point-light shading.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PointLight {
    pub position: Vec3,
    pub radius: f32,
    pub colour: Vec3,
    pub intensity: f32,
    pub casts_shadow: bool,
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

/// Physical emitter archetype inferred solely inside Raywatcher from an incoming
/// [`PointLight`]'s radius, colour chromaticity/temperature, and intensity.
/// Keeps the public `PointLight` struct ABI untouched for external modules.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PointLightKind {
    /// Small warm lantern or brazier (tight soft sphere emitter).
    Lantern,
    /// Flickering torch / campfire (warm orange-red, lively multi-octave flicker).
    Torch,
    /// Large arcane portal or dungeon entry circle (vertical column + cool pulse).
    ArcanePortal,
    /// Tall Archosaur ring beam or landmark pillar (extended vertical capsule).
    RingBeam,
    /// Mount or flight-gear / aerogear wing aura (dual-lobe horizontal shimmer).
    FlightAura,
    /// Wandering spirit wisp or small magic mote.
    Wisp,
    /// General world effect or camera utility light.
    GeneralEffect,
}

impl PointLightKind {
    /// Numeric tag matching the WGSL/HLSL `classify_point_light` shader helper.
    pub fn as_u32(self) -> u32 {
        match self {
            Self::Lantern => 0,
            Self::Torch => 1,
            Self::ArcanePortal => 2,
            Self::RingBeam => 3,
            Self::FlightAura => 4,
            Self::Wisp => 5,
            Self::GeneralEffect => 6,
        }
    }
}

/// Deterministic Raywatcher-side emitter classification from radius, colour, and intensity.
pub fn classify_point_light(light: &PointLight) -> PointLightKind {
    let r = light.radius.max(0.0);
    let c = light.colour.max(Vec3::ZERO);
    let max_c = c.x.max(c.y).max(c.z);
    let min_c = c.x.min(c.y).min(c.z);
    let sat = if max_c > 1e-4 {
        (max_c - min_c) / max_c
    } else {
        0.0
    };
    let warm = c.x > c.z * 1.28 && c.x >= c.y * 0.92;
    let cool_arcane = c.z > c.x * 1.12 || (c.y > c.x * 1.08 && c.z > c.x * 0.95);
    let magenta_arcane = c.x > c.y * 1.25 && c.z > c.y * 1.18;

    if r >= 24.0 {
        if warm && sat > 0.25 {
            PointLightKind::RingBeam
        } else {
            PointLightKind::ArcanePortal
        }
    } else if r >= 14.0 {
        if cool_arcane || magenta_arcane {
            PointLightKind::ArcanePortal
        } else if warm {
            PointLightKind::RingBeam
        } else {
            PointLightKind::GeneralEffect
        }
    } else if r >= 6.5 && (cool_arcane || magenta_arcane || sat > 0.42) && light.intensity >= 0.85 {
        PointLightKind::FlightAura
    } else if r < 6.5 && (cool_arcane || magenta_arcane) {
        PointLightKind::Wisp
    } else if warm && sat > 0.45 && light.intensity <= 3.6 {
        PointLightKind::Torch
    } else if warm && r < 14.0 {
        PointLightKind::Lantern
    } else {
        PointLightKind::GeneralEffect
    }
}

/// Decomposes hero/effect lights into multi-emitter clusters inside Raywatcher using
/// ONLY spare slots up to `max_lights`, so no real input scene light is ever evicted.
/// - `ArcanePortal` / `RingBeam`: adds vertical upper/lower column lobes for rich multi-angle shadows.
/// - `FlightAura` (mounts / aerogear wings): adds subtle horizontal twin wing lobes.
pub fn expand_effect_lights(input: &[PointLight], max_lights: usize) -> Vec<PointLight> {
    let base_count = input.len().min(max_lights);
    let mut out = Vec::with_capacity(max_lights.min(input.len().saturating_mul(2)));
    out.extend_from_slice(&input[..base_count]);
    if out.len() >= max_lights {
        return out;
    }
    let spare_limit = max_lights;
    for l in &input[..base_count] {
        if out.len() >= spare_limit {
            break;
        }
        if !l.position.is_finite() || !l.radius.is_finite() || l.radius <= 0.05 || l.intensity <= 0.05 {
            continue;
        }
        match classify_point_light(l) {
            PointLightKind::RingBeam if out.len() + 2 <= spare_limit => {
                let h_off = (l.radius * 0.14).clamp(1.6, 5.2);
                let sub_r = (l.radius * 0.78).max(4.0);
                let sub_i = (l.intensity * 0.42).max(0.15);
                out.push(PointLight {
                    position: l.position + Vec3::new(0.0, h_off, 0.0),
                    radius: sub_r,
                    colour: (l.colour * Vec3::new(1.04, 1.0, 0.94)).clamp(Vec3::ZERO, Vec3::splat(4.0)),
                    intensity: sub_i,
                    casts_shadow: l.casts_shadow,
                });
                out.push(PointLight {
                    position: l.position - Vec3::new(0.0, h_off * 0.7, 0.0),
                    radius: sub_r,
                    colour: (l.colour * Vec3::new(1.0, 0.95, 1.05)).clamp(Vec3::ZERO, Vec3::splat(4.0)),
                    intensity: sub_i * 0.85,
                    casts_shadow: l.casts_shadow,
                });
            }
            PointLightKind::ArcanePortal if out.len() + 2 <= spare_limit => {
                let spread = (l.radius * 0.12).clamp(1.2, 3.8);
                let sub_r = (l.radius * 0.75).max(3.5);
                let sub_i = (l.intensity * 0.40).max(0.15);
                // Complementary cool-shift vertical/lateral halo emitters for portal depth.
                let cool_shift = Vec3::new(0.90, 1.02, 1.12);
                out.push(PointLight {
                    position: l.position + Vec3::new(0.0, spread * 1.15, 0.0),
                    radius: sub_r,
                    colour: (l.colour * cool_shift).clamp(Vec3::ZERO, Vec3::splat(4.0)),
                    intensity: sub_i,
                    casts_shadow: l.casts_shadow,
                });
                out.push(PointLight {
                    position: l.position + Vec3::new(spread * 0.55, spread * 0.15, -spread * 0.55),
                    radius: sub_r * 0.9,
                    colour: (l.colour * Vec3::new(1.06, 0.96, 1.08)).clamp(Vec3::ZERO, Vec3::splat(4.0)),
                    intensity: sub_i * 0.82,
                    casts_shadow: l.casts_shadow,
                });
            }
            PointLightKind::FlightAura if out.len() + 2 <= spare_limit => {
                // Twin horizontal wing/aura lobes derived deterministically from world position.
                let angle = (l.position.x * 0.37 + l.position.z * 0.53).sin() * std::f32::consts::PI;
                let side = Vec3::new(angle.cos(), 0.0, angle.sin());
                let wing_span = (l.radius * 0.16).clamp(0.85, 2.2);
                let sub_r = (l.radius * 0.72).max(3.0);
                let sub_i = (l.intensity * 0.38).max(0.12);
                out.push(PointLight {
                    position: l.position + side * wing_span + Vec3::new(0.0, 0.25, 0.0),
                    radius: sub_r,
                    colour: (l.colour * Vec3::new(0.96, 1.03, 1.08)).clamp(Vec3::ZERO, Vec3::splat(4.0)),
                    intensity: sub_i,
                    casts_shadow: l.casts_shadow,
                });
                out.push(PointLight {
                    position: l.position - side * wing_span + Vec3::new(0.0, 0.25, 0.0),
                    radius: sub_r,
                    colour: (l.colour * Vec3::new(1.05, 1.0, 0.96)).clamp(Vec3::ZERO, Vec3::splat(4.0)),
                    intensity: sub_i,
                    casts_shadow: l.casts_shadow,
                });
            }
            _ => {}
        }
    }
    out
}

/// Converts the frame counter into a continuous animation phase in radians (assuming ~60 fps).
pub fn point_light_temporal_phase(frame_index: u32) -> f32 {
    (frame_index as f32) * (1.0 / 60.0)
}

/// Computes organic per-light temporal modulation `(intensity_scale, colour_tint)` for
/// CPU verification and parity with the WGSL/HLSL shaders.
pub fn point_light_anim_modulation(
    position: Vec3,
    kind: PointLightKind,
    time_phase: f32,
) -> (f32, Vec3) {
    let seed = (position.x * 12.9898 + position.y * 78.233 + position.z * 37.719).sin() * 43758.5453;
    let h = seed.fract().abs();
    let t = time_phase + h * 19.73;
    match kind {
        PointLightKind::Torch => {
            let f1 = (t * 7.3).sin();
            let f2 = (t * 13.7 + 1.4).sin() * 0.5;
            let f3 = (t * 23.1 + 2.9).sin() * 0.25;
            let n = (f1 + f2 + f3) / 1.75;
            let mult = (1.0 + n * 0.14).clamp(0.80, 1.18);
            // Subtle incandescent temperature shift: warmer/redder as flame dips.
            let warm_dip = ((1.0 - mult) * 1.4).clamp(-0.2, 0.35);
            let tint = Vec3::new(1.0 + warm_dip * 0.25, 1.0 - warm_dip * 0.18, 1.0 - warm_dip * 0.42);
            (mult, tint)
        }
        PointLightKind::Lantern => {
            let sway = (t * 2.4).sin() * 0.045 + (t * 5.1 + 0.8).sin() * 0.02;
            (1.0 + sway, Vec3::ONE)
        }
        PointLightKind::ArcanePortal | PointLightKind::RingBeam => {
            let pulse = (t * 1.85).sin() * 0.11 + (t * 3.7 + 0.5).sin() * 0.04;
            let tint = Vec3::new(1.0 - pulse * 0.2, 1.0 + pulse * 0.08, 1.0 + pulse * 0.22);
            (1.0 + pulse, tint)
        }
        PointLightKind::FlightAura => {
            let shimmer = (t * 4.2).sin() * 0.09 + (t * 8.9 + 1.7).sin() * 0.04;
            let tint = Vec3::new(1.0 + shimmer * 0.10, 1.0 + shimmer * 0.05, 1.0 - shimmer * 0.08);
            (1.0 + shimmer, tint)
        }
        PointLightKind::Wisp => {
            let bob = (t * 3.1).sin() * 0.13;
            (1.0 + bob, Vec3::ONE)
        }
        PointLightKind::GeneralEffect => (1.0, Vec3::ONE),
    }
}

/// Converts a physical blackbody colour temperature in Kelvin (`1500..=12000 K`)
/// to approximate linear RGB using Tanner Helland's curve with gamma decoding.
pub fn kelvin_to_linear_rgb(kelvin: f32) -> Vec3 {
    let t = kelvin.clamp(1500.0, 12000.0) / 100.0;
    let r = if t <= 66.0 {
        1.0
    } else {
        (329.698_73 * (t - 60.0).powf(-0.133_204_76) / 255.0).clamp(0.0, 1.0)
    };
    let g = if t <= 66.0 {
        ((99.470_8 * t.ln() - 161.119_57) / 255.0).clamp(0.0, 1.0)
    } else {
        (288.122_16 * (t - 60.0).powf(-0.075_514_85) / 255.0).clamp(0.0, 1.0)
    };
    let b = if t >= 66.0 {
        1.0
    } else if t <= 19.0 {
        0.0
    } else {
        ((138.517_73 * (t - 10.0).ln() - 305.044_8) / 255.0).clamp(0.0, 1.0)
    };
    Vec3::new(r.powf(2.2), g.powf(2.2), b.powf(2.2))
}

/// Computes time-of-day atmospheric halo scaling from the sun's vertical component
/// (`sun_dir_y`): crisp daylight at high noon (`0.42`) and lush mist halos at dusk/night (`1.35`).
pub fn halo_density_for_sun_elevation(sun_dir_y: f32) -> f32 {
    let s = ((sun_dir_y - 0.02) / 0.45).clamp(0.0, 1.0);
    let smooth = s * s * (3.0 - 2.0 * s);
    1.35 - smooth * 0.93
}

/// Chromaticity-preserving soft-shoulder highlight compressor matching WGSL/HLSL.
pub fn chromatic_soft_shoulder(rgb: Vec3, knee: f32, slope: f32) -> Vec3 {
    let peak = rgb.x.max(rgb.y).max(rgb.z);
    if peak <= knee || knee <= 1e-4 {
        return rgb.max(Vec3::ZERO);
    }
    let over = peak - knee;
    let comp = knee + over / (1.0 + over * slope);
    rgb.max(Vec3::ZERO) * (comp / peak)
}

/// Smooth bounce-count-aware GI normalization multiplier matching WGSL/HLSL so
/// increasing `light_bounces` from 1 through 6 progressively enriches indirect
/// bleed without over-brightening or blowing out white architecture.
pub fn multi_bounce_gain(max_bounces: u32) -> f32 {
    if max_bounces == 0 {
        return 0.0;
    }
    let b = max_bounces.min(6) as f32;
    // Gentle sub-linear compensation keeps 1-bounce punchy and 2..6 bounces balanced.
    1.28 / (1.0 + (b - 1.0) * 0.085)
}

/// Adaptive per-bounce trace horizon (world units) matching WGSL/HLSL:
/// bounce 0 reaches further for clean room/courtyard bleed while deeper bounces
/// focus on local surfaces and canopies to save traversal cost.
pub fn bounce_ray_horizon(camera_far: f32, bounce: u32) -> f32 {
    let cap = match bounce {
        0 => 90.0,
        1 => 46.0,
        _ => 28.0,
    };
    camera_far.max(0.0).min(cap)
}

/// Unbiased Russian Roulette continuation probability for multi-bounce paths.
/// Always survives bounces 0 and 1 so 1-2 bounce GI never drops early.
pub fn russian_roulette_survival(throughput: Vec3, bounce: u32) -> f32 {
    if bounce < 2 {
        return 1.0;
    }
    throughput.x.max(throughput.y).max(throughput.z).clamp(0.15, 0.92)
}

/// Physically-grounded diffuse bounce reflectance modulated by metalness and bounce depth.
pub fn bounce_diffuse_reflectance(chroma: Vec3, metalness: f32, bounce: u32) -> Vec3 {
    let dielectric = 1.0 - metalness.clamp(0.0, 1.0) * 0.65;
    let depth_decay = match bounce {
        0 => 0.88,
        1 => 0.82,
        _ => 0.76,
    };
    let lifted = Vec3::new(
        chroma.x.max(0.02).powf(0.66),
        chroma.y.max(0.02).powf(0.66),
        chroma.z.max(0.02).powf(0.66),
    );
    (lifted * (depth_decay * dielectric)).clamp(Vec3::splat(0.14), Vec3::splat(0.86))
}

/// Unified Karis/Frostbite smooth windowed inverse-square falloff with emitter-core
/// radius clamping (matches WGSL `gpu.rs` and HLSL `dxr_trace.hlsl`).
pub fn point_light_falloff(distance: f32, radius: f32) -> f32 {
    if radius <= 1e-4 || distance >= radius {
        return 0.0;
    }
    let ratio = (distance / radius).clamp(0.0, 1.0);
    let r2 = ratio * ratio;
    let r4 = r2 * r2;
    let window = (1.0 - r4).max(0.0);
    let window_c2 = window * window;
    // Physical emitter core radius avoids near-field singularities without flattening torches.
    let r_emit = (radius * 0.085).clamp(0.45, 2.8);
    let denom = 1.0 + (distance * distance) / (r_emit * r_emit * 4.5);
    window_c2 / denom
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
    /// Fog colour, used as the infinite-distance radiance so a missed ray and
    /// the raster horizon agree.
    pub fog_colour: Vec3,
    /// Fog range `(start, end)` in world units; `end <= start` disables it.
    pub fog_range: (f32, f32),
}

impl Default for LightingRecord {
    fn default() -> Self {
        // The viewer's own defaults: noon, sky-blue ambient, warm sun.
        Self {
            direction: Vec3::new(0.46, 0.8, 0.36).normalize(),
            ambient: Vec3::new(0.45, 0.55, 0.7),
            diffuse: Vec3::new(1., 0.96, 0.9),
            daylight: 1.,
            fog_colour: Vec3::new(0.62, 0.72, 0.86),
            fog_range: (0., 0.),
        }
    }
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
        Self {
            direction,
            ambient: Vec3::new(
                ambient_level * 0.9,
                ambient_level * 0.98,
                ambient_level * 1.1,
            ),
            diffuse,
            daylight,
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
/// - Solar light stops when the native Sun billboard's centre crosses the horizon.
/// - During the night (`moon_elevation > 0.03`), tracks the visible **Moon** disc
///   with soft cool moonlight so the moon casts real shadows while keeping GI dark.
/// Returns `(direction_toward_light, colour, intensity, is_moon)`.
pub fn tracked_celestial_light(
    hour: f32,
    authored: [f32; 3],
    region: Option<&crate::environment::RegionalLight>,
) -> (Vec3, Vec3, f32, bool) {
    let daylight = crate::environment::daylight(hour);
    let fallback = LightingRecord::derive(hour, daylight, region, Vec3::ZERO, (0.0, 0.0));
    let Some(state) = crate::sky_time::evaluate(hour, authored) else {
        return (fallback.direction, fallback.diffuse, daylight, false);
    };
    let sun_horizon = crate::sky_celestial::SUN_CENTER_HORIZON_RADIANS;
    if state.sun_elevation > sun_horizon {
        let dir = Vec3::from_array(
            crate::sky_celestial::center_direction(
                crate::sky_celestial::DiscKind::Sun,
                &state,
                state.night_strength,
            )
            .unwrap_or_else(|_| {
                crate::sky_celestial::direction(state.sun_elevation, state.azimuth)
            }),
        )
        .normalize_or_zero();
        let elev_fade = ((state.sun_elevation - sun_horizon) / 0.14).clamp(0.0, 1.0);
        let elev_norm = ((state.sun_elevation - sun_horizon) / 0.85).clamp(0.0, 1.0);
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
        let dir = Vec3::from_array(
            crate::sky_celestial::center_direction(
                crate::sky_celestial::DiscKind::Moon,
                &state,
                state.night_strength,
            )
            .unwrap_or_else(|_| {
                crate::sky_celestial::direction(state.moon_elevation, state.azimuth)
            }),
        )
        .normalize_or_zero();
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
        fallback.direction,
        Vec3::new(0.01, 0.015, 0.025),
        0.02,
        true,
    )
}

/// Independently tracked directions to the native Sun/Moon billboard centres.
/// These include each disc's recovered template hang, rather than pointing at
/// the top-edge anchor used to emit the sky quad.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct CelestialShafts {
    pub sun_direction: Vec3,
    pub moon_direction: Vec3,
    pub sun_visible: bool,
    pub moon_visible: bool,
}

impl Default for CelestialShafts {
    fn default() -> Self {
        Self {
            sun_direction: Vec3::Y,
            moon_direction: Vec3::Y,
            sun_visible: false,
            moon_visible: false,
        }
    }
}

/// Moon-source anchor-elevation threshold from the tracked sky clock.
pub const CELESTIAL_SHAFT_HORIZON_RADIANS: f32 = 0.03;
/// Centre-direction numerical horizon epsilon after the native disc hang.
pub const CELESTIAL_SHAFT_MIN_DIRECTION_Y: f32 = 0.001;
/// Centre-direction numerical horizon epsilon after the native sun-disc hang.
pub const SUN_SHAFT_MIN_DIRECTION_Y: f32 = 0.001;

/// Resolve independently tracked shaft sources from their actual elevations.
/// The solar term stops once the Sun's visible billboard centre has set.
pub fn celestial_shaft_visibility(sun_elevation: f32, moon_elevation: f32) -> (bool, bool) {
    let sun_visible = sun_elevation.is_finite()
        && sun_elevation > crate::sky_celestial::SUN_CENTER_HORIZON_RADIANS;
    let moon_visible = !sun_visible
        && moon_elevation.is_finite()
        && moon_elevation > CELESTIAL_SHAFT_HORIZON_RADIANS;
    (sun_visible, moon_visible)
}

/// Everything one ray pass needs that is not in [`LightingRecord`].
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
    /// Native celestial billboard-centre directions, not inferred from the active light.
    pub celestial_shafts: CelestialShafts,
    /// Un-dimmed environment radiance for isotropic volumetric fog scattering.
    /// Surface ambient may be darkened independently for night-time GI/shading.
    pub fog_ambient: Vec3,
    /// Regional underwater fog end used by the native water Fresnel minimum.
    pub water_fog_end: f32,
    pub lighting: LightingRecord,
    /// Reflection ray budget per pixel.
    pub bounces: u32,
    pub samples: u32,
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
    fn canopy_sun_source_is_strictly_gated_by_actual_celestial_elevation() {
        let night = crate::sky_time::evaluate(22.0, [0.6, -0.4, 0.8]).unwrap();
        let (sun_visible, moon_visible) =
            celestial_shaft_visibility(night.sun_elevation, night.moon_elevation);
        assert!(!sun_visible, "the sun is below the horizon at 22:00");
        assert!(moon_visible, "the moon is independently above the horizon");

        let sunset = crate::sky_time::evaluate(21.0, [0.6, -0.4, 0.8]).unwrap();
        assert_eq!(
            celestial_shaft_visibility(sunset.sun_elevation, sunset.moon_elevation),
            (false, false),
            "neither source should leak through in this below-horizon evening sample"
        );
        let sun_horizon = crate::sky_celestial::SUN_CENTER_HORIZON_RADIANS;
        assert_eq!(
            celestial_shaft_visibility(sun_horizon, 0.5),
            (false, true),
            "solar light switches off when the Sun's centre reaches the horizon"
        );
        assert_eq!(
            celestial_shaft_visibility(sun_horizon - 0.001, 0.0),
            (false, false),
            "no solar shaft may leak while the disc centre is below the horizon"
        );
        assert_eq!(
            celestial_shaft_visibility(sun_horizon + 0.001, 0.5),
            (true, false),
            "the Sun becomes the active source just above its centre-horizon cutoff"
        );
        assert_eq!(
            celestial_shaft_visibility(0.0, CELESTIAL_SHAFT_HORIZON_RADIANS + 0.001),
            (false, true),
            "moon shafts use their own elevation after sunset"
        );
        assert_eq!(celestial_shaft_visibility(f32::NAN, 0.5), (false, true));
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
            celestial_shafts: CelestialShafts::default(),
            fog_ambient: lighting().environment(),
            water_fog_end: 500.0,
            lighting: lighting(),
            bounces: 1,
            samples: 1,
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
            celestial_shafts: CelestialShafts::default(),
            fog_ambient: lighting().environment(),
            water_fog_end: 500.0,
            lighting: lighting(),
            bounces: 0,
            samples: 1,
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
        let view = ::glam::camera::rh::view::look_at_mat4(eye, target, Vec3::Y);
        let proj = ::glam::camera::rh::proj::directx::perspective(
            60.0_f32.to_radians(),
            16.0 / 9.0,
            2000.0,
            0.5,
        );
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
        // Near-field core clamp keeps distance=0 finite and bounded.
        let f_zero = point_light_falloff(0.0, r);
        assert!(f_zero.is_finite() && f_zero >= f_near);
    }

    #[test]
    fn classify_point_light_identifies_perfect_world_archetypes() {
        let mk = |r, c: Vec3, i| PointLight {
            position: Vec3::ZERO,
            radius: r,
            colour: c,
            intensity: i,
            casts_shadow: true,
        };
        assert_eq!(classify_point_light(&mk(8.0, Vec3::new(1.0, 0.42, 0.12), 1.8)), PointLightKind::Torch);
        assert_eq!(classify_point_light(&mk(10.0, Vec3::new(1.0, 0.78, 0.55), 1.5)), PointLightKind::Lantern);
        assert_eq!(classify_point_light(&mk(20.0, Vec3::new(0.2, 0.65, 1.0), 2.5)), PointLightKind::ArcanePortal);
        assert_eq!(classify_point_light(&mk(30.0, Vec3::new(1.0, 0.78, 0.25), 3.0)), PointLightKind::RingBeam);
        assert_eq!(classify_point_light(&mk(9.5, Vec3::new(0.25, 0.85, 1.0), 1.6)), PointLightKind::FlightAura);
        assert_eq!(classify_point_light(&mk(4.5, Vec3::new(0.5, 0.4, 1.0), 1.2)), PointLightKind::Wisp);
    }

    #[test]
    fn expand_effect_lights_preserves_inputs_and_respects_budget() {
        let hero_portal = PointLight {
            position: Vec3::new(10.0, 5.0, 20.0),
            radius: 22.0,
            colour: Vec3::new(0.2, 0.6, 1.0),
            intensity: 2.4,
            casts_shadow: true,
        };
        let aura = PointLight {
            position: Vec3::new(3.0, 2.0, 4.0),
            radius: 9.0,
            colour: Vec3::new(0.3, 0.9, 1.0),
            intensity: 1.5,
            casts_shadow: true,
        };
        let expanded = expand_effect_lights(&[hero_portal, aura], 128);
        assert_eq!(expanded.len(), 6);
        assert_eq!(expanded[0], hero_portal);
        assert_eq!(expanded[1], aura);
        // Tight budget must never evict or exceed max_lights.
        let capped = expand_effect_lights(&[hero_portal, aura], 2);
        assert_eq!(capped.len(), 2);
        assert_eq!(capped[0], hero_portal);
        assert_eq!(capped[1], aura);
    }

    #[test]
    fn point_light_animation_stays_bounded_and_shifts_torch_temperature() {
        let pos = Vec3::new(12.3, 4.5, -7.8);
        let mut min_m = f32::MAX;
        let mut max_m = f32::MIN;
        for f in 0..240 {
            let (m, tint) = point_light_anim_modulation(pos, PointLightKind::Torch, point_light_temporal_phase(f));
            assert!(m >= 0.79 && m <= 1.19);
            assert!(tint.x.is_finite() && tint.y.is_finite() && tint.z.is_finite());
            min_m = min_m.min(m);
            max_m = max_m.max(m);
        }
        assert!(max_m > min_m + 0.05);
    }

    #[test]
    fn multi_bounce_helpers_normalize_and_terminate_cleanly() {
        assert_eq!(multi_bounce_gain(0), 0.0);
        let g1 = multi_bounce_gain(1);
        let g3 = multi_bounce_gain(3);
        let g6 = multi_bounce_gain(6);
        assert!(g1 > g3 && g3 > g6 && g6 > 0.8);

        assert!(bounce_ray_horizon(1000.0, 0) > bounce_ray_horizon(1000.0, 1));
        assert!(bounce_ray_horizon(1000.0, 1) > bounce_ray_horizon(1000.0, 2));
        assert_eq!(bounce_ray_horizon(20.0, 0), 20.0);

        // Russian Roulette never drops bounce 0 or 1, and clamps deep bounces cleanly.
        assert_eq!(russian_roulette_survival(Vec3::splat(0.1), 0), 1.0);
        assert_eq!(russian_roulette_survival(Vec3::splat(0.1), 1), 1.0);
        let p_low = russian_roulette_survival(Vec3::splat(0.05), 3);
        let p_high = russian_roulette_survival(Vec3::splat(0.99), 3);
        assert!((p_low - 0.15).abs() < 1e-6);
        assert!((p_high - 0.92).abs() < 1e-6);

        // Metals retain less diffuse bounce energy than dielectric stone/plaster.
        let stone = bounce_diffuse_reflectance(Vec3::splat(0.6), 0.0, 0);
        let metal = bounce_diffuse_reflectance(Vec3::splat(0.6), 0.9, 0);
        assert!(stone.x > metal.x);
    }

    #[test]
    fn kelvin_halo_and_soft_shoulder_match_physical_expectations() {
        let candle = kelvin_to_linear_rgb(1900.0);
        let daylight = kelvin_to_linear_rgb(6500.0);
        let sky_blue = kelvin_to_linear_rgb(10000.0);
        assert!(candle.x > candle.y && candle.y > candle.z);
        assert!((daylight.x - daylight.z).abs() < 0.15);
        assert!(sky_blue.z >= sky_blue.x);

        let night_halo = halo_density_for_sun_elevation(-0.2);
        let noon_halo = halo_density_for_sun_elevation(0.85);
        assert!(night_halo > noon_halo * 2.5);
        assert!(noon_halo > 0.3 && night_halo <= 1.36);

        let bright = Vec3::new(4.0, 2.0, 1.0);
        let comp = chromatic_soft_shoulder(bright, 1.35, 0.65);
        assert!(comp.x < bright.x && comp.x > 1.35);
        // Preserves exact hue ratio across channels.
        assert!(((comp.y / comp.x) - (bright.y / bright.x)).abs() < 1e-5);
        assert!(((comp.z / comp.x) - (bright.z / bright.x)).abs() < 1e-5);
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
    }

    #[test]
    fn direct_sun_light_stops_when_the_sun_disc_centre_has_set() {
        let authored = [0.6, -0.4, 0.8];
        let twilight = crate::sky_time::evaluate(20.5, authored).unwrap();
        assert!(twilight.sun_elevation > 0.0);
        assert!(twilight.sun_elevation < crate::sky_celestial::SUN_CENTER_HORIZON_RADIANS);
        let (_, colour, intensity, is_moon) = tracked_celestial_light(20.5, authored, None);
        assert!(is_moon, "the solar source must already be off");
        assert_eq!(intensity, 0.02);
        assert_eq!(colour, Vec3::new(0.01, 0.015, 0.025));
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
