//! Raywatcher settings, and the frame plan derived from them.
//!
//! Everything in this file is plain data plus deterministic arithmetic: it says
//! *what* a frame should ray trace, at which budget, and with which
//! reconstruction provider tried first. Nothing here touches wgpu, a DLL or the
//! clock, so the whole decision surface is unit-testable on a headless runner —
//! which matters here, because the interesting failures (a disabled effect that
//! silently keeps its raster path, an upscaler that loses its jitter, a
//! reconstruction provider that is selected but cannot run) are decisions, not
//! pixels.

/// How the rays are traced.
///
/// `Software` walks the CPU BVH in a compute shader; `Hardware` binds the same
/// world geometry as a Vulkan ray-query acceleration structure and traces it on
/// the GPU's fixed-function ray traversal units. Both paths write the same
/// G-buffer and the same ray outputs, so the denoiser, the reconstruction and
/// the upscaler never know which one produced a frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum RayTracingMode {
    /// Raywatcher draws nothing and every original effect stays exactly as it
    /// was before the module existed.
    #[default]
    Off,
    /// CPU-side BVH traversal, in a compute shader, on any wgpu adapter.
    Software,
    /// `VK_KHR_ray_query` traversal of a scene BLAS/TLAS on supporting GPUs.
    Hardware,
}

impl RayTracingMode {
    pub const ALL: [RayTracingMode; 3] = [Self::Off, Self::Software, Self::Hardware];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Software => "Software (CPU)",
            Self::Hardware => "Hardware (GPU)",
        }
    }

    /// Persisted spelling. Unknown spellings keep the default rather than
    /// silently becoming a different mode.
    pub fn token(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Software => "software",
            Self::Hardware => "hardware",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "off" => Some(Self::Off),
            "software" | "cpu" => Some(Self::Software),
            "hardware" | "gpu" => Some(Self::Hardware),
            _ => None,
        }
    }

    pub fn enabled(self) -> bool {
        self != Self::Off
    }
}

/// Which ray-reconstruction provider replaces the denoiser's output before the
/// upscaler runs.
///
/// Ray reconstruction is *not* a denoiser: it consumes the noisy ray signals,
/// the G-buffer and the motion vectors and produces a cleaner image with the
/// temporal guide data the vendor's network was trained on. It is therefore
/// mutually exclusive with the in-house denoiser — the selected provider
/// replaces it, exactly as the ray-traced effects replace the raster ones.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum RayReconstruction {
    /// Raywatcher's own variance-guided à-trous denoiser. Runs on every backend
    /// and every platform.
    #[default]
    Off,
    /// NVIDIA DLSS Ray Reconstruction (`nvngx_dlssd.dll`, NGX feature
    /// `NVSDK_NGX_Feature_RayReconstruction`). RTX GPUs, Windows + DX12 — the
    /// same platform gate the DLSS upscaler already lives behind.
    DlssRayReconstruction,
    /// AMD FSR Ray Regeneration (`amd_fidelityfx_denoiser_dx12.dll`, FFX
    /// denoiser API). RDNA GPUs get the machine-learning path; any other DX12
    /// GPU gets the same API backed by the spatial fallback the SDK ships.
    FsrRayRegeneration,
}

impl RayReconstruction {
    pub const ALL: [RayReconstruction; 3] = [
        Self::Off,
        Self::DlssRayReconstruction,
        Self::FsrRayRegeneration,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Raywatcher denoiser",
            Self::DlssRayReconstruction => "DLSS Ray Reconstruction",
            Self::FsrRayRegeneration => "FSR Ray Regeneration",
        }
    }

    /// Short form for the on-screen badge.
    pub fn badge(self) -> &'static str {
        match self {
            Self::Off => "denoise",
            Self::DlssRayReconstruction => "DLSS RR",
            Self::FsrRayRegeneration => "FSR RR",
        }
    }

    pub fn token(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::DlssRayReconstruction => "dlssrr",
            Self::FsrRayRegeneration => "fsrrr",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "off" | "denoiser" => Some(Self::Off),
            "dlssrr" | "dlss" => Some(Self::DlssRayReconstruction),
            "fsrrr" | "fsr" => Some(Self::FsrRayRegeneration),
            _ => None,
        }
    }

    /// The SDK file this provider needs, for the module's status line.
    pub fn sdk_file(self) -> Option<&'static str> {
        match self {
            Self::Off => None,
            Self::DlssRayReconstruction => Some("nvngx_dlssd.dll"),
            Self::FsrRayRegeneration => Some("amd_fidelityfx_denoiser_dx12.dll"),
        }
    }
}

/// Single-term debug view (Phase 0) that isolates one RT signal at a time or
/// bypasses compositing to prove the raster baseline is unchanged.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum DebugView {
    /// Normal composited output (raster + layered RT).
    #[default]
    None,
    /// Render the untouched raster frame alone with RT compositing bypassed.
    RasterOnly,
    /// Greyscale sun shadow visibility (0 = occluded, 1 = lit).
    SunVisibility,
    /// Greyscale ray-traced ambient occlusion (0 = occluded, 1 = open).
    AmbientOcclusion,
    /// Indirect diffuse global illumination irradiance.
    GlobalIllumination,
    /// Ray-traced specular reflection radiance.
    Reflections,
    /// Local / point-light direct shadowed contribution.
    PointLights,
    /// Colours each shadow/AO hit by occluder source: cyan = water quad,
    /// orange = LOD terrain, green = real mesh, magenta = proxy, dark = none.
    OccluderKind,
    /// Colours each reflection hit by its source kind (same palette).
    ReflectionHitKind,
    /// R = raster-only sun fraction, G = RT sun visibility, B = combined.
    ShadowSource,
    /// Visualises tree/leaf geometry: primary hit alpha-mask coverage (bright
    /// green = leaf, dark = not), plus reflection-hit foliage coverage in blue.
    /// Reveals which leaves have sparse alpha masks (the "patches" problem).
    FoliageDebug,
}

impl DebugView {
    pub const ALL: [DebugView; 11] = [
        Self::None,
        Self::RasterOnly,
        Self::SunVisibility,
        Self::AmbientOcclusion,
        Self::GlobalIllumination,
        Self::Reflections,
        Self::PointLights,
        Self::OccluderKind,
        Self::ReflectionHitKind,
        Self::ShadowSource,
        Self::FoliageDebug,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "Off (normal)",
            Self::RasterOnly => "Raster only (baseline)",
            Self::SunVisibility => "Sun visibility",
            Self::AmbientOcclusion => "Ambient occlusion",
            Self::GlobalIllumination => "Global illumination",
            Self::Reflections => "Reflections",
            Self::PointLights => "Point lights",
            Self::OccluderKind => {
                "Occluder kind (cyan=water, orange=terrain, green=mesh, magenta=proxy)"
            }
            Self::ReflectionHitKind => "Reflection hit kind",
            Self::ShadowSource => "Shadow source (R=raster sun, G=RT vis, B=combined)",
            Self::FoliageDebug => "Foliage debug (leaf alpha coverage + reflection foliage)",
        }
    }

    pub fn token(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::RasterOnly => "raster",
            Self::SunVisibility => "sun",
            Self::AmbientOcclusion => "ao",
            Self::GlobalIllumination => "gi",
            Self::Reflections => "reflections",
            Self::PointLights => "points",
            Self::OccluderKind => "occluder",
            Self::ReflectionHitKind => "reflection_hit",
            Self::ShadowSource => "shadow_source",
            Self::FoliageDebug => "foliage",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "none" | "off" => Some(Self::None),
            "raster" | "baseline" => Some(Self::RasterOnly),
            "sun" | "shadow" | "shadows" => Some(Self::SunVisibility),
            "ao" | "occlusion" => Some(Self::AmbientOcclusion),
            "gi" | "bounce" => Some(Self::GlobalIllumination),
            "reflections" | "refl" => Some(Self::Reflections),
            "points" | "point_lights" | "lights" => Some(Self::PointLights),
            "occluder" | "occluder_kind" => Some(Self::OccluderKind),
            "reflection_hit" | "refl_hit" | "reflection_hit_kind" => Some(Self::ReflectionHitKind),
            "shadow_source" | "shadows_source" => Some(Self::ShadowSource),
            "foliage" | "foliage_debug" | "leaves" | "leaf" => Some(Self::FoliageDebug),
            _ => None,
        }
    }

    pub fn as_u32(self) -> u32 {
        match self {
            Self::None => 0,
            Self::RasterOnly => 1,
            Self::SunVisibility => 2,
            Self::AmbientOcclusion => 3,
            Self::GlobalIllumination => 4,
            Self::Reflections => 5,
            Self::PointLights => 6,
            Self::OccluderKind => 7,
            Self::ReflectionHitKind => 8,
            Self::ShadowSource => 9,
            Self::FoliageDebug => 10,
        }
    }
}

/// The effects Raywatcher can replace. Each one is an independent switch, and
/// the module's whole point is that turning one on *removes* the corresponding
/// raster effect: the world is rebound to the ray-traced lighting model, so a
/// disabled effect is absent rather than doubled.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Effects {
    /// Sun and local-light shadow rays, with the penumbra the light radius
    /// implies.
    pub shadows: bool,
    /// Direct sun + sky lighting evaluated per pixel from the ray-traced
    /// visibility and the region's authored light record. Off leaves the
    /// surfaces with ambient only.
    pub lighting: bool,
    /// Specular reflection rays for water and glossy scenery.
    pub reflections: bool,
    /// Horizon-sampled ambient occlusion in the hemisphere above each pixel.
    pub ambient_occlusion: bool,
    /// One or more diffuse bounce rays, i.e. colour bleeding. The bounce count
    /// is [`Plan::bounces`]; this is the on/off gate the UI owns.
    pub global_illumination: bool,
    /// High-precision short-range screen-space/RT micro-contact shadows for fine grounding.
    pub contact_shadows: bool,
    /// Directional moonlit night sky & starlight hemispherical bounce (pitch black in deep shade).
    pub moonlit_night: bool,
    /// Physical sunset/twilight sky & horizon scattering (Rayleigh/Mie) feeding RT reflections & GI.
    pub twilight_sky: bool,
}

impl Default for Effects {
    /// Everything on: the module's default state is the full ray-traced world,
    /// because a partially-enabled replacement is the bug this module exists to
    /// remove.
    fn default() -> Self {
        Self {
            shadows: true,
            lighting: true,
            reflections: true,
            ambient_occlusion: true,
            global_illumination: true,
            contact_shadows: true,
            moonlit_night: true,
            twilight_sky: true,
        }
    }
}

impl Effects {
    /// Empty core-ray set used when only independent volumetric effects are enabled.
    pub const NONE: Self = Self {
        shadows: false,
        lighting: false,
        reflections: false,
        ambient_occlusion: false,
        global_illumination: false,
        contact_shadows: false,
        moonlit_night: false,
        twilight_sky: false,
    };

    /// Number of enabled effects, for the plan's summary.
    pub fn count(&self) -> usize {
        [
            self.shadows,
            self.lighting,
            self.reflections,
            self.ambient_occlusion,
            self.global_illumination,
            self.contact_shadows,
            self.moonlit_night,
            self.twilight_sky,
        ]
        .iter()
        .filter(|on| **on)
        .count()
    }
}

/// Everything the Raywatcher tab owns.
#[derive(Clone, PartialEq, Debug)]
pub struct Settings {
    pub mode: RayTracingMode,
    pub reconstruction: RayReconstruction,
    pub effects: Effects,
    /// Indirect ray bounces for diffuse transport. `0` means "no diffuse
    /// transport at all", which is a legal way to see direct light only.
    pub bounces: u32,
    /// Primary rays per pixel (1..=4). More samples trade frame time for noise.
    pub samples: u32,
    /// Denoiser iterations, 1..=5; more iterations are smoother and softer.
    pub denoise_iterations: u32,
    /// Shadow angular radius in degrees, the sun's own penumbra.
    pub sun_radius_degrees: f32,
    /// Maximum traced distance in world units, 0 = the camera's far plane.
    pub ray_length: f32,
    /// Strength of the ambient term, 0..=2.
    pub ambient_strength: f32,
    /// Multiplier on radiance gathered by indirect bounces, 0..=2. This is the
    /// only artistic knob on the transport, so sky fill can be dialled without
    /// changing the bounce count.
    pub bounce_strength: f32,
    /// Reflections' roughness cutoff: surfaces rougher than this use diffuse
    /// transport instead of a mirror ray (0..=1).
    pub reflection_roughness_cutoff: f32,
    /// Show the ray-traced image only through the raster frame's motion
    /// vectors, off by default: a debug switch that proves the reprojection is
    /// real.
    pub show_denoiser_input: bool,
    /// Explicit opt-in to zero/replace raster lighting terms instead of
    /// layering ray tracing over the full original world render. Defaults to
    /// `false` so textured terrain, buildings, trees, water, effects, sky and
    /// fog stay intact.
    pub replace_raster: bool,
    /// Shadow visibility modulation for the game's own `SceneLights` point
    /// lights (never adds light on top of raster). Enabled by default to retain
    /// the current effect; the setting can disable its per-light shadow work.
    pub point_light_shadows: bool,
    /// Single-term debug view (Phase 0); `DebugView::None` in normal play.
    pub debug_view: DebugView,
    /// Enable a dynamic ray-traced light attached to the camera (toggled via `L` or UI).
    pub camera_light_enabled: bool,
    /// Camera light intensity (0.5..=20.0).
    pub camera_light_intensity: f32,
    /// Camera light colour warmness: -1.0 (hot red) -> 0.0 (white) -> +1.0 (cold blue).
    pub camera_light_warmness: f32,
    /// Write tree, BMD model, and point/effect-light RT diagnostics to `raywatcher-diag.log`.
    pub diagnostics_log: bool,
    /// Folder the reconstruction SDKs are loaded from. Empty means
    /// `PW_UPSCALER_SDK_DIR`, then `<exe>/sdk`, the same rule the upscalers use.
    pub sdk_dir: String,
    /// Optional canopy-transmittance volumetric shafts. This is module-local and defaults off.
    pub canopy_fog_enabled: bool,
    /// Sun shaft quality controls march samples and map refresh cadence.
    pub canopy_sun_quality: super::canopy::ShaftQuality,
    /// Trace the bluish moon shaft map at night (every second frame).
    pub canopy_moon_shafts: bool,
    /// Fog density slider: 1.0 means an extinction coefficient of 0.0015 per world unit.
    pub canopy_fog_density: f32,
    /// World-space ceiling at which the fog density fades out.
    pub canopy_fog_top_height: f32,
    /// Maximum camera-to-sample fog integration distance in world units.
    /// 4096 preserves the previous automatic camera-far-plane limit.
    pub canopy_fog_distance: f32,
    /// Minimum camera-to-sample distance before volumetric fog begins.
    pub canopy_fog_start_distance: f32,
    /// Strength of the low-altitude mist band, independently from general fog.
    pub canopy_fog_lowland: f32,
    /// Strength of distance-only atmospheric perspective haze.
    pub canopy_fog_haze: f32,
    /// Strength of spatially localized, sunlit fog pockets.
    pub canopy_fog_pockets: f32,
    /// Exponent applied to shaft-map visibility; higher values sharpen occlusion.
    pub canopy_shaft_strength: f32,
    /// Full-resolution pixels per fog texel (1 = full, 2 = half, 4 = quarter, 8 = eighth); default is 2.
    pub canopy_resolution_scale: u32,
    /// Independent volumetric god rays, separate from canopy fog (enabled by default).
    pub godrays_enabled: bool,
    /// Additive HDR radiance multiplier (0..=4).
    pub godrays_intensity: f32,
    /// Independent volumetric medium extinction coefficient.
    pub godrays_medium_density: f32,
    /// Vertical scale over which the god-ray medium density rises.
    pub godrays_medium_height: f32,
    /// World-space maximum integration distance (256..=4096).
    pub godrays_max_distance: f32,
    /// Independent quality tier; selects render scale and 16/24/32 march steps.
    pub godrays_quality: super::godrays::GodRayQuality,
    /// Permit moonlight scattering when the moon is above the horizon.
    pub godrays_moon_enabled: bool,
    /// RDR2-style procedural volumetric clouds with dual-lobe HG + Beer-Powder lighting.
    pub volumetric_clouds_enabled: bool,
    /// Resolution and ray-march budget tier for volumetric clouds.
    pub volumetric_clouds_quality: super::clouds::CloudQuality,
    /// Global cloud coverage (0.0 clear .. 1.0 overcast).
    pub volumetric_clouds_coverage: f32,
    /// Cloud optical density multiplier (0.0..=2.0).
    pub volumetric_clouds_density: f32,
    /// Cloud layer base altitude in world units.
    pub volumetric_clouds_altitude: f32,
    /// Cloud layer thickness in world units.
    pub volumetric_clouds_thickness: f32,
    /// Cloud drift wind speed multiplier (0.0..=5.0).
    pub volumetric_clouds_wind_speed: f32,
    /// Forward silver-lining scattering intensity (0.0..=2.0).
    pub volumetric_clouds_silver_lining: f32,
    /// Active volumetric cloud implementation (`Style1` Bevy / `Style2` WebGPU Realtime).
    pub volumetric_clouds_style: super::clouds::CloudStyle,
    /// Style 1 (Bevy): base cloud map scale.
    pub volumetric_clouds_base_scale: f32,
    /// Style 1 (Bevy): 3D Worley detail scale.
    pub volumetric_clouds_detail_scale: f32,
    /// Style 1 (Bevy): detail erosion strength.
    pub volumetric_clouds_detail_strength: f32,
    /// Style 1 (Bevy): edge softness.
    pub volumetric_clouds_edge_softness: f32,
    /// Style 1 (Bevy): bottom layer softness.
    pub volumetric_clouds_bottom_softness: f32,
    /// Style 1 (Bevy): forward/backward scattering blend.
    pub volumetric_clouds_scattering_lerp: f32,
    /// Style 2 (WebGPU): convective cell puff scale.
    pub volumetric_clouds_puff_scale: f32,
    /// Style 2 (WebGPU): billow fluffiness multiplier.
    pub volumetric_clouds_fluff_factor: f32,
    /// Style 2 (WebGPU): scallop & ridge sharpness.
    pub volumetric_clouds_definition: f32,
    /// Style 2 (WebGPU): spacing between cloud banks.
    pub volumetric_clouds_sparsity: f32,
    /// Style 2 (WebGPU): cumulonimbus anvil cap spread.
    pub volumetric_clouds_anvil_amount: f32,
    /// Volumetric interactable physical water over active water planes.
    pub volumetric_water_enabled: bool,
    /// Resolution and optical detail tier for volumetric physical water.
    pub volumetric_water_quality: super::volumetric_water::WaterQuality,
    /// Gerstner swell amplitude multiplier (0.0..=3.0).
    pub volumetric_water_wave_height: f32,
    /// Water clarity multiplier (higher = deeper light penetration).
    pub volumetric_water_clarity: f32,
    /// Projected solar caustics strength (0.0..=2.0).
    pub volumetric_water_caustics: f32,
    /// Shoreline and interactive wake foam strength (0.0..=2.0).
    pub volumetric_water_foam: f32,
    /// Player/Walker wave interaction impulse strength (0.0..=2.0).
    pub volumetric_water_interaction: f32,
    /// Wave-crest subsurface scattering glow strength (0.0..=2.0).
    pub volumetric_water_sss: f32,
    /// Overall brightness multiplier for physical volumetric water.
    pub volumetric_water_brightness: f32,
    /// Blueness/tint balance (0 = natural olive-slate river, 1 = balanced, 2 = vivid blue).
    pub volumetric_water_blue_tint: f32,
    pub volumetric_water_curl_waves: bool,
}

/// Convert a camera-light warmness slider value (`-1.0` hot red .. `0.0` white .. `+1.0` cold blue)
/// into a smooth linear RGB colour.
pub fn camera_light_rgb(warmness: f32) -> glam::Vec3 {
    let w = warmness.clamp(-1.0, 1.0);
    let hot_red = glam::Vec3::new(1.0, 0.18, 0.05);
    let warm_amber = glam::Vec3::new(1.0, 0.62, 0.24);
    let neutral = glam::Vec3::new(1.0, 0.97, 0.94);
    let cool_sky = glam::Vec3::new(0.62, 0.82, 1.0);
    let cold_blue = glam::Vec3::new(0.24, 0.54, 1.0);
    if w < -0.5 {
        hot_red.lerp(warm_amber, (w + 1.0) * 2.0)
    } else if w < 0.0 {
        warm_amber.lerp(neutral, (w + 0.5) * 2.0)
    } else if w < 0.5 {
        neutral.lerp(cool_sky, w * 2.0)
    } else {
        cool_sky.lerp(cold_blue, (w - 0.5) * 2.0)
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            mode: RayTracingMode::Off,
            reconstruction: RayReconstruction::Off,
            effects: Effects::default(),
            bounces: 2,
            samples: 1,
            denoise_iterations: 2,
            sun_radius_degrees: 0.6,
            ray_length: DEFAULT_RAY_LENGTH,
            ambient_strength: 1.,
            bounce_strength: 1.,
            reflection_roughness_cutoff: 0.4,
            show_denoiser_input: false,
            replace_raster: false,
            point_light_shadows: true,
            debug_view: DebugView::None,
            camera_light_enabled: false,
            camera_light_intensity: 5.0,
            camera_light_warmness: 0.0,
            diagnostics_log: false,
            sdk_dir: String::new(),
            canopy_fog_enabled: false,
            canopy_sun_quality: super::canopy::ShaftQuality::Medium,
            canopy_moon_shafts: true,
            canopy_fog_density: 1.0,
            canopy_fog_top_height: 420.0,
            canopy_fog_distance: DEFAULT_CANOPY_FOG_DISTANCE,
            canopy_fog_start_distance: 0.0,
            canopy_fog_lowland: 0.65,
            canopy_fog_haze: 0.55,
            canopy_fog_pockets: 0.35,
            canopy_shaft_strength: 1.0,
            canopy_resolution_scale: 2,
            godrays_enabled: true,
            godrays_intensity: 1.0,
            godrays_medium_density: 0.00042,
            godrays_medium_height: 768.0,
            godrays_max_distance: 2048.0,
            godrays_quality: super::godrays::GodRayQuality::Medium,
            godrays_moon_enabled: true,
            volumetric_clouds_enabled: false,
            volumetric_clouds_quality: super::clouds::CloudQuality::Medium,
            volumetric_clouds_coverage: 0.52,
            volumetric_clouds_density: 0.85,
            volumetric_clouds_altitude: 650.0,
            volumetric_clouds_thickness: 420.0,
            volumetric_clouds_wind_speed: 1.0,
            volumetric_clouds_silver_lining: 1.0,
            volumetric_clouds_style: super::clouds::CloudStyle::Style1,
            volumetric_clouds_base_scale: 1.5,
            volumetric_clouds_detail_scale: 42.0,
            volumetric_clouds_detail_strength: 0.27,
            volumetric_clouds_edge_softness: 0.10,
            volumetric_clouds_bottom_softness: 0.25,
            volumetric_clouds_scattering_lerp: 0.50,
            volumetric_clouds_puff_scale: 1.0,
            volumetric_clouds_fluff_factor: 1.0,
            volumetric_clouds_definition: 0.70,
            volumetric_clouds_sparsity: 0.30,
            volumetric_clouds_anvil_amount: 0.40,
            volumetric_water_enabled: false,
            volumetric_water_quality: super::volumetric_water::WaterQuality::Medium,
            volumetric_water_wave_height: 0.75,
            volumetric_water_clarity: 1.0,
            volumetric_water_caustics: 0.9,
            volumetric_water_foam: 0.85,
            volumetric_water_interaction: 1.0,
            volumetric_water_sss: 0.9,
            volumetric_water_brightness: 0.78,
            volumetric_water_blue_tint: 0.62,
            volumetric_water_curl_waves: true,
        }
    }
}

/// Bounce-count bounds. Beyond a handful, a 1-spp tracer's variance explodes
/// and the denoiser cannot recover the image.
pub const BOUNCES_RANGE: (u32, u32) = (0, 6);
/// Sample-count bounds.
pub const SAMPLES_RANGE: (u32, u32) = (1, 4);
/// Denoiser iteration bounds.
pub const DENOISE_RANGE: (u32, u32) = (1, 5);
/// Default ray trace & scene harvest distance (world units).
pub const DEFAULT_RAY_LENGTH: f32 = 1024.0;
/// Maximum ray length allowed by the UI and sanitizer to keep BVH/BLAS buffers
/// safely below GPU storage-buffer size limits.
pub const MAX_RAY_LENGTH: f32 = 4096.0;
/// Restored Canopy fog distance defaults to the former shader maximum so the
/// default image remains unchanged.
pub const DEFAULT_CANOPY_FOG_DISTANCE: f32 = 4096.0;
/// User-selectable maximum integration distance, in world units.
pub const CANOPY_FOG_DISTANCE_RANGE: (f32, f32) = (0.0, 4096.0);
/// User-selectable near-camera fog start distance, in world units.
pub const CANOPY_FOG_START_DISTANCE_RANGE: (f32, f32) = (0.0, 1024.0);

impl Settings {
    /// Clamp every numeric field into its advertised range. A settings file is
    /// user-editable text, so nothing downstream may trust it.
    pub fn sanitise(&mut self) {
        self.bounces = self.bounces.clamp(BOUNCES_RANGE.0, BOUNCES_RANGE.1);
        self.samples = self.samples.clamp(SAMPLES_RANGE.0, SAMPLES_RANGE.1);
        self.denoise_iterations = self
            .denoise_iterations
            .clamp(DENOISE_RANGE.0, DENOISE_RANGE.1);
        self.sun_radius_degrees = finite_or(self.sun_radius_degrees, 0.6).clamp(0., 10.);
        self.ray_length = finite_or(self.ray_length, DEFAULT_RAY_LENGTH).clamp(0., MAX_RAY_LENGTH);
        self.ambient_strength = finite_or(self.ambient_strength, 1.).clamp(0., 2.);
        self.bounce_strength = finite_or(self.bounce_strength, 1.).clamp(0., 2.);
        self.reflection_roughness_cutoff =
            finite_or(self.reflection_roughness_cutoff, 0.4).clamp(0., 1.);
        self.camera_light_intensity = finite_or(self.camera_light_intensity, 5.0).clamp(0.5, 100.0);
        self.camera_light_warmness = finite_or(self.camera_light_warmness, 0.0).clamp(-1.0, 1.0);
        self.canopy_fog_density = finite_or(self.canopy_fog_density, 1.0).clamp(0.0, 3.0);
        self.canopy_fog_top_height =
            finite_or(self.canopy_fog_top_height, 420.0).clamp(-4096.0, 8192.0);
        self.canopy_fog_distance = finite_or(self.canopy_fog_distance, DEFAULT_CANOPY_FOG_DISTANCE)
            .clamp(CANOPY_FOG_DISTANCE_RANGE.0, CANOPY_FOG_DISTANCE_RANGE.1);
        self.canopy_fog_start_distance = finite_or(self.canopy_fog_start_distance, 0.0).clamp(
            CANOPY_FOG_START_DISTANCE_RANGE.0,
            CANOPY_FOG_START_DISTANCE_RANGE.1,
        );
        self.canopy_fog_lowland = finite_or(self.canopy_fog_lowland, 0.65).clamp(0.0, 2.0);
        self.canopy_fog_haze = finite_or(self.canopy_fog_haze, 0.55).clamp(0.0, 2.0);
        self.canopy_fog_pockets = finite_or(self.canopy_fog_pockets, 0.35).clamp(0.0, 2.0);
        self.canopy_shaft_strength = finite_or(self.canopy_shaft_strength, 1.0).clamp(0.0, 8.0);
        if !matches!(self.canopy_resolution_scale, 1 | 2 | 4 | 8) {
            self.canopy_resolution_scale = 2;
        }
        self.godrays_intensity = finite_or(self.godrays_intensity, 1.0).clamp(0.0, 4.0);
        self.godrays_medium_density =
            finite_or(self.godrays_medium_density, 0.00042).clamp(0.0, 0.002);
        self.godrays_medium_height =
            finite_or(self.godrays_medium_height, 768.0).clamp(128.0, 2048.0);
        self.godrays_max_distance =
            finite_or(self.godrays_max_distance, 2048.0).clamp(256.0, 4096.0);
        self.volumetric_clouds_coverage = finite_or(self.volumetric_clouds_coverage, 0.52).clamp(
            super::clouds::COVERAGE_RANGE.0,
            super::clouds::COVERAGE_RANGE.1,
        );
        self.volumetric_clouds_density = finite_or(self.volumetric_clouds_density, 0.85).clamp(
            super::clouds::DENSITY_RANGE.0,
            super::clouds::DENSITY_RANGE.1,
        );
        self.volumetric_clouds_altitude = finite_or(self.volumetric_clouds_altitude, 650.0).clamp(
            super::clouds::ALTITUDE_RANGE.0,
            super::clouds::ALTITUDE_RANGE.1,
        );
        self.volumetric_clouds_thickness = finite_or(self.volumetric_clouds_thickness, 420.0)
            .clamp(
                super::clouds::THICKNESS_RANGE.0,
                super::clouds::THICKNESS_RANGE.1,
            );
        self.volumetric_clouds_wind_speed = finite_or(self.volumetric_clouds_wind_speed, 1.0)
            .clamp(
                super::clouds::WIND_SPEED_RANGE.0,
                super::clouds::WIND_SPEED_RANGE.1,
            );
        self.volumetric_clouds_silver_lining = finite_or(self.volumetric_clouds_silver_lining, 1.0)
            .clamp(
                super::clouds::SILVER_LINING_RANGE.0,
                super::clouds::SILVER_LINING_RANGE.1,
            );
        self.volumetric_clouds_base_scale = finite_or(self.volumetric_clouds_base_scale, 1.5)
            .clamp(
                super::clouds::BASE_SCALE_RANGE.0,
                super::clouds::BASE_SCALE_RANGE.1,
            );
        self.volumetric_clouds_detail_scale = finite_or(self.volumetric_clouds_detail_scale, 42.0)
            .clamp(
                super::clouds::DETAIL_SCALE_RANGE.0,
                super::clouds::DETAIL_SCALE_RANGE.1,
            );
        self.volumetric_clouds_detail_strength =
            finite_or(self.volumetric_clouds_detail_strength, 0.27).clamp(
                super::clouds::DETAIL_STRENGTH_RANGE.0,
                super::clouds::DETAIL_STRENGTH_RANGE.1,
            );
        self.volumetric_clouds_edge_softness =
            finite_or(self.volumetric_clouds_edge_softness, 0.10).clamp(
                super::clouds::EDGE_SOFTNESS_RANGE.0,
                super::clouds::EDGE_SOFTNESS_RANGE.1,
            );
        self.volumetric_clouds_bottom_softness =
            finite_or(self.volumetric_clouds_bottom_softness, 0.25).clamp(
                super::clouds::BOTTOM_SOFTNESS_RANGE.0,
                super::clouds::BOTTOM_SOFTNESS_RANGE.1,
            );
        self.volumetric_clouds_scattering_lerp =
            finite_or(self.volumetric_clouds_scattering_lerp, 0.50).clamp(
                super::clouds::SCATTERING_LERP_RANGE.0,
                super::clouds::SCATTERING_LERP_RANGE.1,
            );
        self.volumetric_clouds_puff_scale = finite_or(self.volumetric_clouds_puff_scale, 1.0)
            .clamp(
                super::clouds::PUFF_SCALE_RANGE.0,
                super::clouds::PUFF_SCALE_RANGE.1,
            );
        self.volumetric_clouds_fluff_factor = finite_or(self.volumetric_clouds_fluff_factor, 1.0)
            .clamp(
                super::clouds::FLUFF_FACTOR_RANGE.0,
                super::clouds::FLUFF_FACTOR_RANGE.1,
            );
        self.volumetric_clouds_definition = finite_or(self.volumetric_clouds_definition, 0.70)
            .clamp(
                super::clouds::DEFINITION_RANGE.0,
                super::clouds::DEFINITION_RANGE.1,
            );
        self.volumetric_clouds_sparsity = finite_or(self.volumetric_clouds_sparsity, 0.30).clamp(
            super::clouds::SPARSITY_RANGE.0,
            super::clouds::SPARSITY_RANGE.1,
        );
        self.volumetric_clouds_anvil_amount = finite_or(self.volumetric_clouds_anvil_amount, 0.40)
            .clamp(
                super::clouds::ANVIL_AMOUNT_RANGE.0,
                super::clouds::ANVIL_AMOUNT_RANGE.1,
            );
        self.volumetric_water_wave_height = finite_or(self.volumetric_water_wave_height, 0.75)
            .clamp(
                super::volumetric_water::WAVE_HEIGHT_RANGE.0,
                super::volumetric_water::WAVE_HEIGHT_RANGE.1,
            );
        self.volumetric_water_clarity = finite_or(self.volumetric_water_clarity, 1.0).clamp(
            super::volumetric_water::CLARITY_RANGE.0,
            super::volumetric_water::CLARITY_RANGE.1,
        );
        self.volumetric_water_caustics = finite_or(self.volumetric_water_caustics, 0.9).clamp(
            super::volumetric_water::CAUSTICS_RANGE.0,
            super::volumetric_water::CAUSTICS_RANGE.1,
        );
        self.volumetric_water_foam = finite_or(self.volumetric_water_foam, 0.85).clamp(
            super::volumetric_water::FOAM_RANGE.0,
            super::volumetric_water::FOAM_RANGE.1,
        );
        self.volumetric_water_interaction = finite_or(self.volumetric_water_interaction, 1.0)
            .clamp(
                super::volumetric_water::INTERACTION_RANGE.0,
                super::volumetric_water::INTERACTION_RANGE.1,
            );
        self.volumetric_water_sss = finite_or(self.volumetric_water_sss, 0.9).clamp(
            super::volumetric_water::SSS_RANGE.0,
            super::volumetric_water::SSS_RANGE.1,
        );
        self.volumetric_water_brightness = finite_or(self.volumetric_water_brightness, 0.78).clamp(
            super::volumetric_water::BRIGHTNESS_RANGE.0,
            super::volumetric_water::BRIGHTNESS_RANGE.1,
        );
        self.volumetric_water_blue_tint = finite_or(self.volumetric_water_blue_tint, 0.62).clamp(
            super::volumetric_water::BLUE_TINT_RANGE.0,
            super::volumetric_water::BLUE_TINT_RANGE.1,
        );
    }

    /// Canopy fog needs non-zero extinction and a positive integration distance.
    pub fn canopy_fog_active(&self) -> bool {
        self.canopy_fog_enabled
            && self.canopy_fog_density > 0.0
            && self.canopy_fog_distance > 0.0
            && self.canopy_fog_start_distance < self.canopy_fog_distance
    }

    /// God rays need both a non-zero medium and non-zero output intensity.
    pub fn godrays_active(&self) -> bool {
        self.godrays_enabled && self.godrays_intensity > 0.0 && self.godrays_medium_density > 0.0
    }

    /// Volumetric clouds need non-zero coverage and density.
    pub fn volumetric_clouds_active(&self) -> bool {
        self.volumetric_clouds_enabled
            && self.volumetric_clouds_coverage > 0.01
            && self.volumetric_clouds_density > 0.01
    }

    /// Volumetric interactable water is active whenever enabled in settings.
    pub fn volumetric_water_active(&self) -> bool {
        self.volumetric_water_enabled
    }

    pub fn volumetrics_active(&self) -> bool {
        self.canopy_fog_active()
            || self.godrays_active()
            || self.volumetric_clouds_active()
            || self.volumetric_water_active()
    }

    /// True when this configuration enables core ray effects or an effective
    /// volumetric effect inside Raywatcher.
    pub fn replaces_effects(&self) -> bool {
        self.mode.enabled() && (self.effects.count() > 0 || self.volumetrics_active())
    }
}

fn finite_or(value: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value
    } else {
        fallback
    }
}

/// What one frame's ray pass should do. Derived from [`Settings`] plus the
/// frame's resolution and the device's capabilities; the renderer consults only
/// this, never the settings, so a mid-frame settings change cannot make the
/// passes disagree about the extent or the sample count.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Plan {
    /// Trace rays at all.
    pub trace: bool,
    /// Half (or quarter) resolution ray grid, chosen so the ray pass fits the
    /// frame budget. The upscaler reconstructs to the render resolution, and the
    /// render resolution is already the upscaler's input extent.
    pub ray_scale: u32,
    pub samples: u32,
    pub bounces: u32,
    pub denoise_iterations: u32,
    pub effects: Effects,
    /// The reconstruction provider this frame will actually try. When the
    /// provider's SDK is missing the plan already says `Off`, so the renderer
    /// and the UI cannot disagree about which one produced the pixels.
    pub reconstruction: RayReconstruction,
    /// Ray grid size, in pixels.
    pub grid: (u32, u32),
    /// Render extent the rays are reconstructed into.
    pub render: (u32, u32),
    /// Explicit opt-in to replace raster lighting terms. `false` (default)
    /// keeps the full raster world render untouched and composites RT on top.
    pub replace_raster: bool,
    /// Shadow visibility modulation for the game's own `SceneLights` point
    /// lights (never adds light on top of raster). Enabled by default to retain
    /// the current effect; the setting can disable its per-light shadow work.
    pub point_light_shadows: bool,
    /// Single-term debug view (Phase 0); `DebugView::None` in normal play.
    pub debug_view: DebugView,
}

impl Plan {
    /// The plan for a disabled module: no targets, no passes.
    pub const OFF: Plan = Plan {
        trace: false,
        ray_scale: 1,
        samples: 1,
        bounces: 0,
        denoise_iterations: 0,
        effects: Effects {
            shadows: false,
            lighting: false,
            reflections: false,
            ambient_occlusion: false,
            global_illumination: false,
            contact_shadows: false,
            moonlit_night: false,
            twilight_sky: false,
        },
        reconstruction: RayReconstruction::Off,
        grid: (0, 0),
        render: (0, 0),
        replace_raster: false,
        point_light_shadows: false,
        debug_view: DebugView::None,
    };

    /// Original, quality-preserving Software grid: half resolution at 1080p.
    pub const SOFTWARE_GRID_BUDGET: u64 = 960 * 540;
    /// Original Hardware grid: full render resolution. Adaptive samples and
    /// denoising retain their original high-quality settings independently.
    pub const HARDWARE_GRID_BUDGET: u64 = 1920 * 1080;

    /// Decide one frame.
    ///
    /// * `mode`/`settings` come from the module's settings.
    /// * `render` is the extent the world is drawn at — with any upscaler
    ///   running this is the upscaler's *input* extent, so the ray image is
    ///   reconstructed by that upscaler exactly like the raster image would be.
    /// * `hardware_rays` says whether the adapter really exposes ray queries.
    /// * `reconstruction_available` is the provider's own gate (SDK present and
    ///   platform supported); a provider that cannot run is never planned.
    pub fn decide(
        settings: &Settings,
        render: (u32, u32),
        hardware_rays: bool,
        reconstruction_available: impl Fn(RayReconstruction) -> bool,
    ) -> Plan {
        // Every Raywatcher layer, including canopy fog and independent god
        // rays, requires the selected Software/Hardware mode. Mode Off must
        // leave the renderer completely untouched.
        if !settings.mode.enabled() {
            return Plan::OFF;
        }
        let core_effects = settings.effects;
        let has_core_effects = core_effects.count() > 0;
        let has_volumetrics = settings.volumetrics_active();
        if !has_core_effects && !has_volumetrics {
            return Plan::OFF;
        }
        if settings.mode == RayTracingMode::Hardware && !hardware_rays {
            return Plan::OFF;
        }
        let render = (render.0.max(1), render.1.max(1));
        let budget = if !has_core_effects {
            Self::SOFTWARE_GRID_BUDGET
        } else {
            match settings.mode {
                RayTracingMode::Hardware => Self::HARDWARE_GRID_BUDGET,
                _ => Self::SOFTWARE_GRID_BUDGET,
            }
        };
        let ray_scale = grid_scale(render, budget, settings.samples);
        let mut reconstruction = if !has_core_effects {
            RayReconstruction::Off
        } else {
            settings.reconstruction
        };
        if reconstruction != RayReconstruction::Off && !reconstruction_available(reconstruction) {
            reconstruction = RayReconstruction::Off;
        }
        Plan {
            trace: true,
            ray_scale,
            samples: settings.samples,
            bounces: settings.bounces,
            denoise_iterations: settings.denoise_iterations,
            effects: core_effects,
            reconstruction,
            grid: ((render.0 / ray_scale).max(1), (render.1 / ray_scale).max(1)),
            render,
            replace_raster: has_core_effects && settings.replace_raster,
            point_light_shadows: settings.point_light_shadows,
            debug_view: settings.debug_view,
        }
    }
}

/// Smallest `1 / 2^k` downsample of `render` whose pixel count times `samples`
/// stays inside `budget`. Never upsamples: the result is `>= 1`.
///
/// The cost is non-increasing in `k`, so the first scale that fits is also the
/// finest one that fits. When even the coarsest grid is still over budget (a
/// pathological budget, never the shipped constants) the coarsest legal scale is
/// returned so the caller still allocates something.
/// Hardware transport can skip the CPU BVH only when no volumetric layer
/// needs the shared compute visibility maps, or when DXR has already failed
/// and Software fallback must rebuild that BVH.
pub fn should_skip_cpu_bvh_for_hardware(
    hardware_mode: bool,
    hardware_failed: bool,
    volumetrics_active: bool,
) -> bool {
    hardware_mode && !hardware_failed && !volumetrics_active
}

pub fn grid_scale(render: (u32, u32), budget: u64, samples: u32) -> u32 {
    let samples = samples.max(1) as u64;
    let cost = |scale: u32| {
        let w = (render.0 / scale).max(1) as u64;
        let h = (render.1 / scale).max(1) as u64;
        w * h * samples
    };
    // Eight halvings cover any real extent; the loop is bounded so a zero
    // extent cannot spin.
    let mut scale = 1u32;
    for _ in 0..8 {
        if cost(scale) <= budget {
            return scale;
        }
        scale *= 2;
    }
    scale
}

/// Which reconstruction providers the build and platform can reach. Split out
/// from the plan so the UI can explain each disabled row, and so the tests can
/// pin the gate without a device.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Availability {
    pub dlss_rr: bool,
    pub fsr_rr: bool,
}

impl Availability {
    pub const NONE: Availability = Availability {
        dlss_rr: false,
        fsr_rr: false,
    };

    pub fn get(self, provider: RayReconstruction) -> bool {
        match provider {
            RayReconstruction::Off => true,
            RayReconstruction::DlssRayReconstruction => self.dlss_rr,
            RayReconstruction::FsrRayRegeneration => self.fsr_rr,
        }
    }

    pub fn any(self) -> bool {
        self.dlss_rr || self.fsr_rr
    }

    /// Why a provider is unavailable, for the module's status line. `None` means
    /// it is available.
    pub fn reason(self, provider: RayReconstruction) -> Option<&'static str> {
        if self.get(provider) {
            return None;
        }
        match provider {
            RayReconstruction::Off => None,
            RayReconstruction::DlssRayReconstruction => {
                Some("needs Windows + DX12, an RTX GPU and nvngx_dlssd.dll in the SDK folder")
            }
            RayReconstruction::FsrRayRegeneration => {
                Some("needs Windows + DX12 and amd_fidelityfx_denoiser_dx12.dll in the SDK folder")
            }
        }
    }

    /// One-line summary for the tab.
    pub fn summary(self) -> String {
        if self.any() {
            let mut parts = Vec::new();
            if self.dlss_rr {
                parts.push("DLSS RR");
            }
            if self.fsr_rr {
                parts.push("FSR RR");
            }
            format!("Ray reconstruction available: {}", parts.join(", "))
        } else {
            "Ray reconstruction unavailable on this platform; the Raywatcher denoiser runs instead"
                .to_string()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> Settings {
        Settings::default()
    }

    #[test]
    fn off_mode_disables_all_raywatcher_volumetrics() {
        let mut s = settings();
        s.mode = RayTracingMode::Off;
        s.effects = Effects::NONE;
        s.canopy_fog_enabled = true;
        s.godrays_enabled = true;
        assert!(s.volumetrics_active());
        assert_eq!(
            Plan::decide(&s, (1920, 1080), true, |_| true),
            Plan::OFF,
            "Mode Off must disable even checked volumetric effects"
        );
    }

    #[test]
    fn every_enabled_effect_replaces_its_raster_counterpart() {
        let mut s = settings();
        s.mode = RayTracingMode::Software;
        // With every effect off there is nothing to replace, so the renderer
        // keeps the raster world: that is the guard against a module that turns
        // the raster effects off and then draws nothing.
        s.effects = Effects {
            shadows: false,
            lighting: false,
            reflections: false,
            ambient_occlusion: false,
            global_illumination: false,
            contact_shadows: false,
            moonlit_night: false,
            twilight_sky: false,
        };
        s.godrays_enabled = false;
        assert!(!s.replaces_effects());
        assert_eq!(
            Plan::decide(&s, (1280, 720), false, |_| true),
            Plan::OFF,
            "no enabled effect must not disable the raster path"
        );
        for enable in 0..5 {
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
            match enable {
                0 => e.shadows = true,
                1 => e.lighting = true,
                2 => e.reflections = true,
                3 => e.ambient_occlusion = true,
                _ => e.global_illumination = true,
            }
            s.effects = e;
            assert!(s.replaces_effects(), "effect {enable} must replace");
            let plan = Plan::decide(&s, (1280, 720), false, |_| true);
            assert!(plan.trace);
            assert_eq!(plan.effects.count(), 1);
        }
    }

    #[test]
    fn zero_strength_volumetrics_do_not_schedule_empty_work() {
        let mut s = settings();
        s.mode = RayTracingMode::Software;
        s.effects = Effects::NONE;
        s.canopy_fog_enabled = true;
        s.canopy_fog_density = 0.0;
        s.canopy_fog_distance = 0.0;
        s.godrays_enabled = true;
        s.godrays_intensity = 0.0;
        assert!(!s.volumetrics_active());
        assert!(!s.replaces_effects());
        assert_eq!(Plan::decide(&s, (1920, 1080), false, |_| true), Plan::OFF);
        s.godrays_enabled = false;
        s.canopy_fog_density = 1.0;
        assert!(
            !s.canopy_fog_active(),
            "zero fog distance cannot produce fog"
        );
        s.canopy_fog_distance = 1024.0;
        s.canopy_fog_start_distance = 1024.0;
        assert!(
            !s.canopy_fog_active(),
            "fog start at the far limit leaves no integration range"
        );
        s.canopy_fog_start_distance = 0.0;
        assert!(s.canopy_fog_active());
        s.godrays_enabled = true;
        s.godrays_intensity = 1.0;
        assert!(s.godrays_active());
        assert!(s.volumetrics_active());
    }

    #[test]
    fn godrays_are_enabled_by_default_but_still_obey_the_raywatcher_mode() {
        let mut s = Settings::default();
        assert!(s.godrays_enabled);
        assert!(s.godrays_active());
        assert!(!s.replaces_effects(), "Ray Tracing Mode defaults to Off");
        s.mode = RayTracingMode::Software;
        assert!(
            s.replaces_effects(),
            "the default god-ray layer is schedulable when Raywatcher is enabled"
        );
    }

    #[test]
    fn disabled_volumetrics_do_not_run_when_raywatcher_mode_is_off() {
        let mut s = settings();
        s.mode = RayTracingMode::Off;
        s.effects = Effects::NONE;
        s.canopy_fog_enabled = false;
        s.godrays_enabled = false;
        assert!(!s.replaces_effects());
        assert!(!s.volumetrics_active());
        assert_eq!(Plan::decide(&s, (1920, 1080), false, |_| true), Plan::OFF);
    }

    #[test]
    fn volumetrics_run_inside_software_raywatcher_without_core_effects() {
        let mut s = settings();
        s.mode = RayTracingMode::Software;
        s.effects = Effects::NONE;
        s.canopy_fog_enabled = true;
        s.godrays_enabled = true;
        assert!(s.replaces_effects());
        let plan = Plan::decide(&s, (1920, 1080), false, |_| true);
        assert!(plan.trace);
        assert_eq!(plan.effects.count(), 0);
        assert_eq!(plan.ray_scale, 2);
        assert!(!plan.replace_raster);
        assert_eq!(plan.reconstruction, RayReconstruction::Off);
    }

    #[test]
    fn hardware_volumetrics_require_hardware_ray_queries() {
        let mut s = settings();
        s.mode = RayTracingMode::Hardware;
        s.effects = Effects::NONE;
        s.canopy_fog_enabled = true;
        s.godrays_enabled = true;
        assert_eq!(Plan::decide(&s, (1920, 1080), false, |_| true), Plan::OFF);
        assert!(Plan::decide(&s, (1920, 1080), true, |_| true).trace);
    }

    #[test]
    fn hardware_without_ray_queries_is_never_planned() {
        let mut s = settings();
        s.mode = RayTracingMode::Hardware;
        assert_eq!(Plan::decide(&s, (1920, 1080), false, |_| true), Plan::OFF);
        s.mode = RayTracingMode::Software;
        assert!(Plan::decide(&s, (1920, 1080), false, |_| true).trace);
    }

    #[test]
    fn point_light_shadow_setting_is_respected_by_the_frame_plan() {
        let mut s = settings();
        s.mode = RayTracingMode::Software;
        s.point_light_shadows = false;
        let plan = Plan::decide(&s, (1920, 1080), false, |_| true);
        assert!(!plan.point_light_shadows);
        s.point_light_shadows = true;
        let plan = Plan::decide(&s, (1920, 1080), false, |_| true);
        assert!(plan.point_light_shadows);
    }

    #[test]
    fn software_defaults_to_half_resolution_and_hardware_to_full_resolution() {
        let mut s = settings();
        s.mode = RayTracingMode::Software;
        let plan = Plan::decide(&s, (1920, 1080), false, |_| true);
        assert_eq!(plan.ray_scale, 2, "Software traces 960x540 at 1080p");
        assert_eq!(plan.grid, (960, 540));
        s.mode = RayTracingMode::Hardware;
        let plan = Plan::decide(&s, (1920, 1080), true, |_| true);
        assert_eq!(plan.ray_scale, 1, "Hardware traces full 1080p");
        assert_eq!(plan.grid, (1920, 1080));
    }

    #[test]
    fn hardware_keeps_cpu_bvh_for_shared_volumetric_visibility() {
        assert!(!should_skip_cpu_bvh_for_hardware(true, false, true));
        assert!(should_skip_cpu_bvh_for_hardware(true, false, false));
        assert!(!should_skip_cpu_bvh_for_hardware(true, true, false));
        assert!(!should_skip_cpu_bvh_for_hardware(false, false, false));
    }

    #[test]
    fn more_samples_trade_resolution_for_noise() {
        let mut s = settings();
        s.mode = RayTracingMode::Software;
        s.samples = 4;
        let plan = Plan::decide(&s, (1920, 1080), false, |_| true);
        // The budget counts samples *and* pixels, so four samples trade
        // another factor of four in grid area for the same frame budget.
        assert_eq!(plan.ray_scale, 4);
        assert_eq!(plan.grid, (480, 270));
        // The same extent at one sample uses the half-rate software grid.
        s.samples = 1;
        let plan = Plan::decide(&s, (1920, 1080), false, |_| true);
        assert_eq!(plan.ray_scale, 2);
        assert_eq!(plan.grid, (960, 540));
        // The scale only moves in one direction per axis: more samples never buy
        // a finer grid, a bigger budget never buys a coarser one.
        for budget in [64_000u64, 120_000, 300_000, 518_400, 2_073_600] {
            for samples in SAMPLES_RANGE.0..=SAMPLES_RANGE.1 {
                assert!(grid_scale((1920, 1080), budget, samples) >= 1);
                if samples > 1 {
                    assert!(
                        grid_scale((1920, 1080), budget, samples)
                            >= grid_scale((1920, 1080), budget, 1),
                        "budget {budget} samples {samples}"
                    );
                }
            }
        }
        assert!(
            grid_scale((1920, 1080), 2_073_600, 1) < grid_scale((1920, 1080), 64_000, 1),
            "a bigger budget must not halve more"
        );
    }

    #[test]
    fn the_ray_grid_never_upsamples_or_collapses() {
        // A budget that cannot be met still yields a legal, coarse scale rather
        // than zero — the caller then allocates the smallest grid it can.
        assert_eq!(grid_scale((1920, 1080), 0, 1), 256);
        assert_eq!(grid_scale((64, 32), Plan::HARDWARE_GRID_BUDGET, 1), 1);
        assert_eq!(grid_scale((1, 1), Plan::SOFTWARE_GRID_BUDGET, 4), 1);
        // Non-square and degenerate extents keep at least one pixel per axis.
        for extent in [(2560, 1), (1, 4096), (3, 3), (0, 0)] {
            let scale = grid_scale(extent, Plan::SOFTWARE_GRID_BUDGET, 1);
            assert!((extent.0 / scale).max(1) >= 1);
            assert!((extent.1 / scale).max(1) >= 1);
        }
    }

    #[test]
    fn a_provider_that_cannot_run_is_never_planned() {
        let mut s = settings();
        s.mode = RayTracingMode::Software;
        s.reconstruction = RayReconstruction::DlssRayReconstruction;
        let denied = Plan::decide(&s, (1920, 1080), false, |_| false);
        assert_eq!(denied.reconstruction, RayReconstruction::Off);
        let allowed = Plan::decide(&s, (1920, 1080), false, |p| {
            p == RayReconstruction::DlssRayReconstruction
        });
        assert_eq!(
            allowed.reconstruction,
            RayReconstruction::DlssRayReconstruction
        );
    }

    #[test]
    fn both_reconstruction_providers_are_selectable_and_have_their_own_sdk() {
        assert_eq!(RayReconstruction::ALL.len(), 3);
        assert_eq!(
            RayReconstruction::DlssRayReconstruction.sdk_file(),
            Some("nvngx_dlssd.dll")
        );
        assert_eq!(
            RayReconstruction::FsrRayRegeneration.sdk_file(),
            Some("amd_fidelityfx_denoiser_dx12.dll")
        );
        assert_eq!(RayReconstruction::Off.sdk_file(), None);
        // Both are distinct rows with distinct tokens, so the settings file
        // round-trips them.
        let tokens: Vec<_> = RayReconstruction::ALL.iter().map(|r| r.token()).collect();
        let mut unique = tokens.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(tokens.len(), unique.len());
        for row in RayReconstruction::ALL {
            assert_eq!(RayReconstruction::parse(row.token()), Some(row));
        }
    }

    #[test]
    fn modes_and_providers_round_trip_through_their_tokens() {
        for mode in RayTracingMode::ALL {
            assert_eq!(RayTracingMode::parse(mode.token()), Some(mode));
        }
        // Unknown spellings keep the default instead of guessing.
        assert_eq!(RayTracingMode::parse("nonsense"), None);
        assert_eq!(RayReconstruction::parse("nonsense"), None);
        assert!(RayTracingMode::Hardware.enabled());
        assert!(!RayTracingMode::Off.enabled());
    }

    #[test]
    fn settings_from_a_file_are_clamped_into_range() {
        let mut s = Settings::default();
        s.bounces = 99;
        s.samples = 0;
        s.denoise_iterations = 0;
        s.sun_radius_degrees = f32::NAN;
        s.ray_length = f32::INFINITY;
        s.ambient_strength = -4.;
        s.bounce_strength = 9.;
        s.reflection_roughness_cutoff = 7.;
        s.sanitise();
        assert_eq!(s.bounces, BOUNCES_RANGE.1);
        assert_eq!(s.samples, SAMPLES_RANGE.0);
        assert_eq!(s.denoise_iterations, DENOISE_RANGE.0);
        assert_eq!(s.sun_radius_degrees, 0.6);
        assert_eq!(s.ray_length, DEFAULT_RAY_LENGTH);
        assert_eq!(s.ambient_strength, 0.);
        assert_eq!(s.bounce_strength, 2.);
        assert_eq!(s.reflection_roughness_cutoff, 1.);
    }

    #[test]
    fn availability_explains_every_disabled_row() {
        let none = Availability::NONE;
        assert!(!none.any());
        assert!(none.get(RayReconstruction::Off));
        assert!(none
            .reason(RayReconstruction::DlssRayReconstruction)
            .is_some());
        assert!(none.reason(RayReconstruction::FsrRayRegeneration).is_some());
        let all = Availability {
            dlss_rr: true,
            fsr_rr: true,
        };
        assert!(all.any());
        assert!(all
            .reason(RayReconstruction::DlssRayReconstruction)
            .is_none());
        assert!(all.reason(RayReconstruction::FsrRayRegeneration).is_none());
        assert!(all.summary().contains("DLSS RR"));
    }

    #[test]
    fn the_plan_carries_the_render_extent_the_upscaler_uses() {
        let mut s = settings();
        s.mode = RayTracingMode::Hardware;
        // The caller passes the upscaler's *input* extent here; the plan echoes
        // it unchanged so the ray image is reconstructed by that upscaler.
        let plan = Plan::decide(&s, (1280, 720), true, |_| true);
        assert_eq!(plan.render, (1280, 720));
        assert_eq!(plan.grid, (1280, 720));
        // A degenerate extent still produces a one-pixel plan instead of a
        // zero-sized texture.
        let plan = Plan::decide(&s, (0, 0), true, |_| true);
        assert_eq!(plan.render, (1, 1));
        assert_eq!(plan.grid, (1, 1));
    }
}
