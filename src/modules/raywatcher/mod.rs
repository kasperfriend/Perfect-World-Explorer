//! Raywatcher: real ray-traced lighting for the world, in place of the raster
//! effects, with the upscaler still reconstructing the final image.
//!
//! # What it owns
//!
//! When the module is on, the ray pass *replaces* the effects it covers rather
//! than adding to them: the raster sun term, the sky ambient, the reflection
//! submissions and the fog occlusion term are switched off through
//! [`frame::RasterOverrides`], and the ray-traced versions are drawn instead.
//! Turning an effect off in the tab therefore removes both the rays and the
//! darkening — there is never a state where the world is half raster and half
//! ray traced.
//!
//! # The upscaler contract
//!
//! The ray image is produced at the *render* extent — the upscaler's input —
//! and fed to it exactly as the raster image would be, with the same motion
//! vectors and the same depth. So:
//!
//! * upscaling is never disabled while Raywatcher runs; the ray image is what
//!   gets upscaled,
//! * frame generation keeps working, because it consumes the upscaler's output
//!   and Raywatcher never touches that stage,
//! * and Ray Reconstruction, when selected, replaces the in-house denoiser's
//!   output on its way into that same upscaler.
//!
//! # Software or Hardware
//!
//! Both modes run the same shader and write the same G-buffer. `Software` builds
//! the BVH on the CPU (see [`bvh`]) and uploads it; `Hardware` is the same tree
//! in a Vulkan ray-query acceleration structure when the adapter exposes one.
//! A device without ray queries keeps the module on `Software` rather than
//! silently drawing nothing, and the tab says so.

pub mod bvh;
pub mod canopy;
pub mod clouds;
pub mod denoise;
pub mod dxr;
pub mod frame;
pub mod godrays;
pub mod harvest;
pub mod light_visibility;
pub mod plan;
pub mod shade;
pub mod volumetric_water;

#[cfg(not(target_arch = "wasm32"))]
pub(super) mod shader_cache;
pub(crate) use shader_cache::{pipeline_cache, save_pipeline_cache};

#[cfg(not(target_arch = "wasm32"))]
pub mod gpu;
#[cfg(not(target_arch = "wasm32"))]
pub mod reconstruct;

pub use plan::{
    Availability, DebugView, Effects, Plan, RayReconstruction, RayTracingMode, Settings,
    BOUNCES_RANGE, DENOISE_RANGE, SAMPLES_RANGE,
};

use std::path::{Path, PathBuf};

/// The module's persisted section name in `settings.ini`.
pub const SECTION: &str = "raywatcher";

/// Everything the host needs to know about the module this frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Status {
    /// Whether the ray pass replaces any raster effect this frame.
    pub active: bool,
    /// The plan the renderer must use.
    pub plan: Plan,
    /// What to switch off in the raster path.
    pub overrides: frame::RasterOverrides,
    /// One line for the tab: mode, grid, reconstruction and the effects that
    /// are being replaced.
    pub summary: String,
    /// Why the module is not doing what the settings ask, when it is not.
    pub note: Option<String>,
}

impl Status {
    pub fn inactive(note: Option<String>) -> Self {
        Self {
            active: false,
            plan: Plan::OFF,
            overrides: frame::RasterOverrides::NONE,
            summary: "off".to_string(),
            note,
        }
    }
}

/// The module's own state. Settings are the only thing that survives a restart;
/// everything else is derived.
pub struct Raywatcher {
    settings: Settings,
    availability: Availability,
    /// Sampled adapter capability. `None` until the device is queried.
    hardware_rays: bool,
    /// The SDK folder the reconstruction providers load from, resolved once.
    sdk_dir: PathBuf,
    /// Frame index, used for the temporal sequence and the history reset.
    frame: u32,
    /// Set when the previous frame was reset; the next `status` clears it.
    pending_reset: bool,
    /// Why hardware rays are unavailable, for the tab.
    hardware_note: Option<String>,
    /// True while the one-time DXR capability probe is running off-thread.
    hardware_probing: bool,
    /// True while the background worker thread is rebuilding the BVH.
    scene_building: bool,
    /// True while Raywatcher's GPU pipelines or DXR acceleration structures initialize off-thread.
    hardware_initializing: bool,
    /// Last first-use GPU setup error, shown in the Raywatcher settings tab.
    gpu_init_error: Option<String>,
    /// Current background initialization stage, with a coarse user-facing progress estimate.
    init_progress: Option<(f32, String)>,
    /// Optional note when `PW_UPSCALER_SDK_DIR` lacked `nvngx_dlssd.dll` and fell back to `<exe>/sdk`.
    sdk_fallback_note: Option<String>,
    /// Last runtime NGX DLSS Ray Reconstruction error reported by the GPU runner.
    dlss_rr_error: Option<String>,
    /// The last frame's status, so the UI can show what the renderer did
    /// rather than what it was asked to do.
    last: Status,
}

impl Default for Raywatcher {
    fn default() -> Self {
        Self {
            settings: Settings::default(),
            availability: Availability::NONE,
            hardware_rays: false,
            sdk_dir: PathBuf::new(),
            frame: 0,
            pending_reset: true,
            hardware_note: None,
            hardware_probing: false,
            scene_building: false,
            hardware_initializing: false,
            gpu_init_error: None,
            init_progress: None,
            sdk_fallback_note: None,
            dlss_rr_error: None,
            last: Status::inactive(None),
        }
    }
}

impl Raywatcher {
    /// Create the module, resolving the SDK folder the same way the upscalers
    /// do: the setting if present, then `PW_UPSCALER_SDK_DIR`, then `<exe>/sdk`.
    pub fn new(exe_dir: &Path) -> Self {
        let mut this = Self::default();
        let (sdk_dir, fallback_note) = resolve_sdk_dir_with_note(&this.settings.sdk_dir, exe_dir);
        this.sdk_dir = sdk_dir;
        this.sdk_fallback_note = fallback_note;
        let dlss_present = this.sdk_dir.join("nvngx_dlssd.dll").is_file();
        eprintln!(
            "[Raywatcher] resolved SDK folder: {} (nvngx_dlssd.dll: {})",
            this.sdk_dir.display(),
            if dlss_present { "present" } else { "missing" },
        );
        if let Some(note) = &this.sdk_fallback_note {
            eprintln!("[Raywatcher] {note}");
        }
        this
    }

    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    pub fn set_settings(&mut self, settings: Settings) {
        if settings.mode != self.settings.mode
            || settings.reconstruction != self.settings.reconstruction
            || settings.samples != self.settings.samples
            || settings.replace_raster != self.settings.replace_raster
            || settings.point_light_shadows != self.settings.point_light_shadows
            || settings.debug_view != self.settings.debug_view
            || settings.canopy_fog_enabled != self.settings.canopy_fog_enabled
            || settings.canopy_sun_quality != self.settings.canopy_sun_quality
            || settings.canopy_moon_shafts != self.settings.canopy_moon_shafts
            || settings.canopy_resolution_scale != self.settings.canopy_resolution_scale
            || settings.canopy_fog_density != self.settings.canopy_fog_density
            || settings.canopy_fog_top_height != self.settings.canopy_fog_top_height
            || settings.canopy_fog_distance != self.settings.canopy_fog_distance
            || settings.canopy_fog_start_distance != self.settings.canopy_fog_start_distance
            || settings.canopy_fog_lowland != self.settings.canopy_fog_lowland
            || settings.canopy_fog_haze != self.settings.canopy_fog_haze
            || settings.canopy_fog_pockets != self.settings.canopy_fog_pockets
            || settings.canopy_shaft_strength != self.settings.canopy_shaft_strength
            || settings.godrays_enabled != self.settings.godrays_enabled
            || settings.godrays_intensity != self.settings.godrays_intensity
            || settings.godrays_medium_density != self.settings.godrays_medium_density
            || settings.godrays_medium_height != self.settings.godrays_medium_height
            || settings.godrays_max_distance != self.settings.godrays_max_distance
            || settings.godrays_quality != self.settings.godrays_quality
            || settings.godrays_moon_enabled != self.settings.godrays_moon_enabled
            || settings.volumetric_clouds_enabled != self.settings.volumetric_clouds_enabled
            || settings.volumetric_clouds_quality != self.settings.volumetric_clouds_quality
            || settings.volumetric_clouds_style != self.settings.volumetric_clouds_style
            || settings.volumetric_clouds_coverage != self.settings.volumetric_clouds_coverage
            || settings.volumetric_clouds_density != self.settings.volumetric_clouds_density
            || settings.volumetric_clouds_altitude != self.settings.volumetric_clouds_altitude
            || settings.volumetric_clouds_thickness != self.settings.volumetric_clouds_thickness
            || settings.volumetric_clouds_wind_speed != self.settings.volumetric_clouds_wind_speed
            || settings.volumetric_clouds_silver_lining
                != self.settings.volumetric_clouds_silver_lining
            || settings.volumetric_water_enabled != self.settings.volumetric_water_enabled
            || settings.volumetric_water_quality != self.settings.volumetric_water_quality
        {
            self.pending_reset = true;
        }
        self.settings = settings;
        self.settings.sanitise();
    }

    pub fn availability(&self) -> Availability {
        self.availability
    }

    pub fn hardware_available(&self) -> bool {
        self.hardware_rays
    }

    /// Update whether the background ray-scene worker is currently rebuilding.
    pub fn set_scene_building(&mut self, building: bool) {
        self.scene_building = building;
    }

    pub fn set_hardware_initializing(&mut self, initializing: bool) {
        self.hardware_initializing = initializing;
    }

    pub fn set_gpu_init_error(&mut self, error: Option<String>) {
        let has_error = error.is_some();
        self.gpu_init_error = error;
        if has_error {
            self.init_progress = None;
        }
    }

    /// Update the visible initialization stage. Progress is a phase estimate,
    /// not a measured percentage; it helps distinguish pipeline, scene and DXR work.
    pub fn set_init_progress(&mut self, progress: Option<(f32, String)>) {
        // A completed initialization has no remaining work to display.
        self.init_progress = progress
            .filter(|(fraction, _)| *fraction < 1.0)
            .map(|(fraction, label)| (fraction.clamp(0.0, 1.0), label));
    }

    /// Record or clear the runtime DLSS Ray Reconstruction failure diagnostic
    /// so the tab can display it in red under the reconstruction selector.
    pub fn set_dlss_rr_error(&mut self, error: Option<String>) {
        self.dlss_rr_error = error;
    }

    pub fn hardware_note(&self) -> Option<&str> {
        self.hardware_note.as_deref()
    }

    /// Sample the adapter once the device exists.
    ///
    /// `ray_queries` is the feature bit the adapter advertises,
    /// `sdk_present` says which reconstruction DLLs were found in
    /// [`Self::sdk_dir`]. Keeping both as arguments (rather than reading them
    /// here) is what makes the whole decision surface testable without a GPU.
    pub fn set_hardware_note(&mut self, note: Option<String>) {
        self.hardware_note = note;
    }

    pub fn set_hardware_probing(&mut self, probing: bool) {
        self.hardware_probing = probing;
    }

    pub fn configure(&mut self, ray_queries: bool, sdk_present: (bool, bool)) {
        let next_avail = Availability {
            dlss_rr: sdk_present.0,
            fsr_rr: sdk_present.1,
        };
        let changed = self.hardware_rays != ray_queries || self.availability != next_avail;
        self.hardware_rays = ray_queries;
        self.hardware_note = if ray_queries {
            None
        } else {
            Some("this adapter does not expose DXR 1.1 hardware ray tracing; Software mode runs instead".into())
        };
        self.availability = next_avail;
        // A provider that is no longer available cannot stay selected: that
        // would leave the tab claiming DLSS RR while the denoiser ran.
        if !self.availability.get(self.settings.reconstruction) {
            self.settings.reconstruction = RayReconstruction::Off;
        }
        // Hardware mode without the feature is not a mode at all.
        if self.settings.mode == RayTracingMode::Hardware && !ray_queries {
            self.settings.mode = RayTracingMode::Software;
        }
        if changed {
            self.pending_reset = true;
        }
    }

    /// The mode the renderer should actually use: `Hardware` degrades to
    /// `Software` when the adapter cannot do ray queries.
    pub fn effective_mode(&self) -> RayTracingMode {
        match self.settings.mode {
            RayTracingMode::Hardware if !self.hardware_rays => RayTracingMode::Software,
            other => other,
        }
    }

    /// Whether a temporal Raywatcher reconstruction provider is actually
    /// planned for this module's current mode/effect selection. This does not
    /// change the world render extent; it only informs mip selection.
    pub fn temporal_reconstruction_active(&self) -> bool {
        self.effective_mode().enabled()
            && self.settings.effects.count() > 0
            && self.settings.reconstruction != RayReconstruction::Off
    }

    /// Forget the history (the host calls this on a camera jump).
    pub fn reset_history(&mut self) {
        self.pending_reset = true;
    }

    /// Whether the renderer must clear the temporal history this frame.
    pub fn take_history_reset(&mut self) -> bool {
        let reset = self.pending_reset;
        self.pending_reset = false;
        reset
    }

    /// Advance the frame counter. Called once per rendered frame.
    /// Toggle the dynamic RT Camera Light on/off (bound to the `L` hotkey).
    pub fn toggle_camera_light(&mut self) -> bool {
        self.settings.camera_light_enabled = !self.settings.camera_light_enabled;
        self.settings.camera_light_enabled
    }

    pub fn next_frame(&mut self) {
        self.frame = self.frame.wrapping_add(1);
    }

    pub fn frame_index(&self) -> u32 {
        self.frame
    }

    pub fn sdk_dir(&self) -> &Path {
        &self.sdk_dir
    }

    /// Sync the host's configured upscaler SDK directory (same folder DLSS/FSR/XeSS
    /// use) into Raywatcher so `nvngx_dlssd.dll` is found whenever it sits in the
    /// upscaler SDK folder, `PW_UPSCALER_SDK_DIR`, `<exe>/sdk`, or beside the exe.
    pub fn sync_sdk_dir(&mut self, upscale_sdk_dir: impl AsRef<Path>) {
        let upscale_sdk_dir = upscale_sdk_dir.as_ref();
        if !self.settings.sdk_dir.trim().is_empty() {
            return;
        }
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf))
            .unwrap_or_else(|| upscale_sdk_dir.to_path_buf());
        let (resolved, note) = resolve_sdk_dir_candidates(upscale_sdk_dir, &exe_dir);
        if resolved != self.sdk_dir {
            let dlss_present = resolved.join("nvngx_dlssd.dll").is_file();
            eprintln!(
                "[Raywatcher] synced SDK folder: {} (nvngx_dlssd.dll: {})",
                resolved.display(),
                if dlss_present { "present" } else { "missing" },
            );
            self.sdk_dir = resolved;
            self.sdk_fallback_note = note;
        }
    }

    /// The plan for this frame, given the extent the world is rendered at.
    ///
    /// This is the only place a [`Plan`] is created, so the renderer, the
    /// pass and the tab cannot disagree about what is happening.
    pub fn plan(&self, render_extent: (u32, u32), _history_valid: bool) -> Plan {
        let mode = self.effective_mode();
        let mut effective = self.settings.clone();
        effective.mode = mode;
        let availability = self.availability;
        // `history_valid` deliberately does not change the plan: a frame with
        // no history still traces at the same extent and the same sample count,
        // it just starts the accumulator over. That is expressed in the frame
        // parameters (`history_valid`), not by changing what the plan asks for,
        // so switching a provider on or off never also moves the render
        // extent underneath the upscaler.
        Plan::decide(&effective, render_extent, self.hardware_rays, |provider| {
            availability.get(provider)
        })
    }

    /// Build this frame's status and remember it for the tab.
    pub fn status(&mut self, render_extent: (u32, u32), history_valid: bool) -> Status {
        let plan = self.plan(render_extent, history_valid);
        let overrides = frame::RasterOverrides::for_plan(&plan);
        let note = if !self.settings.mode.enabled() {
            None
        } else if !plan.trace {
            Some(
                "Raywatcher is on but no effect can produce output, so the raster world is drawn unchanged."
                    .to_string(),
            )
        } else if self.scene_building {
            Some("updating ray scene in background...".to_string())
        } else if plan.effects.count() < self.settings.effects.count() {
            Some("Some effects could not be planned this frame.".to_string())
        } else {
            None
        };
        let summary = if plan.trace && plan.effects.count() == 0 {
            let mut layers = Vec::new();
            if self.settings.canopy_fog_active() {
                let scale = self.settings.canopy_resolution_scale.max(1);
                layers.push(format!(
                    "canopy fog {}x{}",
                    plan.render.0.div_ceil(scale),
                    plan.render.1.div_ceil(scale),
                ));
            }
            if self.settings.godrays_active() {
                let (width, height) =
                    godrays::resolution_extent(plan.render, self.settings.godrays_quality);
                layers.push(format!("god rays {width}x{height}"));
            }
            if self.settings.volumetric_clouds_active() {
                let (width, height) =
                    clouds::resolution_extent(plan.render, self.settings.volumetric_clouds_quality);
                layers.push(format!("clouds {width}x{height}"));
            }
            if self.settings.volumetric_water_active() {
                let (width, height) = volumetric_water::resolution_extent(
                    plan.render,
                    self.settings.volumetric_water_quality,
                );
                layers.push(format!("water {width}x{height}"));
            }
            format!("{} | {}", self.effective_mode().label(), layers.join(" + "))
        } else if plan.trace {
            let mut volumetric = Vec::new();
            if self.settings.canopy_fog_active() {
                volumetric.push("canopy fog");
            }
            if self.settings.godrays_active() {
                volumetric.push("god rays");
            }
            if self.settings.volumetric_clouds_active() {
                volumetric.push("clouds");
            }
            if self.settings.volumetric_water_active() {
                volumetric.push("water");
            }
            let suffix = if volumetric.is_empty() {
                String::new()
            } else {
                format!(" | {}", volumetric.join(" + "))
            };
            format!(
                "{} | {}x{} rays | {} bounce{} | {}{}",
                self.effective_mode().label(),
                plan.grid.0,
                plan.grid.1,
                plan.bounces,
                if plan.bounces == 1 { "" } else { "s" },
                plan.reconstruction.label(),
                suffix,
            )
        } else if self.settings.mode.enabled() {
            "on, nothing replaced".to_string()
        } else {
            "off".to_string()
        };
        let status = Status {
            active: plan.trace,
            plan,
            overrides,
            summary,
            note,
        };
        self.last = status.clone();
        status
    }
    /// The module's settings tab, drawn in the Modules page beside Walker and
    /// Populator. It edits `self.settings` in place and reports what the last
    /// frame actually did, so a provider that silently fell back is visible
    /// here rather than inferred from the image.
    pub fn settings_ui(&mut self, ui: &mut egui::Ui) {
        let mut settings = self.settings.clone();
        ui.horizontal(|ui| {
            ui.label("Mode");
            for mode in RayTracingMode::ALL {
                let enabled = mode != RayTracingMode::Hardware
                    || (self.hardware_rays && !self.hardware_probing);
                let response = ui.add_enabled(
                    enabled,
                    egui::Button::new(mode.label()).selected(settings.mode == mode),
                );
                if response.clicked() {
                    settings.mode = mode;
                }
                if mode == RayTracingMode::Hardware && self.hardware_probing {
                    response.on_hover_text(
                        "Checking hardware and reconstruction SDK support in the background",
                    );
                } else if mode == RayTracingMode::Hardware && !self.hardware_rays {
                    response.on_hover_text(
                        self.hardware_note
                            .as_deref()
                            .unwrap_or("this adapter does not expose ray queries"),
                    );
                }
            }
        });
        ui.label(
            egui::RichText::new(
                "Software builds the BVH on the CPU and walks it in a compute shader; Hardware uses the adapter's ray-query units. Both feed the same denoiser, reconstruction and upscaler.",
            )
            .small()
            .weak(),
        );
        ui.separator();
        ui.heading("Layered RT effects");
        ui.label(
            egui::RichText::new(
                "By default, Raywatcher keeps the full original raster world and layers the ticked ray-traced signals on top.",
            )
            .small()
            .weak(),
        );
        let mut effects = settings.effects;
        let mut changed_effects = false;
        for (label, slot) in [
            ("Shadows", &mut effects.shadows),
            ("Lighting", &mut effects.lighting),
            ("Reflections", &mut effects.reflections),
            ("Ambient occlusion", &mut effects.ambient_occlusion),
            ("Global illumination", &mut effects.global_illumination),
            ("Contact shadows", &mut effects.contact_shadows),
            ("Moonlit night sky", &mut effects.moonlit_night),
            ("Twilight sky scattering", &mut effects.twilight_sky),
        ] {
            changed_effects |= ui.checkbox(slot, label).changed();
        }
        if changed_effects {
            settings.effects = effects;
        }
        ui.separator();
        // Mini-tab / collapsible section for the dynamic RT Camera Light (Hotkey: L).
        egui::CollapsingHeader::new("Camera light [Hotkey: L]")
            .default_open(true)
            .show(ui, |ui| {
                ui.checkbox(
                    &mut settings.camera_light_enabled,
                    "Enable camera light (L)",
                )
                .on_hover_text(
                    "Attaches a real ray-traced shadow-casting point light to the camera for exploring dark interiors and night scenes.",
                );
                ui.add(
                    egui::Slider::new(&mut settings.camera_light_intensity, 0.5..=100.0)
                        .logarithmic(true)
                        .text("intensity"),
                );
                ui.horizontal(|ui| {
                    ui.add(
                        egui::Slider::new(&mut settings.camera_light_warmness, -1.0..=1.0)
                            .text("warmness (red -> blue)"),
                    );
                    let rgb = plan::camera_light_rgb(settings.camera_light_warmness);
                    let swatch = egui::Color32::from_rgb(
                        (rgb.x.clamp(0.0, 1.0) * 255.0) as u8,
                        (rgb.y.clamp(0.0, 1.0) * 255.0) as u8,
                        (rgb.z.clamp(0.0, 1.0) * 255.0) as u8,
                    );
                    let (rect, _) =
                        ui.allocate_exact_size(egui::vec2(18.0, 14.0), egui::Sense::hover());
                    ui.painter().rect_filled(rect, 2.0, swatch);
                });
            });
        ui.separator();
        ui.checkbox(
            &mut settings.diagnostics_log,
            "Diagnostics log (trees & broken models -> raywatcher-diag.log)",
        )
        .on_hover_text(
            "Writes SpeedTree species/LOD leaf mask stats, BMD model alpha-mask & degenerate triangle stats, and active light counts to pwe-logs/raywatcher-diag.log immediately when enabled and every few seconds.",
        );
        if settings.diagnostics_log {
            let log_path = crate::diagnostics::dir()
                .unwrap_or_else(crate::diagnostics::default_log_dir)
                .join("raywatcher-diag.log");
            ui.small(format!("Writes to: {}", log_path.display()));
        }
        ui.separator();
        ui.heading("Volumetric god rays");
        ui.checkbox(&mut settings.godrays_enabled, "Enable independent volumetric god rays")
            .on_hover_text("Requires Ray Tracing Mode Software or Hardware. Disabled while Ray Tracing Mode is Off. Uses the shared BVH visibility maps for real sun/moon shafts.");
        ui.add(
            egui::Slider::new(&mut settings.godrays_intensity, 0.0..=4.0).text("God-ray intensity"),
        );
        ui.add(
            egui::Slider::new(&mut settings.godrays_medium_density, 0.0..=0.002)
                .text("God-ray medium density")
                .step_by(0.00002),
        );
        ui.add(
            egui::Slider::new(&mut settings.godrays_medium_height, 128.0..=2048.0)
                .text("God-ray medium height")
                .step_by(32.0),
        );
        ui.add(
            egui::Slider::new(
                &mut settings.godrays_max_distance,
                godrays::MIN_DISTANCE..=godrays::MAX_DISTANCE,
            )
            .text("God-ray max distance (world units)")
            .step_by(64.0),
        );
        ui.horizontal(|ui| {
            ui.label("God-ray quality");
            egui::ComboBox::from_id_salt("raywatcher_godrays_quality")
                .selected_text(settings.godrays_quality.label())
                .show_ui(ui, |ui| {
                    for quality in godrays::GodRayQuality::ALL {
                        ui.selectable_value(
                            &mut settings.godrays_quality,
                            quality,
                            quality.label(),
                        );
                    }
                });
        });
        ui.checkbox(&mut settings.godrays_moon_enabled, "Moon god rays at night");
        ui.separator();
        ui.heading("Volumetric clouds");
        ui.checkbox(
            &mut settings.volumetric_clouds_enabled,
            "Enable volumetric clouds",
        )
        .on_hover_text(
            "Switch between Style 1 (evroon/bevy-volumetric-clouds: Horizon Zero Dawn + Frostbite) and Style 2 (joshbrew/webgpu_realtime_clouds: convective billow banks & anvils). Requires Raywatcher mode Software or Hardware.",
        );
        ui.horizontal(|ui| {
            ui.label("Cloud style");
            egui::ComboBox::from_id_salt("raywatcher_clouds_style")
                .selected_text(settings.volumetric_clouds_style.label())
                .show_ui(ui, |ui| {
                    for style in clouds::CloudStyle::ALL {
                        ui.selectable_value(
                            &mut settings.volumetric_clouds_style,
                            style,
                            style.label(),
                        );
                    }
                });
        });
        ui.horizontal(|ui| {
            ui.label("Cloud quality");
            egui::ComboBox::from_id_salt("raywatcher_clouds_quality")
                .selected_text(settings.volumetric_clouds_quality.label())
                .show_ui(ui, |ui| {
                    for quality in clouds::CloudQuality::ALL {
                        ui.selectable_value(
                            &mut settings.volumetric_clouds_quality,
                            quality,
                            quality.label(),
                        );
                    }
                });
        });
        ui.add(
            egui::Slider::new(
                &mut settings.volumetric_clouds_coverage,
                clouds::COVERAGE_RANGE.0..=clouds::COVERAGE_RANGE.1,
            )
            .text("Cloud coverage")
            .step_by(0.01),
        );
        ui.add(
            egui::Slider::new(
                &mut settings.volumetric_clouds_density,
                clouds::DENSITY_RANGE.0..=clouds::DENSITY_RANGE.1,
            )
            .text("Cloud density")
            .step_by(0.02),
        );
        ui.collapsing("Cloud atmosphere & wind", |ui| {
            ui.add(
                egui::Slider::new(
                    &mut settings.volumetric_clouds_altitude,
                    clouds::ALTITUDE_RANGE.0..=clouds::ALTITUDE_RANGE.1,
                )
                .text("Base altitude (world units)")
                .step_by(10.0),
            );
            ui.add(
                egui::Slider::new(
                    &mut settings.volumetric_clouds_thickness,
                    clouds::THICKNESS_RANGE.0..=clouds::THICKNESS_RANGE.1,
                )
                .text("Layer thickness (world units)")
                .step_by(10.0),
            );
            ui.add(
                egui::Slider::new(
                    &mut settings.volumetric_clouds_wind_speed,
                    clouds::WIND_SPEED_RANGE.0..=clouds::WIND_SPEED_RANGE.1,
                )
                .text("Wind speed")
                .step_by(0.05),
            );
            ui.add(
                egui::Slider::new(
                    &mut settings.volumetric_clouds_silver_lining,
                    clouds::SILVER_LINING_RANGE.0..=clouds::SILVER_LINING_RANGE.1,
                )
                .text("Silver lining")
                .step_by(0.05),
            );
        });
        match settings.volumetric_clouds_style {
            clouds::CloudStyle::Style1 => {
                ui.collapsing("Style 1 settings (Bevy / HZD)", |ui| {
                    ui.add(
                        egui::Slider::new(
                            &mut settings.volumetric_clouds_base_scale,
                            clouds::BASE_SCALE_RANGE.0..=clouds::BASE_SCALE_RANGE.1,
                        )
                        .text("Base scale")
                        .step_by(0.05),
                    );
                    ui.add(
                        egui::Slider::new(
                            &mut settings.volumetric_clouds_detail_scale,
                            clouds::DETAIL_SCALE_RANGE.0..=clouds::DETAIL_SCALE_RANGE.1,
                        )
                        .text("Detail scale")
                        .step_by(1.0),
                    );
                    ui.add(
                        egui::Slider::new(
                            &mut settings.volumetric_clouds_detail_strength,
                            clouds::DETAIL_STRENGTH_RANGE.0..=clouds::DETAIL_STRENGTH_RANGE.1,
                        )
                        .text("Detail strength")
                        .step_by(0.01),
                    );
                    ui.add(
                        egui::Slider::new(
                            &mut settings.volumetric_clouds_edge_softness,
                            clouds::EDGE_SOFTNESS_RANGE.0..=clouds::EDGE_SOFTNESS_RANGE.1,
                        )
                        .text("Edge softness")
                        .step_by(0.01),
                    );
                    ui.add(
                        egui::Slider::new(
                            &mut settings.volumetric_clouds_bottom_softness,
                            clouds::BOTTOM_SOFTNESS_RANGE.0..=clouds::BOTTOM_SOFTNESS_RANGE.1,
                        )
                        .text("Bottom softness")
                        .step_by(0.01),
                    );
                    ui.add(
                        egui::Slider::new(
                            &mut settings.volumetric_clouds_scattering_lerp,
                            clouds::SCATTERING_LERP_RANGE.0..=clouds::SCATTERING_LERP_RANGE.1,
                        )
                        .text("Scattering blend")
                        .step_by(0.02),
                    );
                });
            }
            clouds::CloudStyle::Style2 => {
                ui.collapsing("Style 2 settings (WebGPU Realtime)", |ui| {
                    ui.add(
                        egui::Slider::new(
                            &mut settings.volumetric_clouds_puff_scale,
                            clouds::PUFF_SCALE_RANGE.0..=clouds::PUFF_SCALE_RANGE.1,
                        )
                        .text("Puff scale")
                        .step_by(0.05),
                    );
                    ui.add(
                        egui::Slider::new(
                            &mut settings.volumetric_clouds_fluff_factor,
                            clouds::FLUFF_FACTOR_RANGE.0..=clouds::FLUFF_FACTOR_RANGE.1,
                        )
                        .text("Fluff factor")
                        .step_by(0.05),
                    );
                    ui.add(
                        egui::Slider::new(
                            &mut settings.volumetric_clouds_definition,
                            clouds::DEFINITION_RANGE.0..=clouds::DEFINITION_RANGE.1,
                        )
                        .text("Definition")
                        .step_by(0.02),
                    );
                    ui.add(
                        egui::Slider::new(
                            &mut settings.volumetric_clouds_sparsity,
                            clouds::SPARSITY_RANGE.0..=clouds::SPARSITY_RANGE.1,
                        )
                        .text("Sparsity")
                        .step_by(0.02),
                    );
                    ui.add(
                        egui::Slider::new(
                            &mut settings.volumetric_clouds_anvil_amount,
                            clouds::ANVIL_AMOUNT_RANGE.0..=clouds::ANVIL_AMOUNT_RANGE.1,
                        )
                        .text("Anvil amount")
                        .step_by(0.02),
                    );
                });
            }
        }
        ui.separator();
        ui.heading("Volumetric interactable physical water");
        ui.checkbox(
            &mut settings.volumetric_water_enabled,
            "Enable volumetric physical water",
        )
        .on_hover_text(
            "Replaces native flat water with physical volumetric water (non-repeating directional swells, 256x256 damped-wave wake sim, Beer-Lambert absorption, vertical-depth shore foam, caustics, SSS glow, GGX glitter, and underwater mode). Respects Raywatcher's Reflections toggle using SSR + sky/cloud cubemap reflections.",
        );
        ui.horizontal(|ui| {
            ui.label("Water quality");
            egui::ComboBox::from_id_salt("raywatcher_water_quality")
                .selected_text(settings.volumetric_water_quality.label())
                .show_ui(ui, |ui| {
                    for quality in volumetric_water::WaterQuality::ALL {
                        ui.selectable_value(
                            &mut settings.volumetric_water_quality,
                            quality,
                            quality.label(),
                        );
                    }
                });
        });
        ui.add(
            egui::Slider::new(
                &mut settings.volumetric_water_wave_height,
                volumetric_water::WAVE_HEIGHT_RANGE.0..=volumetric_water::WAVE_HEIGHT_RANGE.1,
            )
            .text("Wave height")
            .step_by(0.05),
        );
        ui.add(
            egui::Slider::new(
                &mut settings.volumetric_water_clarity,
                volumetric_water::CLARITY_RANGE.0..=volumetric_water::CLARITY_RANGE.1,
            )
            .text("Water clarity")
            .step_by(0.05),
        );
        ui.collapsing("Water optics & interaction", |ui| {
            ui.add(
                egui::Slider::new(
                    &mut settings.volumetric_water_caustics,
                    volumetric_water::CAUSTICS_RANGE.0..=volumetric_water::CAUSTICS_RANGE.1,
                )
                .text("Solar caustics")
                .step_by(0.05),
            );
            ui.add(
                egui::Slider::new(
                    &mut settings.volumetric_water_foam,
                    volumetric_water::FOAM_RANGE.0..=volumetric_water::FOAM_RANGE.1,
                )
                .text("Shore & wake foam")
                .step_by(0.05),
            );
            ui.add(
                egui::Slider::new(
                    &mut settings.volumetric_water_interaction,
                    volumetric_water::INTERACTION_RANGE.0..=volumetric_water::INTERACTION_RANGE.1,
                )
                .text("Wake interaction strength")
                .step_by(0.05),
            );
            ui.add(
                egui::Slider::new(
                    &mut settings.volumetric_water_sss,
                    volumetric_water::SSS_RANGE.0..=volumetric_water::SSS_RANGE.1,
                )
                .text("Subsurface crest scattering")
                .step_by(0.05),
            );
            ui.add(
                egui::Slider::new(
                    &mut settings.volumetric_water_brightness,
                    volumetric_water::BRIGHTNESS_RANGE.0..=volumetric_water::BRIGHTNESS_RANGE.1,
                )
                .text("Water brightness")
                .step_by(0.02),
            );
            ui.add(
                egui::Slider::new(
                    &mut settings.volumetric_water_blue_tint,
                    volumetric_water::BLUE_TINT_RANGE.0..=volumetric_water::BLUE_TINT_RANGE.1,
                )
                .text("Water blue tint")
                .step_by(0.02),
            );
            ui.checkbox(
                &mut settings.volumetric_water_curl_waves,
                "3D curling wave barrels",
            )
            .on_hover_text(
                "Raymarched 3D overhanging curling wave tubes with foam and spray along breaking shorelines. Disable for lower GPU cost.",
            );
        });
        ui.heading("Canopy-transmittance volumetric fog");
        ui.checkbox(
            &mut settings.canopy_fog_enabled,
            "Enable canopy volumetric fog and sun/moon shafts",
        )
        .on_hover_text(
            "Optional compute-BVH shaft maps and temporal fog. Requires Raywatcher mode Software or Hardware; it does not replace the core RT mode.",
        );
        ui.horizontal(|ui| {
            ui.label("Sun shaft quality");
            egui::ComboBox::from_id_salt("raywatcher_canopy_quality")
                .selected_text(settings.canopy_sun_quality.label())
                .show_ui(ui, |ui| {
                    for quality in canopy::ShaftQuality::ALL {
                        ui.selectable_value(
                            &mut settings.canopy_sun_quality,
                            quality,
                            quality.label(),
                        );
                    }
                });
        });
        ui.checkbox(&mut settings.canopy_moon_shafts, "Moon shafts at night");
        ui.add(
            egui::Slider::new(&mut settings.canopy_fog_density, 0.0..=3.0)
                .text("Fog density (×0.001)"),
        );
        ui.add(
            egui::Slider::new(&mut settings.canopy_fog_top_height, -512.0..=4096.0)
                .text("Fog top height"),
        );
        ui.add(
            egui::Slider::new(
                &mut settings.canopy_fog_distance,
                plan::CANOPY_FOG_DISTANCE_RANGE.0..=plan::CANOPY_FOG_DISTANCE_RANGE.1,
            )
            .text("Fog max distance (world units)")
            .step_by(16.0),
        )
        .on_hover_text(
            "Maximum camera-to-sample distance. The march still stops at visible geometry and the camera far plane.",
        );
        ui.add(
            egui::Slider::new(
                &mut settings.canopy_fog_start_distance,
                plan::CANOPY_FOG_START_DISTANCE_RANGE.0..=plan::CANOPY_FOG_START_DISTANCE_RANGE.1,
            )
            .text("Fog start distance (world units)")
            .step_by(8.0),
        )
        .on_hover_text(
            "Minimum distance from the camera before fog begins. Increase it to keep nearby objects and the immediate camera space clear; it is capped by the fog max distance.",
        );
        ui.collapsing("Atmospheric layers", |ui| {
            ui.add(egui::Slider::new(&mut settings.canopy_fog_lowland, 0.0..=2.0).text("Lowland mist").step_by(0.05))
                .on_hover_text("Adds a soft lower-altitude mist band. Set to zero to disable it.");
            ui.add(egui::Slider::new(&mut settings.canopy_fog_haze, 0.0..=2.0).text("Distant atmospheric haze").step_by(0.05))
                .on_hover_text("Adds distance-based atmospheric perspective independently of lowland mist.");
            ui.add(egui::Slider::new(&mut settings.canopy_fog_pockets, 0.0..=2.0).text("Localized fog wisps").step_by(0.05))
                .on_hover_text("Adds smooth world-anchored density pockets that catch existing sunlight/moonlight. Set to zero for uniform fog.");
        });
        ui.add(
            egui::Slider::new(&mut settings.canopy_shaft_strength, 0.0..=8.0)
                .text("Ray strength / occlusion contrast"),
        )
        .on_hover_text(
            "0 disables shafts; 1 preserves the neutral visibility response. Higher values increase contrast between open light paths and partially occluded paths instead of multiplying brightness. Static scene maps are combined with current-frame Walker and nearby NPC depth silhouettes, so moving actors can visibly block the shafts.",
        );
        ui.horizontal(|ui| {
            ui.label("Fog resolution");
            egui::ComboBox::from_id_salt("raywatcher_canopy_resolution")
                .selected_text(match settings.canopy_resolution_scale {
                    1 => "Full (1:1)",
                    2 => "Half (1/2)",
                    8 => "Eighth (1/8)",
                    _ => "Quarter (1/4)",
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut settings.canopy_resolution_scale, 1, "Full (1:1)");
                    ui.selectable_value(&mut settings.canopy_resolution_scale, 2, "Half (1/2)");
                    ui.selectable_value(&mut settings.canopy_resolution_scale, 4, "Quarter (1/4)");
                    ui.selectable_value(&mut settings.canopy_resolution_scale, 8, "Eighth (1/8)");
                });
        });
        ui.label(
            egui::RichText::new("Sun map refresh: Low every 2 frames; Medium/High every frame. Moon map every 2 frames. Temporal history now gives twice the weight to new frames. High uses 16 fog steps.")
                .small()
                .weak(),
        );
        ui.separator();
        ui.heading("Quality");
        ui.add(
            egui::Slider::new(&mut settings.bounces, BOUNCES_RANGE.0..=BOUNCES_RANGE.1)
                .text("light bounces"),
        );
        ui.add(
            egui::Slider::new(&mut settings.samples, SAMPLES_RANGE.0..=SAMPLES_RANGE.1)
                .text("rays per pixel"),
        );
        ui.add(
            egui::Slider::new(
                &mut settings.denoise_iterations,
                DENOISE_RANGE.0..=DENOISE_RANGE.1,
            )
            .text("denoiser iterations"),
        );
        ui.add(
            egui::Slider::new(&mut settings.sun_radius_degrees, 0.0..=10.0)
                .text("sun radius")
                .suffix("°"),
        );
        ui.add(
            egui::Slider::new(&mut settings.ray_length, 0.0..=plan::MAX_RAY_LENGTH)
                .text("ray length")
                .suffix(" u")
                .logarithmic(true),
        )
        .on_hover_text(
            "Maximum RT trace & scene harvest distance (0 = default 1024 u, max 4096 u).",
        );
        ui.add(egui::Slider::new(&mut settings.ambient_strength, 0.0..=2.0).text("ambient"));
        ui.add(egui::Slider::new(&mut settings.bounce_strength, 0.0..=2.0).text("bounce strength"));
        ui.add(
            egui::Slider::new(&mut settings.reflection_roughness_cutoff, 0.0..=1.0)
                .text("reflection roughness cutoff"),
        );
        ui.checkbox(&mut settings.show_denoiser_input, "Show denoiser input")
            .on_hover_text(
                "Draws the raw one-sample-per-pixel ray image instead of the filtered one. A debug switch: it makes the denoiser's work visible.",
            );
        // Point lights & RT point-light shadows are always enabled when Raywatcher is active.
        ui.checkbox(&mut settings.replace_raster, "Replace raster lighting (debug opt-in)")
            .on_hover_text(
                "Off by default: Raywatcher layers ray-traced shadows, reflections, AO, point lights and GI over the full textured raster world.",
            );
        egui::ComboBox::from_label("Debug view")
            .selected_text(settings.debug_view.label())
            .show_ui(ui, |ui| {
                for view in DebugView::ALL {
                    ui.selectable_value(&mut settings.debug_view, view, view.label());
                }
            });
        ui.separator();
        ui.heading("Ray reconstruction");
        ui.horizontal(|ui| {
            for provider in [
                RayReconstruction::Off,
                RayReconstruction::DlssRayReconstruction,
                RayReconstruction::FsrRayRegeneration,
            ] {
                let available = self.availability.get(provider);
                let response = ui.add_enabled(
                    available || provider == RayReconstruction::Off,
                    egui::Button::new(provider.label())
                        .selected(settings.reconstruction == provider),
                );
                if response.clicked() {
                    settings.reconstruction = provider;
                }
                if !available && provider != RayReconstruction::Off {
                    let file = provider.sdk_file().unwrap_or("the vendor DLL");
                    response.on_hover_text(format!(
                        "{file} was not found in {}",
                        self.sdk_dir.display()
                    ));
                }
            }
        });
        if let Some(err) = &self.dlss_rr_error {
            ui.colored_label(
                egui::Color32::RED,
                format!("DLSS Ray Reconstruction failed: {err}"),
            );
        }
        let sdk_line = ui.label(
            egui::RichText::new(format!(
                "SDK folder: {} | nvngx_dlssd.dll: {} | FSR RR: {}",
                self.sdk_dir.display(),
                if self.availability.dlss_rr {
                    "present"
                } else {
                    "missing"
                },
                if self.availability.fsr_rr {
                    "present"
                } else {
                    "missing"
                },
            ))
            .small()
            .weak(),
        );
        sdk_line.on_hover_text(format!("Resolved SDK folder: {}", self.sdk_dir.display()));
        if let Some(note) = &self.sdk_fallback_note {
            ui.label(egui::RichText::new(note).small().weak());
        }
        if self.hardware_probing {
            ui.colored_label(
                egui::Color32::YELLOW,
                "Checking DXR 1.1 hardware support in the background…",
            );
        }
        if self.scene_building {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Building the ray-tracing scene from loaded terrain, models and foliage…");
            });
        }
        if let Some((fraction, label)) = &self.init_progress {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(egui::RichText::new(label).strong());
            });
            ui.add(
                egui::ProgressBar::new(*fraction)
                    .desired_width(ui.available_width())
                    .show_percentage(),
            );
        } else if self.hardware_initializing {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Preparing Raywatcher hardware acceleration structures…");
            });
        }
        if let Some(error) = &self.gpu_init_error {
            ui.colored_label(
                egui::Color32::LIGHT_RED,
                format!("Raywatcher GPU initialization failed: {error}"),
            );
        }
        if let Some(note) = &self.hardware_note {
            ui.colored_label(egui::Color32::YELLOW, note);
        }
        ui.separator();
        let status = self.last.clone();
        ui.label(egui::RichText::new(format!("Last frame: {}", status.summary)).strong());
        ui.label(
            egui::RichText::new(status.overrides.summary())
                .small()
                .weak(),
        );
        if let Some(note) = status.note {
            ui.colored_label(egui::Color32::YELLOW, note);
        }
        self.set_settings(settings);
    }

    /// The status of the frame that was last recorded.
    pub fn last_status(&self) -> &Status {
        &self.last
    }

    /// Persist the settings into a `settings.ini`-style section.
    pub fn encode(&self, out: &mut String) {
        use std::fmt::Write;
        writeln!(out, "[{SECTION}]")
            .expect("writing Raywatcher settings into String is infallible");
        writeln!(out, "mode={}", self.settings.mode.token())
            .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "reconstruction={}",
            self.settings.reconstruction.token()
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(out, "bounces={}", self.settings.bounces)
            .expect("writing Raywatcher settings into String is infallible");
        writeln!(out, "samples={}", self.settings.samples)
            .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "denoise_iterations={}",
            self.settings.denoise_iterations
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(out, "sun_radius={}", self.settings.sun_radius_degrees)
            .expect("writing Raywatcher settings into String is infallible");
        writeln!(out, "ray_length={}", self.settings.ray_length)
            .expect("writing Raywatcher settings into String is infallible");
        writeln!(out, "ambient_strength={}", self.settings.ambient_strength)
            .expect("writing Raywatcher settings into String is infallible");
        writeln!(out, "bounce_strength={}", self.settings.bounce_strength)
            .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "reflection_roughness={}",
            self.settings.reflection_roughness_cutoff
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "show_denoiser_input={}",
            u8::from(self.settings.show_denoiser_input)
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "replace_raster={}",
            u8::from(self.settings.replace_raster)
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "point_light_shadows={}",
            u8::from(self.settings.point_light_shadows)
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(out, "debug_view={}", self.settings.debug_view.token())
            .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "godrays_enabled={}",
            u8::from(self.settings.godrays_enabled)
        )
        .expect("writing Raywatcher settings into String is infallible");
        // Version the opt-in state so old files that contain the previous
        // default-off value can be migrated once without overriding future
        // explicit user choices.
        writeln!(
            out,
            "godrays_enabled_v2={}",
            u8::from(self.settings.godrays_enabled)
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(out, "godrays_intensity={}", self.settings.godrays_intensity)
            .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "godrays_medium_density={}",
            self.settings.godrays_medium_density
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "godrays_medium_height={}",
            self.settings.godrays_medium_height
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "godrays_max_distance={}",
            self.settings.godrays_max_distance
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "godrays_quality={}",
            self.settings.godrays_quality.token()
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "godrays_moon_enabled={}",
            u8::from(self.settings.godrays_moon_enabled)
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_clouds_enabled={}",
            u8::from(self.settings.volumetric_clouds_enabled)
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_clouds_quality={}",
            self.settings.volumetric_clouds_quality.token()
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_clouds_coverage={}",
            self.settings.volumetric_clouds_coverage
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_clouds_density={}",
            self.settings.volumetric_clouds_density
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_clouds_altitude={}",
            self.settings.volumetric_clouds_altitude
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_clouds_thickness={}",
            self.settings.volumetric_clouds_thickness
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_clouds_wind_speed={}",
            self.settings.volumetric_clouds_wind_speed
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_clouds_silver_lining={}",
            self.settings.volumetric_clouds_silver_lining
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_clouds_style={}",
            self.settings.volumetric_clouds_style.token()
        )
        .expect("writing Raywatcher settings into String is infallible");
        for (k, v) in [
            (
                "volumetric_clouds_base_scale",
                self.settings.volumetric_clouds_base_scale,
            ),
            (
                "volumetric_clouds_detail_scale",
                self.settings.volumetric_clouds_detail_scale,
            ),
            (
                "volumetric_clouds_detail_strength",
                self.settings.volumetric_clouds_detail_strength,
            ),
            (
                "volumetric_clouds_edge_softness",
                self.settings.volumetric_clouds_edge_softness,
            ),
            (
                "volumetric_clouds_bottom_softness",
                self.settings.volumetric_clouds_bottom_softness,
            ),
            (
                "volumetric_clouds_scattering_lerp",
                self.settings.volumetric_clouds_scattering_lerp,
            ),
            (
                "volumetric_clouds_puff_scale",
                self.settings.volumetric_clouds_puff_scale,
            ),
            (
                "volumetric_clouds_fluff_factor",
                self.settings.volumetric_clouds_fluff_factor,
            ),
            (
                "volumetric_clouds_definition",
                self.settings.volumetric_clouds_definition,
            ),
            (
                "volumetric_clouds_sparsity",
                self.settings.volumetric_clouds_sparsity,
            ),
            (
                "volumetric_clouds_anvil_amount",
                self.settings.volumetric_clouds_anvil_amount,
            ),
        ] {
            writeln!(out, "{k}={v}")
                .expect("writing Raywatcher settings into String is infallible");
        }
        writeln!(
            out,
            "volumetric_water_enabled={}",
            u8::from(self.settings.volumetric_water_enabled)
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_water_quality={}",
            self.settings.volumetric_water_quality.token()
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_water_wave_height={}",
            self.settings.volumetric_water_wave_height
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_water_clarity={}",
            self.settings.volumetric_water_clarity
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_water_caustics={}",
            self.settings.volumetric_water_caustics
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_water_foam={}",
            self.settings.volumetric_water_foam
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_water_interaction={}",
            self.settings.volumetric_water_interaction
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_water_sss={}",
            self.settings.volumetric_water_sss
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_water_brightness={}",
            self.settings.volumetric_water_brightness
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_water_blue_tint={}",
            self.settings.volumetric_water_blue_tint
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_water_curl_waves={}",
            u8::from(self.settings.volumetric_water_curl_waves)
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "canopy_fog_enabled={}",
            u8::from(self.settings.canopy_fog_enabled)
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "canopy_sun_quality={}",
            self.settings.canopy_sun_quality.token()
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "canopy_moon_shafts={}",
            u8::from(self.settings.canopy_moon_shafts)
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "canopy_fog_density={}",
            self.settings.canopy_fog_density
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(out, "canopy_fog_density_v2=1")
            .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "canopy_fog_top_height={}",
            self.settings.canopy_fog_top_height
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "canopy_fog_distance={}",
            self.settings.canopy_fog_distance
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "canopy_fog_start_distance={}",
            self.settings.canopy_fog_start_distance
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "canopy_fog_lowland={}",
            self.settings.canopy_fog_lowland
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(out, "canopy_fog_haze={}", self.settings.canopy_fog_haze)
            .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "canopy_fog_pockets={}",
            self.settings.canopy_fog_pockets
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "canopy_shaft_strength={}",
            self.settings.canopy_shaft_strength
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "canopy_resolution_scale={}",
            self.settings.canopy_resolution_scale
        )
        .expect("writing Raywatcher settings into String is infallible");
        let effects = self.settings.effects;
        for (name, on) in [
            ("shadows", effects.shadows),
            ("lighting", effects.lighting),
            ("reflections", effects.reflections),
            ("ambient_occlusion", effects.ambient_occlusion),
            ("global_illumination", effects.global_illumination),
            ("contact_shadows", effects.contact_shadows),
            ("moonlit_night", effects.moonlit_night),
            ("twilight_sky", effects.twilight_sky),
        ] {
            writeln!(out, "{name}={}", u8::from(on))
                .expect("writing Raywatcher settings into String is infallible");
        }
        writeln!(
            out,
            "camera_light_enabled={}",
            u8::from(self.settings.camera_light_enabled)
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "camera_light_intensity={}",
            self.settings.camera_light_intensity
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "camera_light_warmness={}",
            self.settings.camera_light_warmness
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(out, "diagnostics_log={}", self.settings.diagnostics_log)
            .expect("writing Raywatcher settings into String is infallible");
        if !self.settings.sdk_dir.is_empty() {
            writeln!(out, "sdk_dir={}", self.settings.sdk_dir)
                .expect("writing Raywatcher settings into String is infallible");
        }
    }

    /// Read the section back. Missing keys keep their defaults, and every
    /// numeric value is clamped: the file is user-editable text.
    pub fn decode(&mut self, get: impl Fn(&str) -> Option<String>) {
        let mut s = self.settings.clone();
        if let Some(mode) = get("mode").and_then(|v| RayTracingMode::parse(&v)) {
            s.mode = mode;
        }
        if let Some(provider) = get("reconstruction").and_then(|v| RayReconstruction::parse(&v)) {
            s.reconstruction = provider;
        }
        if let Some(v) = get("bounces").and_then(|v| v.parse().ok()) {
            s.bounces = v;
        }
        if let Some(v) = get("samples").and_then(|v| v.parse().ok()) {
            s.samples = v;
        }
        if let Some(v) = get("denoise_iterations").and_then(|v| v.parse().ok()) {
            s.denoise_iterations = v;
        }
        if let Some(v) = get("sun_radius").and_then(|v| v.parse().ok()) {
            s.sun_radius_degrees = v;
        }
        if let Some(v) = get("ray_length").and_then(|v| v.parse().ok()) {
            s.ray_length = v;
        }
        if let Some(v) = get("ambient_strength").and_then(|v| v.parse().ok()) {
            s.ambient_strength = v;
        }
        if let Some(v) = get("bounce_strength").and_then(|v| v.parse().ok()) {
            s.bounce_strength = v;
        }
        if let Some(v) = get("reflection_roughness").and_then(|v| v.parse().ok()) {
            s.reflection_roughness_cutoff = v;
        }
        if let Some(v) = get("show_denoiser_input").and_then(parse_flag) {
            s.show_denoiser_input = v;
        }
        if let Some(v) = get("replace_raster").and_then(parse_flag) {
            s.replace_raster = v;
        }
        if let Some(v) = get("point_light_shadows").and_then(parse_flag) {
            s.point_light_shadows = v;
        }
        if let Some(v) = get("debug_view").and_then(|v| DebugView::parse(&v)) {
            s.debug_view = v;
        }
        if let Some(v) = get("godrays_enabled_v2").and_then(parse_flag) {
            // New-format value: preserve an explicit on/off choice.
            s.godrays_enabled = v;
        } else if get("godrays_enabled").is_some() {
            // Older builds wrote godrays_enabled=0 by default. Treat that
            // legacy value as "not yet configured" so existing installations
            // actually receive the now-default-on feature once.
            s.godrays_enabled = true;
        }
        if let Some(v) = get("godrays_intensity").and_then(|v| v.parse::<f32>().ok()) {
            s.godrays_intensity = v;
        }
        if let Some(v) = get("godrays_medium_density").and_then(|v| v.parse::<f32>().ok()) {
            s.godrays_medium_density = v;
        }
        if let Some(v) = get("godrays_medium_height").and_then(|v| v.parse::<f32>().ok()) {
            s.godrays_medium_height = v;
        }
        if let Some(v) = get("godrays_max_distance").and_then(|v| v.parse::<f32>().ok()) {
            s.godrays_max_distance = v;
        }
        if let Some(v) = get("godrays_quality").and_then(|v| godrays::GodRayQuality::parse(&v)) {
            s.godrays_quality = v;
        }
        if let Some(v) = get("godrays_moon_enabled").and_then(parse_flag) {
            s.godrays_moon_enabled = v;
        }
        if let Some(v) = get("volumetric_clouds_enabled").and_then(parse_flag) {
            s.volumetric_clouds_enabled = v;
        }
        if let Some(v) =
            get("volumetric_clouds_quality").and_then(|v| clouds::CloudQuality::parse(&v))
        {
            s.volumetric_clouds_quality = v;
        }
        if let Some(v) = get("volumetric_clouds_coverage").and_then(|v| v.parse().ok()) {
            s.volumetric_clouds_coverage = v;
        }
        if let Some(v) = get("volumetric_clouds_density").and_then(|v| v.parse().ok()) {
            s.volumetric_clouds_density = v;
        }
        if let Some(v) = get("volumetric_clouds_altitude").and_then(|v| v.parse().ok()) {
            s.volumetric_clouds_altitude = v;
        }
        if let Some(v) = get("volumetric_clouds_thickness").and_then(|v| v.parse().ok()) {
            s.volumetric_clouds_thickness = v;
        }
        if let Some(v) = get("volumetric_clouds_wind_speed").and_then(|v| v.parse().ok()) {
            s.volumetric_clouds_wind_speed = v;
        }
        if let Some(v) = get("volumetric_clouds_silver_lining").and_then(|v| v.parse().ok()) {
            s.volumetric_clouds_silver_lining = v;
        }
        if let Some(v) =
            get("volumetric_clouds_style").and_then(|v| clouds::CloudStyle::parse(&v))
        {
            s.volumetric_clouds_style = v;
        }
        if let Some(v) = get("volumetric_clouds_base_scale").and_then(|v| v.parse().ok()) {
            s.volumetric_clouds_base_scale = v;
        }
        if let Some(v) = get("volumetric_clouds_detail_scale").and_then(|v| v.parse().ok()) {
            s.volumetric_clouds_detail_scale = v;
        }
        if let Some(v) = get("volumetric_clouds_detail_strength").and_then(|v| v.parse().ok()) {
            s.volumetric_clouds_detail_strength = v;
        }
        if let Some(v) = get("volumetric_clouds_edge_softness").and_then(|v| v.parse().ok()) {
            s.volumetric_clouds_edge_softness = v;
        }
        if let Some(v) = get("volumetric_clouds_bottom_softness").and_then(|v| v.parse().ok()) {
            s.volumetric_clouds_bottom_softness = v;
        }
        if let Some(v) = get("volumetric_clouds_scattering_lerp").and_then(|v| v.parse().ok()) {
            s.volumetric_clouds_scattering_lerp = v;
        }
        if let Some(v) = get("volumetric_clouds_puff_scale").and_then(|v| v.parse().ok()) {
            s.volumetric_clouds_puff_scale = v;
        }
        if let Some(v) = get("volumetric_clouds_fluff_factor").and_then(|v| v.parse().ok()) {
            s.volumetric_clouds_fluff_factor = v;
        }
        if let Some(v) = get("volumetric_clouds_definition").and_then(|v| v.parse().ok()) {
            s.volumetric_clouds_definition = v;
        }
        if let Some(v) = get("volumetric_clouds_sparsity").and_then(|v| v.parse().ok()) {
            s.volumetric_clouds_sparsity = v;
        }
        if let Some(v) = get("volumetric_clouds_anvil_amount").and_then(|v| v.parse().ok()) {
            s.volumetric_clouds_anvil_amount = v;
        }
        if let Some(v) = get("volumetric_water_enabled").and_then(parse_flag) {
            s.volumetric_water_enabled = v;
        }
        if let Some(v) =
            get("volumetric_water_quality").and_then(|v| volumetric_water::WaterQuality::parse(&v))
        {
            s.volumetric_water_quality = v;
        }
        if let Some(v) = get("volumetric_water_wave_height").and_then(|v| v.parse().ok()) {
            s.volumetric_water_wave_height = v;
        }
        if let Some(v) = get("volumetric_water_clarity").and_then(|v| v.parse().ok()) {
            s.volumetric_water_clarity = v;
        }
        if let Some(v) = get("volumetric_water_caustics").and_then(|v| v.parse().ok()) {
            s.volumetric_water_caustics = v;
        }
        if let Some(v) = get("volumetric_water_foam").and_then(|v| v.parse().ok()) {
            s.volumetric_water_foam = v;
        }
        if let Some(v) = get("volumetric_water_interaction").and_then(|v| v.parse().ok()) {
            s.volumetric_water_interaction = v;
        }
        if let Some(v) = get("volumetric_water_sss").and_then(|v| v.parse().ok()) {
            s.volumetric_water_sss = v;
        }
        if let Some(v) = get("volumetric_water_brightness").and_then(|v| v.parse().ok()) {
            s.volumetric_water_brightness = v;
        }
        if let Some(v) = get("volumetric_water_blue_tint").and_then(|v| v.parse().ok()) {
            s.volumetric_water_blue_tint = v;
        }
        if let Some(v) = get("volumetric_water_curl_waves").and_then(|v| v.parse::<u8>().ok()) {
            s.volumetric_water_curl_waves = v != 0;
        }
        if let Some(v) = get("canopy_fog_enabled").and_then(parse_flag) {
            s.canopy_fog_enabled = v;
        }
        if let Some(v) = get("canopy_sun_quality").and_then(|v| canopy::ShaftQuality::parse(&v)) {
            s.canopy_sun_quality = v;
        }
        if let Some(v) = get("canopy_moon_shafts").and_then(parse_flag) {
            s.canopy_moon_shafts = v;
        }
        let density_uses_new_units = get("canopy_fog_density_v2")
            .and_then(parse_flag)
            .unwrap_or(false);
        if let Some(v) = get("canopy_fog_density").and_then(|v| v.parse::<f32>().ok()) {
            // Older files stored the physical coefficient directly. Convert
            // those values to the new slider units (1.0 == 0.001). Preserve
            // the old default as the new preferred default rather than turning
            // every previously-defaulted profile up to the new slider maximum.
            s.canopy_fog_density = if density_uses_new_units {
                v
            } else if (v - 0.035).abs() <= 1e-6 {
                1.0
            } else {
                v * 1000.0
            };
        }
        if let Some(v) = get("canopy_fog_top_height").and_then(|v| v.parse().ok()) {
            s.canopy_fog_top_height = v;
        }
        if let Some(v) = get("canopy_fog_distance").and_then(|v| v.parse().ok()) {
            s.canopy_fog_distance = v;
        }
        if let Some(v) = get("canopy_fog_start_distance").and_then(|v| v.parse().ok()) {
            s.canopy_fog_start_distance = v;
        }
        if let Some(v) = get("canopy_fog_lowland").and_then(|v| v.parse().ok()) {
            s.canopy_fog_lowland = v;
        }
        if let Some(v) = get("canopy_fog_haze").and_then(|v| v.parse().ok()) {
            s.canopy_fog_haze = v;
        }
        if let Some(v) = get("canopy_fog_pockets").and_then(|v| v.parse().ok()) {
            s.canopy_fog_pockets = v;
        }
        if let Some(v) = get("canopy_shaft_strength")
            .or_else(|| get("canopy_shaft_intensity"))
            .and_then(|v| v.parse().ok())
        {
            s.canopy_shaft_strength = v;
        }
        if let Some(v) = get("canopy_resolution_scale").and_then(|v| v.parse().ok()) {
            s.canopy_resolution_scale = v;
        }
        let mut effects = s.effects;
        for (name, slot) in [
            ("shadows", &mut effects.shadows),
            ("lighting", &mut effects.lighting),
            ("reflections", &mut effects.reflections),
            ("ambient_occlusion", &mut effects.ambient_occlusion),
            ("global_illumination", &mut effects.global_illumination),
            ("contact_shadows", &mut effects.contact_shadows),
            ("moonlit_night", &mut effects.moonlit_night),
            ("twilight_sky", &mut effects.twilight_sky),
        ] {
            if let Some(v) = get(name).and_then(parse_flag) {
                *slot = v;
            }
        }
        s.effects = effects;
        if let Some(v) = get("camera_light_enabled").and_then(parse_flag) {
            s.camera_light_enabled = v;
        }
        if let Some(v) = get("camera_light_intensity").and_then(|v| v.parse().ok()) {
            s.camera_light_intensity = v;
        }
        if let Some(v) = get("camera_light_warmness").and_then(|v| v.parse().ok()) {
            s.camera_light_warmness = v;
        }
        if let Some(v) = get("diagnostics_log").and_then(parse_flag) {
            s.diagnostics_log = v;
        }
        if let Some(dir) = get("sdk_dir") {
            s.sdk_dir = dir.trim().to_string();
        }
        s.sanitise();
        let reset = s.mode != self.settings.mode
            || s.reconstruction != self.settings.reconstruction
            || s.samples != self.settings.samples
            || s.replace_raster != self.settings.replace_raster
            || s.point_light_shadows != self.settings.point_light_shadows
            || s.debug_view != self.settings.debug_view
            || s.canopy_fog_enabled != self.settings.canopy_fog_enabled
            || s.canopy_sun_quality != self.settings.canopy_sun_quality
            || s.canopy_moon_shafts != self.settings.canopy_moon_shafts
            || s.canopy_resolution_scale != self.settings.canopy_resolution_scale
            || s.canopy_fog_density != self.settings.canopy_fog_density
            || s.canopy_fog_top_height != self.settings.canopy_fog_top_height
            || s.canopy_fog_distance != self.settings.canopy_fog_distance
            || s.canopy_fog_start_distance != self.settings.canopy_fog_start_distance
            || s.canopy_fog_lowland != self.settings.canopy_fog_lowland
            || s.canopy_fog_haze != self.settings.canopy_fog_haze
            || s.canopy_fog_pockets != self.settings.canopy_fog_pockets
            || s.canopy_shaft_strength != self.settings.canopy_shaft_strength
            || s.godrays_enabled != self.settings.godrays_enabled
            || s.godrays_intensity != self.settings.godrays_intensity
            || s.godrays_medium_density != self.settings.godrays_medium_density
            || s.godrays_medium_height != self.settings.godrays_medium_height
            || s.godrays_max_distance != self.settings.godrays_max_distance
            || s.godrays_quality != self.settings.godrays_quality
            || s.godrays_moon_enabled != self.settings.godrays_moon_enabled
            || s.volumetric_clouds_enabled != self.settings.volumetric_clouds_enabled
            || s.volumetric_clouds_quality != self.settings.volumetric_clouds_quality
            || s.volumetric_clouds_style != self.settings.volumetric_clouds_style
            || s.volumetric_water_enabled != self.settings.volumetric_water_enabled
            || s.volumetric_water_quality != self.settings.volumetric_water_quality;
        self.settings = s;
        if reset {
            self.pending_reset = true;
        }
        let (sdk_dir, fallback_note) =
            resolve_sdk_dir_with_note(&self.settings.sdk_dir, &self.sdk_dir);
        self.sdk_dir = sdk_dir;
        self.sdk_fallback_note = fallback_note;
    }
}

fn parse_flag(value: String) -> Option<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// The folder the reconstruction SDKs load from.
///
/// Same precedence as the upscalers: the explicit setting, then
/// `PW_UPSCALER_SDK_DIR`, then `<exe>/sdk`. A setting that points somewhere
/// without the DLLs is still honoured — the availability probe decides whether
/// the provider can actually run, so the tab can explain the mistake instead of
/// silently ignoring it.
pub fn resolve_sdk_dir(configured: &str, fallback: &Path) -> PathBuf {
    resolve_sdk_dir_with_note(configured, fallback).0
}

/// Resolve the reconstruction SDK folder, returning an optional diagnostic note
/// when `PW_UPSCALER_SDK_DIR` does not contain `nvngx_dlssd.dll` and `<exe>/sdk`
/// does, so the status line can explain the fallback.
pub fn resolve_sdk_dir_with_note(configured: &str, fallback: &Path) -> (PathBuf, Option<String>) {
    let env_dir = std::env::var("PW_UPSCALER_SDK_DIR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    resolve_sdk_dir_with_env(configured, fallback, env_dir.as_deref())
}

fn resolve_sdk_dir_with_env(
    configured: &str,
    fallback: &Path,
    env_dir: Option<&Path>,
) -> (PathBuf, Option<String>) {
    let configured = configured.trim();
    if !configured.is_empty() {
        return (PathBuf::from(configured), None);
    }
    // `<exe dir>/sdk` when the fallback path is already a directory, else the
    // fallback's own `sdk` child; both spellings appear in the host's callers.
    let exe_sdk = if fallback.ends_with("sdk") {
        fallback.to_path_buf()
    } else {
        fallback.join("sdk")
    };
    if let Some(dir) = env_dir {
        let env_has_dlssd = dir.join("nvngx_dlssd.dll").is_file();
        let exe_has_dlssd = exe_sdk.join("nvngx_dlssd.dll").is_file();
        if !env_has_dlssd && exe_has_dlssd {
            let note = format!(
                "PW_UPSCALER_SDK_DIR ({}) lacked nvngx_dlssd.dll; fell back to {}",
                dir.display(),
                exe_sdk.display(),
            );
            return (exe_sdk, Some(note));
        }
        if !env_has_dlssd && fallback.join("nvngx_dlssd.dll").is_file() {
            let note = format!(
                "PW_UPSCALER_SDK_DIR ({}) lacked nvngx_dlssd.dll; fell back to {}",
                dir.display(),
                fallback.display(),
            );
            return (fallback.to_path_buf(), Some(note));
        }
        return (dir.to_path_buf(), None);
    }
    if !exe_sdk.join("nvngx_dlssd.dll").is_file() && fallback.join("nvngx_dlssd.dll").is_file() {
        return (fallback.to_path_buf(), None);
    }
    (exe_sdk, None)
}

fn resolve_sdk_dir_candidates(upscale_sdk_dir: &Path, exe_dir: &Path) -> (PathBuf, Option<String>) {
    let env_dir = std::env::var("PW_UPSCALER_SDK_DIR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let exe_sdk = if exe_dir.ends_with("sdk") {
        exe_dir.to_path_buf()
    } else {
        exe_dir.join("sdk")
    };
    let mut candidates: Vec<PathBuf> = Vec::new();
    if !upscale_sdk_dir.as_os_str().is_empty() {
        candidates.push(upscale_sdk_dir.to_path_buf());
    }
    if let Some(ref d) = env_dir {
        if !candidates.contains(d) {
            candidates.push(d.clone());
        }
    }
    if !candidates.contains(&exe_sdk) {
        candidates.push(exe_sdk.clone());
    }
    if !candidates.contains(&exe_dir.to_path_buf()) {
        candidates.push(exe_dir.to_path_buf());
    }
    for dir in &candidates {
        if dir.join("nvngx_dlssd.dll").is_file() {
            let note = if let Some(first) = candidates.first() {
                if first != dir {
                    Some(format!(
                        "{} lacked nvngx_dlssd.dll; using {}",
                        first.display(),
                        dir.display()
                    ))
                } else {
                    None
                }
            } else {
                None
            };
            return (dir.clone(), note);
        }
    }
    if !upscale_sdk_dir.as_os_str().is_empty() {
        (upscale_sdk_dir.to_path_buf(), None)
    } else {
        resolve_sdk_dir_with_env("", exe_dir, env_dir.as_deref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn module() -> Raywatcher {
        Raywatcher::default()
    }

    #[test]
    fn completed_raywatcher_initialization_hides_the_progress_bar() {
        let mut m = module();
        m.set_init_progress(Some((0.99, "Finishing GPU setup".into())));
        assert!(m.init_progress.is_some());
        m.set_init_progress(Some((1.0, "Hardware ray tracing is ready".into())));
        assert!(m.init_progress.is_none());
        m.set_init_progress(None);
        assert!(m.init_progress.is_none());
    }

    #[test]
    fn temporal_reconstruction_only_requests_upscaler_mip_bias_when_core_rays_are_active() {
        let mut m = module();
        let mut s = m.settings().clone();
        s.mode = RayTracingMode::Software;
        s.effects = plan::Effects {
            shadows: true,
            ..plan::Effects::NONE
        };
        for provider in [
            RayReconstruction::DlssRayReconstruction,
            RayReconstruction::FsrRayRegeneration,
        ] {
            s.reconstruction = provider;
            m.set_settings(s.clone());
            assert!(m.temporal_reconstruction_active());
        }

        s.reconstruction = RayReconstruction::Off;
        m.set_settings(s.clone());
        assert!(!m.temporal_reconstruction_active());

        s.reconstruction = RayReconstruction::DlssRayReconstruction;
        s.mode = RayTracingMode::Off;
        m.set_settings(s.clone());
        assert!(!m.temporal_reconstruction_active());

        s.mode = RayTracingMode::Software;
        s.effects = plan::Effects::NONE;
        m.set_settings(s);
        assert!(!m.temporal_reconstruction_active());
    }

    #[test]
    fn a_fresh_module_is_off_and_changes_nothing() {
        let mut m = module();
        m.configure(true, (true, true));
        assert_eq!(m.settings().mode, RayTracingMode::Off);
        let status = m.status((1920, 1080), false);
        assert!(!status.active);
        assert_eq!(status.overrides, frame::RasterOverrides::NONE);
        assert_eq!(status.summary, "off");
        assert!(status.note.is_none());
    }

    #[test]
    fn default_enabled_frame_preserves_raster_terms_identical_to_disabled() {
        let mut off_mod = module();
        off_mod.configure(true, (true, true));
        let disabled = off_mod.status((1920, 1080), false);

        let mut on_mod = module();
        on_mod.configure(true, (true, true));
        let mut s = on_mod.settings().clone();
        s.mode = RayTracingMode::Hardware;
        assert!(!s.replace_raster, "layered mode must be the default");
        on_mod.set_settings(s);
        let enabled = on_mod.status((1920, 1080), false);

        assert!(enabled.active);
        assert_eq!(
            enabled.overrides.directional_light,
            disabled.overrides.directional_light
        );
        assert_eq!(enabled.overrides.ambient, disabled.overrides.ambient);
        assert!(enabled.overrides.reflection_pass);
        assert!(!disabled.overrides.reflection_pass);
        assert_eq!(enabled.overrides.occlusion, disabled.overrides.occlusion);
        assert!(
            enabled.overrides.suppress_baked_shadows,
            "Phase 5 single shadow source suppresses baked lightmaps when RT shadows are active"
        );
        assert_eq!(enabled.plan.render, (1920, 1080));
        assert_eq!(enabled.plan.grid, (1920, 1080));
    }

    #[test]
    fn software_mode_layers_by_default_and_only_replaces_when_opted_in() {
        let mut m = module();
        m.configure(false, (false, false));
        let mut s = m.settings().clone();
        s.mode = RayTracingMode::Software;
        m.set_settings(s);
        let layered = m.status((1920, 1080), false);
        assert!(layered.active);
        assert!(!layered.overrides.directional_light);
        assert!(!layered.overrides.ambient);
        assert!(layered.overrides.reflection_pass);
        assert!(!layered.overrides.occlusion);
        assert!(layered.overrides.suppress_baked_shadows);
        assert_eq!(layered.plan.render, (1920, 1080));
        assert_eq!(layered.plan.grid, (960, 540));
        assert!(layered.summary.contains("Software"));
        assert!(layered.summary.contains("960x540"));

        // Opting into `replace_raster` removes the raster sun/ambient/reflection terms.
        let mut s = m.settings().clone();
        s.replace_raster = true;
        m.set_settings(s);
        let replaced = m.status((1920, 1080), false);
        assert!(replaced.active);
        assert!(replaced.overrides.directional_light);
        assert!(replaced.overrides.ambient);
        assert!(replaced.overrides.reflection_pass);
    }

    #[test]
    fn volumetrics_only_status_reports_each_actual_layer_resolution() {
        let mut m = module();
        m.configure(false, (false, false));
        let mut s = m.settings().clone();
        s.mode = RayTracingMode::Software;
        s.effects = plan::Effects::NONE;
        s.canopy_fog_enabled = true;
        s.canopy_fog_density = 0.7;
        s.canopy_fog_distance = 2048.0;
        s.canopy_resolution_scale = 4;
        s.godrays_enabled = true;
        m.set_settings(s);
        let status = m.status((1920, 1080), false);
        assert!(status.active);
        assert!(status.summary.contains("canopy fog 480x270"));
        assert!(status.summary.contains("god rays 1920x1080"));
    }

    #[test]
    fn hardware_degrades_to_software_without_ray_queries_and_says_why() {
        let mut m = module();
        // The mode is only downgraded by `configure`, which runs when the
        // device exists; `set_settings` records what the user asked for.
        m.configure(false, (false, false));
        let mut s = m.settings().clone();
        s.mode = RayTracingMode::Hardware;
        m.set_settings(s);
        m.configure(false, (false, false));
        assert_eq!(m.settings().mode, RayTracingMode::Software);
        assert!(m.hardware_note().is_some());
        // ...and a later attempt through `effective_mode` still degrades.
        let mut s = m.settings().clone();
        s.mode = RayTracingMode::Hardware;
        m.set_settings(s);
        assert_eq!(m.effective_mode(), RayTracingMode::Software);
        assert!(m.status((1280, 720), false).active);
        // With the feature, the same settings trace at full rate.
        m.configure(true, (false, false));
        let mut s = m.settings().clone();
        s.mode = RayTracingMode::Hardware;
        m.set_settings(s);
        assert_eq!(m.effective_mode(), RayTracingMode::Hardware);
        assert_eq!(m.status((1280, 720), false).plan.grid, (1280, 720));
        assert!(m.hardware_note().is_none());
    }

    #[test]
    fn a_provider_that_is_not_installed_cannot_stay_selected() {
        let mut m = module();
        let mut s = m.settings().clone();
        s.mode = RayTracingMode::Software;
        s.reconstruction = RayReconstruction::DlssRayReconstruction;
        m.set_settings(s);
        // No SDKs: the selection falls back to the in-house denoiser.
        m.configure(false, (false, false));
        assert_eq!(m.settings().reconstruction, RayReconstruction::Off);
        // With the DLLs, the same choice survives.
        let mut s = m.settings().clone();
        s.reconstruction = RayReconstruction::FsrRayRegeneration;
        m.set_settings(s);
        m.configure(false, (true, true));
        assert_eq!(
            m.settings().reconstruction,
            RayReconstruction::FsrRayRegeneration
        );
        assert_eq!(
            m.status((1280, 720), false).plan.reconstruction,
            RayReconstruction::FsrRayRegeneration
        );
    }

    #[test]
    fn every_effect_switch_reaches_the_overrides_when_replace_opted_in() {
        let mut m = module();
        m.configure(false, (false, false));
        let mut s = m.settings().clone();
        s.mode = RayTracingMode::Software;
        s.replace_raster = true;
        m.set_settings(s);
        let all = m.status((640, 360), false);
        assert!(all.overrides.any());
        // Turning everything off leaves the raster world alone.
        let mut s = m.settings().clone();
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
        m.set_settings(s);
        let none = m.status((640, 360), false);
        assert!(!none.active);
        assert_eq!(none.overrides, frame::RasterOverrides::NONE);
        assert!(none.note.is_some(), "the tab must explain the empty state");
    }

    #[test]
    fn settings_round_trip_through_the_file_format() {
        let mut m = module();
        m.configure(true, (true, true));
        let mut s = m.settings().clone();
        s.mode = RayTracingMode::Hardware;
        s.reconstruction = RayReconstruction::DlssRayReconstruction;
        s.bounces = 4;
        s.samples = 2;
        s.denoise_iterations = 5;
        s.effects.reflections = false;
        s.effects.contact_shadows = false;
        s.effects.moonlit_night = false;
        s.canopy_fog_enabled = true;
        s.godrays_enabled = true;
        s.godrays_intensity = 2.25;
        s.godrays_medium_density = 0.00073;
        s.godrays_medium_height = 1152.0;
        s.godrays_max_distance = 3072.0;
        s.godrays_quality = godrays::GodRayQuality::High;
        s.godrays_moon_enabled = false;
        s.canopy_sun_quality = canopy::ShaftQuality::High;
        s.canopy_moon_shafts = false;
        s.canopy_fog_density = 0.082;
        s.canopy_fog_top_height = 730.0;
        s.canopy_fog_distance = 1536.0;
        s.canopy_fog_start_distance = 96.0;
        s.canopy_fog_lowland = 1.1;
        s.canopy_fog_haze = 0.8;
        s.canopy_fog_pockets = 0.6;
        s.canopy_shaft_strength = 2.5;
        s.canopy_resolution_scale = 8;
        s.sun_radius_degrees = 1.5;
        m.set_settings(s.clone());
        let mut text = String::new();
        m.encode(&mut text);
        assert!(text.contains("[raywatcher]"));
        let mut restored = module();
        restored.configure(true, (true, true));
        restored.decode(|key| {
            text.lines()
                .find_map(|line| line.strip_prefix(&format!("{key}=")))
                .map(str::to_string)
        });
        assert_eq!(restored.settings(), &s);
    }

    #[test]
    fn legacy_default_off_godrays_are_migrated_but_new_opt_out_is_preserved() {
        let mut migrated = module();
        migrated.decode(|key| match key {
            "godrays_enabled" => Some("0".into()),
            _ => None,
        });
        assert!(
            migrated.settings().godrays_enabled,
            "the old implicit default-off value must not disable the new feature"
        );

        let mut opted_out = module();
        opted_out.decode(|key| match key {
            "godrays_enabled" => Some("0".into()),
            "godrays_enabled_v2" => Some("0".into()),
            _ => None,
        });
        assert!(!opted_out.settings().godrays_enabled);

        let mut encoded = String::new();
        opted_out.encode(&mut encoded);
        assert!(encoded.lines().any(|line| line == "godrays_enabled_v2=0"));
    }

    #[test]
    fn changing_canopy_fog_distance_invalidates_temporal_history() {
        let mut m = module();
        assert!(m.take_history_reset());
        let mut settings = m.settings().clone();
        settings.canopy_fog_distance = 768.0;
        m.set_settings(settings);
        assert!(m.take_history_reset());
    }

    #[test]
    fn changing_canopy_fog_start_distance_invalidates_temporal_history() {
        let mut m = module();
        assert!(m.take_history_reset());
        let mut settings = m.settings().clone();
        settings.canopy_fog_start_distance = 96.0;
        m.set_settings(settings);
        assert!(m.take_history_reset());
    }

    #[test]
    fn legacy_shaft_intensity_setting_is_loaded_as_visibility_strength() {
        let mut m = module();
        m.decode(|key| match key {
            "canopy_shaft_intensity" => Some("2.5".into()),
            _ => None,
        });
        assert_eq!(m.settings().canopy_shaft_strength, 2.5);
    }

    #[test]
    fn legacy_canopy_density_is_migrated_to_thousandth_slider_units() {
        let mut m = module();
        m.decode(|key| match key {
            "canopy_fog_density" => Some("0.001".into()),
            "canopy_resolution_scale" => Some("1".into()),
            _ => None,
        });
        assert_eq!(m.settings().canopy_fog_density, 1.0);
        assert_eq!(m.settings().canopy_resolution_scale, 1);
    }

    #[test]
    fn a_corrupt_settings_file_keeps_defaults_and_is_clamped() {
        let mut m = module();
        m.configure(true, (true, true));
        m.decode(|key| match key {
            "mode" => Some("nonsense".into()),
            "bounces" => Some("999".into()),
            "samples" => Some("0".into()),
            "denoise_iterations" => Some("99".into()),
            "sun_radius" => Some("NaN".into()),
            "shadows" => Some("maybe".into()),
            "ambient_strength" => Some("1e9".into()),
            "canopy_fog_density" => Some("NaN".into()),
            "canopy_fog_top_height" => Some("90000".into()),
            "canopy_fog_distance" => Some("NaN".into()),
            "canopy_fog_start_distance" => Some("NaN".into()),
            "canopy_shaft_strength" => Some("-1".into()),
            "canopy_resolution_scale" => Some("3".into()),
            _ => None,
        });
        let s = m.settings();
        assert_eq!(s.mode, RayTracingMode::Off);
        assert_eq!(s.bounces, BOUNCES_RANGE.1);
        assert_eq!(s.samples, SAMPLES_RANGE.0);
        assert_eq!(s.denoise_iterations, DENOISE_RANGE.1);
        assert_eq!(s.sun_radius_degrees, 0.6);
        assert!(s.effects.shadows, "an unparseable flag keeps the default");
        assert_eq!(s.ambient_strength, 2.);
        assert_eq!(s.canopy_fog_density, 1.0);
        assert_eq!(s.canopy_fog_top_height, 8192.0);
        assert_eq!(s.canopy_fog_distance, plan::DEFAULT_CANOPY_FOG_DISTANCE);
        assert_eq!(s.canopy_fog_start_distance, 0.0);
        assert_eq!(s.canopy_shaft_strength, 0.0);
        assert_eq!(s.canopy_resolution_scale, 2);
        assert!(!s.canopy_fog_enabled, "optional fog stays off by default");
    }

    #[test]
    fn the_history_reset_is_consumed_once() {
        let mut m = module();
        assert!(m.take_history_reset(), "the first frame starts clean");
        assert!(!m.take_history_reset());
        m.reset_history();
        assert!(m.take_history_reset());
        assert!(!m.take_history_reset());
        // Changing the mode or the provider also resets, because the image
        // being accumulated changes meaning.
        let mut s = m.settings().clone();
        s.mode = RayTracingMode::Software;
        m.set_settings(s);
        assert!(m.take_history_reset());
    }

    #[test]
    fn the_sdk_folder_follows_the_upscalers_precedence() {
        let exe = Path::new("/games/pwe");
        assert_eq!(resolve_sdk_dir("", exe), PathBuf::from("/games/pwe/sdk"));
        assert_eq!(
            resolve_sdk_dir("  /custom/sdk  ", exe),
            PathBuf::from("/custom/sdk")
        );
        // A caller that already passes the sdk folder does not get a nested one.
        assert_eq!(
            resolve_sdk_dir("", Path::new("/games/pwe/sdk")),
            PathBuf::from("/games/pwe/sdk")
        );
    }

    #[test]
    fn the_frame_counter_advances_and_wraps() {
        let mut m = module();
        assert_eq!(m.frame_index(), 0);
        m.next_frame();
        m.next_frame();
        assert_eq!(m.frame_index(), 2);
        m.frame = u32::MAX;
        m.next_frame();
        assert_eq!(m.frame_index(), 0);
    }

    #[test]
    fn pw_upscaler_sdk_dir_without_dlssd_falls_back_to_exe_sdk() {
        let root = std::env::temp_dir().join(format!("pwe_rw_sdk_fallback_{}", std::process::id()));
        let env_dir = root.join("env_empty");
        let exe_dir = root.join("exe_bin");
        let exe_sdk = exe_dir.join("sdk");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&env_dir).unwrap();
        std::fs::create_dir_all(&exe_sdk).unwrap();
        std::fs::write(exe_sdk.join("nvngx_dlssd.dll"), b"stub").unwrap();

        let (resolved, note) = resolve_sdk_dir_with_env("", &exe_dir, Some(&env_dir));
        assert_eq!(resolved, exe_sdk);
        let note = note.expect("fallback note must be populated when falling back to <exe>/sdk");
        assert!(
            note.contains("nvngx_dlssd.dll"),
            "fallback note should mention nvngx_dlssd.dll: {note}"
        );

        // When env_dir DOES contain nvngx_dlssd.dll, keep env_dir with no fallback note.
        std::fs::write(env_dir.join("nvngx_dlssd.dll"), b"stub").unwrap();
        let (resolved2, note2) = resolve_sdk_dir_with_env("", &exe_dir, Some(&env_dir));
        assert_eq!(resolved2, env_dir);
        assert!(note2.is_none());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn sync_sdk_dir_finds_nvngx_dlssd_in_upscale_sdk_dir() {
        let base = std::env::temp_dir().join(format!("pwe_rw_sync_sdk_{}", std::process::id()));
        let wrong_dir = base.join("game_root");
        let upscale_dir = base.join("upscaler_sdk");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&wrong_dir).unwrap();
        std::fs::create_dir_all(&upscale_dir).unwrap();
        std::fs::write(upscale_dir.join("nvngx_dlssd.dll"), b"stub").unwrap();

        let mut m = Raywatcher::new(&wrong_dir);
        m.sync_sdk_dir(&upscale_dir);
        assert_eq!(m.sdk_dir(), upscale_dir.as_path());
        let (dlss, _) = super::reconstruct::probe_offline_now(m.sdk_dir(), true);
        assert!(
            dlss.available,
            "DLSS RR should be available once synced to upscale_sdk_dir"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn volumetric_clouds_and_water_settings_round_trip_and_sanitise() {
        let mut m = module();
        m.configure(true, (true, true));
        let mut s = m.settings().clone();
        s.mode = RayTracingMode::Software;
        s.effects = plan::Effects::NONE;
        s.canopy_fog_enabled = false;
        s.godrays_enabled = false;
        s.volumetric_clouds_enabled = true;
        s.volumetric_clouds_quality = clouds::CloudQuality::High;
        s.volumetric_clouds_coverage = 0.68;
        s.volumetric_clouds_density = 1.25;
        s.volumetric_clouds_altitude = 820.0;
        s.volumetric_clouds_thickness = 540.0;
        s.volumetric_clouds_wind_speed = 2.1;
        s.volumetric_clouds_silver_lining = 1.4;
        s.volumetric_water_enabled = true;
        s.volumetric_water_quality = volumetric_water::WaterQuality::High;
        s.volumetric_water_wave_height = 1.2;
        s.volumetric_water_clarity = 1.6;
        s.volumetric_water_caustics = 1.3;
        s.volumetric_water_foam = 1.1;
        s.volumetric_water_interaction = 1.75;
        s.volumetric_water_sss = 1.25;
        m.set_settings(s.clone());
        let status = m.status((1920, 1080), false);
        assert!(status.active);
        assert!(status.summary.contains("clouds 960x540"));
        assert!(status.summary.contains("water 1920x1080"));

        let mut text = String::new();
        m.encode(&mut text);
        let mut restored = module();
        restored.configure(true, (true, true));
        restored.decode(|key| {
            text.lines()
                .find_map(|line| line.strip_prefix(&format!("{key}=")))
                .map(str::to_string)
        });
        assert_eq!(restored.settings(), &s);

        let mut corrupt = module();
        corrupt.decode(|key| match key {
            "volumetric_clouds_coverage" => Some("99.0".into()),
            "volumetric_clouds_density" => Some("NaN".into()),
            "volumetric_clouds_quality" => Some("bogus".into()),
            "volumetric_water_clarity" => Some("-5.0".into()),
            "volumetric_water_wave_height" => Some("NaN".into()),
            _ => None,
        });
        assert_eq!(corrupt.settings().volumetric_clouds_coverage, 1.0);
        assert_eq!(corrupt.settings().volumetric_clouds_density, 0.85);
        assert_eq!(
            corrupt.settings().volumetric_clouds_quality,
            clouds::CloudQuality::Medium
        );
        assert_eq!(corrupt.settings().volumetric_water_clarity, 0.1);
        assert_eq!(corrupt.settings().volumetric_water_wave_height, 0.75);
    }

    #[test]
    fn camera_light_warmness_and_toggle_work() {
        let mut m = module();
        assert!(!m.settings().camera_light_enabled);
        assert!(m.toggle_camera_light());
        assert!(m.settings().camera_light_enabled);
        assert!(!m.toggle_camera_light());
        assert!(!m.settings().camera_light_enabled);

        let mut s = m.settings().clone();
        s.camera_light_warmness = -1.0;
        let hot = plan::camera_light_rgb(s.camera_light_warmness);
        assert!(
            hot[0] > hot[2] * 3.0,
            "warmness=-1 should be hot red: {hot:?}"
        );

        s.camera_light_warmness = 0.0;
        let neutral = plan::camera_light_rgb(s.camera_light_warmness);
        assert!(
            (neutral[0] - 1.0).abs() < 1e-4
                && (neutral[1] - 0.97).abs() < 1e-4
                && (neutral[2] - 0.94).abs() < 1e-4
        );

        s.camera_light_warmness = 1.0;
        let cold = plan::camera_light_rgb(s.camera_light_warmness);
        assert!(
            cold[2] > cold[0] * 3.0,
            "warmness=+1 should be cold blue: {cold:?}"
        );
    }
}
