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
pub mod denoise;
pub mod dxr;
pub mod frame;
pub mod harvest;
pub mod plan;
pub mod scene_cache;
pub mod shade;

#[cfg(not(target_arch = "wasm32"))]
pub(super) mod shader_cache;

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
            || settings.volumetric_fog != self.settings.volumetric_fog
            || settings.volumetric_fog_half_resolution
                != self.settings.volumetric_fog_half_resolution
            || settings.volumetric_fog_density != self.settings.volumetric_fog_density
            || settings.volumetric_fog_max_range != self.settings.volumetric_fog_max_range
            || settings.volumetric_fog_wind_speed != self.settings.volumetric_fog_wind_speed
            || settings.volumetric_fog_weather != self.settings.volumetric_fog_weather
            || settings.volumetric_fog_regions != self.settings.volumetric_fog_regions
            || settings.volumetric_fog_anisotropy != self.settings.volumetric_fog_anisotropy
            || settings.volumetric_fog_scattering_albedo
                != self.settings.volumetric_fog_scattering_albedo
            || settings.volumetric_fog_ambient_strength
                != self.settings.volumetric_fog_ambient_strength
            || settings.volumetric_fog_multiple_scattering
                != self.settings.volumetric_fog_multiple_scattering
            || settings.volumetric_fog_absorption_tint
                != self.settings.volumetric_fog_absorption_tint
            || settings.volumetric_fog_emission_colour
                != self.settings.volumetric_fog_emission_colour
            || settings.volumetric_fog_emission_strength
                != self.settings.volumetric_fog_emission_strength
            || settings.volumetric_fog_light_radius_scale
                != self.settings.volumetric_fog_light_radius_scale
            || settings.volumetric_fog_local_light_strength
                != self.settings.volumetric_fog_local_light_strength
            || settings.volumetric_fog_volumes != self.settings.volumetric_fog_volumes
            || settings.debug_view != self.settings.debug_view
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
        self.gpu_init_error = error;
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
                "Raywatcher is on but no effect is enabled, so the raster world is drawn unchanged."
                    .to_string(),
            )
        } else if self.scene_building {
            Some("updating ray scene in background...".to_string())
        } else if plan.effects.count() < self.settings.effects.count() {
            Some("Some effects could not be planned this frame.".to_string())
        } else {
            None
        };
        let summary = if plan.trace {
            format!(
                "{} | {}x{} rays | {} bounce{} | {}",
                self.effective_mode().label(),
                plan.grid.0,
                plan.grid.1,
                plan.bounces,
                if plan.bounces == 1 { "" } else { "s" },
                plan.reconstruction.label(),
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
                    egui::SelectableLabel::new(settings.mode == mode, mode.label()),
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
        changed_effects |= ui
            .checkbox(&mut settings.volumetric_fog, "Volumetric fog")
            .on_hover_text("Ray-marches a heterogeneous, shadowed medium lit by the active sun or moon and nearby scene lights.")
            .changed();
        if settings.volumetric_fog {
            egui::CollapsingHeader::new("Volumetric fog quality")
                .default_open(false)
                .show(ui, |ui| {
                    ui.checkbox(
                        &mut settings.volumetric_fog_half_resolution,
                        "Half-resolution fog",
                    )
                    .on_hover_text(
                        "Uses the shared Raywatcher ray grid at half resolution or lower, then reconstructs with depth- and normal-aware filtering. Disable for full resolution; because the G-buffer is shared, this also increases the resolution of the other ray-traced effects.",
                    );
                    ui.add(
                        egui::Slider::new(&mut settings.volumetric_fog_density, 0.1..=3.0)
                            .text("Density"),
                    );
                    ui.add(
                        egui::Slider::new(&mut settings.volumetric_fog_max_range, 80.0..=480.0)
                            .text("Maximum camera range"),
                    );
                    ui.add(
                        egui::Slider::new(&mut settings.volumetric_fog_wind_speed, 0.0..=4.0)
                            .text("Wind speed"),
                    );
                    ui.checkbox(&mut settings.volumetric_fog_weather, "Weather density influence");
                    ui.checkbox(&mut settings.volumetric_fog_regions, "Regional density variation");
                    ui.add(egui::Slider::new(&mut settings.volumetric_fog_anisotropy, -0.2..=0.85)
                        .text("Scattering anisotropy"));
                    ui.add(egui::Slider::new(&mut settings.volumetric_fog_scattering_albedo, 0.0..=1.0)
                        .text("Scattering albedo"));
                    ui.add(egui::Slider::new(&mut settings.volumetric_fog_ambient_strength, 0.0..=2.0)
                        .text("Sky / ambient scattering"));
                    ui.add(egui::Slider::new(&mut settings.volumetric_fog_multiple_scattering, 0.0..=1.0)
                        .text("Density-dependent multiple scattering"));
                    ui.separator();
                    ui.label("Absorption tint (RGB)");
                    for (channel, label) in ["Red", "Green", "Blue"].into_iter().enumerate() {
                        ui.add(egui::Slider::new(&mut settings.volumetric_fog_absorption_tint[channel], 0.05..=4.0)
                            .text(label));
                    }
                    ui.label("Fog self-emission (RGB)");
                    for (channel, label) in ["Red", "Green", "Blue"].into_iter().enumerate() {
                        ui.add(egui::Slider::new(&mut settings.volumetric_fog_emission_colour[channel], 0.0..=4.0)
                            .text(label));
                    }
                    ui.add(egui::Slider::new(&mut settings.volumetric_fog_emission_strength, 0.0..=4.0)
                        .text("Emission strength"));
                    ui.separator();
                    ui.add(egui::Slider::new(&mut settings.volumetric_fog_light_radius_scale, 0.25..=4.0)
                        .text("Volumetric light source radius"));
                    ui.add(egui::Slider::new(&mut settings.volumetric_fog_local_light_strength, 0.0..=4.0)
                        .text("Local-light scattering"));
                    ui.separator();
                    ui.label(format!(
                        "Local fog volumes ({}/{})",
                        settings.volumetric_fog_volumes.len(),
                        frame::MAX_LOCAL_FOG_VOLUMES
                    ));
                    ui.label("Spherical regions add density independently of the procedural atmosphere.");
                    let mut remove_volume = None;
                    for (index, volume) in settings.volumetric_fog_volumes.iter_mut().enumerate() {
                        ui.horizontal(|ui| {
                            ui.label(format!("#{index}"));
                            ui.add(egui::DragValue::new(&mut volume.center.x).speed(1.0).prefix("X "));
                            ui.add(egui::DragValue::new(&mut volume.center.y).speed(1.0).prefix("Y "));
                            ui.add(egui::DragValue::new(&mut volume.center.z).speed(1.0).prefix("Z "));
                            if ui.small_button("Remove").clicked() {
                                remove_volume = Some(index);
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.add(egui::DragValue::new(&mut volume.radius).speed(1.0).clamp_range(0.0..=4096.0).prefix("Radius "));
                            ui.add(egui::DragValue::new(&mut volume.density).speed(0.05).clamp_range(0.0..=4.0).prefix("Density "));
                            ui.add(egui::DragValue::new(&mut volume.edge_softness).speed(0.01).clamp_range(0.02..=1.0).prefix("Edge "));
                        });
                    }
                    if let Some(index) = remove_volume {
                        settings.volumetric_fog_volumes.remove(index);
                    }
                    if settings.volumetric_fog_volumes.len() < frame::MAX_LOCAL_FOG_VOLUMES
                        && ui.button("Add local fog sphere").clicked()
                    {
                        settings.volumetric_fog_volumes.push(frame::LocalFogVolume::new(
                            glam::Vec3::ZERO, 40.0, 0.8, 0.25,
                        ));
                    }
                });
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
                    egui::SelectableLabel::new(
                        settings.reconstruction == provider,
                        provider.label(),
                    ),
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
        if self.hardware_initializing {
            ui.colored_label(
                egui::Color32::YELLOW,
                "Preparing Raywatcher GPU pipelines and hardware acceleration structures in the background…",
            );
        }
        let timing = harvest::latest_build_timings();
        if timing.build_id != 0 {
            ui.separator();
            ui.heading("Latest scene-build timings");
            ui.label(
                egui::RichText::new(format!(
                    "Build #{} | {} | CPU worker {:.1} ms | aggregate work {:.1} ms",
                    timing.build_id,
                    if timing.cache_hit {
                        "disk cache hit"
                    } else {
                        "harvested"
                    },
                    timing.cpu_build_ms,
                    timing.total_ms
                ))
                .strong(),
            );
            ui.label(egui::RichText::new(format!(
                "Terrain sampling: {:.2} ms | Tree expansion: {:.2} ms | Real meshes + proxies: {:.2} ms",
                timing.terrain_sampling_ms, timing.tree_harvest_ms, timing.real_mesh_proxy_ms
            )).small().monospace());
            ui.label(
                egui::RichText::new(format!(
                    "Near pass: {:.2} ms | BVH: {:.2} ms | GPU upload: {:.2} ms | Shader modules: {:.2} ms | Pipeline prewarm: {:.2} ms",
                    timing.near_pass_ms, timing.bvh_build_ms, timing.gpu_upload_ms, timing.shader_compile_ms, timing.pipeline_prewarm_ms
                ))
                .small()
                .monospace(),
            );
            ui.label(
                egui::RichText::new(format!(
                    "DXR BLAS/TLAS: {:.2} ms | DXR PSO: {:.2} ms | DXR resources: {:.2} ms",
                    timing.dxr_blas_tlas_ms, timing.dxr_pso_compile_ms, timing.dxr_resources_ms
                ))
                .small()
                .monospace(),
            );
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
        let effects = self.settings.effects;
        writeln!(
            out,
            "volumetric_fog={}",
            u8::from(self.settings.volumetric_fog)
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_fog_half_resolution={}",
            u8::from(self.settings.volumetric_fog_half_resolution)
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_fog_density={}",
            self.settings.volumetric_fog_density
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_fog_max_range={}",
            self.settings.volumetric_fog_max_range
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_fog_wind_speed={}",
            self.settings.volumetric_fog_wind_speed
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_fog_weather={}",
            u8::from(self.settings.volumetric_fog_weather)
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_fog_regions={}",
            u8::from(self.settings.volumetric_fog_regions)
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_fog_anisotropy={}",
            self.settings.volumetric_fog_anisotropy
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_fog_scattering_albedo={}",
            self.settings.volumetric_fog_scattering_albedo
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_fog_ambient_strength={}",
            self.settings.volumetric_fog_ambient_strength
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_fog_multiple_scattering={}",
            self.settings.volumetric_fog_multiple_scattering
        )
        .expect("writing Raywatcher settings into String is infallible");
        for (axis, value) in ["r", "g", "b"]
            .into_iter()
            .zip(self.settings.volumetric_fog_absorption_tint)
        {
            writeln!(out, "volumetric_fog_absorption_{axis}={value}")
            .expect("writing Raywatcher settings into String is infallible");
        }
        for (axis, value) in ["r", "g", "b"]
            .into_iter()
            .zip(self.settings.volumetric_fog_emission_colour)
        {
            writeln!(out, "volumetric_fog_emission_{axis}={value}")
            .expect("writing Raywatcher settings into String is infallible");
        }
        writeln!(
            out,
            "volumetric_fog_emission_strength={}",
            self.settings.volumetric_fog_emission_strength
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_fog_light_radius_scale={}",
            self.settings.volumetric_fog_light_radius_scale
        )
        .expect("writing Raywatcher settings into String is infallible");
        writeln!(
            out,
            "volumetric_fog_local_light_strength={}",
            self.settings.volumetric_fog_local_light_strength
        )
        .expect("writing Raywatcher settings into String is infallible");
        for (index, volume) in self.settings.volumetric_fog_volumes.iter().enumerate() {
            writeln!(
                out,
                "volumetric_fog_volume_{index}={},{},{},{},{},{}",
                volume.center.x,
                volume.center.y,
                volume.center.z,
                volume.radius,
                volume.density,
                volume.edge_softness
            )
            .expect("writing Raywatcher settings into String is infallible");
        }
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
        if let Some(v) = get("volumetric_fog").and_then(parse_flag) {
            s.volumetric_fog = v;
        }
        if let Some(v) = get("volumetric_fog_half_resolution").and_then(parse_flag) {
            s.volumetric_fog_half_resolution = v;
        }
        if let Some(v) = get("volumetric_fog_density").and_then(|v| v.parse().ok()) {
            s.volumetric_fog_density = v;
        }
        if let Some(v) = get("volumetric_fog_max_range").and_then(|v| v.parse().ok()) {
            s.volumetric_fog_max_range = v;
        }
        if let Some(v) = get("volumetric_fog_wind_speed").and_then(|v| v.parse().ok()) {
            s.volumetric_fog_wind_speed = v;
        }
        if let Some(v) = get("volumetric_fog_weather").and_then(parse_flag) {
            s.volumetric_fog_weather = v;
        }
        if let Some(v) = get("volumetric_fog_regions").and_then(parse_flag) {
            s.volumetric_fog_regions = v;
        }
        if let Some(v) = get("volumetric_fog_anisotropy").and_then(|v| v.parse().ok()) {
            s.volumetric_fog_anisotropy = v;
        }
        if let Some(v) = get("volumetric_fog_scattering_albedo").and_then(|v| v.parse().ok()) {
            s.volumetric_fog_scattering_albedo = v;
        }
        if let Some(v) = get("volumetric_fog_ambient_strength").and_then(|v| v.parse().ok()) {
            s.volumetric_fog_ambient_strength = v;
        }
        if let Some(v) = get("volumetric_fog_multiple_scattering").and_then(|v| v.parse().ok()) {
            s.volumetric_fog_multiple_scattering = v;
        }
        for (axis, value) in ["r", "g", "b"]
            .into_iter()
            .zip(s.volumetric_fog_absorption_tint.iter_mut())
        {
            if let Some(v) =
                get(&format!("volumetric_fog_absorption_{axis}")).and_then(|v| v.parse().ok())
            {
                *value = v;
            }
        }
        for (axis, value) in ["r", "g", "b"]
            .into_iter()
            .zip(s.volumetric_fog_emission_colour.iter_mut())
        {
            if let Some(v) =
                get(&format!("volumetric_fog_emission_{axis}")).and_then(|v| v.parse().ok())
            {
                *value = v;
            }
        }
        if let Some(v) = get("volumetric_fog_emission_strength").and_then(|v| v.parse().ok()) {
            s.volumetric_fog_emission_strength = v;
        }
        if let Some(v) = get("volumetric_fog_light_radius_scale").and_then(|v| v.parse().ok()) {
            s.volumetric_fog_light_radius_scale = v;
        }
        if let Some(v) = get("volumetric_fog_local_light_strength").and_then(|v| v.parse().ok()) {
            s.volumetric_fog_local_light_strength = v;
        }
        s.volumetric_fog_volumes.clear();
        for index in 0..frame::MAX_LOCAL_FOG_VOLUMES {
            let Some(encoded) = get(&format!("volumetric_fog_volume_{index}")) else {
                continue;
            };
            let values: Option<Vec<f32>> = encoded
                .split(',')
                .map(|part| part.trim().parse::<f32>().ok())
                .collect();
            if let Some(values) = values.filter(|values| values.len() == 6) {
                s.volumetric_fog_volumes.push(frame::LocalFogVolume::new(
                    glam::Vec3::new(values[0], values[1], values[2]),
                    values[3],
                    values[4],
                    values[5],
                ));
            }
        }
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
            || s.volumetric_fog != self.settings.volumetric_fog
            || s.volumetric_fog_half_resolution != self.settings.volumetric_fog_half_resolution
            || s.volumetric_fog_density != self.settings.volumetric_fog_density
            || s.volumetric_fog_max_range != self.settings.volumetric_fog_max_range
            || s.volumetric_fog_wind_speed != self.settings.volumetric_fog_wind_speed
            || s.volumetric_fog_weather != self.settings.volumetric_fog_weather
            || s.volumetric_fog_regions != self.settings.volumetric_fog_regions
            || s.volumetric_fog_anisotropy != self.settings.volumetric_fog_anisotropy
            || s.volumetric_fog_scattering_albedo != self.settings.volumetric_fog_scattering_albedo
            || s.volumetric_fog_ambient_strength != self.settings.volumetric_fog_ambient_strength
            || s.volumetric_fog_multiple_scattering
                != self.settings.volumetric_fog_multiple_scattering
            || s.volumetric_fog_absorption_tint != self.settings.volumetric_fog_absorption_tint
            || s.volumetric_fog_emission_colour != self.settings.volumetric_fog_emission_colour
            || s.volumetric_fog_emission_strength != self.settings.volumetric_fog_emission_strength
            || s.volumetric_fog_light_radius_scale
                != self.settings.volumetric_fog_light_radius_scale
            || s.volumetric_fog_local_light_strength
                != self.settings.volumetric_fog_local_light_strength
            || s.volumetric_fog_volumes != self.settings.volumetric_fog_volumes
            || s.debug_view != self.settings.debug_view;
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
        s.volumetric_fog = false;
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
    fn hardware_degrades_to_software_without_ray_queries_and_says_why() {
        let mut m = module();
        // The mode is only downgraded by `configure`, which runs when the
        // device exists; `set_settings` records what the user asked for.
        m.configure(false, (false, false));
        let mut s = m.settings().clone();
        s.mode = RayTracingMode::Hardware;
        s.volumetric_fog = false;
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
        s.volumetric_fog = false;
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
        s.volumetric_fog = false;
        s.volumetric_fog_half_resolution = false;
        s.volumetric_fog_density = 1.7;
        s.volumetric_fog_max_range = 390.0;
        s.volumetric_fog_wind_speed = 2.3;
        s.volumetric_fog_weather = true;
        s.volumetric_fog_regions = false;
        s.volumetric_fog_anisotropy = 0.64;
        s.volumetric_fog_scattering_albedo = 0.71;
        s.volumetric_fog_ambient_strength = 1.35;
        s.volumetric_fog_multiple_scattering = 0.42;
        s.volumetric_fog_absorption_tint = [0.75, 1.25, 2.0];
        s.volumetric_fog_emission_colour = [0.2, 0.6, 1.1];
        s.volumetric_fog_emission_strength = 0.8;
        s.volumetric_fog_light_radius_scale = 1.75;
        s.volumetric_fog_local_light_strength = 2.2;
        s.volumetric_fog_volumes = vec![
            frame::LocalFogVolume::new(glam::Vec3::new(12.0, 18.0, -6.0), 48.0, 1.25, 0.30),
            frame::LocalFogVolume::new(glam::Vec3::new(-30.0, 4.0, 22.0), 16.0, 0.55, 0.18),
        ];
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
            "volumetric_fog_density" => Some("99".into()),
            "volumetric_fog_max_range" => Some("1".into()),
            "volumetric_fog_wind_speed" => Some("NaN".into()),
            "volumetric_fog_anisotropy" => Some("99".into()),
            "volumetric_fog_scattering_albedo" => Some("-1".into()),
            "volumetric_fog_ambient_strength" => Some("NaN".into()),
            "volumetric_fog_multiple_scattering" => Some("99".into()),
            "volumetric_fog_absorption_r" => Some("99".into()),
            "volumetric_fog_absorption_g" => Some("NaN".into()),
            "volumetric_fog_emission_b" => Some("-1".into()),
            "volumetric_fog_emission_strength" => Some("99".into()),
            "volumetric_fog_light_radius_scale" => Some("0".into()),
            "volumetric_fog_local_light_strength" => Some("NaN".into()),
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
        assert_eq!(s.volumetric_fog_density, 3.0);
        assert_eq!(s.volumetric_fog_max_range, 80.0);
        assert_eq!(s.volumetric_fog_wind_speed, 1.0);
        assert_eq!(s.volumetric_fog_anisotropy, 0.85);
        assert_eq!(s.volumetric_fog_scattering_albedo, 0.0);
        assert_eq!(s.volumetric_fog_ambient_strength, 0.72);
        assert_eq!(s.volumetric_fog_multiple_scattering, 1.0);
        assert_eq!(s.volumetric_fog_absorption_tint, [4.0, 1.0, 1.0]);
        assert_eq!(s.volumetric_fog_emission_colour, [1.0, 0.42, 0.0]);
        assert_eq!(s.volumetric_fog_emission_strength, 4.0);
        assert_eq!(s.volumetric_fog_light_radius_scale, 0.25);
        assert_eq!(s.volumetric_fog_local_light_strength, 1.0);
    }

    #[test]
    fn fog_control_changes_invalidate_temporal_history() {
        let mut m = module();
        assert!(m.take_history_reset());
        let mut settings = m.settings().clone();
        settings.mode = RayTracingMode::Software;
        m.set_settings(settings);
        assert!(
            m.take_history_reset(),
            "enabling the RT mode resets history"
        );

        let mut settings = m.settings().clone();
        settings.volumetric_fog_density = 1.6;
        m.set_settings(settings);
        assert!(
            m.take_history_reset(),
            "density changes reset fog accumulation"
        );

        let mut settings = m.settings().clone();
        settings.volumetric_fog_weather = true;
        m.set_settings(settings);
        assert!(
            m.take_history_reset(),
            "weather changes reset fog accumulation"
        );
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
