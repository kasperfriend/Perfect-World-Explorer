//! Additive camera and lighting controls for in-game photo mode.
use glam::{Vec3, Vec4};
use winit::keyboard::KeyCode;

/// Twenty colour looks, plus the neutral "Off" entry.
pub const FILTER_NAMES: [&str; 21] = [
    "Off", "Vivid", "Warm", "Cool", "Sepia", "Monochrome", "Noir",
    "Vintage", "Faded", "Teal & Orange", "Golden Hour", "Arctic",
    "Forest", "Rose", "Lavender", "Infrared", "Bleach Bypass",
    "Night Vision", "Retro Film", "Cinematic", "Soft Contrast",
];

/// Compact, copyable look state passed from the module to the post-process chain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhotoGrade {
    pub filter: u32,
    pub strength: f32,
    pub exposure_ev: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub vignette: f32,
    pub grain: f32,
}
impl Default for PhotoGrade {
    fn default() -> Self {
        Self {
            filter: 0,
            strength: 0.0,
            exposure_ev: 0.0,
            contrast: 1.0,
            saturation: 1.0,
            vignette: 0.0,
            grain: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum AspectGuide {
    #[default]
    Off,
    FourThree,
    SixteenNine,
    TwentyOneNine,
}

impl AspectGuide {
    fn ratio(self) -> Option<f32> {
        match self {
            Self::Off => None,
            Self::FourThree => Some(4.0 / 3.0),
            Self::SixteenNine => Some(16.0 / 9.0),
            Self::TwentyOneNine => Some(21.0 / 9.0),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::FourThree => "4:3",
            Self::SixteenNine => "16:9",
            Self::TwentyOneNine => "21:9",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PhotoLight {
    pub enabled: bool,
    pub position: Vec3,
    pub direction: Vec3,
    pub colour: [f32; 3],
    pub intensity: f32,
    pub radius: f32,
    pub cone_angle_degrees: f32,
    pub smoothness: f32,
    pub source_size: f32,
}

impl Default for PhotoLight {
    fn default() -> Self {
        Self {
            enabled: false,
            position: Vec3::ZERO,
            direction: Vec3::new(0.0, -0.2, -1.0).normalize(),
            colour: [1.0, 0.83, 0.68],
            intensity: 8.0,
            radius: 55.0,
            cone_angle_degrees: 75.0,
            smoothness: 0.65,
            source_size: 0.55,
        }
    }
}

impl PhotoLight {
    pub fn raytracer_light(self) -> crate::modules::raywatcher::frame::PointLight {
        crate::modules::raywatcher::frame::PointLight {
            position: self.position,
            radius: self.radius.clamp(1.0, 1000.0),
            colour: Vec3::from_array(self.colour).max(Vec3::ZERO),
            intensity: self.intensity.max(0.0),
            // Photographer lights use the active Raywatcher shadow mode; do not
            // expose a redundant per-light shadow switch in photo mode.
            casts_shadow: true,
            direction: self.direction.normalize_or_zero(),
            cone_angle_degrees: self.cone_angle_degrees.clamp(5.0, 175.0),
            smoothness: self.smoothness.clamp(0.0, 1.0),
            source_size: self.source_size.clamp(0.0, 1.35),
        }
    }
}

pub struct Photographer {
    active: bool,
    freeze_world: bool,
    hotkey: KeyCode,
    awaiting_hotkey: bool,
    fov_degrees: f32,
    zoom: f32,
    roll_degrees: f32,
    filter: usize,
    filter_strength: f32,
    exposure_ev: f32,
    contrast: f32,
    saturation: f32,
    vignette: f32,
    grain: f32,
    show_thirds: bool,
    show_center_cross: bool,
    aspect_guide: AspectGuide,
    selected_light: usize,
    lights: [PhotoLight; 3],
    gizmo_drag_origin: [Vec3; 3],
    gizmo_axis_drag_origin: [[Vec3; 3]; 3],
    lights_positioned: bool,
    screenshot_requested: bool,
    panorama_requested: bool,
    upscale_enabled: bool,
    upscale_percent: u32,
}

impl Default for Photographer {
    fn default() -> Self {
        Self {
            active: false,
            freeze_world: true,
            hotkey: KeyCode::KeyP,
            awaiting_hotkey: false,
            fov_degrees: 70.0,
            zoom: 1.0,
            roll_degrees: 0.0,
            filter: 0,
            filter_strength: 1.0,
            exposure_ev: 0.0,
            contrast: 1.0,
            saturation: 1.0,
            vignette: 0.0,
            grain: 0.0,
            show_thirds: false,
            show_center_cross: false,
            aspect_guide: AspectGuide::Off,
            selected_light: 0,
            lights: [
                PhotoLight { enabled: true, ..PhotoLight::default() },
                PhotoLight::default(),
                PhotoLight::default(),
            ],
            gizmo_drag_origin: [Vec3::ZERO; 3],
            gizmo_axis_drag_origin: [[Vec3::ZERO; 3]; 3],
            lights_positioned: false,
            screenshot_requested: false,
            panorama_requested: false,
            upscale_enabled: false,
            upscale_percent: 200,
        }
    }
}

impl Photographer {
    pub fn is_active(&self) -> bool { self.active }
    pub fn take_screenshot_request(&mut self) -> bool {
        std::mem::take(&mut self.screenshot_requested)
    }
    pub fn take_panorama_request(&mut self) -> bool {
        std::mem::take(&mut self.panorama_requested)
    }
    pub fn screenshot_upscale_percent(&self) -> u32 {
        if self.upscale_enabled { self.upscale_percent.clamp(100, 400) } else { 100 }
    }
    pub fn freezes_world(&self) -> bool { self.active && self.freeze_world }
    pub fn roll_radians(&self) -> Option<f32> {
        self.active.then(|| self.roll_degrees.to_radians())
    }
    pub fn grade(&self) -> PhotoGrade {
        if !self.active { return PhotoGrade::default(); }
        PhotoGrade {
            filter: if self.filter > 0 { self.filter as u32 } else { 0 },
            strength: if self.filter > 0 { self.filter_strength.clamp(0.0, 1.0) } else { 0.0 },
            exposure_ev: self.exposure_ev.clamp(-4.0, 4.0),
            contrast: self.contrast.clamp(0.25, 2.0),
            saturation: self.saturation.clamp(0.0, 2.0),
            vignette: self.vignette.clamp(0.0, 1.0),
            grain: self.grain.clamp(0.0, 0.35),
        }
    }
    pub fn fov_y_radians(&self) -> Option<f32> {
        self.active.then(|| {
            (self.fov_degrees.to_radians() / self.zoom.max(0.25))
                .clamp(8.0_f32.to_radians(), 120.0_f32.to_radians())
        })
    }
    pub fn lights(&self) -> &[PhotoLight; 3] { &self.lights }
    pub fn light_count(&self) -> usize {
        if self.active { self.lights.iter().filter(|l| l.enabled).count() } else { 0 }
    }

    pub fn set_active(&mut self, active: bool, camera_pos: Vec3, camera_direction: Vec3) {
        if active && !self.active {
            self.position_lights(camera_pos, camera_direction);
            self.freeze_world = true;
        }
        self.active = active;
        if !active {
            self.awaiting_hotkey = false;
            self.freeze_world = false;
        }
    }

    pub fn key_pressed(
        &mut self, key: KeyCode, camera_pos: Vec3, camera_direction: Vec3, allow_toggle: bool,
    ) -> bool {
        if self.awaiting_hotkey {
            if key == KeyCode::Escape {
                self.awaiting_hotkey = false;
            } else {
                self.hotkey = key;
                self.awaiting_hotkey = false;
            }
            return true;
        }
        if allow_toggle && key == self.hotkey {
            self.set_active(!self.active, camera_pos, camera_direction);
            return true;
        }
        false
    }

    fn position_lights(&mut self, camera_pos: Vec3, camera_direction: Vec3) {
        if self.lights_positioned { return; }
        let forward = camera_direction.normalize_or_zero();
        let forward = if forward.length_squared() > 0.5 { forward } else { Vec3::NEG_Z };
        let right = forward.cross(Vec3::Y).normalize_or_zero();
        let right = if right.length_squared() > 0.5 { right } else { Vec3::X };
        let up = right.cross(forward).normalize_or_zero();
        for (index, light) in self.lights.iter_mut().enumerate() {
            Self::place_light_in_front(light, index, camera_pos, forward, right, up);
        }
        self.lights_positioned = true;
    }

    /// Put a newly enabled light within the camera's current view and aim it
    /// out into the scene. The previous placement put the emitter farther away
    /// than its target, so its spotlight pointed back toward the camera.
    fn place_light_in_front(
        light: &mut PhotoLight,
        index: usize,
        camera_pos: Vec3,
        camera_forward: Vec3,
        camera_right: Vec3,
        camera_up: Vec3,
    ) {
        let forward = camera_forward.normalize_or_zero();
        let forward = if forward.length_squared() > 0.5 { forward } else { Vec3::NEG_Z };
        let right = camera_right.normalize_or_zero();
        let right = if right.length_squared() > 0.5 { right } else { Vec3::X };
        let up = camera_up.normalize_or_zero();
        let up = if up.length_squared() > 0.5 { up } else { right.cross(forward).normalize_or_zero() };

        let side = index as f32 - 1.0;
        light.position = camera_pos
            + forward * 5.0
            + right * (side * 1.5)
            + up * (1.15 + index as f32 * 0.25);
        let target = camera_pos + forward * 24.0 + up * 0.35;
        light.direction = (target - light.position).normalize_or_zero();
    }

    pub fn module_description_ui(&mut self, ui: &mut egui::Ui, camera_pos: Vec3, yaw: f32) {
        ui.label("Photo mode pauses world simulation and opens a floating camera/light workspace.");
        ui.horizontal(|ui| {
            ui.label(format!("Toggle hotkey: {}", hotkey_label(self.hotkey)));
            if ui.button(if self.awaiting_hotkey { "Press a key…" } else { "Change" }).clicked() {
                self.awaiting_hotkey = true;
            }
        });
        if self.awaiting_hotkey {
            ui.label(egui::RichText::new("Press the new key; Escape cancels.").weak());
        }
        if ui.add_sized([190.0, 32.0], egui::Button::new(if self.active { "Exit Photo Mode" } else { "Enter Photo Mode" })).clicked() {
            self.set_active(!self.active, camera_pos, Vec3::new(yaw.sin(), 0.0, -yaw.cos()));
        }
        ui.separator();
        ui.label("Available controls: FOV, optical zoom, 20 colour looks and three independent adjustable spot/area lights.");
    }

    fn camera_controls_ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("Camera");
        ui.add(egui::Slider::new(&mut self.fov_degrees, 25.0..=110.0).text("FOV").suffix("°"));
        ui.add(egui::Slider::new(&mut self.zoom, 0.5..=4.0).text("Optical zoom").logarithmic(true));
        ui.add(egui::Slider::new(&mut self.roll_degrees, -180.0..=180.0).text("Camera roll").suffix("°"));
        ui.horizontal(|ui| {
            if ui.button("Reset camera").clicked() {
                self.fov_degrees = 70.0;
                self.zoom = 1.0;
                self.roll_degrees = 0.0;
            }
            if ui.button("Reset look").clicked() {
                self.filter = 0;
                self.filter_strength = 1.0;
                self.exposure_ev = 0.0;
                self.contrast = 1.0;
                self.saturation = 1.0;
                self.vignette = 0.0;
                self.grain = 0.0;
            }
        });
        egui::ComboBox::from_id_salt("photographer-filter")
            .selected_text(FILTER_NAMES[self.filter.min(FILTER_NAMES.len() - 1)])
            .show_ui(ui, |ui| {
                for (index, name) in FILTER_NAMES.iter().enumerate() {
                    ui.selectable_value(&mut self.filter, index, *name);
                }
            });
        if self.filter > 0 {
            ui.add(egui::Slider::new(&mut self.filter_strength, 0.0..=1.0).text("Filter strength"));
        }
        ui.collapsing("Manual colour controls", |ui| {
            ui.add(egui::Slider::new(&mut self.exposure_ev, -4.0..=4.0).text("Exposure").suffix(" EV"));
            ui.add(egui::Slider::new(&mut self.contrast, 0.25..=2.0).text("Contrast"));
            ui.add(egui::Slider::new(&mut self.saturation, 0.0..=2.0).text("Saturation"));
            ui.add(egui::Slider::new(&mut self.vignette, 0.0..=1.0).text("Vignette"));
            ui.add(egui::Slider::new(&mut self.grain, 0.0..=0.35).text("Film grain"));
        });
        ui.collapsing("Composition guides", |ui| {
            ui.checkbox(&mut self.show_thirds, "Rule of thirds");
            ui.checkbox(&mut self.show_center_cross, "Center crosshair");
            egui::ComboBox::from_id_salt("photographer-aspect-guide")
                .selected_text(format!("Aspect frame: {}", self.aspect_guide.label()))
                .show_ui(ui, |ui| {
                    for guide in [
                        AspectGuide::Off,
                        AspectGuide::FourThree,
                        AspectGuide::SixteenNine,
                        AspectGuide::TwentyOneNine,
                    ] {
                        ui.selectable_value(&mut self.aspect_guide, guide, guide.label());
                    }
                });
        });
    }

    fn light_controls_ui(
        &mut self,
        ui: &mut egui::Ui,
        camera_pos: Vec3,
        camera_forward: Vec3,
        camera_right: Vec3,
        camera_up: Vec3,
    ) {
        ui.heading("Movable light rig");
        ui.horizontal_wrapped(|ui| {
            for index in 0..3 {
                ui.selectable_value(&mut self.selected_light, index, format!("Light {}", index + 1));
            }
        });
        ui.separator();
        let index = self.selected_light.min(2);
        ui.horizontal(|ui| {
            if ui.button("Reset selected").clicked() {
                let position = self.lights[index].position;
                let enabled = self.lights[index].enabled;
                self.lights[index] = PhotoLight { position, enabled, ..PhotoLight::default() };
            }
            if ui.button("Aim at camera").clicked() {
                let direction = (camera_pos - self.lights[index].position).normalize_or_zero();
                if direction.length_squared() > 0.5 {
                    self.lights[index].direction = direction;
                }
            }
        });
        let light = &mut self.lights[index];
        if ui.checkbox(&mut light.enabled, "Enable this light").changed() && light.enabled {
            Self::place_light_in_front(
                light, index, camera_pos, camera_forward, camera_right, camera_up,
            );
        }
        ui.color_edit_button_rgb(&mut light.colour);
        ui.add(egui::Slider::new(&mut light.intensity, 0.0..=40.0).text("Intensity"));
        ui.add(egui::Slider::new(&mut light.radius, 2.0..=500.0).text("Reach").suffix(" u"));
        ui.add(egui::Slider::new(&mut light.cone_angle_degrees, 5.0..=175.0).text("Cone angle").suffix("°"));
        ui.add(egui::Slider::new(&mut light.smoothness, 0.0..=1.0).text("Edge smoothness"));
        ui.add(egui::Slider::new(&mut light.source_size, 0.0..=1.35).text("Source size"));
        let mut yaw = light.direction.x.atan2(-light.direction.z).to_degrees();
        let mut pitch = light.direction.y.clamp(-1.0, 1.0).asin().to_degrees();
        let yaw_changed = ui.add(egui::Slider::new(&mut yaw, -180.0..=180.0).text("Direction yaw").suffix("°")).changed();
        let pitch_changed = ui.add(egui::Slider::new(&mut pitch, -89.0..=89.0).text("Direction pitch").suffix("°")).changed();
        if yaw_changed || pitch_changed {
            let y = yaw.to_radians();
            let p = pitch.to_radians();
            light.direction = Vec3::new(y.sin() * p.cos(), p.sin(), -y.cos() * p.cos()).normalize_or_zero();
        }
        ui.horizontal(|ui| {
            ui.label("Position");
            ui.add(egui::DragValue::new(&mut light.position.x).speed(0.1).prefix("X "));
            ui.add(egui::DragValue::new(&mut light.position.y).speed(0.1).prefix("Y "));
            ui.add(egui::DragValue::new(&mut light.position.z).speed(0.1).prefix("Z "));
        });
    }

    pub fn floating_ui(
        &mut self, ctx: &egui::Context, view_projection: glam::Mat4, screen: egui::Rect,
        camera_pos: Vec3, camera_right: Vec3, camera_up: Vec3, raywatcher_enabled: bool,
    ) {
        if !self.active { return; }
        let mut close = false;
        egui::Window::new("Photographer")
            .id(egui::Id::new("photographer-floating-panel"))
            .default_pos(egui::pos2((screen.width() - 440.0).max(16.0), 50.0))
            .default_size(egui::vec2(420.0, 570.0))
            .min_size(egui::vec2(340.0, 360.0))
            .collapsible(false).resizable(true).vscroll(true)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("PHOTO MODE").strong());
                    ui.separator();
                    if ui.button("Exit").clicked() { close = true; }
                    if ui.button("Save screenshot").clicked() { self.screenshot_requested = true; }
                    if ui.button("Save 360° panorama").clicked() { self.panorama_requested = true; }
                });
                ui.checkbox(&mut self.freeze_world, "Freeze world simulation");
                ui.separator();
                ui.checkbox(&mut self.upscale_enabled, "Supersampled screenshot");
                ui.add_enabled(
                    self.upscale_enabled,
                    egui::Slider::new(&mut self.upscale_percent, 100..=400)
                        .step_by(100.0)
                        .suffix("%")
                        .text("SSAA scale"),
                );
                ui.label(egui::RichText::new(
                    "The app pauses for a multi-pass supersampled still. 400% renders 16 sub-pixel samples (4× width and height, 16× the pixels) and interleaves them into a true higher-detail image. This is SSAA, not MSAA or a resize filter."
                ).small().weak());
                ui.label(egui::RichText::new(if self.freeze_world {
                    "World clock, weather and animated actors are paused."
                } else { "World simulation is running." }).small().weak());
                ui.separator();
                self.camera_controls_ui(ui);
                ui.separator();
                let mut camera_forward = camera_up.cross(camera_right).normalize_or_zero();
                if camera_forward.length_squared() < 0.5 {
                    camera_forward = Vec3::NEG_Z;
                }
                self.light_controls_ui(ui, camera_pos, camera_forward, camera_right, camera_up);
                if !raywatcher_enabled {
                    ui.colored_label(egui::Color32::YELLOW,
                        "Enable Raywatcher Combined to illuminate the scene with these photo lights.");
                }
                ui.label(egui::RichText::new(
                    "Drag the coloured handles in the world view to reposition each enabled light."
                ).small().weak());
            });
        if close { self.set_active(false, camera_pos, Vec3::NEG_Z); return; }
        self.draw_light_gizmos(ctx, view_projection, screen, camera_pos, camera_right, camera_up);
        self.draw_composition_guides(ctx, screen);
    }

    fn draw_light_gizmos(
        &mut self,
        ctx: &egui::Context,
        view_projection: glam::Mat4,
        screen: egui::Rect,
        camera_pos: Vec3,
        camera_right: Vec3,
        camera_up: Vec3,
    ) {
        let fov = self.fov_y_radians().unwrap_or(70.0_f32.to_radians());
        let camera_right = camera_right.normalize_or_zero();
        let camera_up = camera_up.normalize_or_zero();
        let mut camera_forward = camera_up.cross(camera_right).normalize_or_zero();
        if camera_forward.length_squared() < 0.5 {
            camera_forward = Vec3::NEG_Z;
        }

        for index in 0..3 {
            if !self.lights[index].enabled {
                continue;
            }

            let position = self.lights[index].position;
            let Some(anchor) = project_to_screen(position, view_projection, screen) else {
                continue;
            };
            let colour = self.lights[index].colour;
            let light_colour = egui::Color32::from_rgb(
                (colour[0].clamp(0.0, 1.0) * 255.0) as u8,
                (colour[1].clamp(0.0, 1.0) * 255.0) as u8,
                (colour[2].clamp(0.0, 1.0) * 255.0) as u8,
            );
            let distance = position.distance(camera_pos).max(0.1);
            let world_per_pixel =
                2.0 * distance * (fov * 0.5).tan() / screen.height().max(1.0);
            // The previous fixed minimum axis size projected past the 104px
            // canvas. Its hit targets were clipped, making the gizmo hard to
            // grab. Keep the handles at a fixed, safely clickable screen size.
            let axis_length = gizmo_axis_world_length(distance, fov, screen.height());
            let axes = [
                (Vec3::X, egui::Color32::from_rgb(245, 90, 90)),
                (Vec3::Y, egui::Color32::from_rgb(105, 220, 125)),
                (Vec3::Z, egui::Color32::from_rgb(100, 155, 255)),
            ];
            let mut plane_started = false;
            let mut plane_dragged = false;
            let mut plane_delta = egui::Vec2::ZERO;
            let mut axis_started = [false; 3];
            let mut axis_dragged = [false; 3];
            let mut axis_deltas = [egui::Vec2::ZERO; 3];

            egui::Area::new(egui::Id::new(("photographer-light-gizmo", index)))
                .fixed_pos(anchor - egui::Vec2::splat(56.0))
                .order(egui::Order::Foreground)
                .show(ctx, |ui| {
                    let (canvas, _) =
                        ui.allocate_exact_size(egui::vec2(112.0, 112.0), egui::Sense::hover());
                    let center = canvas.center();
                    let painter = ui.painter().with_clip_rect(canvas);

                    for (axis_index, (axis, axis_colour)) in axes.iter().copied().enumerate() {
                        let Some(tip_screen) =
                            project_to_screen(position + axis * axis_length, view_projection, screen)
                        else {
                            continue;
                        };
                        let tip = center + (tip_screen - anchor);
                        let axis_screen = tip - center;
                        let pixel_length = axis_screen.length();
                        if pixel_length < 10.0 {
                            continue;
                        }
                        let direction = axis_screen / pixel_length;
                        let handle_center = center + direction * (pixel_length - 2.0);
                        painter.line_segment(
                            [center, tip],
                            egui::Stroke::new(2.5, axis_colour),
                        );
                        let handle_rect = egui::Rect::from_center_size(
                            handle_center,
                            egui::vec2(20.0, 20.0),
                        );
                        let response = ui.interact(
                            handle_rect,
                            ui.id().with(("axis", axis_index)),
                            egui::Sense::drag(),
                        );
                        painter.circle_filled(handle_center, 7.0, axis_colour);
                        painter.circle_stroke(
                            handle_center,
                            8.5,
                            egui::Stroke::new(1.0, egui::Color32::WHITE),
                        );
                        axis_started[axis_index] = response.drag_started();
                        axis_dragged[axis_index] = response.dragged();
                        axis_deltas[axis_index] = response.drag_delta();
                        response.on_hover_text(match axis_index {
                            0 => "Move along world X",
                            1 => "Move along world Y",
                            _ => "Move along world Z",
                        });
                    }

                    let plane_rect = egui::Rect::from_center_size(center, egui::vec2(24.0, 24.0));
                    let plane_response = ui.interact(
                        plane_rect,
                        ui.id().with("camera-plane"),
                        egui::Sense::drag(),
                    );
                    painter.circle_filled(center, 7.0, light_colour);
                    painter.circle_stroke(
                        center,
                        10.0,
                        egui::Stroke::new(1.5, egui::Color32::WHITE),
                    );
                    plane_started = plane_response.drag_started();
                    plane_dragged = plane_response.dragged();
                    plane_delta = plane_response.drag_delta();
                    plane_response.on_hover_text(
                        "Move in the camera plane; use the coloured axis handles for world X/Y/Z.",
                    );
                });

            // egui's drag_delta is cumulative from the drag start. Apply it to
            // a saved world-space origin instead of subtracting frame-to-frame
            // values; this remains stable when the Area follows the moving light.
            if plane_started {
                self.gizmo_drag_origin[index] = self.lights[index].position;
                self.selected_light = index;
            }
            if plane_dragged {
                let origin = self.gizmo_drag_origin[index];
                self.lights[index].position = origin
                    + camera_right * (plane_delta.x * world_per_pixel)
                    - camera_up * (plane_delta.y * world_per_pixel);
            }

            for axis_index in 0..3 {
                if axis_started[axis_index] {
                    self.gizmo_axis_drag_origin[index][axis_index] = self.lights[index].position;
                    self.selected_light = index;
                }
                if axis_dragged[axis_index] {
                    let origin = self.gizmo_axis_drag_origin[index][axis_index];
                    let axis = axes[axis_index].0;
                    let Some(origin_screen) = project_to_screen(origin, view_projection, screen)
                    else {
                        continue;
                    };
                    let Some(tip_screen) =
                        project_to_screen(origin + axis * axis_length, view_projection, screen)
                    else {
                        continue;
                    };
                    let projected = tip_screen - origin_screen;
                    let pixel_length = projected.length();
                    if pixel_length < 10.0 {
                        continue;
                    }
                    let axis_screen = projected / pixel_length;
                    let world_distance =
                        axis_deltas[axis_index].dot(axis_screen) * axis_length / pixel_length * 2.0;
                    self.lights[index].position = origin + axis * world_distance;
                }
            }

            // The mouse wheel moves the selected light along camera depth while
            // hovering its centre handle, completing three-dimensional placement.
            if camera_forward.length_squared() > 0.5 {
                let hovered = ctx.input(|input| input.pointer.hover_pos())
                    .is_some_and(|pointer| pointer.distance(anchor) <= 16.0);
                if hovered {
                    let scroll = ctx.input(|input| input.smooth_scroll_delta.y);
                    if scroll.abs() > 0.0 {
                        let depth_step =
                            (-scroll * world_per_pixel * 2.0).clamp(-axis_length * 2.0, axis_length * 2.0);
                        self.lights[index].position += camera_forward * depth_step;
                        self.selected_light = index;
                    }
                }
            }
        }
    }

    fn draw_composition_guides(&self, ctx: &egui::Context, screen: egui::Rect) {
        if !self.show_thirds && !self.show_center_cross && self.aspect_guide == AspectGuide::Off {
            return;
        }

        let mut frame = screen;
        if let Some(target_aspect) = self.aspect_guide.ratio() {
            let current_aspect = screen.width() / screen.height().max(1.0);
            if current_aspect > target_aspect {
                let width = screen.height() * target_aspect;
                frame.min.x = screen.center().x - width * 0.5;
                frame.max.x = screen.center().x + width * 0.5;
            } else {
                let height = screen.width() / target_aspect;
                frame.min.y = screen.center().y - height * 0.5;
                frame.max.y = screen.center().y + height * 0.5;
            }
        }

        let layer = egui::LayerId::new(
            egui::Order::Background,
            egui::Id::new("photographer-composition-guides"),
        );
        let painter = ctx.layer_painter(layer);
        let frame_stroke = egui::Stroke::new(
            1.5,
            egui::Color32::from_rgba_unmultiplied(255, 255, 255, 175),
        );

        if self.aspect_guide != AspectGuide::Off {
            let tl = frame.left_top();
            let tr = frame.right_top();
            let bl = frame.left_bottom();
            let br = frame.right_bottom();
            painter.line_segment([tl, tr], frame_stroke);
            painter.line_segment([tr, br], frame_stroke);
            painter.line_segment([br, bl], frame_stroke);
            painter.line_segment([bl, tl], frame_stroke);
        }

        if self.show_thirds {
            let stroke = egui::Stroke::new(
                1.0,
                egui::Color32::from_rgba_unmultiplied(255, 255, 255, 100),
            );
            for fraction in [1.0 / 3.0, 2.0 / 3.0] {
                let x = frame.left() + frame.width() * fraction;
                let y = frame.top() + frame.height() * fraction;
                painter.line_segment(
                    [egui::pos2(x, frame.top()), egui::pos2(x, frame.bottom())],
                    stroke,
                );
                painter.line_segment(
                    [egui::pos2(frame.left(), y), egui::pos2(frame.right(), y)],
                    stroke,
                );
            }
        }

        if self.show_center_cross {
            let center = frame.center();
            let stroke = egui::Stroke::new(
                1.5,
                egui::Color32::from_rgba_unmultiplied(255, 255, 255, 150),
            );
            painter.line_segment(
                [center - egui::vec2(14.0, 0.0), center + egui::vec2(14.0, 0.0)],
                stroke,
            );
            painter.line_segment(
                [center - egui::vec2(0.0, 14.0), center + egui::vec2(0.0, 14.0)],
                stroke,
            );
        }
    }

}

fn hotkey_label(key: KeyCode) -> String {
    format!("{key:?}").replace("Key", "")
}

fn gizmo_axis_world_length(distance: f32, fov_y: f32, viewport_height: f32) -> f32 {
    const TARGET_AXIS_PIXELS: f32 = 34.0;
    (TARGET_AXIS_PIXELS * 2.0 * distance.max(0.1) * (fov_y * 0.5).tan()
        / viewport_height.max(1.0))
        .clamp(0.05, 25.0)
}

fn project_to_screen(position: Vec3, view_projection: glam::Mat4, screen: egui::Rect) -> Option<egui::Pos2> {
    let clip = view_projection * Vec4::new(position.x, position.y, position.z, 1.0);
    if !clip.is_finite() || clip.w <= 0.001 { return None; }
    let ndc = clip.truncate() / clip.w;
    if !ndc.is_finite() || ndc.x.abs() > 1.35 || ndc.y.abs() > 1.35 { return None; }
    Some(screen.center() + egui::Vec2::new(ndc.x * screen.width() * 0.5, -ndc.y * screen.height() * 0.5))
}


#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn composition_overlays_are_off_by_default() {
        let photographer = Photographer::default();
        assert!(!photographer.show_thirds);
        assert!(!photographer.show_center_cross);
        assert_eq!(photographer.aspect_guide, AspectGuide::Off);
        assert_eq!(AspectGuide::TwentyOneNine.ratio(), Some(21.0 / 9.0));
    }

    #[test]
    fn photo_grade_is_neutral_when_inactive_and_clamps_user_values() {
        let mut photographer = Photographer::default();
        assert_eq!(photographer.grade(), PhotoGrade::default());
        photographer.set_active(true, Vec3::ZERO, Vec3::NEG_Z);
        photographer.exposure_ev = 12.0;
        photographer.contrast = -1.0;
        photographer.saturation = 9.0;
        photographer.vignette = -2.0;
        photographer.grain = 2.0;
        let grade = photographer.grade();
        assert_eq!(grade.exposure_ev, 4.0);
        assert_eq!(grade.contrast, 0.25);
        assert_eq!(grade.saturation, 2.0);
        assert_eq!(grade.vignette, 0.0);
        assert_eq!(grade.grain, 0.35);
    }

    #[test]
    fn roll_is_only_published_while_photo_mode_is_active() {
        let mut photographer = Photographer::default();
        photographer.roll_degrees = 45.0;
        assert_eq!(photographer.roll_radians(), None);
        photographer.set_active(true, Vec3::ZERO, Vec3::NEG_Z);
        assert!((photographer.roll_radians().unwrap() - 45.0_f32.to_radians()).abs() < 1e-6);
    }

    #[test]
    fn hotkey_rebinding_consumes_one_key_and_escape_cancels() {
        let mut photographer = Photographer::default();
        photographer.awaiting_hotkey = true;
        assert!(photographer.key_pressed(KeyCode::Escape, Vec3::ZERO, Vec3::NEG_Z, true));
        assert_eq!(photographer.hotkey, KeyCode::KeyP);
        photographer.awaiting_hotkey = true;
        assert!(photographer.key_pressed(KeyCode::KeyK, Vec3::ZERO, Vec3::NEG_Z, true));
        assert_eq!(photographer.hotkey, KeyCode::KeyK);
        assert!(!photographer.key_pressed(KeyCode::KeyP, Vec3::ZERO, Vec3::NEG_Z, false));
    }

    #[test]
    fn enabling_a_light_places_it_ahead_of_the_camera_and_aims_into_the_scene() {
        let mut light = PhotoLight::default();
        Photographer::place_light_in_front(
            &mut light,
            1,
            Vec3::ZERO,
            Vec3::NEG_Z,
            Vec3::X,
            Vec3::Y,
        );

        assert!(light.position.dot(Vec3::NEG_Z) > 0.0);
        assert!(light.direction.dot(Vec3::NEG_Z) > 0.95);
        assert!(light.raytracer_light().casts_shadow);
    }

    #[test]
    fn gizmo_axis_length_stays_inside_the_clickable_canvas() {
        let fov = 70.0_f32.to_radians();
        for distance in [2.0_f32, 8.0, 30.0, 100.0] {
            let length = gizmo_axis_world_length(distance, fov, 720.0);
            let projected_pixels =
                length * 720.0 / (2.0 * distance * (fov * 0.5).tan());
            assert!((projected_pixels - 34.0).abs() < 0.01);
            assert!(projected_pixels < 44.0);
        }
    }

    #[test]
    fn light_conversion_bounds_all_shader_parameters() {
        let light = PhotoLight {
            radius: -4.0,
            intensity: -2.0,
            cone_angle_degrees: 300.0,
            smoothness: 4.0,
            source_size: 9.0,
            direction: Vec3::ZERO,
            colour: [-1.0, 0.5, 2.0],
            ..PhotoLight::default()
        }.raytracer_light();
        assert_eq!(light.radius, 1.0);
        assert_eq!(light.intensity, 0.0);
        assert_eq!(light.cone_angle_degrees, 175.0);
        assert_eq!(light.smoothness, 1.0);
        assert_eq!(light.source_size, 1.35);
        assert_eq!(light.direction, Vec3::ZERO);
        assert_eq!(light.colour, Vec3::new(0.0, 0.5, 2.0));
    }
}
