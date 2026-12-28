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
    pub casts_shadow: bool,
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
            casts_shadow: true,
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
            casts_shadow: self.casts_shadow,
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
    filter: usize,
    filter_strength: f32,
    selected_light: usize,
    lights: [PhotoLight; 3],
    gizmo_last_drag: [egui::Vec2; 3],
    lights_positioned: bool,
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
            filter: 0,
            filter_strength: 1.0,
            selected_light: 0,
            lights: [
                PhotoLight { enabled: true, ..PhotoLight::default() },
                PhotoLight::default(),
                PhotoLight::default(),
            ],
            gizmo_last_drag: [egui::Vec2::ZERO; 3],
            lights_positioned: false,
        }
    }
}

impl Photographer {
    pub fn is_active(&self) -> bool { self.active }
    pub fn freezes_world(&self) -> bool { self.active && self.freeze_world }
    pub fn fov_y_radians(&self) -> Option<f32> {
        self.active.then(|| {
            (self.fov_degrees.to_radians() / self.zoom.max(0.25))
                .clamp(8.0_f32.to_radians(), 120.0_f32.to_radians())
        })
    }
    pub fn filter(&self) -> (u32, f32) {
        if self.active && self.filter > 0 {
            (self.filter as u32, self.filter_strength.clamp(0.0, 1.0))
        } else {
            (0, 0.0)
        }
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
        let up = right.cross(forward).normalize_or_zero();
        for (index, light) in self.lights.iter_mut().enumerate() {
            let side = index as f32 - 1.0;
            light.position = camera_pos + forward * (12.0 + index as f32 * 1.5)
                + right * (side * 3.0) + up * (1.8 + index as f32 * 0.6);
            light.direction = (camera_pos + forward * 5.0 - light.position).normalize_or_zero();
        }
        self.lights_positioned = true;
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
        ui.add(egui::Slider::new(&mut self.zoom, 0.5..=4.0).text("Zoom").logarithmic(true));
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
    }

    fn light_controls_ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("Movable light rig");
        ui.horizontal_wrapped(|ui| {
            for index in 0..3 {
                ui.selectable_value(&mut self.selected_light, index, format!("Light {}", index + 1));
            }
        });
        ui.separator();
        let light = &mut self.lights[self.selected_light.min(2)];
        ui.checkbox(&mut light.enabled, "Enable this light");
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
        ui.checkbox(&mut light.casts_shadow, "Cast ray-traced shadows");
        ui.label(egui::RichText::new(format!(
            "Position: {:.1}, {:.1}, {:.1} — drag its viewport handle to move it.",
            light.position.x, light.position.y, light.position.z
        )).small().weak());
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
                });
                ui.checkbox(&mut self.freeze_world, "Freeze world simulation");
                ui.label(egui::RichText::new(if self.freeze_world {
                    "World clock, weather and animated actors are paused."
                } else { "World simulation is running." }).small().weak());
                ui.separator();
                self.camera_controls_ui(ui);
                ui.separator();
                self.light_controls_ui(ui);
                if !raywatcher_enabled {
                    ui.colored_label(egui::Color32::YELLOW,
                        "Enable Raywatcher to render these lights and their dynamic shadows.");
                }
                ui.label(egui::RichText::new(
                    "Drag the coloured handles in the world view to reposition each enabled light."
                ).small().weak());
            });
        if close { self.set_active(false, camera_pos, Vec3::NEG_Z); return; }
        self.draw_light_gizmos(ctx, view_projection, screen, camera_pos, camera_right, camera_up);
    }

    fn draw_light_gizmos(
        &mut self, ctx: &egui::Context, view_projection: glam::Mat4, screen: egui::Rect,
        camera_pos: Vec3, camera_right: Vec3, camera_up: Vec3,
    ) {
        let fov = self.fov_y_radians().unwrap_or(70.0_f32.to_radians());
        for index in 0..3 {
            if !self.lights[index].enabled { continue; }
            let Some(anchor) = project_to_screen(self.lights[index].position, view_projection, screen) else { continue; };
            let c = self.lights[index].colour;
            let color = egui::Color32::from_rgb(
                (c[0].clamp(0.0, 1.0) * 255.0) as u8,
                (c[1].clamp(0.0, 1.0) * 255.0) as u8,
                (c[2].clamp(0.0, 1.0) * 255.0) as u8,
            );
            let mut started = false;
            let mut dragging = false;
            let mut drag = egui::Vec2::ZERO;
            egui::Area::new(egui::Id::new(("photographer-light-gizmo", index)))
                .fixed_pos(anchor - egui::Vec2::splat(14.0))
                .order(egui::Order::Foreground)
                .show(ctx, |ui| {
                    let (rect, response) = ui.allocate_exact_size(egui::vec2(28.0, 28.0), egui::Sense::drag());
                    ui.painter().circle_filled(rect.center(), 8.0, color);
                    ui.painter().circle_stroke(rect.center(), 11.0, egui::Stroke::new(2.0, egui::Color32::WHITE));
                    ui.painter().line_segment(
                        [rect.center() - egui::Vec2::new(13.0, 0.0), rect.center() + egui::Vec2::new(13.0, 0.0)],
                        egui::Stroke::new(1.0, color));
                    ui.painter().line_segment(
                        [rect.center() - egui::Vec2::new(0.0, 13.0), rect.center() + egui::Vec2::new(0.0, 13.0)],
                        egui::Stroke::new(1.0, color));
                    started = response.drag_started();
                    dragging = response.dragged();
                    drag = response.drag_delta();
                    response.on_hover_text(format!("Light {} — drag to move", index + 1));
                });
            if started {
                self.gizmo_last_drag[index] = egui::Vec2::ZERO;
                self.selected_light = index;
            }
            if dragging {
                let delta = drag - self.gizmo_last_drag[index];
                self.gizmo_last_drag[index] = drag;
                let distance = self.lights[index].position.distance(camera_pos).max(2.0);
                let world_per_pixel = 2.0 * distance * (fov * 0.5).tan() / screen.height().max(1.0);
                self.lights[index].position += camera_right * (delta.x * world_per_pixel)
                    - camera_up * (delta.y * world_per_pixel);
            }
        }
    }
}

fn hotkey_label(key: KeyCode) -> String {
    format!("{key:?}").replace("Key", "")
}

fn project_to_screen(position: Vec3, view_projection: glam::Mat4, screen: egui::Rect) -> Option<egui::Pos2> {
    let clip = view_projection * Vec4::new(position.x, position.y, position.z, 1.0);
    if !clip.is_finite() || clip.w <= 0.001 { return None; }
    let ndc = clip.truncate() / clip.w;
    if !ndc.is_finite() || ndc.x.abs() > 1.35 || ndc.y.abs() > 1.35 { return None; }
    Some(screen.center() + egui::Vec2::new(ndc.x * screen.width() * 0.5, -ndc.y * screen.height() * 0.5))
}
