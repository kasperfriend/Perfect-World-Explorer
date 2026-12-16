//! Walker-owned character-design state. Applying an edit returns one design for
//! the Walker to assemble in place; there is no separate preview character.

use super::character::starter_design;
use crate::modules::designer::{
    assets::{Assets, UserPreset},
    catalog::{
        class_allows_gender_id, class_gender_label_for_id, class_name_for_id, class_race_for_id,
        Class, Gender, ModelDetail, Race,
    },
    controls,
    customize::CharacterDesign,
};

pub(super) struct Designer {
    design: CharacterDesign,
    initialized: bool,
    control_state: controls::ControlState,
    preset_name: String,
    user_presets: Vec<UserPreset>,
    user_presets_for: Option<(Class, Gender)>,
    status: String,
    status_error: bool,
}

impl Default for Designer {
    fn default() -> Self {
        Self {
            design: CharacterDesign::new(Class::Blademaster, Gender::Male),
            initialized: false,
            control_state: controls::ControlState::default(),
            preset_name: String::new(),
            user_presets: Vec::new(),
            user_presets_for: None,
            status: "Authentic level-one preview equipment will be equipped on spawn.".into(),
            status_error: false,
        }
    }
}

impl Designer {
    fn available_characters(assets: &Assets) -> Vec<(Class, Gender)> {
        let mut available = Vec::new();
        for class in Class::ALL {
            for gender in Gender::ALL {
                // Availability follows the selected client's actual body
                // files, not elements.data class tables or optional userdata
                // presets. Old schemas often have no readable catalogue, and
                // later clients may omit characterXX.ini/head/face packages.
                if class_allows_gender_id(class.index() as u32, gender)
                    && !assets.body_variants(class, gender).is_empty()
                {
                    available.push((class, gender));
                }
            }
        }
        available
    }

    pub(super) fn ensure_initialized(
        &mut self,
        assets: &mut Assets,
    ) -> Result<CharacterDesign, String> {
        if !self.initialized {
            let available = Self::available_characters(assets);
            let (class, gender) = available
                .iter()
                .copied()
                .find(|choice| *choice == (self.design.class, self.design.gender))
                .or_else(|| available.first().copied())
                .ok_or_else(|| {
                    "the loaded client has no supported class/gender combination with both a loadable body ECM and body SKI"
                        .to_owned()
                })?;
            self.design = starter_design(assets, class, gender)?;
            self.initialized = true;
            self.status = if assets.catalog.weapons.is_empty() && assets.catalog.armor.is_empty() {
                "Walker body loaded. This client's elements.data catalogue is not readable yet, so catalogue-only starter equipment is omitted.".into()
            } else {
                "Authentic client-compatible level-one preview equipment equipped.".into()
            };
            self.status_error = false;
        }
        Ok(self.design.clone())
    }

    pub(super) fn restore_applied(&mut self, design: CharacterDesign) {
        self.design = design;
        self.initialized = true;
    }

    pub(super) fn rebuild_succeeded(&mut self, equipment: usize, warnings: usize) {
        self.status = format!(
            "Applied to this Walker — {equipment} equipment skin(s), {warnings} asset warning(s)."
        );
        self.status_error = false;
    }

    pub(super) fn rebuild_failed(&mut self, error: &str) {
        self.status =
            format!("Could not customize Walker: {error}. The previous character is still active.");
        self.status_error = true;
    }

    fn load_default(
        &mut self,
        assets: &mut Assets,
        class: Class,
        gender: Gender,
    ) -> Option<CharacterDesign> {
        match starter_design(assets, class, gender) {
            Ok(design) => {
                self.design = design;
                self.initialized = true;
                self.status = if assets.catalog.weapons.is_empty()
                    && assets.catalog.armor.is_empty()
                {
                    "Walker body loaded. This client's elements.data catalogue is not readable yet, so catalogue-only starter equipment is omitted.".into()
                } else {
                    "Authentic client-compatible level-one preview equipment equipped.".into()
                };
                self.status_error = false;
                Some(self.design.clone())
            }
            Err(error) => {
                self.status = format!("Could not load starter preview equipment: {error}");
                self.status_error = true;
                None
            }
        }
    }

    /// Show the Designer inside Walker settings. A returned design is the only
    /// rebuild request, and the Walker applies it to its current character.
    pub(super) fn ui(&mut self, ui: &mut egui::Ui, assets: &mut Assets) -> Option<CharacterDesign> {
        ui.heading("Character Designer");
        if let Some(warning) = &assets.catalog_warning {
            ui.colored_label(egui::Color32::YELLOW, warning);
        }
        let additional_classes = assets.catalog.additional_class_ids();
        if !additional_classes.is_empty() {
            let detected = additional_classes
                .iter()
                .map(|id| {
                    let name = class_name_for_id(*id)
                        .map(str::to_owned)
                        .unwrap_or_else(|| format!("Class {id}"));
                    let race = class_race_for_id(*id)
                        .map(|race| race.name())
                        .unwrap_or("unknown race");
                    let gender = class_gender_label_for_id(*id).unwrap_or("gender not recorded");
                    format!("{name} (ID {id}, {race}, {gender})")
                })
                .collect::<Vec<_>>()
                .join(", ");
            ui.label(
                egui::RichText::new(format!(
                    "Additional classes detected in this client: {detected}"
                ))
                .small(),
            );
            ui.colored_label(
                egui::Color32::YELLOW,
                "These classes spawn from their own client rigs. When this client's models2.pck ships a high-detail rig for the selected class, the Model detail switch loads it; classes without one keep their classic rig. HD face and hair customization is not mixed into the HD skeleton.",
            );
        }

        // SD/HD switch. Only later clients ship the high-detail character
        // tree, and only for the classes it contains; everything else keeps
        // the classic rig instead of borrowing another rig.
        let mut detail = assets.detail;
        let mut detail_changed = false;
        let hd_characters = assets.has_hd_characters();
        ui.horizontal(|ui| {
            ui.label("Model detail");
            ui.selectable_value(&mut detail, ModelDetail::Sd, "SD (classic)");
            ui.add_enabled_ui(hd_characters, |ui| {
                ui.selectable_value(&mut detail, ModelDetail::Hd, "HD (通用高模)");
            })
            .response
            .on_hover_text(ModelDetail::Hd.description());
        });
        if !hd_characters {
            ui.label(
                egui::RichText::new(if assets.has_models2() {
                    "This client's models2.pck has no HD character rigs (it holds other content), so the SD rig set is used."
                } else {
                    "This client has no models2.pck, so it has no HD character models; the SD rig set is used."
                })
                .small()
                .weak(),
            );
        }
        if detail != assets.detail {
            let previous = assets.detail;
            assets.detail = detail;
            if detail == ModelDetail::Hd && Self::available_characters(assets).is_empty() {
                assets.detail = previous;
                detail = previous;
                self.status =
                    "This client's models2.pck has no complete HD class rig; keeping SD.".into();
                self.status_error = true;
            } else {
                detail_changed = true;
            }
        }

        let available = Self::available_characters(assets);
        if available.is_empty() {
            ui.colored_label(
                egui::Color32::LIGHT_RED,
                "No supported Walker body rig was found in this client. Walker needs a matching body ECM and body SKI; it will not substitute another race's model.",
            );
            return None;
        }
        ui.label(
            egui::RichText::new(
                "Customize this Walker character; every change applies immediately. New and reset characters use an Explorer-selected loadout of authentic item-level-0 weapons and level-1 armor; this is not a recovered server grant table.",
            )
            .small()
            .weak(),
        );

        let mut class = self.design.class;
        let mut gender = self.design.gender;
        if !available.contains(&(class, gender)) {
            (class, gender) = available
                .iter()
                .copied()
                .find(|(candidate, _)| *candidate == class)
                .unwrap_or(available[0]);
        }

        let available_races: Vec<_> = Race::ALL
            .into_iter()
            .filter(|race| {
                available
                    .iter()
                    .any(|(candidate, _)| candidate.race() == *race)
            })
            .collect();
        let mut race = class.race();
        egui::ComboBox::from_label("Race")
            .selected_text(race.name())
            .show_ui(ui, |ui| {
                for choice in &available_races {
                    ui.selectable_value(&mut race, *choice, choice.name());
                }
            });
        if race != class.race() {
            if let Some((next_class, next_gender)) = available
                .iter()
                .copied()
                .find(|(candidate, candidate_gender)| {
                    candidate.race() == race && *candidate_gender == gender
                })
                .or_else(|| {
                    available
                        .iter()
                        .copied()
                        .find(|(candidate, _)| candidate.race() == race)
                })
            {
                class = next_class;
                gender = next_gender;
            }
        }

        egui::ComboBox::from_label("Profession")
            .selected_text(class.name())
            .show_ui(ui, |ui| {
                for choice in Class::ALL {
                    if choice.race() == race
                        && available.iter().any(|(candidate, _)| *candidate == choice)
                    {
                        ui.selectable_value(&mut class, choice, choice.name());
                    }
                }
            });
        egui::ComboBox::from_label("Gender")
            .selected_text(gender.name())
            .show_ui(ui, |ui| {
                for choice in Gender::ALL {
                    if available.contains(&(class, choice)) {
                        ui.selectable_value(&mut gender, choice, choice.name());
                    }
                }
            });
        if !available.contains(&(class, gender)) {
            if let Some((_, available_gender)) = available
                .iter()
                .copied()
                .find(|(candidate, _)| *candidate == class)
            {
                gender = available_gender;
            } else {
                (class, gender) = available[0];
            }
        }
        let mut rebuild =
            if detail_changed || class != self.design.class || gender != self.design.gender {
                self.load_default(assets, class, gender)
            } else {
                None
            };

        if !assets.has_head_skin(
            self.design.class,
            self.design.gender,
            self.design.customize.body_id,
        ) {
            ui.colored_label(
                egui::Color32::YELLOW,
                "This client has no separate head SKI for this body variant. Walker uses the head geometry, if present, in the character's own body skin.",
            );
        }
        if assets.rig_is_hd(self.design.class, self.design.gender) {
            ui.label(
                egui::RichText::new(
                    "HD rig active. The separate face, hair and eye assets belong to the classic skeleton, so they are not mixed into the HD rig; the HD head skin is used.",
                )
                .small()
                .weak(),
            );
        } else if assets.detail == ModelDetail::Hd {
            ui.label(
                egui::RichText::new(
                    "This class has no HD rig in this client's models2.pck, so it keeps its classic SD rig.",
                )
                .small()
                .weak(),
            );
        } else if !assets.has_face_rig(
            self.design.class,
            self.design.gender,
            self.design.customize.body_id,
        ) {
            ui.colored_label(
                egui::Color32::YELLOW,
                "This client has no separate face BON/SKI for this body variant. The body remains usable, but separate facial customization and accessories are unavailable.",
            );
        }

        let mut selected_preset = None;
        egui::ComboBox::from_label("Native preset")
            .selected_text("Choose a preset to apply")
            .show_ui(ui, |ui| {
                for preset in assets
                    .catalog
                    .preset_options(self.design.class, self.design.gender)
                {
                    if ui
                        .selectable_label(false, format!("{} — {}", preset.id, preset.name))
                        .clicked()
                    {
                        selected_preset = Some(preset.path.clone());
                    }
                }
            });
        if let Some(path) = selected_preset {
            let mut design = self.design.clone();
            match assets.apply_preset(&mut design, &path) {
                Ok(()) => {
                    self.design = design;
                    self.status_error = false;
                    rebuild = Some(self.design.clone());
                }
                Err(error) => {
                    self.status = format!("Could not apply preset {path}: {error}");
                    self.status_error = true;
                }
            }
        }

        let preset_class = self.design.class;
        let preset_gender = self.design.gender;
        if self.user_presets_for != Some((preset_class, preset_gender)) {
            match assets.user_presets(preset_class, preset_gender) {
                Ok(presets) => {
                    self.user_presets = presets;
                    self.user_presets_for = Some((preset_class, preset_gender));
                }
                Err(error) => {
                    self.user_presets.clear();
                    self.user_presets_for = Some((preset_class, preset_gender));
                    self.status = format!("Could not list saved presets: {error}");
                    self.status_error = true;
                }
            }
        }
        let mut selected_user_preset = None;
        egui::ComboBox::from_label("Saved preset")
            .selected_text(if self.user_presets.is_empty() {
                "No saved presets for this character"
            } else {
                "Choose a saved preset to apply"
            })
            .show_ui(ui, |ui| {
                for preset in &self.user_presets {
                    if ui.selectable_label(false, &preset.name).clicked() {
                        selected_user_preset = Some(preset.path.clone());
                    }
                }
            });
        if let Some(path) = selected_user_preset {
            let mut design = self.design.clone();
            match assets.apply_user_preset(&mut design, &path) {
                Ok(()) => {
                    self.design = design;
                    self.status_error = false;
                    rebuild = Some(self.design.clone());
                }
                Err(error) => {
                    self.status =
                        format!("Could not apply saved preset {}: {error}", path.display());
                    self.status_error = true;
                }
            }
        }

        let face_available = assets.has_face_rig(
            self.design.class,
            self.design.gender,
            self.design.customize.body_id,
        );
        if controls::show(
            ui,
            &mut self.design,
            assets,
            face_available,
            &assets.bounds,
            &mut self.control_state,
        ) {
            rebuild = Some(self.design.clone());
        }

        if ui.button("Reset class and preview equipment").clicked() {
            rebuild = self.load_default(assets, self.design.class, self.design.gender);
        }
        ui.horizontal(|ui| {
            ui.label("Preset name");
            ui.text_edit_singleline(&mut self.preset_name);
            if ui.button("Save new preset").clicked() {
                match assets.save_preset(&self.design, &self.preset_name) {
                    Ok(path) => {
                        self.status = format!("Saved {}", path.display());
                        self.status_error = false;
                        self.user_presets_for = None;
                    }
                    Err(error) => {
                        self.status = format!("Could not save preset: {error}");
                        self.status_error = true;
                    }
                }
            }
        });
        if self.status_error {
            ui.colored_label(egui::Color32::LIGHT_RED, &self.status);
        } else {
            ui.label(egui::RichText::new(&self.status).small().weak());
        }
        rebuild
    }
}
