//! Minimal versioned elements.data reader for Walker's catalog tables.
//!
//! Table sizes and selected field offsets are derived from the independently
//! validated v7/v156/v159 layouts in mur1ll0/pw-universal-server (MIT).
//! The parser below is a small, Walker-specific implementation; see
//! licenses/pw-universal-server-MIT.txt for the required notice.

use ahash::AHashMap as HashMap;

#[derive(Clone, Copy)]
enum FieldKind {
    Int32,
    Float32,
    WString,
    GbkString,
}

#[derive(Clone, Copy)]
struct FieldSpec {
    name: &'static str,
    offset: usize,
    size: usize,
    kind: FieldKind,
}

#[derive(Clone, Copy)]
struct TableSpec {
    index: usize,
    name: &'static str,
    record_size: usize,
    variable_size: bool,
    fields: &'static [FieldSpec],
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum FieldValue {
    Int(i64),
    Float(f64),
    Text(String),
    Bytes(Vec<u8>),
}

pub(crate) type Record = HashMap<String, FieldValue>;

#[derive(Debug, PartialEq)]
pub(crate) struct ParsedTables {
    tables: HashMap<String, Vec<Record>>,
}

impl ParsedTables {
    pub(crate) fn new(tables: HashMap<String, Vec<Record>>) -> Self {
        Self { tables }
    }

    pub(crate) fn get(&self, name: &str) -> &[Record] {
        self.tables.get(name).map(Vec::as_slice).unwrap_or(&[])
    }
}

#[rustfmt::skip]
const V7_TABLES: &[TableSpec] = &[
    TableSpec { index: 0, name: "EQUIPMENT_ADDON", record_size: 84, variable_size: false, fields: &[] },
    TableSpec { index: 1, name: "WEAPON_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 2, name: "WEAPON_SUB_TYPE", record_size: 356, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "action_type", offset: 352, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 3, name: "WEAPON_ESSENCE", record_size: 1404, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_major_type", offset: 4, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_sub_type", offset: 8, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 12, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_model_right", offset: 80, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "file_model_left", offset: 208, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "character_combo_id", offset: 608, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "require_level", offset: 612, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "level", offset: 616, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 4, name: "ARMOR_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 5, name: "ARMOR_SUB_TYPE", record_size: 72, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "equip_mask", offset: 68, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 6, name: "ARMOR_ESSENCE", record_size: 1104, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_sub_type", offset: 8, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 12, size: 64, kind: FieldKind::WString }, FieldSpec { name: "realname", offset: 76, size: 32, kind: FieldKind::GbkString }, FieldSpec { name: "equip_location", offset: 364, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "level", offset: 368, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "character_combo_id", offset: 388, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "require_level", offset: 392, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 7, name: "DECORATION_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 8, name: "DECORATION_SUB_TYPE", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 9, name: "DECORATION_ESSENCE", record_size: 1156, variable_size: false, fields: &[] },
    TableSpec { index: 10, name: "MEDICINE_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 11, name: "MEDICINE_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 12, name: "MEDICINE_ESSENCE", record_size: 376, variable_size: false, fields: &[] },
    TableSpec { index: 13, name: "MATERIAL_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 14, name: "MATERIAL_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 15, name: "MATERIAL_ESSENCE", record_size: 368, variable_size: false, fields: &[] },
    TableSpec { index: 16, name: "DAMAGERUNE_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 17, name: "DAMAGERUNE_ESSENCE", record_size: 364, variable_size: false, fields: &[] },
    TableSpec { index: 18, name: "ARMORRUNE_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 19, name: "ARMORRUNE_ESSENCE", record_size: 624, variable_size: false, fields: &[] },
    TableSpec { index: 20, name: "SKILLTOME_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 21, name: "SKILLTOME_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 22, name: "FLYSWORD_ESSENCE", record_size: 516, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_model", offset: 68, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "require_player_level_min", offset: 464, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "speed_increase_min", offset: 468, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "speed_increase_max", offset: 472, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "speed_rush_increase_min", offset: 476, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "speed_rush_increase_max", offset: 480, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "time_max_min", offset: 484, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "time_max_max", offset: 488, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "time_increase_per_element", offset: 492, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "fly_mode", offset: 496, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "character_combo_id", offset: 500, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 23, name: "WINGMANWING_ESSENCE", record_size: 488, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_model", offset: 68, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "require_player_level_min", offset: 460, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "speed_increase", offset: 464, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "mp_launch", offset: 468, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "mp_per_second", offset: 472, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 24, name: "TOWNSCROLL_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 25, name: "UNIONSCROLL_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 26, name: "REVIVESCROLL_ESSENCE", record_size: 352, variable_size: false, fields: &[] },
    TableSpec { index: 27, name: "ELEMENT_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 28, name: "TASKMATTER_ESSENCE", record_size: 208, variable_size: false, fields: &[] },
    TableSpec { index: 29, name: "TOSSMATTER_ESSENCE", record_size: 888, variable_size: false, fields: &[] },
    TableSpec { index: 30, name: "PROJECTILE_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 31, name: "PROJECTILE_ESSENCE", record_size: 892, variable_size: false, fields: &[] },
    TableSpec { index: 32, name: "QUIVER_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 33, name: "QUIVER_ESSENCE", record_size: 340, variable_size: false, fields: &[] },
    TableSpec { index: 34, name: "STONE_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 35, name: "STONE_ESSENCE", record_size: 436, variable_size: false, fields: &[] },
    TableSpec { index: 36, name: "MONSTER_ADDON", record_size: 84, variable_size: false, fields: &[] },
    TableSpec { index: 37, name: "MONSTER_TYPE", record_size: 196, variable_size: false, fields: &[] },
    TableSpec { index: 38, name: "MONSTER_ESSENCE", record_size: 1500, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_type", offset: 4, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 8, size: 64, kind: FieldKind::WString }, FieldSpec { name: "desc", offset: 104, size: 32, kind: FieldKind::WString }, FieldSpec { name: "file_model", offset: 144, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "level", offset: 544, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "life", offset: 556, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 39, name: "NPC_TALK_SERVICE", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 40, name: "NPC_SELL_SERVICE", record_size: 1224, variable_size: false, fields: &[] },
    TableSpec { index: 41, name: "NPC_BUY_SERVICE", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 42, name: "NPC_REPAIR_SERVICE", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 43, name: "NPC_INSTALL_SERVICE", record_size: 200, variable_size: false, fields: &[] },
    TableSpec { index: 44, name: "NPC_UNINSTALL_SERVICE", record_size: 200, variable_size: false, fields: &[] },
    TableSpec { index: 45, name: "NPC_TASK_IN_SERVICE", record_size: 196, variable_size: false, fields: &[] },
    TableSpec { index: 46, name: "NPC_TASK_OUT_SERVICE", record_size: 196, variable_size: false, fields: &[] },
    TableSpec { index: 47, name: "NPC_TASK_MATTER_SERVICE", record_size: 644, variable_size: false, fields: &[] },
    TableSpec { index: 48, name: "NPC_SKILL_SERVICE", record_size: 584, variable_size: false, fields: &[] },
    TableSpec { index: 49, name: "NPC_HEAL_SERVICE", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 50, name: "NPC_TRANSMIT_SERVICE", record_size: 460, variable_size: false, fields: &[] },
    TableSpec { index: 51, name: "NPC_TRANSPORT_SERVICE", record_size: 328, variable_size: false, fields: &[] },
    TableSpec { index: 52, name: "NPC_PROXY_SERVICE", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 53, name: "NPC_STORAGE_SERVICE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 54, name: "NPC_MAKE_SERVICE", record_size: 1224, variable_size: false, fields: &[] },
    TableSpec { index: 55, name: "NPC_DECOMPOSE_SERVICE", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 56, name: "NPC_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 57, name: "NPC_ESSENCE", record_size: 848, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_model", offset: 80, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "hello_msg", offset: 216, size: 512, kind: FieldKind::WString }] },
    TableSpec { index: 58, name: "TALK_PROC", record_size: 0, variable_size: true, fields: &[] },
    TableSpec { index: 59, name: "FACE_TEXTURE_ESSENCE", record_size: 476, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_base_tex", offset: 68, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "file_high_tex", offset: 196, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "tex_part_id", offset: 452, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "character_combo_id", offset: 456, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "gender_id", offset: 460, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "visualize_id", offset: 464, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "user_data", offset: 468, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "facepill_only", offset: 472, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 60, name: "FACE_SHAPE_ESSENCE", record_size: 348, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_shape", offset: 68, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "shape_part_id", offset: 324, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "character_combo_id", offset: 328, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "gender_id", offset: 332, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "visualize_id", offset: 336, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "user_data", offset: 340, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "facepill_only", offset: 344, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 61, name: "FACE_EMOTION_TYPE", record_size: 196, variable_size: false, fields: &[] },
    TableSpec { index: 62, name: "FACE_EXPRESSION_ESSENCE", record_size: 336, variable_size: false, fields: &[] },
    TableSpec { index: 63, name: "FACE_HAIR_ESSENCE", record_size: 468, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_hair_skin", offset: 68, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "file_hair_model", offset: 196, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "character_combo_id", offset: 452, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "gender_id", offset: 456, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "visualize_id", offset: 460, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "facepill_only", offset: 464, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 64, name: "FACE_MOUSTACHE_ESSENCE", record_size: 340, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_moustache_skin", offset: 68, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "character_combo_id", offset: 324, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "gender_id", offset: 328, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "visualize_id", offset: 332, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "facepill_only", offset: 336, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 65, name: "COLORPICKER_ESSENCE", record_size: 208, variable_size: false, fields: &[] },
    TableSpec { index: 66, name: "CUSTOMIZEDATA_ESSENCE", record_size: 204, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_data", offset: 68, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "character_combo_id", offset: 196, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "gender_id", offset: 200, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 67, name: "RECIPE_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 68, name: "RECIPE_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 69, name: "RECIPE_ESSENCE", record_size: 400, variable_size: false, fields: &[] },
    TableSpec { index: 70, name: "ENEMY_FACTION_CONFIG", record_size: 196, variable_size: false, fields: &[] },
    TableSpec { index: 71, name: "CHARRACTER_CLASS_CONFIG", record_size: 160, variable_size: false, fields: &[FieldSpec { name: "character_class_id", offset: 68, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "walk_speed", offset: 96, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "run_speed", offset: 100, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "swim_speed", offset: 104, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "fly_speed", offset: 108, size: 4, kind: FieldKind::Float32 }] },
    TableSpec { index: 72, name: "PARAM_ADJUST_CONFIG", record_size: 612, variable_size: false, fields: &[] },
    TableSpec { index: 73, name: "PLAYER_ACTION_INFO_CONFIG", record_size: 488, variable_size: false, fields: &[] },
    TableSpec { index: 74, name: "TASKDICE_ESSENCE", record_size: 404, variable_size: false, fields: &[] },
    TableSpec { index: 75, name: "TASKNORMALMATTER_ESSENCE", record_size: 344, variable_size: false, fields: &[] },
    TableSpec { index: 76, name: "FACE_FALING_ESSENCE", record_size: 340, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_faling_skin", offset: 68, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "character_combo_id", offset: 324, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "gender_id", offset: 328, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "visualize_id", offset: 332, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "facepill_only", offset: 336, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 77, name: "PLAYER_LEVELEXP_CONFIG", record_size: 668, variable_size: false, fields: &[] },
    TableSpec { index: 78, name: "MINE_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 79, name: "MINE_ESSENCE", record_size: 452, variable_size: false, fields: &[] },
    TableSpec { index: 80, name: "NPC_IDENTIFY_SERVICE", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 81, name: "FASHION_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 82, name: "FASHION_SUB_TYPE", record_size: 72, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "equip_fashion_mask", offset: 68, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 83, name: "FASHION_ESSENCE", record_size: 404, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_sub_type", offset: 8, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 12, size: 64, kind: FieldKind::WString }, FieldSpec { name: "realname", offset: 76, size: 32, kind: FieldKind::GbkString }, FieldSpec { name: "equip_location", offset: 364, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "level", offset: 368, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "require_level", offset: 372, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "require_dye_count", offset: 376, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "gender", offset: 388, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_hair", offset: 392, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_hair_texture", offset: 396, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 84, name: "FACETICKET_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 85, name: "FACETICKET_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 86, name: "FACETICKET_ESSENCE", record_size: 488, variable_size: false, fields: &[] },
    TableSpec { index: 87, name: "FACEPILL_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 88, name: "FACEPILL_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 89, name: "FACEPILL_ESSENCE", record_size: 2412, variable_size: false, fields: &[] },
    TableSpec { index: 90, name: "SUITE_ESSENCE", record_size: 292, variable_size: false, fields: &[] },
    TableSpec { index: 91, name: "GM_GENERATOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 92, name: "GM_GENERATOR_ESSENCE", record_size: 344, variable_size: false, fields: &[] },
    TableSpec { index: 93, name: "PET_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 94, name: "PET_ESSENCE", record_size: 476, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_type", offset: 4, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 8, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_model", offset: 72, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "character_combo_id", offset: 328, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "level_max", offset: 332, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "level_require", offset: 336, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "speed_a", offset: 380, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "speed_b", offset: 384, size: 4, kind: FieldKind::Float32 }] },
    TableSpec { index: 95, name: "PET_EGG_ESSENCE", record_size: 628, variable_size: false, fields: &[] },
    TableSpec { index: 96, name: "PET_FOOD_ESSENCE", record_size: 360, variable_size: false, fields: &[] },
    TableSpec { index: 97, name: "PET_FACETICKET_ESSENCE", record_size: 344, variable_size: false, fields: &[] },
    TableSpec { index: 98, name: "FIREWORKS_ESSENCE", record_size: 480, variable_size: false, fields: &[] },
    TableSpec { index: 99, name: "WAR_TANKCALLIN_ESSENCE", record_size: 344, variable_size: false, fields: &[] },
    TableSpec { index: 100, name: "NPC_WAR_TOWERBUILD_SERVICE", record_size: 148, variable_size: false, fields: &[] },
    TableSpec { index: 101, name: "PLAYER_SECONDLEVEL_CONFIG", record_size: 1092, variable_size: false, fields: &[] },
    TableSpec { index: 102, name: "NPC_RESETPROP_SERVICE", record_size: 368, variable_size: false, fields: &[] },
    TableSpec { index: 103, name: "NPC_PETNAME_SERVICE", record_size: 76, variable_size: false, fields: &[] },
    TableSpec { index: 104, name: "NPC_PETLEARNSKILL_SERVICE", record_size: 584, variable_size: false, fields: &[] },
    TableSpec { index: 105, name: "NPC_PETFORGETSKILL_SERVICE", record_size: 76, variable_size: false, fields: &[] },
    TableSpec { index: 106, name: "SKILLMATTER_ESSENCE", record_size: 356, variable_size: false, fields: &[] },
    TableSpec { index: 107, name: "REFINE_TICKET_ESSENCE", record_size: 436, variable_size: false, fields: &[] },
    TableSpec { index: 108, name: "DESTROYING_ESSENCE", record_size: 344, variable_size: false, fields: &[] },
    TableSpec { index: 109, name: "NPC_EQUIPBIND_SERVICE", record_size: 76, variable_size: false, fields: &[] },
    TableSpec { index: 110, name: "NPC_EQUIPDESTROY_SERVICE", record_size: 76, variable_size: false, fields: &[] },
    TableSpec { index: 111, name: "NPC_EQUIPUNDESTROY_SERVICE", record_size: 76, variable_size: false, fields: &[] },
    TableSpec { index: 112, name: "BIBLE_ESSENCE", record_size: 384, variable_size: false, fields: &[] },
    TableSpec { index: 113, name: "SPEAKER_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 114, name: "AUTOHP_ESSENCE", record_size: 356, variable_size: false, fields: &[] },
    TableSpec { index: 115, name: "AUTOMP_ESSENCE", record_size: 356, variable_size: false, fields: &[] },
    TableSpec { index: 116, name: "DOUBLE_EXP_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 117, name: "TRANSMITSCROLL_ESSENCE", record_size: 344, variable_size: false, fields: &[] },
    TableSpec { index: 118, name: "DYE_TICKET_ESSENCE", record_size: 368, variable_size: false, fields: &[] },
];

#[rustfmt::skip]
const V156_TABLES: &[TableSpec] = &[
    TableSpec { index: 0, name: "EQUIPMENT_ADDON", record_size: 84, variable_size: false, fields: &[] },
    TableSpec { index: 1, name: "WEAPON_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 2, name: "WEAPON_SUB_TYPE", record_size: 356, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "action_type", offset: 352, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 3, name: "WEAPON_ESSENCE", record_size: 1556, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_major_type", offset: 4, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_sub_type", offset: 8, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 12, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_model_right", offset: 80, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "file_model_left", offset: 208, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "character_combo_id", offset: 608, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "require_level", offset: 612, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "level", offset: 620, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 4, name: "ARMOR_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 5, name: "ARMOR_SUB_TYPE", record_size: 72, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "equip_mask", offset: 68, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 6, name: "ARMOR_ESSENCE", record_size: 1132, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_sub_type", offset: 8, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 12, size: 64, kind: FieldKind::WString }, FieldSpec { name: "realname", offset: 76, size: 32, kind: FieldKind::GbkString }, FieldSpec { name: "equip_location", offset: 364, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "level", offset: 368, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "character_combo_id", offset: 388, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "require_level", offset: 392, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_hair", offset: 1108, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_hair_texture", offset: 1112, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 7, name: "DECORATION_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 8, name: "DECORATION_SUB_TYPE", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 9, name: "DECORATION_ESSENCE", record_size: 1172, variable_size: false, fields: &[] },
    TableSpec { index: 10, name: "MEDICINE_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 11, name: "MEDICINE_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 12, name: "MEDICINE_ESSENCE", record_size: 376, variable_size: false, fields: &[] },
    TableSpec { index: 13, name: "MATERIAL_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 14, name: "MATERIAL_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 15, name: "MATERIAL_ESSENCE", record_size: 368, variable_size: false, fields: &[] },
    TableSpec { index: 16, name: "DAMAGERUNE_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 17, name: "DAMAGERUNE_ESSENCE", record_size: 364, variable_size: false, fields: &[] },
    TableSpec { index: 18, name: "ARMORRUNE_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 19, name: "ARMORRUNE_ESSENCE", record_size: 624, variable_size: false, fields: &[] },
    TableSpec { index: 20, name: "SKILLTOME_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 21, name: "SKILLTOME_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 22, name: "FLYSWORD_ESSENCE", record_size: 776, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_model", offset: 68, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "file_model2", offset: 196, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "require_player_level_min", offset: 592, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "speed_increase_min", offset: 596, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "speed_increase_max", offset: 600, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "speed_rush_increase_min", offset: 604, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "speed_rush_increase_max", offset: 608, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "time_max_min", offset: 612, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "time_max_max", offset: 616, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "time_increase_per_element", offset: 620, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "fly_mode", offset: 624, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "character_combo_id", offset: 628, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 23, name: "WINGMANWING_ESSENCE", record_size: 488, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_model", offset: 68, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "require_player_level_min", offset: 460, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "speed_increase", offset: 464, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "mp_launch", offset: 468, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "mp_per_second", offset: 472, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 24, name: "TOWNSCROLL_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 25, name: "UNIONSCROLL_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 26, name: "REVIVESCROLL_ESSENCE", record_size: 352, variable_size: false, fields: &[] },
    TableSpec { index: 27, name: "ELEMENT_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 28, name: "TASKMATTER_ESSENCE", record_size: 208, variable_size: false, fields: &[] },
    TableSpec { index: 29, name: "TOSSMATTER_ESSENCE", record_size: 888, variable_size: false, fields: &[] },
    TableSpec { index: 30, name: "PROJECTILE_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 31, name: "PROJECTILE_ESSENCE", record_size: 892, variable_size: false, fields: &[] },
    TableSpec { index: 32, name: "QUIVER_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 33, name: "QUIVER_ESSENCE", record_size: 340, variable_size: false, fields: &[] },
    TableSpec { index: 34, name: "STONE_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 35, name: "STONE_ESSENCE", record_size: 476, variable_size: false, fields: &[] },
    TableSpec { index: 36, name: "MONSTER_ADDON", record_size: 84, variable_size: false, fields: &[] },
    TableSpec { index: 37, name: "MONSTER_TYPE", record_size: 196, variable_size: false, fields: &[] },
    TableSpec { index: 38, name: "MONSTER_ESSENCE", record_size: 1664, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_type", offset: 4, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 8, size: 64, kind: FieldKind::WString }, FieldSpec { name: "desc", offset: 104, size: 32, kind: FieldKind::WString }, FieldSpec { name: "file_model", offset: 144, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "level", offset: 544, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "life", offset: 556, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 39, name: "NPC_TALK_SERVICE", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 40, name: "NPC_SELL_SERVICE", record_size: 4392, variable_size: false, fields: &[] },
    TableSpec { index: 41, name: "NPC_BUY_SERVICE", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 42, name: "NPC_REPAIR_SERVICE", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 43, name: "NPC_INSTALL_SERVICE", record_size: 200, variable_size: false, fields: &[] },
    TableSpec { index: 44, name: "NPC_UNINSTALL_SERVICE", record_size: 200, variable_size: false, fields: &[] },
    TableSpec { index: 45, name: "NPC_TASK_IN_SERVICE", record_size: 1092, variable_size: false, fields: &[] },
    TableSpec { index: 46, name: "NPC_TASK_OUT_SERVICE", record_size: 1124, variable_size: false, fields: &[] },
    TableSpec { index: 47, name: "NPC_TASK_MATTER_SERVICE", record_size: 644, variable_size: false, fields: &[] },
    TableSpec { index: 48, name: "NPC_SKILL_SERVICE", record_size: 1096, variable_size: false, fields: &[] },
    TableSpec { index: 49, name: "NPC_HEAL_SERVICE", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 50, name: "NPC_TRANSMIT_SERVICE", record_size: 460, variable_size: false, fields: &[] },
    TableSpec { index: 51, name: "NPC_TRANSPORT_SERVICE", record_size: 328, variable_size: false, fields: &[] },
    TableSpec { index: 52, name: "NPC_PROXY_SERVICE", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 53, name: "NPC_STORAGE_SERVICE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 54, name: "NPC_MAKE_SERVICE", record_size: 1228, variable_size: false, fields: &[] },
    TableSpec { index: 55, name: "NPC_DECOMPOSE_SERVICE", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 56, name: "NPC_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 57, name: "NPC_ESSENCE", record_size: 880, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_model", offset: 80, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "hello_msg", offset: 216, size: 512, kind: FieldKind::WString }] },
    TableSpec { index: 58, name: "TALK_PROC", record_size: 0, variable_size: true, fields: &[] },
    TableSpec { index: 59, name: "FACE_TEXTURE_ESSENCE", record_size: 480, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_base_tex", offset: 68, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "file_high_tex", offset: 196, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "tex_part_id", offset: 452, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "character_combo_id", offset: 456, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "gender_id", offset: 460, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "visualize_id", offset: 464, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "user_data", offset: 468, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "facepill_only", offset: 472, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 60, name: "FACE_SHAPE_ESSENCE", record_size: 348, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_shape", offset: 68, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "shape_part_id", offset: 324, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "character_combo_id", offset: 328, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "gender_id", offset: 332, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "visualize_id", offset: 336, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "user_data", offset: 340, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "facepill_only", offset: 344, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 61, name: "FACE_EMOTION_TYPE", record_size: 196, variable_size: false, fields: &[] },
    TableSpec { index: 62, name: "FACE_EXPRESSION_ESSENCE", record_size: 336, variable_size: false, fields: &[] },
    TableSpec { index: 63, name: "FACE_HAIR_ESSENCE", record_size: 472, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_hair_skin", offset: 68, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "file_hair_model", offset: 196, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "character_combo_id", offset: 452, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "gender_id", offset: 456, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "visualize_id", offset: 460, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "facepill_only", offset: 464, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 64, name: "FACE_MOUSTACHE_ESSENCE", record_size: 340, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_moustache_skin", offset: 68, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "character_combo_id", offset: 324, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "gender_id", offset: 328, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "visualize_id", offset: 332, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "facepill_only", offset: 336, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 65, name: "COLORPICKER_ESSENCE", record_size: 208, variable_size: false, fields: &[] },
    TableSpec { index: 66, name: "CUSTOMIZEDATA_ESSENCE", record_size: 332, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_data", offset: 68, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "character_combo_id", offset: 324, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "gender_id", offset: 328, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 67, name: "RECIPE_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 68, name: "RECIPE_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 69, name: "RECIPE_ESSENCE", record_size: 428, variable_size: false, fields: &[] },
    TableSpec { index: 70, name: "ENEMY_FACTION_CONFIG", record_size: 196, variable_size: false, fields: &[] },
    TableSpec { index: 71, name: "CHARRACTER_CLASS_CONFIG", record_size: 208, variable_size: false, fields: &[FieldSpec { name: "character_class_id", offset: 68, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "walk_speed", offset: 96, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "run_speed", offset: 100, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "swim_speed", offset: 104, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "fly_speed", offset: 108, size: 4, kind: FieldKind::Float32 }] },
    TableSpec { index: 72, name: "PARAM_ADJUST_CONFIG", record_size: 676, variable_size: false, fields: &[] },
    TableSpec { index: 73, name: "PLAYER_ACTION_INFO_CONFIG", record_size: 616, variable_size: false, fields: &[] },
    TableSpec { index: 74, name: "TASKDICE_ESSENCE", record_size: 512, variable_size: false, fields: &[] },
    TableSpec { index: 75, name: "TASKNORMALMATTER_ESSENCE", record_size: 344, variable_size: false, fields: &[] },
    TableSpec { index: 76, name: "FACE_FALING_ESSENCE", record_size: 340, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_faling_skin", offset: 68, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "character_combo_id", offset: 324, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "gender_id", offset: 328, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "visualize_id", offset: 332, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "facepill_only", offset: 336, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 77, name: "PLAYER_LEVELEXP_CONFIG", record_size: 668, variable_size: false, fields: &[] },
    TableSpec { index: 78, name: "MINE_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 79, name: "MINE_ESSENCE", record_size: 560, variable_size: false, fields: &[] },
    TableSpec { index: 80, name: "NPC_IDENTIFY_SERVICE", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 81, name: "FASHION_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 82, name: "FASHION_SUB_TYPE", record_size: 72, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "equip_fashion_mask", offset: 68, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 83, name: "FASHION_ESSENCE", record_size: 736, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_sub_type", offset: 8, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 12, size: 64, kind: FieldKind::WString }, FieldSpec { name: "realname", offset: 76, size: 32, kind: FieldKind::GbkString }, FieldSpec { name: "equip_location", offset: 364, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "level", offset: 368, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "require_level", offset: 372, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "require_dye_count", offset: 376, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "gender", offset: 388, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_hair", offset: 392, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_hair_texture", offset: 396, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 84, name: "FACETICKET_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 85, name: "FACETICKET_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 86, name: "FACETICKET_ESSENCE", record_size: 488, variable_size: false, fields: &[] },
    TableSpec { index: 87, name: "FACEPILL_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 88, name: "FACEPILL_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 89, name: "FACEPILL_ESSENCE", record_size: 3436, variable_size: false, fields: &[] },
    TableSpec { index: 90, name: "SUITE_ESSENCE", record_size: 292, variable_size: false, fields: &[] },
    TableSpec { index: 91, name: "GM_GENERATOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 92, name: "GM_GENERATOR_ESSENCE", record_size: 344, variable_size: false, fields: &[] },
    TableSpec { index: 93, name: "PET_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 94, name: "PET_ESSENCE", record_size: 684, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_type", offset: 4, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 8, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_model", offset: 72, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "character_combo_id", offset: 328, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "level_max", offset: 332, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "level_require", offset: 336, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "pet_snd_type", offset: 340, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "speed_a", offset: 384, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "speed_b", offset: 388, size: 4, kind: FieldKind::Float32 }] },
    TableSpec { index: 95, name: "PET_EGG_ESSENCE", record_size: 628, variable_size: false, fields: &[] },
    TableSpec { index: 96, name: "PET_FOOD_ESSENCE", record_size: 360, variable_size: false, fields: &[] },
    TableSpec { index: 97, name: "PET_FACETICKET_ESSENCE", record_size: 344, variable_size: false, fields: &[] },
    TableSpec { index: 98, name: "FIREWORKS_ESSENCE", record_size: 480, variable_size: false, fields: &[] },
    TableSpec { index: 99, name: "WAR_TANKCALLIN_ESSENCE", record_size: 344, variable_size: false, fields: &[] },
    TableSpec { index: 100, name: "NPC_WAR_TOWERBUILD_SERVICE", record_size: 148, variable_size: false, fields: &[] },
    TableSpec { index: 101, name: "PLAYER_SECONDLEVEL_CONFIG", record_size: 1092, variable_size: false, fields: &[] },
    TableSpec { index: 102, name: "NPC_RESETPROP_SERVICE", record_size: 368, variable_size: false, fields: &[] },
    TableSpec { index: 103, name: "NPC_PETNAME_SERVICE", record_size: 76, variable_size: false, fields: &[] },
    TableSpec { index: 104, name: "NPC_PETLEARNSKILL_SERVICE", record_size: 584, variable_size: false, fields: &[] },
    TableSpec { index: 105, name: "NPC_PETFORGETSKILL_SERVICE", record_size: 76, variable_size: false, fields: &[] },
    TableSpec { index: 106, name: "SKILLMATTER_ESSENCE", record_size: 356, variable_size: false, fields: &[] },
    TableSpec { index: 107, name: "REFINE_TICKET_ESSENCE", record_size: 444, variable_size: false, fields: &[] },
    TableSpec { index: 108, name: "DESTROYING_ESSENCE", record_size: 344, variable_size: false, fields: &[] },
    TableSpec { index: 109, name: "NPC_EQUIPBIND_SERVICE", record_size: 92, variable_size: false, fields: &[] },
    TableSpec { index: 110, name: "NPC_EQUIPDESTROY_SERVICE", record_size: 76, variable_size: false, fields: &[] },
    TableSpec { index: 111, name: "NPC_EQUIPUNDESTROY_SERVICE", record_size: 76, variable_size: false, fields: &[] },
    TableSpec { index: 112, name: "BIBLE_ESSENCE", record_size: 392, variable_size: false, fields: &[] },
    TableSpec { index: 113, name: "SPEAKER_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 114, name: "AUTOHP_ESSENCE", record_size: 356, variable_size: false, fields: &[] },
    TableSpec { index: 115, name: "AUTOMP_ESSENCE", record_size: 356, variable_size: false, fields: &[] },
    TableSpec { index: 116, name: "DOUBLE_EXP_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 117, name: "TRANSMITSCROLL_ESSENCE", record_size: 344, variable_size: false, fields: &[] },
    TableSpec { index: 118, name: "DYE_TICKET_ESSENCE", record_size: 372, variable_size: false, fields: &[] },
    TableSpec { index: 119, name: "GOBLIN_ESSENCE", record_size: 1356, variable_size: false, fields: &[] },
    TableSpec { index: 120, name: "GOBLIN_EQUIP_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 121, name: "GOBLIN_EQUIP_ESSENCE", record_size: 392, variable_size: false, fields: &[] },
    TableSpec { index: 122, name: "GOBLIN_EXPPILL_ESSENCE", record_size: 352, variable_size: false, fields: &[] },
    TableSpec { index: 123, name: "SELL_CERTIFICATE_ESSENCE", record_size: 612, variable_size: false, fields: &[] },
    TableSpec { index: 124, name: "TARGET_ITEM_ESSENCE", record_size: 548, variable_size: false, fields: &[] },
    TableSpec { index: 125, name: "LOOK_INFO_ESSENCE", record_size: 344, variable_size: false, fields: &[] },
    TableSpec { index: 126, name: "UPGRADE_PRODUCTION_CONFIG", record_size: 1028, variable_size: false, fields: &[] },
    TableSpec { index: 127, name: "ACC_STORAGE_BLACKLIST_CONFIG", record_size: 2116, variable_size: false, fields: &[] },
    TableSpec { index: 128, name: "FACE_HAIR_TEXTURE_MAP", record_size: 1092, variable_size: false, fields: &[] },
    TableSpec { index: 129, name: "MULTI_EXP_CONFIG", record_size: 468, variable_size: false, fields: &[] },
    TableSpec { index: 130, name: "INC_SKILL_ABILITY_ESSENCE", record_size: 356, variable_size: false, fields: &[] },
    TableSpec { index: 131, name: "GOD_EVIL_CONVERT_CONFIG", record_size: 1092, variable_size: false, fields: &[] },
    TableSpec { index: 132, name: "WEDDING_CONFIG", record_size: 908, variable_size: false, fields: &[] },
    TableSpec { index: 133, name: "WEDDING_BOOKCARD_ESSENCE", record_size: 356, variable_size: false, fields: &[] },
    TableSpec { index: 134, name: "WEDDING_INVITECARD_ESSENCE", record_size: 344, variable_size: false, fields: &[] },
    TableSpec { index: 135, name: "SHARPENER_ESSENCE", record_size: 372, variable_size: false, fields: &[] },
    TableSpec { index: 136, name: "FACE_THIRDEYE_ESSENCE", record_size: 336, variable_size: false, fields: &[] },
    TableSpec { index: 137, name: "FACTION_FORTRESS_CONFIG", record_size: 1956, variable_size: false, fields: &[] },
    TableSpec { index: 138, name: "FACTION_BUILDING_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 139, name: "FACTION_BUILDING_ESSENCE", record_size: 280, variable_size: false, fields: &[] },
    TableSpec { index: 140, name: "FACTION_MATERIAL_ESSENCE", record_size: 376, variable_size: false, fields: &[] },
    TableSpec { index: 141, name: "CONGREGATE_ESSENCE", record_size: 508, variable_size: false, fields: &[] },
    TableSpec { index: 142, name: "ENGRAVE_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 143, name: "ENGRAVE_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 144, name: "ENGRAVE_ESSENCE", record_size: 560, variable_size: false, fields: &[] },
    TableSpec { index: 145, name: "NPC_ENGRAVE_SERVICE", record_size: 132, variable_size: false, fields: &[] },
    TableSpec { index: 146, name: "NPC_RANDPROP_SERVICE", record_size: 228, variable_size: false, fields: &[] },
    TableSpec { index: 147, name: "RANDPROP_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 148, name: "RANDPROP_ESSENCE", record_size: 280, variable_size: false, fields: &[] },
    TableSpec { index: 149, name: "WIKI_TABOO_CONFIG", record_size: 5188, variable_size: false, fields: &[] },
    TableSpec { index: 150, name: "FORCE_CONFIG", record_size: 736, variable_size: false, fields: &[] },
    TableSpec { index: 151, name: "FORCE_TOKEN_ESSENCE", record_size: 356, variable_size: false, fields: &[] },
    TableSpec { index: 152, name: "NPC_FORCE_SERVICE", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 153, name: "PLAYER_DEATH_DROP_CONFIG", record_size: 1092, variable_size: false, fields: &[] },
    TableSpec { index: 154, name: "DYNSKILLEQUIP_ESSENCE", record_size: 360, variable_size: false, fields: &[] },
    TableSpec { index: 155, name: "CONSUME_POINTS_CONFIG", record_size: 8260, variable_size: false, fields: &[] },
    TableSpec { index: 156, name: "ONLINE_AWARDS_CONFIG", record_size: 2632, variable_size: false, fields: &[] },
    TableSpec { index: 157, name: "COUNTRY_CONFIG", record_size: 1660, variable_size: false, fields: &[] },
    TableSpec { index: 158, name: "GM_ACTIVITY_CONFIG", record_size: 136, variable_size: false, fields: &[] },
    TableSpec { index: 159, name: "FASHION_WEAPON_CONFIG", record_size: 128, variable_size: false, fields: &[] },
    TableSpec { index: 160, name: "PET_EVOLVE_CONFIG", record_size: 428, variable_size: false, fields: &[] },
    TableSpec { index: 161, name: "PET_EVOLVED_SKILL_CONFIG", record_size: 84, variable_size: false, fields: &[] },
    TableSpec { index: 162, name: "MONEY_CONVERTIBLE_ESSENCE", record_size: 344, variable_size: false, fields: &[] },
    TableSpec { index: 163, name: "STONE_CHANGE_RECIPE_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 164, name: "STONE_CHANGE_RECIPE", record_size: 148, variable_size: false, fields: &[] },
    TableSpec { index: 165, name: "MERIDIAN_CONFIG", record_size: 308, variable_size: false, fields: &[] },
    TableSpec { index: 166, name: "PET_EVOLVED_SKILL_RAND_CONFIG", record_size: 440, variable_size: false, fields: &[] },
    TableSpec { index: 167, name: "AUTOTASK_DISPLAY_CONFIG", record_size: 4292, variable_size: false, fields: &[] },
    TableSpec { index: 168, name: "TOUCH_SHOP_CONFIG", record_size: 2244, variable_size: false, fields: &[] },
    TableSpec { index: 169, name: "TITLE_CONFIG", record_size: 1128, variable_size: false, fields: &[] },
    TableSpec { index: 170, name: "COMPLEX_TITLE_CONFIG", record_size: 1164, variable_size: false, fields: &[] },
    TableSpec { index: 171, name: "MONSTER_SPIRIT_ESSENCE", record_size: 356, variable_size: false, fields: &[] },
    TableSpec { index: 172, name: "PLAYER_SPIRIT_CONFIG", record_size: 232, variable_size: false, fields: &[] },
    TableSpec { index: 173, name: "PLAYER_REINCARNATION_CONFIG", record_size: 148, variable_size: false, fields: &[] },
    TableSpec { index: 174, name: "HISTORY_STAGE_CONFIG", record_size: 588, variable_size: false, fields: &[] },
    TableSpec { index: 175, name: "HISTORY_ADVANCE_CONFIG", record_size: 196, variable_size: false, fields: &[] },
    TableSpec { index: 176, name: "AUTOTEAM_CONFIG", record_size: 1148, variable_size: false, fields: &[] },
    TableSpec { index: 177, name: "PLAYER_REALM_CONFIG", record_size: 868, variable_size: false, fields: &[] },
    TableSpec { index: 178, name: "CHARIOT_CONFIG", record_size: 784, variable_size: false, fields: &[] },
    TableSpec { index: 179, name: "CHARIOT_WAR_CONFIG", record_size: 92, variable_size: false, fields: &[] },
    TableSpec { index: 180, name: "POKER_LEVELEXP_CONFIG", record_size: 488, variable_size: false, fields: &[] },
    TableSpec { index: 181, name: "POKER_SUITE_ESSENCE", record_size: 96, variable_size: false, fields: &[] },
    TableSpec { index: 182, name: "POKER_DICE_ESSENCE", record_size: 2396, variable_size: false, fields: &[] },
    TableSpec { index: 183, name: "POKER_SUB_TYPE", record_size: 80, variable_size: false, fields: &[] },
    TableSpec { index: 184, name: "POKER_ESSENCE", record_size: 728, variable_size: false, fields: &[] },
    TableSpec { index: 185, name: "TOKEN_SHOP_CONFIG", record_size: 324, variable_size: false, fields: &[] },
    TableSpec { index: 186, name: "SHOP_TOKEN_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 187, name: "GT_CONFIG", record_size: 76, variable_size: false, fields: &[] },
    TableSpec { index: 188, name: "RAND_SHOP_CONFIG", record_size: 2128, variable_size: false, fields: &[] },
    TableSpec { index: 189, name: "PROFIT_TIME_CONFIG", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 190, name: "FACTION_PVP_CONFIG", record_size: 468, variable_size: false, fields: &[] },
    TableSpec { index: 191, name: "UNIVERSAL_TOKEN_ESSENCE", record_size: 476, variable_size: false, fields: &[] },
    TableSpec { index: 192, name: "TASK_LIST_CONFIG", record_size: 1092, variable_size: false, fields: &[] },
    TableSpec { index: 193, name: "TASK_DICE_BY_WEIGHT_CONFIG", record_size: 204, variable_size: false, fields: &[] },
    TableSpec { index: 194, name: "FASHION_SUITE_ESSENCE", record_size: 224, variable_size: false, fields: &[] },
    TableSpec { index: 195, name: "FASHION_BEST_COLOR_CONFIG", record_size: 580, variable_size: false, fields: &[] },
    TableSpec { index: 196, name: "SIGN_AWARD_CONFIG", record_size: 316, variable_size: false, fields: &[] },
    TableSpec { index: 197, name: "ASTROLABE_ESSENCE", record_size: 764, variable_size: false, fields: &[] },
    TableSpec { index: 198, name: "ASTROLABE_RANDOM_ADDON_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 199, name: "ASTROLABE_INC_INNER_POINT_VALUE_ESSENCE", record_size: 396, variable_size: false, fields: &[] },
    TableSpec { index: 200, name: "ASTROLABE_INC_EXP_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 201, name: "ITEM_PACKAGE_BY_PROFESSION_ESSENCE", record_size: 444, variable_size: false, fields: &[] },
    TableSpec { index: 202, name: "ASTROLABE_LEVELEXP_CONFIG", record_size: 468, variable_size: false, fields: &[] },
    TableSpec { index: 203, name: "ASTROLABE_ADDON_RANDOM_CONFIG", record_size: 508, variable_size: false, fields: &[] },
    TableSpec { index: 204, name: "ASTROLABE_APPEARANCE_CONFIG", record_size: 1388, variable_size: false, fields: &[] },
    TableSpec { index: 205, name: "EQUIP_MAKE_HOLE_CONFIG", record_size: 1028, variable_size: false, fields: &[] },
    TableSpec { index: 206, name: "SOLO_TOWER_CHALLENGE_LEVEL_CONFIG", record_size: 2940, variable_size: false, fields: &[] },
    TableSpec { index: 207, name: "SOLO_TOWER_CHALLENGE_AWARD_PAGE_CONFIG", record_size: 308, variable_size: false, fields: &[] },
    TableSpec { index: 208, name: "SOLO_TOWER_CHALLENGE_AWARD_LIST_CONFIG", record_size: 1364, variable_size: false, fields: &[] },
    TableSpec { index: 209, name: "SOLO_TOWER_CHALLENGE_SCORE_COST_CONFIG", record_size: 8772, variable_size: false, fields: &[] },
    TableSpec { index: 210, name: "MNFACTION_WAR_CONFIG", record_size: 684, variable_size: false, fields: &[] },
    TableSpec { index: 211, name: "NPC_CROSS_SERVER_SERVICE", record_size: 104, variable_size: false, fields: &[] },
    TableSpec { index: 212, name: "FIREWORKS2_ESSENCE", record_size: 1416, variable_size: false, fields: &[] },
    TableSpec { index: 213, name: "FIX_POSITION_TRANSMIT_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 214, name: "HOME_CONFIG", record_size: 1412, variable_size: false, fields: &[] },
    TableSpec { index: 215, name: "HOME_PRODUCTS_CONFIG", record_size: 624, variable_size: false, fields: &[] },
    TableSpec { index: 216, name: "HOME_RESOURCE_PRODUCE_CONFIG", record_size: 716, variable_size: false, fields: &[] },
    TableSpec { index: 217, name: "HOME_FORMULAS_PRODUCE_RECIPE", record_size: 232, variable_size: false, fields: &[] },
    TableSpec { index: 218, name: "HOME_FORMULAS_ITEM_ESSENCE", record_size: 360, variable_size: false, fields: &[] },
    TableSpec { index: 219, name: "HOME_PRODUCE_SERVICE_CONFIG", record_size: 1092, variable_size: false, fields: &[] },
    TableSpec { index: 220, name: "HOME_FACTORY_CONFIG", record_size: 520, variable_size: false, fields: &[] },
    TableSpec { index: 221, name: "HOME_ITEM_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 222, name: "HOME_ITEM_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 223, name: "HOME_ITEM_ENTITY", record_size: 904, variable_size: false, fields: &[] },
    TableSpec { index: 224, name: "HOME_FORMULAS_PRODUCE_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 225, name: "HOME_FORMULAS_PRODUCE_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 226, name: "HOME_FORMULAS_ITEM_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 227, name: "HOME_FORMULAS_ITEM_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 228, name: "HOME_STORAGE_TASK_CONFIG", record_size: 344, variable_size: false, fields: &[] },
    TableSpec { index: 229, name: "WISH_TRIBUTE_ESSENCE", record_size: 368, variable_size: false, fields: &[] },
    TableSpec { index: 230, name: "RED_PACKET_PAPER_ESSENCE", record_size: 504, variable_size: false, fields: &[] },
];

#[rustfmt::skip]
const V159_TABLES: &[TableSpec] = &[
    TableSpec { index: 0, name: "EQUIPMENT_ADDON", record_size: 84, variable_size: false, fields: &[] },
    TableSpec { index: 1, name: "WEAPON_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 2, name: "WEAPON_SUB_TYPE", record_size: 356, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "action_type", offset: 352, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 3, name: "WEAPON_ESSENCE", record_size: 1556, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_major_type", offset: 4, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_sub_type", offset: 8, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 12, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_model_right", offset: 80, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "file_model_left", offset: 208, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "character_combo_id", offset: 608, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "require_level", offset: 612, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "level", offset: 620, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 4, name: "ARMOR_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 5, name: "ARMOR_SUB_TYPE", record_size: 72, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "equip_mask", offset: 68, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 6, name: "ARMOR_ESSENCE", record_size: 1132, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_sub_type", offset: 8, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 12, size: 64, kind: FieldKind::WString }, FieldSpec { name: "realname", offset: 76, size: 32, kind: FieldKind::GbkString }, FieldSpec { name: "equip_location", offset: 364, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "level", offset: 368, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "character_combo_id", offset: 388, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "require_level", offset: 392, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_hair", offset: 1108, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_hair_texture", offset: 1112, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 7, name: "DECORATION_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 8, name: "DECORATION_SUB_TYPE", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 9, name: "DECORATION_ESSENCE", record_size: 1172, variable_size: false, fields: &[] },
    TableSpec { index: 10, name: "MEDICINE_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 11, name: "MEDICINE_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 12, name: "MEDICINE_ESSENCE", record_size: 376, variable_size: false, fields: &[] },
    TableSpec { index: 13, name: "MATERIAL_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 14, name: "MATERIAL_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 15, name: "MATERIAL_ESSENCE", record_size: 368, variable_size: false, fields: &[] },
    TableSpec { index: 16, name: "DAMAGERUNE_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 17, name: "DAMAGERUNE_ESSENCE", record_size: 364, variable_size: false, fields: &[] },
    TableSpec { index: 18, name: "ARMORRUNE_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 19, name: "ARMORRUNE_ESSENCE", record_size: 624, variable_size: false, fields: &[] },
    TableSpec { index: 20, name: "SKILLTOME_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 21, name: "SKILLTOME_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 22, name: "FLYSWORD_ESSENCE", record_size: 776, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_model", offset: 68, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "file_model2", offset: 196, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "require_player_level_min", offset: 592, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "speed_increase_min", offset: 596, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "speed_increase_max", offset: 600, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "speed_rush_increase_min", offset: 604, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "speed_rush_increase_max", offset: 608, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "time_max_min", offset: 612, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "time_max_max", offset: 616, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "time_increase_per_element", offset: 620, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "fly_mode", offset: 624, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "character_combo_id", offset: 628, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 23, name: "WINGMANWING_ESSENCE", record_size: 488, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_model", offset: 68, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "require_player_level_min", offset: 460, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "speed_increase", offset: 464, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "mp_launch", offset: 468, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "mp_per_second", offset: 472, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 24, name: "TOWNSCROLL_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 25, name: "UNIONSCROLL_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 26, name: "REVIVESCROLL_ESSENCE", record_size: 352, variable_size: false, fields: &[] },
    TableSpec { index: 27, name: "ELEMENT_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 28, name: "TASKMATTER_ESSENCE", record_size: 208, variable_size: false, fields: &[] },
    TableSpec { index: 29, name: "TOSSMATTER_ESSENCE", record_size: 888, variable_size: false, fields: &[] },
    TableSpec { index: 30, name: "PROJECTILE_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 31, name: "PROJECTILE_ESSENCE", record_size: 892, variable_size: false, fields: &[] },
    TableSpec { index: 32, name: "QUIVER_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 33, name: "QUIVER_ESSENCE", record_size: 340, variable_size: false, fields: &[] },
    TableSpec { index: 34, name: "STONE_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 35, name: "STONE_ESSENCE", record_size: 476, variable_size: false, fields: &[] },
    TableSpec { index: 36, name: "MONSTER_ADDON", record_size: 84, variable_size: false, fields: &[] },
    TableSpec { index: 37, name: "MONSTER_TYPE", record_size: 196, variable_size: false, fields: &[] },
    TableSpec { index: 38, name: "MONSTER_ESSENCE", record_size: 1664, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_type", offset: 4, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 8, size: 64, kind: FieldKind::WString }, FieldSpec { name: "desc", offset: 104, size: 32, kind: FieldKind::WString }, FieldSpec { name: "file_model", offset: 144, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "level", offset: 544, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "life", offset: 556, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 39, name: "NPC_TALK_SERVICE", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 40, name: "NPC_SELL_SERVICE", record_size: 4392, variable_size: false, fields: &[] },
    TableSpec { index: 41, name: "NPC_BUY_SERVICE", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 42, name: "NPC_REPAIR_SERVICE", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 43, name: "NPC_INSTALL_SERVICE", record_size: 200, variable_size: false, fields: &[] },
    TableSpec { index: 44, name: "NPC_UNINSTALL_SERVICE", record_size: 200, variable_size: false, fields: &[] },
    TableSpec { index: 45, name: "NPC_TASK_IN_SERVICE", record_size: 1092, variable_size: false, fields: &[] },
    TableSpec { index: 46, name: "NPC_TASK_OUT_SERVICE", record_size: 1124, variable_size: false, fields: &[] },
    TableSpec { index: 47, name: "NPC_TASK_MATTER_SERVICE", record_size: 644, variable_size: false, fields: &[] },
    TableSpec { index: 48, name: "NPC_SKILL_SERVICE", record_size: 1096, variable_size: false, fields: &[] },
    TableSpec { index: 49, name: "NPC_HEAL_SERVICE", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 50, name: "NPC_TRANSMIT_SERVICE", record_size: 460, variable_size: false, fields: &[] },
    TableSpec { index: 51, name: "NPC_TRANSPORT_SERVICE", record_size: 328, variable_size: false, fields: &[] },
    TableSpec { index: 52, name: "NPC_PROXY_SERVICE", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 53, name: "NPC_STORAGE_SERVICE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 54, name: "NPC_MAKE_SERVICE", record_size: 1228, variable_size: false, fields: &[] },
    TableSpec { index: 55, name: "NPC_DECOMPOSE_SERVICE", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 56, name: "NPC_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 57, name: "NPC_ESSENCE", record_size: 880, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_model", offset: 80, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "hello_msg", offset: 216, size: 512, kind: FieldKind::WString }] },
    TableSpec { index: 58, name: "TALK_PROC", record_size: 0, variable_size: true, fields: &[] },
    TableSpec { index: 59, name: "FACE_TEXTURE_ESSENCE", record_size: 480, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_base_tex", offset: 68, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "file_high_tex", offset: 196, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "tex_part_id", offset: 452, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "character_combo_id", offset: 456, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "gender_id", offset: 460, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "visualize_id", offset: 464, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "user_data", offset: 468, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "facepill_only", offset: 472, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 60, name: "FACE_SHAPE_ESSENCE", record_size: 348, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_shape", offset: 68, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "shape_part_id", offset: 324, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "character_combo_id", offset: 328, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "gender_id", offset: 332, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "visualize_id", offset: 336, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "user_data", offset: 340, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "facepill_only", offset: 344, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 61, name: "FACE_EMOTION_TYPE", record_size: 196, variable_size: false, fields: &[] },
    TableSpec { index: 62, name: "FACE_EXPRESSION_ESSENCE", record_size: 336, variable_size: false, fields: &[] },
    TableSpec { index: 63, name: "FACE_HAIR_ESSENCE", record_size: 472, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_hair_skin", offset: 68, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "file_hair_model", offset: 196, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "character_combo_id", offset: 452, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "gender_id", offset: 456, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "visualize_id", offset: 460, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "facepill_only", offset: 464, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 64, name: "FACE_MOUSTACHE_ESSENCE", record_size: 340, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_moustache_skin", offset: 68, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "character_combo_id", offset: 324, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "gender_id", offset: 328, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "visualize_id", offset: 332, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "facepill_only", offset: 336, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 65, name: "COLORPICKER_ESSENCE", record_size: 208, variable_size: false, fields: &[] },
    TableSpec { index: 66, name: "CUSTOMIZEDATA_ESSENCE", record_size: 332, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_data", offset: 68, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "character_combo_id", offset: 324, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "gender_id", offset: 328, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 67, name: "RECIPE_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 68, name: "RECIPE_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 69, name: "RECIPE_ESSENCE", record_size: 428, variable_size: false, fields: &[] },
    TableSpec { index: 70, name: "ENEMY_FACTION_CONFIG", record_size: 196, variable_size: false, fields: &[] },
    TableSpec { index: 71, name: "CHARRACTER_CLASS_CONFIG", record_size: 208, variable_size: false, fields: &[FieldSpec { name: "character_class_id", offset: 68, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "walk_speed", offset: 96, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "run_speed", offset: 100, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "swim_speed", offset: 104, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "fly_speed", offset: 108, size: 4, kind: FieldKind::Float32 }] },
    TableSpec { index: 72, name: "PARAM_ADJUST_CONFIG", record_size: 676, variable_size: false, fields: &[] },
    TableSpec { index: 73, name: "PLAYER_ACTION_INFO_CONFIG", record_size: 616, variable_size: false, fields: &[] },
    TableSpec { index: 74, name: "TASKDICE_ESSENCE", record_size: 512, variable_size: false, fields: &[] },
    TableSpec { index: 75, name: "TASKNORMALMATTER_ESSENCE", record_size: 344, variable_size: false, fields: &[] },
    TableSpec { index: 76, name: "FACE_FALING_ESSENCE", record_size: 340, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 4, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_faling_skin", offset: 68, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "character_combo_id", offset: 324, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "gender_id", offset: 328, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "visualize_id", offset: 332, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "facepill_only", offset: 336, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 77, name: "PLAYER_LEVELEXP_CONFIG", record_size: 668, variable_size: false, fields: &[] },
    TableSpec { index: 78, name: "MINE_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 79, name: "MINE_ESSENCE", record_size: 560, variable_size: false, fields: &[] },
    TableSpec { index: 80, name: "NPC_IDENTIFY_SERVICE", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 81, name: "FASHION_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 82, name: "FASHION_SUB_TYPE", record_size: 72, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "equip_fashion_mask", offset: 68, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 83, name: "FASHION_ESSENCE", record_size: 736, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_sub_type", offset: 8, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 12, size: 64, kind: FieldKind::WString }, FieldSpec { name: "realname", offset: 76, size: 32, kind: FieldKind::GbkString }, FieldSpec { name: "equip_location", offset: 364, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "level", offset: 368, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "require_level", offset: 372, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "require_dye_count", offset: 376, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "gender", offset: 388, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_hair", offset: 392, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_hair_texture", offset: 396, size: 4, kind: FieldKind::Int32 }] },
    TableSpec { index: 84, name: "FACETICKET_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 85, name: "FACETICKET_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 86, name: "FACETICKET_ESSENCE", record_size: 488, variable_size: false, fields: &[] },
    TableSpec { index: 87, name: "FACEPILL_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 88, name: "FACEPILL_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 89, name: "FACEPILL_ESSENCE", record_size: 3436, variable_size: false, fields: &[] },
    TableSpec { index: 90, name: "SUITE_ESSENCE", record_size: 292, variable_size: false, fields: &[] },
    TableSpec { index: 91, name: "GM_GENERATOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 92, name: "GM_GENERATOR_ESSENCE", record_size: 344, variable_size: false, fields: &[] },
    TableSpec { index: 93, name: "PET_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 94, name: "PET_ESSENCE", record_size: 684, variable_size: false, fields: &[FieldSpec { name: "ID", offset: 0, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "id_type", offset: 4, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "Name", offset: 8, size: 64, kind: FieldKind::WString }, FieldSpec { name: "file_model", offset: 72, size: 128, kind: FieldKind::GbkString }, FieldSpec { name: "character_combo_id", offset: 328, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "level_max", offset: 332, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "level_require", offset: 336, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "pet_snd_type", offset: 340, size: 4, kind: FieldKind::Int32 }, FieldSpec { name: "speed_a", offset: 384, size: 4, kind: FieldKind::Float32 }, FieldSpec { name: "speed_b", offset: 388, size: 4, kind: FieldKind::Float32 }] },
    TableSpec { index: 95, name: "PET_EGG_ESSENCE", record_size: 628, variable_size: false, fields: &[] },
    TableSpec { index: 96, name: "PET_FOOD_ESSENCE", record_size: 360, variable_size: false, fields: &[] },
    TableSpec { index: 97, name: "PET_FACETICKET_ESSENCE", record_size: 344, variable_size: false, fields: &[] },
    TableSpec { index: 98, name: "FIREWORKS_ESSENCE", record_size: 480, variable_size: false, fields: &[] },
    TableSpec { index: 99, name: "WAR_TANKCALLIN_ESSENCE", record_size: 344, variable_size: false, fields: &[] },
    TableSpec { index: 100, name: "NPC_WAR_TOWERBUILD_SERVICE", record_size: 148, variable_size: false, fields: &[] },
    TableSpec { index: 101, name: "PLAYER_SECONDLEVEL_CONFIG", record_size: 1092, variable_size: false, fields: &[] },
    TableSpec { index: 102, name: "NPC_RESETPROP_SERVICE", record_size: 368, variable_size: false, fields: &[] },
    TableSpec { index: 103, name: "NPC_PETNAME_SERVICE", record_size: 76, variable_size: false, fields: &[] },
    TableSpec { index: 104, name: "NPC_PETLEARNSKILL_SERVICE", record_size: 584, variable_size: false, fields: &[] },
    TableSpec { index: 105, name: "NPC_PETFORGETSKILL_SERVICE", record_size: 76, variable_size: false, fields: &[] },
    TableSpec { index: 106, name: "SKILLMATTER_ESSENCE", record_size: 356, variable_size: false, fields: &[] },
    TableSpec { index: 107, name: "REFINE_TICKET_ESSENCE", record_size: 444, variable_size: false, fields: &[] },
    TableSpec { index: 108, name: "DESTROYING_ESSENCE", record_size: 344, variable_size: false, fields: &[] },
    TableSpec { index: 109, name: "NPC_EQUIPBIND_SERVICE", record_size: 92, variable_size: false, fields: &[] },
    TableSpec { index: 110, name: "NPC_EQUIPDESTROY_SERVICE", record_size: 76, variable_size: false, fields: &[] },
    TableSpec { index: 111, name: "NPC_EQUIPUNDESTROY_SERVICE", record_size: 76, variable_size: false, fields: &[] },
    TableSpec { index: 112, name: "BIBLE_ESSENCE", record_size: 392, variable_size: false, fields: &[] },
    TableSpec { index: 113, name: "SPEAKER_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 114, name: "AUTOHP_ESSENCE", record_size: 356, variable_size: false, fields: &[] },
    TableSpec { index: 115, name: "AUTOMP_ESSENCE", record_size: 356, variable_size: false, fields: &[] },
    TableSpec { index: 116, name: "DOUBLE_EXP_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 117, name: "TRANSMITSCROLL_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 118, name: "DYE_TICKET_ESSENCE", record_size: 372, variable_size: false, fields: &[] },
    TableSpec { index: 119, name: "GOBLIN_ESSENCE", record_size: 1356, variable_size: false, fields: &[] },
    TableSpec { index: 120, name: "GOBLIN_EQUIP_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 121, name: "GOBLIN_EQUIP_ESSENCE", record_size: 392, variable_size: false, fields: &[] },
    TableSpec { index: 122, name: "GOBLIN_EXPPILL_ESSENCE", record_size: 352, variable_size: false, fields: &[] },
    TableSpec { index: 123, name: "SELL_CERTIFICATE_ESSENCE", record_size: 612, variable_size: false, fields: &[] },
    TableSpec { index: 124, name: "TARGET_ITEM_ESSENCE", record_size: 548, variable_size: false, fields: &[] },
    TableSpec { index: 125, name: "LOOK_INFO_ESSENCE", record_size: 344, variable_size: false, fields: &[] },
    TableSpec { index: 126, name: "UPGRADE_PRODUCTION_CONFIG", record_size: 1028, variable_size: false, fields: &[] },
    TableSpec { index: 127, name: "ACC_STORAGE_BLACKLIST_CONFIG", record_size: 2116, variable_size: false, fields: &[] },
    TableSpec { index: 128, name: "FACE_HAIR_TEXTURE_MAP", record_size: 1092, variable_size: false, fields: &[] },
    TableSpec { index: 129, name: "MULTI_EXP_CONFIG", record_size: 468, variable_size: false, fields: &[] },
    TableSpec { index: 130, name: "INC_SKILL_ABILITY_ESSENCE", record_size: 356, variable_size: false, fields: &[] },
    TableSpec { index: 131, name: "GOD_EVIL_CONVERT_CONFIG", record_size: 1092, variable_size: false, fields: &[] },
    TableSpec { index: 132, name: "WEDDING_CONFIG", record_size: 908, variable_size: false, fields: &[] },
    TableSpec { index: 133, name: "WEDDING_BOOKCARD_ESSENCE", record_size: 356, variable_size: false, fields: &[] },
    TableSpec { index: 134, name: "WEDDING_INVITECARD_ESSENCE", record_size: 344, variable_size: false, fields: &[] },
    TableSpec { index: 135, name: "SHARPENER_ESSENCE", record_size: 372, variable_size: false, fields: &[] },
    TableSpec { index: 136, name: "FACE_THIRDEYE_ESSENCE", record_size: 336, variable_size: false, fields: &[] },
    TableSpec { index: 137, name: "FACTION_FORTRESS_CONFIG", record_size: 1956, variable_size: false, fields: &[] },
    TableSpec { index: 138, name: "FACTION_BUILDING_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 139, name: "FACTION_BUILDING_ESSENCE", record_size: 280, variable_size: false, fields: &[] },
    TableSpec { index: 140, name: "FACTION_MATERIAL_ESSENCE", record_size: 376, variable_size: false, fields: &[] },
    TableSpec { index: 141, name: "CONGREGATE_ESSENCE", record_size: 508, variable_size: false, fields: &[] },
    TableSpec { index: 142, name: "ENGRAVE_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 143, name: "ENGRAVE_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 144, name: "ENGRAVE_ESSENCE", record_size: 560, variable_size: false, fields: &[] },
    TableSpec { index: 145, name: "NPC_ENGRAVE_SERVICE", record_size: 132, variable_size: false, fields: &[] },
    TableSpec { index: 146, name: "NPC_RANDPROP_SERVICE", record_size: 228, variable_size: false, fields: &[] },
    TableSpec { index: 147, name: "RANDPROP_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 148, name: "RANDPROP_ESSENCE", record_size: 280, variable_size: false, fields: &[] },
    TableSpec { index: 149, name: "WIKI_TABOO_CONFIG", record_size: 5188, variable_size: false, fields: &[] },
    TableSpec { index: 150, name: "FORCE_CONFIG", record_size: 736, variable_size: false, fields: &[] },
    TableSpec { index: 151, name: "FORCE_TOKEN_ESSENCE", record_size: 356, variable_size: false, fields: &[] },
    TableSpec { index: 152, name: "NPC_FORCE_SERVICE", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 153, name: "PLAYER_DEATH_DROP_CONFIG", record_size: 1092, variable_size: false, fields: &[] },
    TableSpec { index: 154, name: "DYNSKILLEQUIP_ESSENCE", record_size: 360, variable_size: false, fields: &[] },
    TableSpec { index: 155, name: "CONSUME_POINTS_CONFIG", record_size: 8260, variable_size: false, fields: &[] },
    TableSpec { index: 156, name: "ONLINE_AWARDS_CONFIG", record_size: 2632, variable_size: false, fields: &[] },
    TableSpec { index: 157, name: "COUNTRY_CONFIG", record_size: 1660, variable_size: false, fields: &[] },
    TableSpec { index: 158, name: "GM_ACTIVITY_CONFIG", record_size: 136, variable_size: false, fields: &[] },
    TableSpec { index: 159, name: "FASHION_WEAPON_CONFIG", record_size: 128, variable_size: false, fields: &[] },
    TableSpec { index: 160, name: "PET_EVOLVE_CONFIG", record_size: 428, variable_size: false, fields: &[] },
    TableSpec { index: 161, name: "PET_EVOLVED_SKILL_CONFIG", record_size: 84, variable_size: false, fields: &[] },
    TableSpec { index: 162, name: "MONEY_CONVERTIBLE_ESSENCE", record_size: 344, variable_size: false, fields: &[] },
    TableSpec { index: 163, name: "STONE_CHANGE_RECIPE_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 164, name: "STONE_CHANGE_RECIPE", record_size: 148, variable_size: false, fields: &[] },
    TableSpec { index: 165, name: "MERIDIAN_CONFIG", record_size: 308, variable_size: false, fields: &[] },
    TableSpec { index: 166, name: "PET_EVOLVED_SKILL_RAND_CONFIG", record_size: 440, variable_size: false, fields: &[] },
    TableSpec { index: 167, name: "AUTOTASK_DISPLAY_CONFIG", record_size: 4292, variable_size: false, fields: &[] },
    TableSpec { index: 168, name: "TOUCH_SHOP_CONFIG", record_size: 2244, variable_size: false, fields: &[] },
    TableSpec { index: 169, name: "TITLE_CONFIG", record_size: 1128, variable_size: false, fields: &[] },
    TableSpec { index: 170, name: "COMPLEX_TITLE_CONFIG", record_size: 1164, variable_size: false, fields: &[] },
    TableSpec { index: 171, name: "MONSTER_SPIRIT_ESSENCE", record_size: 356, variable_size: false, fields: &[] },
    TableSpec { index: 172, name: "PLAYER_SPIRIT_CONFIG", record_size: 232, variable_size: false, fields: &[] },
    TableSpec { index: 173, name: "PLAYER_REINCARNATION_CONFIG", record_size: 148, variable_size: false, fields: &[] },
    TableSpec { index: 174, name: "HISTORY_STAGE_CONFIG", record_size: 588, variable_size: false, fields: &[] },
    TableSpec { index: 175, name: "HISTORY_ADVANCE_CONFIG", record_size: 196, variable_size: false, fields: &[] },
    TableSpec { index: 176, name: "AUTOTEAM_CONFIG", record_size: 1148, variable_size: false, fields: &[] },
    TableSpec { index: 177, name: "PLAYER_REALM_CONFIG", record_size: 868, variable_size: false, fields: &[] },
    TableSpec { index: 178, name: "CHARIOT_CONFIG", record_size: 784, variable_size: false, fields: &[] },
    TableSpec { index: 179, name: "CHARIOT_WAR_CONFIG", record_size: 92, variable_size: false, fields: &[] },
    TableSpec { index: 180, name: "POKER_LEVELEXP_CONFIG", record_size: 488, variable_size: false, fields: &[] },
    TableSpec { index: 181, name: "POKER_SUITE_ESSENCE", record_size: 96, variable_size: false, fields: &[] },
    TableSpec { index: 182, name: "POKER_DICE_ESSENCE", record_size: 2396, variable_size: false, fields: &[] },
    TableSpec { index: 183, name: "POKER_SUB_TYPE", record_size: 80, variable_size: false, fields: &[] },
    TableSpec { index: 184, name: "POKER_ESSENCE", record_size: 728, variable_size: false, fields: &[] },
    TableSpec { index: 185, name: "TOKEN_SHOP_CONFIG", record_size: 324, variable_size: false, fields: &[] },
    TableSpec { index: 186, name: "SHOP_TOKEN_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 187, name: "GT_CONFIG", record_size: 76, variable_size: false, fields: &[] },
    TableSpec { index: 188, name: "RAND_SHOP_CONFIG", record_size: 2128, variable_size: false, fields: &[] },
    TableSpec { index: 189, name: "PROFIT_TIME_CONFIG", record_size: 72, variable_size: false, fields: &[] },
    TableSpec { index: 190, name: "FACTION_PVP_CONFIG", record_size: 468, variable_size: false, fields: &[] },
    TableSpec { index: 191, name: "UNIVERSAL_TOKEN_ESSENCE", record_size: 476, variable_size: false, fields: &[] },
    TableSpec { index: 192, name: "TASK_LIST_CONFIG", record_size: 1092, variable_size: false, fields: &[] },
    TableSpec { index: 193, name: "TASK_DICE_BY_WEIGHT_CONFIG", record_size: 204, variable_size: false, fields: &[] },
    TableSpec { index: 194, name: "FASHION_SUITE_ESSENCE", record_size: 224, variable_size: false, fields: &[] },
    TableSpec { index: 195, name: "FASHION_BEST_COLOR_CONFIG", record_size: 580, variable_size: false, fields: &[] },
    TableSpec { index: 196, name: "SIGN_AWARD_CONFIG", record_size: 316, variable_size: false, fields: &[] },
    TableSpec { index: 197, name: "ASTROLABE_ESSENCE", record_size: 764, variable_size: false, fields: &[] },
    TableSpec { index: 198, name: "ASTROLABE_RANDOM_ADDON_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 199, name: "ASTROLABE_INC_INNER_POINT_VALUE_ESSENCE", record_size: 396, variable_size: false, fields: &[] },
    TableSpec { index: 200, name: "ASTROLABE_INC_EXP_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 201, name: "ITEM_PACKAGE_BY_PROFESSION_ESSENCE", record_size: 444, variable_size: false, fields: &[] },
    TableSpec { index: 202, name: "ASTROLABE_LEVELEXP_CONFIG", record_size: 468, variable_size: false, fields: &[] },
    TableSpec { index: 203, name: "ASTROLABE_ADDON_RANDOM_CONFIG", record_size: 508, variable_size: false, fields: &[] },
    TableSpec { index: 204, name: "ASTROLABE_APPEARANCE_CONFIG", record_size: 1388, variable_size: false, fields: &[] },
    TableSpec { index: 205, name: "EQUIP_MAKE_HOLE_CONFIG", record_size: 1028, variable_size: false, fields: &[] },
    TableSpec { index: 206, name: "SOLO_TOWER_CHALLENGE_LEVEL_CONFIG", record_size: 2940, variable_size: false, fields: &[] },
    TableSpec { index: 207, name: "SOLO_TOWER_CHALLENGE_AWARD_PAGE_CONFIG", record_size: 308, variable_size: false, fields: &[] },
    TableSpec { index: 208, name: "SOLO_TOWER_CHALLENGE_AWARD_LIST_CONFIG", record_size: 1364, variable_size: false, fields: &[] },
    TableSpec { index: 209, name: "SOLO_TOWER_CHALLENGE_SCORE_COST_CONFIG", record_size: 8772, variable_size: false, fields: &[] },
    TableSpec { index: 210, name: "MNFACTION_WAR_CONFIG", record_size: 684, variable_size: false, fields: &[] },
    TableSpec { index: 211, name: "NPC_CROSS_SERVER_SERVICE", record_size: 104, variable_size: false, fields: &[] },
    TableSpec { index: 212, name: "FIREWORKS2_ESSENCE", record_size: 1416, variable_size: false, fields: &[] },
    TableSpec { index: 213, name: "FIX_POSITION_TRANSMIT_ESSENCE", record_size: 348, variable_size: false, fields: &[] },
    TableSpec { index: 214, name: "HOME_CONFIG", record_size: 1412, variable_size: false, fields: &[] },
    TableSpec { index: 215, name: "HOME_PRODUCTS_CONFIG", record_size: 624, variable_size: false, fields: &[] },
    TableSpec { index: 216, name: "HOME_RESOURCE_PRODUCE_CONFIG", record_size: 716, variable_size: false, fields: &[] },
    TableSpec { index: 217, name: "HOME_FORMULAS_PRODUCE_RECIPE", record_size: 232, variable_size: false, fields: &[] },
    TableSpec { index: 218, name: "HOME_FORMULAS_ITEM_ESSENCE", record_size: 360, variable_size: false, fields: &[] },
    TableSpec { index: 219, name: "HOME_PRODUCE_SERVICE_CONFIG", record_size: 1092, variable_size: false, fields: &[] },
    TableSpec { index: 220, name: "HOME_FACTORY_CONFIG", record_size: 520, variable_size: false, fields: &[] },
    TableSpec { index: 221, name: "HOME_ITEM_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 222, name: "HOME_ITEM_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 223, name: "HOME_ITEM_ENTITY", record_size: 904, variable_size: false, fields: &[] },
    TableSpec { index: 224, name: "HOME_FORMULAS_PRODUCE_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 225, name: "HOME_FORMULAS_PRODUCE_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 226, name: "HOME_FORMULAS_ITEM_MAJOR_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 227, name: "HOME_FORMULAS_ITEM_SUB_TYPE", record_size: 68, variable_size: false, fields: &[] },
    TableSpec { index: 228, name: "HOME_STORAGE_TASK_CONFIG", record_size: 344, variable_size: false, fields: &[] },
    TableSpec { index: 229, name: "WISH_TRIBUTE_ESSENCE", record_size: 368, variable_size: false, fields: &[] },
    TableSpec { index: 230, name: "RED_PACKET_PAPER_ESSENCE", record_size: 504, variable_size: false, fields: &[] },
    TableSpec { index: 231, name: "LOTTORY_TICKET_STORAGE_CONFIG", record_size: 1668, variable_size: false, fields: &[] },
    TableSpec { index: 232, name: "LOTTORY_TICKET_COST_CONFIG", record_size: 116, variable_size: false, fields: &[] },
    TableSpec { index: 233, name: "LOTTORY_TICKET_OTHER_AWARD_CONFIG", record_size: 508, variable_size: false, fields: &[] },
];

fn layout_for(version: u32) -> Option<&'static [TableSpec]> {
    match version {
        7 => Some(V7_TABLES),
        156 => Some(V156_TABLES),
        159 => Some(V159_TABLES),
        _ => None,
    }
}

pub(crate) fn parse_tables(bytes: &[u8], expected_version: u32) -> Result<ParsedTables, String> {
    if bytes.len() < 8 {
        return Err(format!(
            "elements.data v{expected_version} is too small for its header"
        ));
    }
    let raw_version = read_u32(bytes, 0)?;
    let version = raw_version & 0xffff;
    if raw_version >> 16 != 0x3000 {
        return Err(format!(
            "elements.data has an unrecognized family header 0x{raw_version:08x}"
        ));
    }
    if version != expected_version {
        return Err(format!(
            "elements.data header is v{version}, expected v{expected_version}"
        ));
    }
    let second = read_u32(bytes, 4)?;
    let header_size = if second > 900_000_000 { 8 } else { 4 };
    if (version == 7 && header_size != 4) || (version != 7 && header_size != 8) {
        return Err(format!(
            "elements.data v{version} has an unexpected header size {header_size}"
        ));
    }
    let layout = layout_for(version)
        .ok_or_else(|| format!("no Walker table layout for elements.data v{version}"))?;
    let mut offset = header_size;
    let mut tables = HashMap::new();

    for table in layout {
        if table.variable_size {
            if table.name != "TALK_PROC" {
                return Err(format!(
                    "unhandled variable table {} at index {}",
                    table.name, table.index
                ));
            }
            offset = skip_talk_proc(bytes, offset)?;
            continue;
        }
        if table.record_size == 0 {
            return Err(format!("table {} has no fixed record size", table.name));
        }
        let count = read_u32(bytes, offset)? as usize;
        let start = offset
            .checked_add(4)
            .ok_or("elements.data offset overflow")?;
        let end = advance(bytes, start, count, table.record_size)?;
        if !table.fields.is_empty() {
            let mut records = Vec::with_capacity(count);
            for index in 0..count {
                let begin = start + index * table.record_size;
                records.push(decode_record(
                    &bytes[begin..begin + table.record_size],
                    table,
                )?);
            }
            tables.insert(table.name.to_string(), records);
        }
        offset = end;

        if version != 7 {
            match table.name {
                "ARMORRUNE_ESSENCE" => {
                    offset = skip_control_block(bytes, offset, 0xab76_89dd, true)?;
                }
                "WAR_TANKCALLIN_ESSENCE" => {
                    offset = skip_control_block(bytes, offset, 0xee35_679f, false)?;
                }
                _ => {}
            }
        }
    }

    if offset != bytes.len() {
        return Err(format!(
            "elements.data v{version} layout ended at {offset}, file has {} bytes ({} trailing)",
            bytes.len(),
            bytes.len().saturating_sub(offset)
        ));
    }
    Ok(ParsedTables { tables })
}

fn decode_record(bytes: &[u8], table: &TableSpec) -> Result<Record, String> {
    let mut record = HashMap::with_capacity(table.fields.len());
    for field in table.fields {
        let end = field
            .offset
            .checked_add(field.size)
            .ok_or("record field overflow")?;
        let raw = bytes.get(field.offset..end).ok_or_else(|| {
            format!(
                "{} field {} exceeds its {}-byte record",
                table.name, field.name, table.record_size
            )
        })?;
        let value = match field.kind {
            FieldKind::Int32 => {
                if raw.len() != 4 {
                    return Err(format!(
                        "{} field {} is not a 32-bit integer",
                        table.name, field.name
                    ));
                }
                FieldValue::Int(i64::from(i32::from_le_bytes(raw.try_into().unwrap())))
            }
            FieldKind::Float32 => {
                if raw.len() != 4 {
                    return Err(format!(
                        "{} field {} is not a 32-bit float",
                        table.name, field.name
                    ));
                }
                let value = f32::from_le_bytes(raw.try_into().unwrap());
                if !value.is_finite() {
                    return Err(format!("{} field {} is not finite", table.name, field.name));
                }
                FieldValue::Float(f64::from(value))
            }
            FieldKind::WString => {
                let units: Vec<u16> = raw
                    .chunks_exact(2)
                    .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
                    .take_while(|unit| *unit != 0)
                    .collect();
                FieldValue::Text(String::from_utf16_lossy(&units))
            }
            FieldKind::GbkString => {
                let raw = nul_terminated(raw);
                FieldValue::Text(encoding_rs::GBK.decode(raw).0.into_owned())
            }
        };
        record.insert(field.name.to_string(), value);
    }
    Ok(record)
}

fn nul_terminated(bytes: &[u8]) -> &[u8] {
    &bytes[..bytes
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(bytes.len())]
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, String> {
    let raw = bytes
        .get(
            offset
                ..offset
                    .checked_add(4)
                    .ok_or("elements.data offset overflow")?,
        )
        .ok_or_else(|| format!("truncated elements.data at offset {offset}"))?;
    Ok(u32::from_le_bytes(raw.try_into().unwrap()))
}

fn advance(bytes: &[u8], offset: usize, count: usize, size: usize) -> Result<usize, String> {
    let end = count
        .checked_mul(size)
        .and_then(|length| offset.checked_add(length))
        .ok_or("elements.data table size overflow")?;
    if end > bytes.len() {
        return Err(format!(
            "elements.data table extends to {end}, beyond {} bytes",
            bytes.len()
        ));
    }
    Ok(end)
}

fn skip_control_block(
    bytes: &[u8],
    offset: usize,
    expected_tag: u32,
    has_timestamp: bool,
) -> Result<usize, String> {
    let tag = read_u32(bytes, offset)?;
    if tag != expected_tag {
        return Err(format!("unexpected elements.data control tag 0x{tag:08x} at {offset}, expected 0x{expected_tag:08x}"));
    }
    let length = read_u32(bytes, offset + 4)? as usize;
    let mut end = advance(
        bytes,
        offset.checked_add(8).ok_or("control block overflow")?,
        length,
        1,
    )?;
    if has_timestamp {
        end = advance(bytes, end, 1, 4)?;
    }
    Ok(end)
}

pub(crate) fn skip_talk_proc(bytes: &[u8], offset: usize) -> Result<usize, String> {
    let count = read_u32(bytes, offset)? as usize;
    let mut cursor = offset.checked_add(4).ok_or("talk table overflow")?;
    for _ in 0..count {
        cursor = advance(bytes, cursor, 1, 132)?; // id + fixed 64-character UTF-16 text
        let windows = read_u32(bytes, cursor)? as usize;
        cursor = cursor.checked_add(4).ok_or("talk window overflow")?;
        for _ in 0..windows {
            cursor = advance(bytes, cursor, 1, 8)?; // id + parent id
            let text_length = read_u32(bytes, cursor)? as usize;
            cursor = cursor.checked_add(4).ok_or("talk text overflow")?;
            cursor = advance(bytes, cursor, text_length, 2)?;
            let options = read_u32(bytes, cursor)? as usize;
            cursor = cursor.checked_add(4).ok_or("talk options overflow")?;
            cursor = advance(bytes, cursor, options, 136)?;
        }
    }
    Ok(cursor)
}

#[cfg(test)]
pub(crate) fn synthetic_file(version: u32, records: &[(&str, Vec<Vec<u8>>)]) -> Vec<u8> {
    let layout = layout_for(version).expect("known test layout");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(0x3000_0000u32 | version).to_le_bytes());
    if version != 7 {
        bytes.extend_from_slice(&1_700_000_000u32.to_le_bytes());
    }
    for table in layout {
        if table.variable_size {
            bytes.extend_from_slice(&0u32.to_le_bytes());
            continue;
        }
        let table_records = records
            .iter()
            .find(|(name, _)| *name == table.name)
            .map(|(_, rows)| rows.as_slice())
            .unwrap_or(&[]);
        bytes.extend_from_slice(&(table_records.len() as u32).to_le_bytes());
        for record in table_records {
            assert_eq!(
                record.len(),
                table.record_size,
                "test record size for {}",
                table.name
            );
            bytes.extend_from_slice(record);
        }
        if version != 7 && table.name == "ARMORRUNE_ESSENCE" {
            bytes.extend_from_slice(&0xab76_89ddu32.to_le_bytes());
            bytes.extend_from_slice(&0u32.to_le_bytes());
            bytes.extend_from_slice(&1_700_000_000u32.to_le_bytes());
        }
        if version != 7 && table.name == "WAR_TANKCALLIN_ESSENCE" {
            bytes.extend_from_slice(&0xee35_679fu32.to_le_bytes());
            bytes.extend_from_slice(&0u32.to_le_bytes());
        }
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_layouts_parse_empty_tables_and_reject_trailing_bytes() {
        for version in [7, 156, 159] {
            let bytes = synthetic_file(version, &[]);
            assert!(parse_tables(&bytes, version).is_ok(), "v{version}");
            let mut trailing = bytes;
            trailing.push(0);
            assert!(parse_tables(&trailing, version).is_err(), "v{version}");
        }
    }

    #[test]
    fn rejects_wrong_header_family_and_version() {
        let mut bytes = synthetic_file(156, &[]);
        bytes[0..4].copy_from_slice(&0x2000_009cu32.to_le_bytes());
        assert!(parse_tables(&bytes, 156).unwrap_err().contains("family"));
        let bytes = synthetic_file(156, &[]);
        assert!(parse_tables(&bytes, 159)
            .unwrap_err()
            .contains("expected v159"));
    }
}
